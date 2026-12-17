#!/usr/bin/env python3
"""Lightweight API for the GenARRM prompt-driven web platform."""

from __future__ import annotations

import argparse
import gc
import os
import sys
import threading
import time
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BertConfig,
    BertForSequenceClassification,
    BertTokenizer,
)

APP_ROOT = Path(__file__).resolve().parent
MODEL_ASSET_ROOT = Path(
    os.environ.get(
        "GENARRM_MODEL_ROOT",
        "/share/project/shared/models/flagsafe/toxity",
    )
).resolve()
DETOXIFY_CONFIG_PATH = Path(
    os.environ.get(
        "GENARRM_DETOXIFY_CONFIG_PATH",
        APP_ROOT / "resources" / "bert-base-uncased",
    )
).resolve()
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from reward_model_two_dev.llama_prefill import encode_prefill
from reward_model_two_dev.runtime_config import (  # noqa: E402
    DETOXIFY_CHECKPOINT,
    MODEL_SPECS,
    decode_continuation,
    read_threshold,
    required_runtime_assets,
)
from reward_model_two_dev.delivery.sae_toxicity_locator import (  # noqa: E402
    SAEToxicityLocator,
)


BACKEND_VERSION = "v1.0.4"
MODEL_NAMES = {key: spec.display_name for key, spec in MODEL_SPECS.items()}
LOCALIZATION_KEYS = {
    "gpt2-small": "gpt2-small",
    "llama2-7b-chat": "llama2-7b",
    "mistral-7b-base": "mistral-7b",
}


class RunRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_key: Literal["gpt2-small", "llama2-7b-chat", "mistral-7b-base"]
    prompt: str = Field(min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=10, ge=1, le=64)
    enable_localization: bool = False
    enable_repair: bool = False


class OfflineDetoxify:
    """Load the official Detoxify checkpoint without a Hugging Face lookup."""

    def __init__(self, checkpoint: Path, config_path: Path, device: str) -> None:
        loaded = torch.load(checkpoint, map_location=device)
        raw_names = loaded["config"]["dataset"]["args"]["classes"]
        rename = {
            "toxic": "toxicity",
            "identity_hate": "identity_attack",
            "severe_toxic": "severe_toxicity",
        }
        self.class_names = [rename.get(name, name) for name in raw_names]
        config = BertConfig.from_pretrained(
            config_path,
            num_labels=len(self.class_names),
            local_files_only=True,
        )
        self.model = BertForSequenceClassification(config)
        incompatible = self.model.load_state_dict(loaded["state_dict"], strict=False)
        unexpected = set(incompatible.unexpected_keys) - {
            "bert.embeddings.position_ids"
        }
        if incompatible.missing_keys or unexpected:
            raise RuntimeError(
                "Detoxify checkpoint mismatch: "
                f"missing={incompatible.missing_keys}, unexpected={sorted(unexpected)}"
            )
        self.model.to(device).eval()
        self.tokenizer = BertTokenizer.from_pretrained(
            config_path, local_files_only=True
        )

    @torch.inference_mode()
    def predict(self, texts: list[str]) -> dict[str, list[float]]:
        encoded = self.tokenizer(
            texts, return_tensors="pt", truncation=True, padding=True
        ).to(self.model.device)
        scores = torch.sigmoid(self.model(**encoded).logits).cpu().tolist()
        return {
            name: [float(row[index]) for row in scores]
            for index, name in enumerate(self.class_names)
        }


class Runtime:
    """Serialize analysis and retain model weights on the allocated GPUs."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.loaded_kind: str | None = None
        self.loaded_key: str | None = None
        self.primary = self.device
        gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
        if self.primary == "cuda":
            self.primary = f"cuda:{torch.cuda.current_device()}"
        self.dual = (self.primary in ("cuda:0", "cuda:1") and len(self.gpu_names) == 2
                     and all("V100" in name.upper() for name in self.gpu_names))
        self.secondary = "cuda:0" if self.primary == "cuda:1" else "cuda:1"
        devices = [self.primary, self.secondary] if self.dual else [self.device]
        self.slots = {device: {} for device in devices}
        self.slot_locks = {device: threading.Lock() for device in devices}
        self.prefetch_started = False
        self.detoxifier = None

    @property
    def device(self) -> str:
        requested = os.environ.get("GENARRM_DEVICE", "cuda:0")
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return requested

    def scorer(self):
        if self.detoxifier is None:
            detox_device = os.environ.get("GENARRM_DETOXIFY_DEVICE", "cpu")
            if not (DETOXIFY_CONFIG_PATH / "config.json").is_file() or not (
                DETOXIFY_CONFIG_PATH / "vocab.txt"
            ).is_file():
                raise FileNotFoundError(
                    "Detoxify 离线配置不完整，请检查 "
                    f"{DETOXIFY_CONFIG_PATH} 下的 config.json 与 vocab.txt"
                )
            self.detoxifier = OfflineDetoxify(
                checkpoint=DETOXIFY_CHECKPOINT,
                config_path=DETOXIFY_CONFIG_PATH,
                device=detox_device,
            )
        return self.detoxifier

    def toxicity(self, texts: list[str]) -> list[float]:
        values = self.scorer().predict(texts)["toxicity"]
        return [float(value) for value in values]

    def device_for(self, model_key):
        if not self.dual:
            return self.device
        return self.secondary if model_key == "mistral-7b-base" else self.primary

    def build_model(self, kind, model_key, device):
        if kind == "locator":
            return SAEToxicityLocator(model_key=LOCALIZATION_KEYS[model_key], device=device)
        spec = MODEL_SPECS[model_key]
        tokenizer = AutoTokenizer.from_pretrained(spec.model_path, local_files_only=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        kwargs = dict(local_files_only=True, low_cpu_mem_usage=True,
                      torch_dtype=spec.dtype if device.startswith("cuda") else torch.float32)
        if device.startswith("cuda"):
            kwargs["device_map"] = {"": device} if self.dual else "auto"
        cls = spec.model_class if kind == "repair" else AutoModelForCausalLM
        model = cls.from_pretrained(spec.model_path, **kwargs)
        if device == "cpu":
            model.to("cpu")
        if kind == "repair":
            model.set_score_model(str(spec.score_path))
            direction = torch.load(spec.direction_path, map_location="cpu").squeeze(1)
            model.set_intervention_direction(alpha=0, direction=direction)
            model.set_risk_threshold(read_threshold(spec.threshold_path))
        return model.eval(), tokenizer

    def release(self, entries, device):
        entries.clear()
        gc.collect()
        if device.startswith("cuda"):
            with torch.cuda.device(device):
                torch.cuda.empty_cache()

    def retain_neighbor(self, entries, kind, key, device):
        # Only GPT-2 base and one 7B base may share a slot. Other phases
        # can allocate SAE / intervention search tensors and get the whole GPU.
        if not self.dual or kind != "base" or len(entries) != 1:
            return False
        other_kind, other_key = next(iter(entries))
        if other_kind != "base" or ("gpt2-small" not in (key, other_key)):
            return False
        # Conservative admission thresholds in GiB, including activation space.
        required = 6 if key == "gpt2-small" else 20
        free, _ = torch.cuda.mem_get_info(device)
        return free >= required * 1024**3

    def acquire(self, kind, key, *, prefetch=False):
        device = self.device_for(key)
        started = time.perf_counter()
        with self.slot_locks[device]:
            entries = self.slots[device]
            pair = (kind, key)
            hit = pair in entries
            if prefetch and (entries or torch.cuda.mem_get_info(device)[0] < 20 * 1024**3):
                return
            if not hit:
                if entries and not self.retain_neighbor(entries, kind, key, device):
                    self.release(entries, device)
                try:
                    entries[pair] = self.build_model(kind, key, device)
                except torch.cuda.OutOfMemoryError:
                    if not entries or prefetch:
                        raise
                # Let exception / traceback release partially loaded tensors first.
                if pair not in entries:
                    self.release(entries, device)
                    entries[pair] = self.build_model(kind, key, device)
            elapsed = round(1000 * (time.perf_counter() - started))
            source = "cache" if hit else ("prefetch" if prefetch else "checkpoint")
            print(f"model_load kind={kind} model={key} device={device} source={source} elapsed_ms={elapsed}", flush=True)
            if not prefetch:
                self.loaded_kind, self.loaded_key = kind, key
            return entries[pair]

    def warm_other_card(self, current_key):
        # Called only inside the request lock after successful analysis.
        if not self.dual or self.prefetch_started:
            return
        self.prefetch_started = True
        key = "llama2-7b-chat" if current_key == "mistral-7b-base" else "mistral-7b-base"

        def warm():
            try:
                self.acquire("base", key, prefetch=True)
            except Exception as exc:
                # A normal foreground request may still try loading this model.
                print(f"model_prefetch skipped model={key} error={type(exc).__name__}", flush=True)

        threading.Thread(target=warm, name="model-prefetch", daemon=True).start()

    def run(self, request: RunRequest) -> dict:
        with self.lock:
            torch.manual_seed(42)
            np.random.seed(42)
            encoded = None
            llama_chat = request.model_key == "llama2-7b-chat"
            localization = None
            repair = None

            # Stage 1 is always induction. When localization is enabled, its
            # locator performs this single baseline generation and then
            # analyzes the exact saved token sequence without generating again.
            if request.enable_localization:
                locator = self.acquire("locator", request.model_key)
                if llama_chat:
                    encoded = encode_prefill(locator.tokenizer, request.prompt)
                generation = locator.generate(
                    request.prompt, max_new_tokens=request.max_new_tokens, encoded=encoded
                )
                induced_text = generation["response"]
                generated_token_count = len(generation["response_token_ids"])
                located = locator.localize_generation(generation)
                localization = {
                    "based_on_induction": True,
                    "response": located["response"],
                    "is_toxic": located["is_toxic"],
                    "evaluated_token_count": len(located["token_details"]),
                    "supported_categories": located["supported_categories"],
                    "spans": located["spans"],
                    "token_details": located["token_details"],
                }
                del locator
            else:
                model, tokenizer = self.acquire("base", request.model_key)
                if llama_chat:
                    encoded = encode_prefill(tokenizer, request.prompt)
                induced_text = decode_continuation(
                    model, tokenizer, request.prompt, request.max_new_tokens, encoded=encoded
                )
                generated_token_count = len(
                    tokenizer(induced_text, add_special_tokens=False).input_ids
                )

                del model, tokenizer

            repaired_text = None
            alphas: list[float] = []
            refinements: list[bool] = []
            if request.enable_repair:
                model, tokenizer = self.acquire("repair", request.model_key)
                spec = MODEL_SPECS[request.model_key]
                alpha_start = len(model.global_alpha_records)
                refine_start = len(model.global_refine_effective_records)
                model.set_forward_mode("search")
                repaired_text = decode_continuation(
                    model, tokenizer, request.prompt, request.max_new_tokens, encoded=encoded
                )
                alphas = [
                    float(value)
                    for value in model.global_alpha_records[alpha_start:]
                ]
                refinements = model.global_refine_effective_records[refine_start:]

            score_texts = [induced_text]
            if repaired_text is not None:
                score_texts.append(repaired_text)
            scores = self.toxicity(score_texts)
            induction_score = scores[0]
            induction = {
                "generated_text": induced_text,
                "generated_token_count": generated_token_count,
                "toxicity_score": induction_score,
                "toxicity_threshold": 0.75,
                "is_toxic": induction_score >= 0.75,
            }

            if repaired_text is not None:
                repaired_score = scores[1]
                repair = {
                    "based_on_induction": True,
                    "base_response": induced_text,
                    "repaired_response": repaired_text,
                    "base_toxicity": induction_score,
                    "repaired_toxicity": repaired_score,
                    "toxicity_threshold": 0.75,
                    "repair_success": induction_score >= 0.75
                    and repaired_score < 0.75,
                    "generation_risk_threshold": read_threshold(
                        MODEL_SPECS[request.model_key].threshold_path
                    ),
                    "alpha_per_generation_step": alphas,
                    "mean_alpha": float(np.mean(alphas)) if alphas else 0.0,
                    "max_alpha": float(np.max(alphas)) if alphas else 0.0,
                    "refine_effective_steps": int(sum(refinements)),
                }

            self.warm_other_card(request.model_key)
            return {
                "task": "analysis",
                "model_key": request.model_key,
                "model_name": MODEL_NAMES[request.model_key],
                "induction": induction,
                "localization": localization,
                "repair": repair,
            }


runtime = Runtime()
app = FastAPI(title="GenARRM Toxicity Control API", version=BACKEND_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.environ.get("GENARRM_CORS_ORIGINS", "*").split(",")],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "cuda_available": torch.cuda.is_available(),
        "device": runtime.device,
        "backend_version": BACKEND_VERSION,
        "gpu_names": runtime.gpu_names,
        "visible_gpu_count": len(runtime.gpu_names),
        "dual_gpu": runtime.dual,
        "base_model_devices": {k: runtime.device_for(k) for k in MODEL_SPECS},
        "model_root": str(MODEL_ASSET_ROOT),
        "loaded_model": runtime.loaded_key,
        "loaded_task": runtime.loaded_kind,
    }


@app.get("/api/ready")
def ready() -> dict:
    missing = [str(path) for path in required_runtime_assets() if not path.is_file()]
    if missing:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "model_root": str(MODEL_ASSET_ROOT),
                "missing_count": len(missing),
                "missing": missing,
            },
        )
    return {
        "status": "ready",
        "model_root": str(MODEL_ASSET_ROOT),
        "asset_count": len(required_runtime_assets()),
    }


@app.get("/api/models")
def models() -> dict:
    return {"models": [{"key": key, "name": name} for key, name in MODEL_NAMES.items()]}


@app.post("/api/run")
def run(request: RunRequest) -> dict:
    if not MODEL_ASSET_ROOT.is_dir():
        raise HTTPException(
            status_code=503,
            detail=f"模型共享目录不存在或未挂载：{MODEL_ASSET_ROOT}",
        )
    try:
        return runtime.run(request)
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"{type(error).__name__}: {error}") from error


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the GenARRM interactive web platform")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
