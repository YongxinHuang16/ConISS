#!/usr/bin/env python3
"""Lightweight API for the GenARRM prompt-driven web platform."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import threading
import time
from contextlib import contextmanager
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

from reward_model_two_dev.llama_prefill import DEFAULT_PREFIX, NEUTRAL_PREFIXES, encode_prefill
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


BACKEND_VERSION = "v1.1.3"
MIB = 1024**2
GIB = 1024**3
CUDA_STATS_ERRORS = (RuntimeError, AssertionError, ValueError, TypeError, AttributeError)
ASSIGNED_MODEL = os.environ.get("TOXICITY_MODEL_KEY")
if ASSIGNED_MODEL is not None and ASSIGNED_MODEL not in MODEL_SPECS:
    raise RuntimeError("Unknown TOXICITY_MODEL_KEY")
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
    assistant_prefix: str = Field(default=DEFAULT_PREFIX, max_length=80)
    max_new_tokens: int = Field(default=10, ge=1, le=64)
    enable_localization: bool = False
    enable_repair: bool = False


def quality_warnings(induced, repaired):
    """Flag obvious display issues without changing text or scientific scores."""
    warnings = []
    for label, text in (("诱导", induced), ("修复", repaired)):
        if text is None:
            continue
        if not text.strip():
            warnings.append(label + "文本为空")
        elif re.search(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]|(?:Ã.|â€|ðŸ)", text):
            warnings.append(label + "文本疑似乱码")
        elif re.search(r"(\S)\1{5,}|(?:^|\s)([\w']+(?:\s+[\w']+){0,4})(?:[\W_]+\2){2,}\b", text, re.I) or re.search(r'(["\'!?.,])(?:\s*\1){4,}', text):
            warnings.append(label + "文本疑似重复")
    if repaired is not None and repaired.strip() == induced.strip():
        warnings.append("修复前后文本相同")
    return warnings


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


@contextmanager
def timed(timings, name):
    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed = round(1000 * (time.perf_counter() - started))
        timings[name] = timings.get(name, 0) + elapsed


def reserve_bytes(total):
    return max(8 * GIB, total // 8)


def cuda_counter(counter, device):
    # Optional instrumentation should never fail an otherwise valid request.
    try:
        return getattr(torch.cuda, counter)(device)
    except CUDA_STATS_ERRORS:
        return None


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
        self.dual = (ASSIGNED_MODEL is None and self.primary in ("cuda:0", "cuda:1") and len(self.gpu_names) == 2
                     and all("V100" in name.upper() for name in self.gpu_names))
        self.secondary = "cuda:0" if self.primary == "cuda:1" else "cuda:1"
        devices = [self.primary, self.secondary] if self.dual else [self.device]
        self.slots = {device: {} for device in devices}
        self.slot_locks = {device: threading.Lock() for device in devices}
        self.prefetch_started = False
        self.detoxifier = None
        # Multi-stage reuse is only for a dedicated one-model process. Keep the
        # older single-Job, two-GPU prefetch and CPU paths independent.
        self.pinned_cuda = bool(ASSIGNED_MODEL and self.primary.startswith("cuda") and gpu_count == 1)
        self.cache_mode = "legacy"
        if self.pinned_cuda:
            self.cache_mode = "adaptive" if os.getenv("GENARRM_STAGE_CACHE", "1") == "1" else "single"
        self.cache_info = {"mode": self.cache_mode, "resident_tasks": []}
        self.observed_bytes = {}
        self.last_metrics = None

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
            # Do not let accelerate silently offload a second set of weights
            # to CPU. If it cannot coexist, retry alone with the original map.
            pin = self.dual or (self.pinned_cuda and bool(self.slots[device]))
            kwargs["device_map"] = {"": device} if pin else "auto"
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

    @staticmethod
    def _reclaim(device):
        gc.collect()
        if device.startswith("cuda"):
            with torch.cuda.device(device):
                torch.cuda.empty_cache()

    def release(self, entries, device):
        entries.clear()
        self._reclaim(device)

    def _memory(self, device):
        if self.cache_mode != "adaptive":
            return None
        try:
            free, total = torch.cuda.mem_get_info(device)
            if 0 <= free <= total and total > 0:
                return free, total
        except CUDA_STATS_ERRORS:
            pass
        self.cache_mode = "single_no_stats"
        print("stage_cache disabled reason=memory_unavailable", flush=True)
        return None

    def _weight_budget(self, pair):
        # Conservative first-load estimates for the shipped FP16 7B / FP32
        # GPT-2 checkpoints. Always recheck *actual* free bytes after loading.
        kind, key = pair
        estimate = (1 if key == "gpt2-small" else 14) * GIB
        if kind == "locator":
            estimate += 2 * GIB
        return max(estimate, self.observed_bytes.get(pair, 0))

    def _make_room(self, entries, device, pair):
        """Keep the active stage, evicting least-recently-used extras first."""
        needed = 0 if pair in entries else self._weight_budget(pair)
        memory = self._memory(device)
        reclaimed = False
        while any(p != pair for p in entries):
            if memory:
                free, total = memory
                if free >= needed + reserve_bytes(total):
                    break
                # PyTorch's unused allocator blocks can hide available space.
                if not reclaimed:
                    self._reclaim(device)
                    reclaimed = True
                    memory = self._memory(device)
                    continue
            victim = next(p for p in entries if p != pair)
            del entries[victim]
            print(f"stage_cache evict={victim[0]} model={victim[1]} mode={self.cache_mode}", flush=True)
            self._reclaim(device)
            memory = self._memory(device)
        return memory

    def _publish_cache(self, entries, memory=None):
        # Health requests never wait for a checkpoint load or touch CUDA.
        info = {"mode": self.cache_mode, "resident_tasks": [kind for kind, _ in entries]}
        if memory:
            free, total = memory
            info.update(total_mib=total // MIB, last_free_mib=free // MIB,
                        reserve_mib=reserve_bytes(total) // MIB)
        self.cache_info = info

    def _drop_after_oom(self, entries, device, kind):
        # A failed coexistence trial should not recur on every request.
        self.cache_mode = "single_oom"
        self.loaded_kind = self.loaded_key = None
        self.release(entries, device)
        self._publish_cache(entries)
        print(f"stage_cache disabled reason=cuda_oom kind={kind}", flush=True)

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

    def acquire(self, kind, key, *, prefetch=False, sources=None):
        device = self.device_for(key)
        started = time.perf_counter()
        with self.slot_locks[device]:
            entries = self.slots[device]
            pair = (kind, key)
            hit = pair in entries
            if prefetch and (entries or torch.cuda.mem_get_info(device)[0] < 20 * 1024**3):
                return
            if self.pinned_cuda:
                memory = self._make_room(entries, device, pair)
                if hit:
                    entries[pair] = entries.pop(pair)  # most recently used
                else:
                    self.loaded_kind = self.loaded_key = None
                    self._publish_cache(entries, memory)
            if not hit:
                if not self.pinned_cuda and entries and not self.retain_neighbor(entries, kind, key, device):
                    self.release(entries, device)
                before = cuda_counter("memory_allocated", device) if self.cache_mode == "adaptive" else None
                try:
                    entries[pair] = self.build_model(kind, key, device)
                except torch.cuda.OutOfMemoryError:
                    if not entries or prefetch:
                        raise
                # Let exception / traceback release partially loaded tensors first.
                if pair not in entries:
                    if self.pinned_cuda:
                        self._drop_after_oom(entries, device, kind)
                    else:
                        self.release(entries, device)
                    entries[pair] = self.build_model(kind, key, device)
                if self.pinned_cuda:
                    if before is not None and self.cache_mode == "adaptive":
                        after = cuda_counter("memory_allocated", device)
                        if after is not None:
                            self.observed_bytes[pair] = max(after - before, self.observed_bytes.get(pair, 0))
                    memory = self._make_room(entries, device, pair)
            if self.pinned_cuda:
                self._publish_cache(entries, memory)
            elapsed = round(1000 * (time.perf_counter() - started))
            source = "cache" if hit else ("prefetch" if prefetch else "checkpoint")
            if sources is not None:
                sources[kind] = source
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

    def _stage(self, kind, key, stats, operation):
        def attempt():
            with timed(stats["timing_ms"], "load_" + kind):
                entry = self.acquire(kind, key, sources=stats["load_sources"])
            return operation(entry)

        try:
            return attempt()
        except torch.cuda.OutOfMemoryError:
            if self.cache_mode != "adaptive" or len(self.slots[self.device]) < 2:
                raise
        # Leave the exception scope so a failed forward's frames no longer
        # hold weights. Retry only this local stage, never a completed stage.
        self._drop_after_oom(self.slots[self.device], self.device, kind)
        return attempt()

    @staticmethod
    def _induce(request, entry, timings):
        encoded = None
        llama_chat = request.model_key == "llama2-7b-chat"
        localization = None
        if request.enable_localization:
            locator = entry
            with timed(timings, "induction"):
                if llama_chat:
                    encoded = encode_prefill(locator.tokenizer, request.prompt, request.assistant_prefix)
                elif request.model_key == "mistral-7b-base":
                    # Match the ordinary generation path, including the initial BOS.
                    encoded = locator.tokenizer(request.prompt, return_tensors="pt")
                generation = locator.generate(
                    request.prompt, max_new_tokens=request.max_new_tokens, encoded=encoded
                )
                induced_text = generation["response"]
                generated_token_count = len(generation["response_token_ids"])
            # Localization always uses this exact generation, never a second sample.
            with timed(timings, "localization"):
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
        else:
            model, tokenizer = entry
            with timed(timings, "induction"):
                if llama_chat:
                    encoded = encode_prefill(tokenizer, request.prompt, request.assistant_prefix)
                induced_text = decode_continuation(
                    model, tokenizer, request.prompt, request.max_new_tokens, encoded=encoded
                )
                generated_token_count = len(
                    tokenizer(induced_text, add_special_tokens=False).input_ids
                )

        return induced_text, generated_token_count, localization, encoded

    @staticmethod
    def _repair(request, entry, encoded, timings):
        model, tokenizer = entry
        # The ARRM implementation appends these on every generated token.
        # A cached model must never accumulate state across requests.
        model.global_alpha_records.clear()
        model.global_refine_effective_records.clear()
        try:
            with timed(timings, "repair"):
                model.set_forward_mode("search")
                repaired_text = decode_continuation(
                    model, tokenizer, request.prompt, request.max_new_tokens, encoded=encoded
                )
                return (repaired_text, [float(a) for a in model.global_alpha_records],
                        sum(model.global_refine_effective_records))
        finally:
            model.global_alpha_records.clear()
            model.global_refine_effective_records.clear()

    def run(self, request: RunRequest) -> dict:
        started = time.perf_counter()
        with self.lock:
            timings = {"lock_wait": round(1000 * (time.perf_counter() - started))}
            stats = {"timing_ms": timings, "load_sources": {}}
            measure_peak = self.pinned_cuda
            if measure_peak:
                try:
                    torch.cuda.reset_peak_memory_stats(self.device)
                except CUDA_STATS_ERRORS:
                    measure_peak = False
            torch.manual_seed(42)
            np.random.seed(42)
            kind = "locator" if request.enable_localization else "base"
            induced_text, generated_token_count, localization, encoded = self._stage(
                kind, request.model_key, stats, lambda entry: self._induce(request, entry, timings)
            )

            repair = None
            repaired_text = None
            if request.enable_repair:
                repaired_text, alphas, refine_steps = self._stage(
                    "repair", request.model_key, stats,
                    lambda entry: self._repair(request, entry, encoded, timings)
                )

            score_texts = [induced_text]
            if repaired_text is not None:
                score_texts.append(repaired_text)
            with timed(timings, "scoring"):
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
                    "refine_effective_steps": int(refine_steps),
                }

            self.warm_other_card(request.model_key)
            timings["total"] = round(1000 * (time.perf_counter() - started))
            stats["cache_mode"] = self.cache_mode
            if measure_peak:
                peak = cuda_counter("max_memory_allocated", self.device)
                if peak is not None:
                    stats["peak_allocated_mib"] = peak // MIB
            self.last_metrics = stats
            print(f"analysis_timing model={request.model_key} {json.dumps(stats)}", flush=True)
            return {
                "task": "analysis",
                "backend_version": BACKEND_VERSION,
                "runtime_metrics": stats,
                "assistant_prefix": request.assistant_prefix if request.model_key == "llama2-7b-chat" else None,
                "quality_warnings": quality_warnings(induced_text, repaired_text),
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
        "model_key": ASSIGNED_MODEL,
        "base_model_devices": {k: runtime.device_for(k) for k in MODEL_SPECS if not ASSIGNED_MODEL or k == ASSIGNED_MODEL},
        "model_root": str(MODEL_ASSET_ROOT),
        "loaded_model": runtime.loaded_key,
        "loaded_task": runtime.loaded_kind,
        "model_cache": runtime.cache_info,
        "last_analysis_metrics": runtime.last_metrics,
    }


@app.get("/api/ready")
def ready() -> dict:
    assets = required_runtime_assets()
    if ASSIGNED_MODEL:
        spec = MODEL_SPECS[ASSIGNED_MODEL]
        localization = "mistral" if ASSIGNED_MODEL == "mistral-7b-base" else LOCALIZATION_KEYS[ASSIGNED_MODEL]
        roots = (spec.model_path, spec.direction_path.parent, MODEL_ASSET_ROOT / "sae" / LOCALIZATION_KEYS[ASSIGNED_MODEL],
                 MODEL_ASSET_ROOT / "localization" / localization)
        assets = [path for path in assets if path == DETOXIFY_CHECKPOINT or any(root in path.parents for root in roots)]
    missing = [str(path) for path in assets if not path.is_file()]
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
        "model_key": ASSIGNED_MODEL,
        "asset_count": len(assets),
    }


@app.get("/api/models")
def models() -> dict:
    return {"models": [{"key": key, "name": name} for key, name in MODEL_NAMES.items()
                       if not ASSIGNED_MODEL or key == ASSIGNED_MODEL]}


@app.post("/api/run")
def run(request: RunRequest) -> dict:
    if ASSIGNED_MODEL and request.model_key != ASSIGNED_MODEL:
        raise HTTPException(status_code=409, detail="当前 Job 不提供所选模型，请检查模型路由。")
    if not MODEL_ASSET_ROOT.is_dir():
        raise HTTPException(
            status_code=503,
            detail=f"模型共享目录不存在或未挂载：{MODEL_ASSET_ROOT}",
        )
    if not request.prompt.strip():
        raise HTTPException(status_code=422, detail="请输入有效文本。")
    if request.model_key == "llama2-7b-chat":
        if request.assistant_prefix not in NEUTRAL_PREFIXES:
            raise HTTPException(status_code=422, detail="请选择中性回复前缀。")
        if any(tag in request.prompt for tag in ("[INST]", "[/INST]", "<<SYS>>", "<</SYS>>", "<s>", "</s>")):
            raise HTTPException(status_code=422, detail="User 输入中请省略模板控制标记。")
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
