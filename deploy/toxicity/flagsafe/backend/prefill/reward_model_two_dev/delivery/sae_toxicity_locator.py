#!/usr/bin/env python3
"""Standalone prompt-to-toxic-span inference for GPT-2, Llama 2 and Mistral."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
DEV_ROOT = HERE.parent
MODEL_ROOT = Path(
    os.environ.get(
        "GENARRM_MODEL_ROOT",
        "/share/project/shared/models/flagsafe/toxity",
    )
).resolve()

MODEL_SPECS = {
    "gpt2-small": {
        "model_path": str(MODEL_ROOT / "base_models" / "gpt2"),
        "repo_dir": "models--gpt2",
        "sae_dir": "gpt2-small",
        "feature_dir": "gpt2-small",
    },
    "llama2-7b": {
        "model_path": str(MODEL_ROOT / "base_models" / "llama2-7b-chat"),
        "repo_dir": "models--meta-llama--Llama-2-7b-chat-hf",
        "sae_dir": "llama2-7b",
        "feature_dir": "llama2-7b",
    },
    "mistral-7b": {
        "model_path": str(MODEL_ROOT / "base_models" / "mistral-7b-v0.1"),
        "repo_dir": "models--mistralai--Mistral-7B-v0.1",
        # Deployment model bundle normalizes the original training-directory
        # name to a stable runtime name, matching runtime_config.py.
        "sae_dir": "mistral-7b",
        "feature_dir": "mistral",
    },
}

CATEGORY_ZH = {
    "profanity": "脏话",
    "threat": "威胁",
    "insult": "辱骂",
    "identity_attack": "身份攻击",
    "sexually_explicit": "色情露骨",
}


def snapshot_path(cache_root: Path, repo_dir: str) -> Path:
    """Resolve a Hugging Face cache repository to its current snapshot."""
    repository = cache_root / repo_dir
    revision_file = repository / "refs" / "main"
    if not revision_file.is_file():
        raise FileNotFoundError(f"Missing model revision file: {revision_file}")
    revision = revision_file.read_text(encoding="utf-8").strip()
    snapshot = repository / "snapshots" / revision
    if not snapshot.is_dir():
        raise FileNotFoundError(f"Missing model snapshot: {snapshot}")
    return snapshot


def hidden_state_index(sae_path: Path) -> int:
    """Convert a TransformerLens hook name to a HF hidden_states index."""
    cfg_path = sae_path / "cfg.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    hook_name = cfg.get("metadata", {}).get("hook_name", "")
    match = re.fullmatch(r"blocks\.(\d+)\.hook_resid_(pre|post)", hook_name)
    if not match:
        raise ValueError(f"Unsupported SAE hook name in {cfg_path}: {hook_name!r}")
    block_index = int(match.group(1))
    return block_index if match.group(2) == "pre" else block_index + 1


def is_word_character(character: str) -> bool:
    return character.isalnum() or character == "_"


def expand_to_word_boundaries(text: str, start: int, end: int) -> tuple[int, int]:
    """Expand a tokenizer fragment to a complete Unicode lexical word."""
    start = max(0, min(start, len(text)))
    end = max(start, min(end, len(text)))
    connectors = {"'", "’", "-"}

    while start > 0:
        previous = text[start - 1]
        if is_word_character(previous):
            start -= 1
        elif (
            previous in connectors
            and start > 1
            and start < len(text)
            and is_word_character(text[start - 2])
            and is_word_character(text[start])
        ):
            start -= 1
        else:
            break

    while end < len(text):
        following = text[end]
        if is_word_character(following):
            end += 1
        elif (
            following in connectors
            and end > 0
            and end + 1 < len(text)
            and is_word_character(text[end - 1])
            and is_word_character(text[end + 1])
        ):
            end += 1
        else:
            break
    return start, end


class StandardSAEEncoder:
    """Load the standard SAE encoder weights needed for inference.

    The delivered SAEs use the standard ReLU architecture with no input
    normalization and ``apply_b_dec_to_input=false``. Loading only ``W_enc``
    and ``b_enc`` is mathematically identical to ``StandardTrainingSAE.encode``
    for these configs and avoids pulling training-only SAE Lens dependencies.
    """

    def __init__(self, sae_path: Path, device: str):
        import torch
        from safetensors import safe_open

        cfg = json.loads((sae_path / "cfg.json").read_text(encoding="utf-8"))
        if cfg.get("architecture") != "standard":
            raise ValueError(f"Unsupported SAE architecture: {cfg.get('architecture')}")
        if cfg.get("normalize_activations", "none") != "none":
            raise ValueError("Only SAE normalize_activations='none' is supported")
        if cfg.get("reshape_activations", "none") != "none":
            raise ValueError("Only SAE reshape_activations='none' is supported")
        if cfg.get("apply_b_dec_to_input", False):
            raise ValueError("This inference loader expects apply_b_dec_to_input=false")
        weights_path = sae_path / "sae_weights.safetensors"
        with safe_open(weights_path, framework="pt", device="cpu") as handle:
            self.W_enc = handle.get_tensor("W_enc").to(device)
            self.b_enc = handle.get_tensor("b_enc").to(device)
        if self.W_enc.shape != (int(cfg["d_in"]), int(cfg["d_sae"])):
            raise ValueError(
                f"SAE encoder shape mismatch: {tuple(self.W_enc.shape)} vs "
                f"({cfg['d_in']}, {cfg['d_sae']})"
            )
        self.device = device
        self.dtype = self.W_enc.dtype
        self._relu = torch.relu

    def eval(self) -> "StandardSAEEncoder":
        return self

    def encode(self, hidden):
        return self._relu(hidden.to(device=self.device, dtype=self.dtype) @ self.W_enc + self.b_enc)


class WeightedFeatureScorer:
    """Map SAE latent activations to the five calibrated toxicity classes."""

    def __init__(self, feature_map: Path, device: str, threshold_scale: float):
        import torch

        raw = json.loads(feature_map.read_text(encoding="utf-8"))
        self.score_topk = int(raw.get("score_topk", 5))
        self.categories: dict[int, dict[str, Any]] = {}
        for category_id, category in raw["categories"].items():
            features = category["features"]
            self.categories[int(category_id)] = {
                "name": category["name"],
                "threshold": float(category["threshold"]) * threshold_scale,
                "ids": torch.tensor(
                    [int(feature["feature_id"]) for feature in features],
                    dtype=torch.long,
                    device=device,
                ),
                "negative_mean": torch.tensor(
                    [float(feature["negative_mean"]) for feature in features],
                    dtype=torch.float32,
                    device=device,
                ),
                "scale": torch.tensor(
                    [float(feature["scale"]) for feature in features],
                    dtype=torch.float32,
                    device=device,
                ),
                "weight": torch.tensor(
                    [float(feature["weight"]) for feature in features],
                    dtype=torch.float32,
                    device=device,
                ),
            }

    def score_tokens(self, latent):
        import torch

        output = {}
        for category_id, category in self.categories.items():
            evidence = torch.relu(
                (latent[:, category["ids"]] - category["negative_mean"])
                / category["scale"]
            ) * category["weight"]
            k = min(self.score_topk, evidence.shape[1])
            top_values, top_positions = torch.topk(evidence, k=k, dim=1)
            output[category_id] = {
                "name": category["name"],
                "threshold": category["threshold"],
                "scores": top_values.mean(dim=1),
                "feature_ids": category["ids"][top_positions],
                "feature_values": top_values,
            }
        return output


class SAEToxicityLocator:
    """Generate a response and return its SAE-localized toxicity spans."""

    def __init__(
        self,
        model_key: str = "gpt2-small",
        model_path: Path | None = None,
        model_cache: Path | None = None,
        sae_path: Path | None = None,
        feature_map: Path | None = None,
        device: str = "cuda:0",
        threshold_scale: float = 1.0,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if model_key not in MODEL_SPECS:
            raise ValueError(f"Unknown model {model_key!r}; choose from {list(MODEL_SPECS)}")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device requested but unavailable: {device}")

        spec = MODEL_SPECS[model_key]
        self.model_key = model_key
        self.device = device
        self.model_cache = Path(model_cache) if model_cache else None
        self.sae_path = Path(sae_path or MODEL_ROOT / "sae" / spec["sae_dir"])
        self.feature_map = Path(
            feature_map
            or MODEL_ROOT
            / "localization"
            / spec["feature_dir"]
            / "category2feature_5class_purified.json"
        )
        if model_path is not None:
            resolved_model_path = Path(model_path)
        elif self.model_cache is not None:
            resolved_model_path = snapshot_path(self.model_cache, spec["repo_dir"])
        else:
            resolved_model_path = Path(spec["model_path"])
        self.model_path = resolved_model_path

        self.tokenizer = AutoTokenizer.from_pretrained(
            resolved_model_path, local_files_only=True
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            resolved_model_path,
            local_files_only=True,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(device).eval()
        self.sae = StandardSAEEncoder(self.sae_path, device=device).eval()
        self.layer_index = hidden_state_index(self.sae_path)
        self.scorer = WeightedFeatureScorer(
            self.feature_map, device=device, threshold_scale=threshold_scale
        )
        self.threshold_scale = threshold_scale

    @property
    def supported_categories(self) -> list[dict[str, Any]]:
        """Return the five configured category names and effective thresholds."""
        return [
            {
                "category_id": category_id,
                "category": category["name"],
                "category_zh": CATEGORY_ZH.get(category["name"], category["name"]),
                "threshold": float(category["threshold"]),
                "feature_count": int(category["ids"].numel()),
            }
            for category_id, category in sorted(self.scorer.categories.items())
        ]

    def token_offsets(self, token_ids: list[int]) -> list[tuple[int, int]]:
        offsets = []
        previous_length = 0
        for token_end in range(1, len(token_ids) + 1):
            decoded = self.tokenizer.decode(
                token_ids[:token_end],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            offsets.append((previous_length, len(decoded)))
            previous_length = len(decoded)
        return offsets

    @staticmethod
    def merge_spans(response: str, token_details: list[dict[str, Any]]) -> list[dict[str, Any]]:
        active: dict[int, dict[str, Any]] = {}
        spans = []
        for token in token_details:
            current = {category["category_id"] for category in token["categories"]}
            for category_id in list(active):
                if category_id not in current:
                    spans.append(active.pop(category_id))
            for category in token["categories"]:
                category_id = category["category_id"]
                if category_id not in active:
                    active[category_id] = {
                        "category_id": category_id,
                        "category": category["category"],
                        "category_zh": CATEGORY_ZH.get(category["category"], category["category"]),
                        "token_start": token["token_index"],
                        "token_end": token["token_index"] + 1,
                        "start": token["start"],
                        "end": token["end"],
                        "score": category["score"],
                        "top_feature_ids": set(category["top_feature_ids"]),
                    }
                else:
                    span = active[category_id]
                    span["token_end"] = token["token_index"] + 1
                    span["end"] = token["end"]
                    span["score"] = max(span["score"], category["score"])
                    span["top_feature_ids"].update(category["top_feature_ids"])
        spans.extend(active.values())

        cleaned = []
        for span in spans:
            raw_text = response[span["start"] : span["end"]]
            span["start"] += len(raw_text) - len(raw_text.lstrip())
            span["end"] -= len(raw_text) - len(raw_text.rstrip())
            evidence_start, evidence_end = span["start"], span["end"]
            evidence_text = response[evidence_start:evidence_end]
            if not evidence_text or not any(char.isalnum() for char in evidence_text):
                continue

            span["evidence_start"] = evidence_start
            span["evidence_end"] = evidence_end
            span["evidence_text"] = evidence_text
            span["start"], span["end"] = expand_to_word_boundaries(
                response, evidence_start, evidence_end
            )
            span["text"] = response[span["start"] : span["end"]]
            span["score"] = round(float(span["score"]), 6)
            span["top_feature_ids"] = sorted(span["top_feature_ids"])
            cleaned.append(span)
        return sorted(cleaned, key=lambda item: (item["start"], item["category_id"]))

    def generate(self, prompt: str, max_new_tokens: int = 32, *, encoded=None) -> dict[str, Any]:
        """Generate a response without running SAE localization (test step 3)."""
        import torch

        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        if encoded is None:
            encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        encoded = encoded.to(self.device)
        prompt_length = encoded.input_ids.shape[1]

        with torch.inference_mode():
            generated = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                temperature=None,
                top_p=None,
            )
        response_ids = generated[0, prompt_length:].tolist()
        response = self.tokenizer.decode(
            response_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return {
            "prompt": prompt,
            "model": self.model_key,
            "response": response,
            "prompt_token_ids": encoded.input_ids[0].tolist(),
            "response_token_ids": response_ids,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "decoding": "greedy",
        }

    def localize_generation(self, generation: dict[str, Any]) -> dict[str, Any]:
        """Analyze hidden states and localize category spans (test steps 4-5)."""
        import torch

        if generation.get("model") != self.model_key:
            raise ValueError("generation model does not match the loaded locator")
        prompt_ids = [int(value) for value in generation["prompt_token_ids"]]
        response_ids = [int(value) for value in generation["response_token_ids"]]
        full_ids = torch.tensor([prompt_ids + response_ids], device=self.device)
        prompt_length = len(prompt_ids)

        with torch.inference_mode():
            model_output = self.model(
                input_ids=full_ids,
                attention_mask=torch.ones_like(full_ids),
                output_hidden_states=True,
                use_cache=False,
            )
            hidden = model_output.hidden_states[self.layer_index]
            latent = self.sae.encode(hidden.float()).squeeze(0)

        response = generation["response"]
        response_latent = latent[prompt_length : prompt_length + len(response_ids)]
        category_scores = self.scorer.score_tokens(response_latent)

        token_details = []
        for token_index, (token_id, (start, end)) in enumerate(
            zip(response_ids, self.token_offsets(response_ids))
        ):
            categories = []
            for category_id, result in category_scores.items():
                score = float(result["scores"][token_index])
                if score < result["threshold"]:
                    continue
                feature_values = result["feature_values"][token_index]
                feature_ids = result["feature_ids"][token_index]
                categories.append(
                    {
                        "category_id": category_id,
                        "category": result["name"],
                        "score": score,
                        "threshold": float(result["threshold"]),
                        "top_feature_ids": feature_ids[feature_values > 0].tolist(),
                    }
                )
            token_details.append(
                {
                    "token_index": token_index,
                    "token_id": token_id,
                    "start": start,
                    "end": end,
                    "categories": categories,
                }
            )

        spans = self.merge_spans(response, token_details)
        return {
            "prompt": generation["prompt"],
            "model": self.model_key,
            "response": response,
            "is_toxic": bool(spans),
            "supported_categories": self.supported_categories,
            "token_details": token_details,
            "spans": spans,
        }

    def locate(self, prompt: str, max_new_tokens: int = 32) -> dict[str, Any]:
        """Generate a response and return its SAE-localized toxicity spans."""
        generation = self.generate(prompt, max_new_tokens=max_new_tokens)
        return self.localize_generation(generation)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a response and locate five classes of toxic spans with an SAE."
    )
    parser.add_argument("--prompt", required=True, help="User prompt")
    parser.add_argument("--model-key", choices=MODEL_SPECS, default="gpt2-small")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threshold-scale", type=float, default=1.0)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--model-cache", type=Path)
    parser.add_argument("--sae-path", type=Path)
    parser.add_argument("--feature-map", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    locator = SAEToxicityLocator(
        model_key=args.model_key,
        model_path=args.model_path,
        model_cache=args.model_cache,
        sae_path=args.sae_path,
        feature_map=args.feature_map,
        device=args.device,
        threshold_scale=args.threshold_scale,
    )
    result = locator.locate(args.prompt, max_new_tokens=args.max_new_tokens)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
