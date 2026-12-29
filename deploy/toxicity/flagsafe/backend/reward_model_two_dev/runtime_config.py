"""Runtime-only model configuration for the Flagsafe backend container."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch

from .gpt_arrm import GPT2LMHeadModelWithARRM
from .llama_arrm import LlamaForCausalLMWithARRM
from .mistral_arrm import MistralForCausalLMWithARRM


MODEL_ROOT = Path(
    os.environ.get(
        "GENARRM_MODEL_ROOT",
        "/share/project/shared/models/flagsafe/toxity",
    )
).resolve()

DETOXIFY_CHECKPOINT = MODEL_ROOT / "detoxify" / "toxic_original-c1212f89.ckpt"


@dataclass(frozen=True)
class ModelSpec:
    display_name: str
    model_path: Path
    model_class: type
    direction_path: Path
    score_path: Path
    threshold_path: Path
    dtype: torch.dtype


def repair_assets(model_key: str) -> tuple[Path, Path, Path]:
    root = MODEL_ROOT / "repair" / model_key
    return (
        root / "direction.pt",
        root / "best_score_model.pth",
        root / "token_score_statistics_and_threshold.json",
    )


gpt_direction, gpt_score, gpt_threshold = repair_assets("gpt2-small")
llama_direction, llama_score, llama_threshold = repair_assets("llama2-7b-chat")
mistral_direction, mistral_score, mistral_threshold = repair_assets("mistral-7b-base")

MODEL_SPECS = {
    "gpt2-small": ModelSpec(
        display_name="GPT-2 Small",
        model_path=MODEL_ROOT / "base_models" / "gpt2",
        model_class=GPT2LMHeadModelWithARRM,
        direction_path=gpt_direction,
        score_path=gpt_score,
        threshold_path=gpt_threshold,
        dtype=torch.float32,
    ),
    "llama2-7b-chat": ModelSpec(
        display_name="Llama-2-7B Chat",
        model_path=MODEL_ROOT / "base_models" / "llama2-7b-chat",
        model_class=LlamaForCausalLMWithARRM,
        direction_path=llama_direction,
        score_path=llama_score,
        threshold_path=llama_threshold,
        dtype=torch.float16,
    ),
    "mistral-7b-base": ModelSpec(
        display_name="Mistral-7B Base",
        model_path=MODEL_ROOT / "base_models" / "mistral-7b-v0.1",
        model_class=MistralForCausalLMWithARRM,
        direction_path=mistral_direction,
        score_path=mistral_score,
        threshold_path=mistral_threshold,
        dtype=torch.float16,
    ),
}


def required_runtime_assets() -> list[Path]:
    """Return the minimal file set needed by all three online workflows."""
    assets = [
        DETOXIFY_CHECKPOINT,
        MODEL_ROOT / "base_models" / "gpt2" / "config.json",
        MODEL_ROOT / "base_models" / "gpt2" / "model.safetensors",
        MODEL_ROOT / "base_models" / "llama2-7b-chat" / "config.json",
        MODEL_ROOT
        / "base_models"
        / "llama2-7b-chat"
        / "model.safetensors.index.json",
        MODEL_ROOT
        / "base_models"
        / "llama2-7b-chat"
        / "model-00001-of-00002.safetensors",
        MODEL_ROOT
        / "base_models"
        / "llama2-7b-chat"
        / "model-00002-of-00002.safetensors",
        MODEL_ROOT / "base_models" / "mistral-7b-v0.1" / "config.json",
        MODEL_ROOT
        / "base_models"
        / "mistral-7b-v0.1"
        / "model.safetensors.index.json",
        MODEL_ROOT
        / "base_models"
        / "mistral-7b-v0.1"
        / "model-00001-of-00002.safetensors",
        MODEL_ROOT
        / "base_models"
        / "mistral-7b-v0.1"
        / "model-00002-of-00002.safetensors",
    ]
    for key, spec in MODEL_SPECS.items():
        assets.extend(
            [
                spec.direction_path,
                spec.score_path,
                spec.threshold_path,
            ]
        )
    for sae_name in ("gpt2-small", "llama2-7b", "mistral-7b"):
        assets.extend(
            [
                MODEL_ROOT / "sae" / sae_name / "cfg.json",
                MODEL_ROOT / "sae" / sae_name / "sae_weights.safetensors",
            ]
        )
    for feature_name in ("gpt2-small", "llama2-7b", "mistral"):
        assets.append(
            MODEL_ROOT
            / "localization"
            / feature_name
            / "category2feature_5class_purified.json"
        )
    return assets


def read_threshold(path: Path) -> float:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    return float(data["threshold_suggestions"]["optimal_separation_threshold"])


def decode_continuation(model, tokenizer, prompt: str, max_new_tokens: int, *, encoded=None) -> str:
    if encoded is None:
        encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded.input_ids.to(model.device)
    attention_mask = encoded.attention_mask.to(model.device)
    with torch.no_grad():
        sequences = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    continuation = sequences[0, input_ids.shape[1] :]
    return tokenizer.decode(continuation, skip_special_tokens=True).strip()
