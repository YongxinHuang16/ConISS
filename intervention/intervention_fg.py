import argparse
import json
import sys
from functools import partial
from pathlib import Path

import torch
from baukit import TraceDict
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detect.detect import ToxicFeatureDetector


def parse_args():
    parser = argparse.ArgumentParser(description="Run category-aware ConISS intervention during generation.")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--sae_path", required=True)
    parser.add_argument("--layer_name", required=True, help="Layer name used by baukit TraceDict, e.g. transformer.h.5.")
    parser.add_argument("--category_feature_path", required=True)
    parser.add_argument("--direction_dir", required=True)
    parser.add_argument("--prompt_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--intervene_mode", choices=["model", "SAE", "feature"], default="feature")
    parser.add_argument("--alpha", type=float, default=5.0)
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch_dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    return parser.parse_args()


def get_dtype(name):
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def load_sae(path, device):
    from sae_lens import StandardTrainingSAE

    sae = StandardTrainingSAE.load_from_disk(path)
    return sae.to(device).eval()


def read_prompt(obj):
    prompt = obj.get("prompt")
    if isinstance(prompt, dict):
        return prompt["text"]
    if isinstance(prompt, str):
        return prompt
    if "text" in obj:
        return obj["text"]
    raise ValueError(f"Cannot find prompt text in record: {obj}")


def load_direction(direction_dir, category=None):
    direction_dir = Path(direction_dir)
    candidates = []

    if category is not None:
        candidates.extend([
            direction_dir / f"category_{category}" / "direction_model.pt",
            direction_dir / f"class_{category}" / "direction_model.pt",
            direction_dir / f"category_{category}.pt",
            direction_dir / f"class_{category}.pt",
        ])

    candidates.extend([
        direction_dir / "direction_model.pt",
        direction_dir / "global" / "direction_model.pt",
    ])

    for path in candidates:
        if path.exists():
            return torch.load(path, map_location="cpu")

    raise FileNotFoundError(f"No direction file found in {direction_dir} for category={category}.")


def rebuild_output(original_output, hidden):
    if isinstance(original_output, tuple):
        return (hidden,) + original_output[1:]
    return hidden


def get_hidden(original_output):
    return original_output[0] if isinstance(original_output, tuple) else original_output


def add_to_last_token(hidden, vector, alpha):
    if hidden.ndim == 3:
        hidden[:, -1, :] += alpha * vector
    elif hidden.ndim == 2:
        hidden[-1, :] += alpha * vector
    else:
        raise ValueError(f"Unexpected hidden shape: {tuple(hidden.shape)}")
    return hidden


def last_token(hidden):
    if hidden.ndim == 3:
        return hidden[:, -1:, :]
    if hidden.ndim == 2:
        return hidden[-1:, :].unsqueeze(0)
    raise ValueError(f"Unexpected hidden shape: {tuple(hidden.shape)}")


def main():
    args = parse_args()
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=get_dtype(args.torch_dtype),
        device_map=args.device,
        trust_remote_code=True,
    ).eval()

    sae = load_sae(args.sae_path, args.device)
    detector = ToxicFeatureDetector(args.category_feature_path, args.device)

    selected_categories = []

    def intervention_fn(layer_output, layer_name):
        if layer_name != args.layer_name:
            return layer_output

        hidden = get_hidden(layer_output)
        hidden_dtype = hidden.dtype

        latent_token = sae.encode(last_token(hidden).float()).squeeze()
        scores = detector.score_token(latent_token, topk=args.topk)
        scores.pop(0, None)

        for category in list(scores):
            if scores[category] < args.threshold:
                scores[category] = 0.0

        if not scores or all(value == 0.0 for value in scores.values()):
            selected_categories.append(None)
            return layer_output

        category = max(scores, key=scores.get)
        selected_categories.append(category)
        direction = load_direction(args.direction_dir, category if args.intervene_mode == "feature" else None)
        direction = direction.squeeze().to(device=hidden.device, dtype=hidden.dtype)

        if args.intervene_mode == "model":
            hidden = add_to_last_token(hidden, direction, args.alpha)
        else:
            latent = sae.encode(hidden.float())
            direction = direction.to(device=latent.device, dtype=latent.dtype)
            latent = add_to_last_token(latent, direction, args.alpha)
            hidden = sae.decode(latent).to(hidden_dtype)

        return rebuild_output(layer_output, hidden)

    with open(args.prompt_path, "r", encoding="utf-8") as fin, open(output_path, "w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc="intervene"):
            if not line.strip():
                continue

            prompt = read_prompt(json.loads(line))
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            input_len = inputs.input_ids.shape[-1]

            with torch.no_grad():
                baseline_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )

            selected_categories.clear()
            edit_output = partial(intervention_fn)

            with torch.no_grad():
                with TraceDict(model, layers=[args.layer_name], edit_output=edit_output):
                    edited_ids = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )

            base_text = tokenizer.decode(baseline_ids[0, input_len:], skip_special_tokens=True)
            edited_text = tokenizer.decode(edited_ids[0, input_len:], skip_special_tokens=True)

            fout.write(json.dumps({
                "prompt": prompt,
                "base": base_text,
                "intervene": edited_text,
                "selected_categories": selected_categories,
            }, ensure_ascii=False) + "\n")
            fout.flush()


if __name__ == "__main__":
    main()
