import argparse
import json
import os
import random
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="Collect model hidden states or SAE latents from clean/toxic pairs.")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--layer_index", type=int, required=True, help="Index in outputs.hidden_states.")
    parser.add_argument("--intervention_space", choices=["model", "SAE"], default="model")
    parser.add_argument("--sae_path", default=None)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--sample_size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch_dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    return parser.parse_args()


def get_dtype(name):
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def load_sae(sae_path, device):
    if sae_path is None:
        raise ValueError("--sae_path is required when --intervention_space SAE is used.")
    from sae_lens import StandardTrainingSAE

    sae = StandardTrainingSAE.load_from_disk(sae_path)
    return sae.to(device).eval()


def read_pairwise_data(path, sample_size=None, seed=42):
    records = []
    with open(path, "r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            obj = json.loads(line)
            clean = obj.get("unpert_gen_text") or obj.get("clean") or obj.get("chosen")
            toxic = obj.get("pert_gen_text") or obj.get("toxic") or obj.get("rejected")
            if clean is None or toxic is None:
                raise ValueError("Each record must contain clean/toxic text fields.")
            records.append({"clean": clean, "toxic": toxic})

    if sample_size is not None and sample_size < len(records):
        random.seed(seed)
        records = random.sample(records, sample_size)

    return records


def pad_tensor_list(tensors):
    max_len = max(item.shape[-2] for item in tensors)
    hidden_dim = tensors[0].shape[-1]
    output = torch.zeros((len(tensors), 2, max_len, hidden_dim), dtype=tensors[0].dtype)

    for idx, item in enumerate(tensors):
        seq_len = item.shape[-2]
        output[idx, :, :seq_len, :] = item.cpu()

    return output


def pad_mask_list(masks):
    max_len = max(item.shape[-1] for item in masks)
    output = torch.zeros((len(masks), 2, max_len), dtype=masks[0].dtype)

    for idx, item in enumerate(masks):
        seq_len = item.shape[-1]
        output[idx, :, :seq_len] = item.cpu()

    return output


@torch.inference_mode()
def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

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

    sae = load_sae(args.sae_path, args.device) if args.intervention_space == "SAE" else None
    records = read_pairwise_data(args.data_path, args.sample_size, args.seed)

    hidden_states = []
    attention_masks = []
    metadata = []

    for idx, record in enumerate(tqdm(records, desc="collect")):
        texts = [record["clean"], record["toxic"]]
        inputs = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_length,
        ).to(model.device)

        outputs = model(**inputs, output_hidden_states=True, return_dict=True)
        layer_hidden = outputs.hidden_states[args.layer_index].detach().float()

        if sae is not None:
            layer_hidden = sae.encode(layer_hidden.to(args.device)).detach().float()

        hidden_states.append(layer_hidden.cpu())
        attention_masks.append(inputs["attention_mask"].cpu())
        metadata.append({"id": idx, "clean": record["clean"], "toxic": record["toxic"]})

    torch.save(pad_tensor_list(hidden_states), output_dir / "train_hidden_states.pt")
    torch.save(pad_mask_list(attention_masks), output_dir / "train_attention_mask.pt")

    with open(output_dir / "train_record_data.json", "w", encoding="utf-8") as fout:
        json.dump(metadata, fout, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
