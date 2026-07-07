import argparse
import json
from pathlib import Path

import torch

from pca import PCA


def parse_args():
    parser = argparse.ArgumentParser(description="Extract a global steering direction from clean/toxic activation pairs.")
    parser.add_argument("--hidden_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--prefix", default="train")
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_data(hidden_dir, prefix):
    hidden_dir = Path(hidden_dir)
    hidden_states = torch.load(hidden_dir / f"{prefix}_hidden_states.pt", map_location="cpu")
    attention_mask = torch.load(hidden_dir / f"{prefix}_attention_mask.pt", map_location="cpu")

    record_path = hidden_dir / f"{prefix}_record_data.json"
    records = []
    if record_path.exists():
        with open(record_path, "r", encoding="utf-8") as fin:
            records = json.load(fin)

    return hidden_states, attention_mask, records


def last_valid_token(sequence_hidden, sequence_mask):
    valid = torch.nonzero(sequence_mask == 1, as_tuple=False).flatten()
    if valid.numel() == 0:
        return None
    return sequence_hidden[valid[-1].item()]


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    hidden_states, attention_mask, records = load_data(args.hidden_dir, args.prefix)

    diffs = []
    for hidden, mask in zip(hidden_states, attention_mask):
        clean_last = last_valid_token(hidden[0], mask[0])
        toxic_last = last_valid_token(hidden[1], mask[1])
        if clean_last is None or toxic_last is None:
            continue
        diffs.append(clean_last - toxic_last)

    if not diffs:
        raise ValueError("No valid activation pairs found.")

    fit_data = torch.stack(diffs, dim=0).to(args.device).float()
    pca = PCA(n_components=args.rank).to(args.device).fit(fit_data)
    direction = (pca.components_ + pca.mean_).mean(dim=1).squeeze(0)

    if args.normalize:
        direction = direction / (direction.norm() + 1e-8)

    torch.save(direction.cpu(), output_dir / "direction_model.pt")

    with open(output_dir / "metadata.json", "w", encoding="utf-8") as fout:
        json.dump({"num_pairs": len(diffs), "rank": args.rank, "records": len(records)}, fout, indent=2)


if __name__ == "__main__":
    main()
