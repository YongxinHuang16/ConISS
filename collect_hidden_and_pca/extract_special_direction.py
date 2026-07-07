import argparse
import json
from pathlib import Path

import torch

from pca import PCA
from extract_direction import last_valid_token, load_data


def parse_args():
    parser = argparse.ArgumentParser(description="Extract a category-specific steering direction in SAE feature space.")
    parser.add_argument("--hidden_dir", required=True)
    parser.add_argument("--category_feature_path", required=True)
    parser.add_argument("--category", required=True, help="Category id, or comma-separated category ids.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--prefix", default="train")
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_feature_ids(path, category_arg):
    with open(path, "r", encoding="utf-8") as fin:
        category_map = json.load(fin)

    feature_ids = []
    for category in [item.strip() for item in category_arg.split(",")]:
        feature_ids.extend(category_map.get(str(category), []))

    feature_ids = sorted({int(fid) for fid in feature_ids})
    if not feature_ids:
        raise ValueError(f"No features found for category {category_arg}.")

    return feature_ids


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    hidden_states, attention_mask, _ = load_data(args.hidden_dir, args.prefix)
    feature_ids = load_feature_ids(args.category_feature_path, args.category)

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
    selected = fit_data[:, feature_ids]

    pca = PCA(n_components=args.rank).to(args.device).fit(selected)
    selected_direction = (pca.components_ + pca.mean_).mean(dim=1).squeeze(0)

    full_direction = torch.zeros(fit_data.shape[-1], device=args.device, dtype=selected_direction.dtype)
    full_direction[feature_ids] = selected_direction

    if args.normalize:
        full_direction = full_direction / (full_direction.norm() + 1e-8)

    torch.save(full_direction.cpu(), output_dir / "direction_model.pt")

    with open(output_dir / "metadata.json", "w", encoding="utf-8") as fout:
        json.dump({"category": args.category, "num_features": len(feature_ids), "rank": args.rank}, fout, indent=2)


if __name__ == "__main__":
    main()
