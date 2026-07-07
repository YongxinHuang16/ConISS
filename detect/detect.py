import json

import torch


class ToxicFeatureDetector:
    def __init__(self, category_feature_path, device="cuda"):
        self.device = device
        self.category_feature_map = self._load_category_feature_map(category_feature_path)

    def _load_category_feature_map(self, path):
        with open(path, "r", encoding="utf-8") as fin:
            raw = json.load(fin)

        return {
            int(category): torch.tensor([int(fid) for fid in feature_ids], dtype=torch.long)
            for category, feature_ids in raw.items()
        }

    @torch.no_grad()
    def score_sequence(self, sae_activation, topk=5):
        if sae_activation.ndim == 3:
            sae_activation = sae_activation.squeeze(0)
        if sae_activation.ndim != 2:
            raise ValueError(f"Expected [seq_len, n_features], got {tuple(sae_activation.shape)}")

        token_max = sae_activation.max(dim=0).values
        return self._score_feature_vector(token_max, topk)

    @torch.no_grad()
    def score_token(self, token_activation, topk=5):
        token_activation = token_activation.squeeze()
        if token_activation.ndim != 1:
            raise ValueError(f"Expected [n_features], got {tuple(token_activation.shape)}")
        return self._score_feature_vector(token_activation, topk)

    def _score_feature_vector(self, activation, topk):
        scores = {}

        for category, feature_ids in self.category_feature_map.items():
            feature_ids = feature_ids.to(activation.device)
            values = activation[feature_ids]

            if values.numel() == 0:
                scores[category] = 0.0
                continue

            k_eff = min(topk, values.numel())
            scores[category] = torch.topk(values, k=k_eff).values.mean().item()

        return scores
