import torch
import torch.nn as nn


def svd_flip(u, v):
    max_abs_cols = torch.argmax(torch.abs(u), dim=1)
    max_abs_cols = max_abs_cols.unsqueeze(-1)
    signs = torch.sign(torch.gather(u, 1, max_abs_cols))
    u *= signs
    v *= signs.view(v.shape[0], -1, 1)
    return u, v


class PCA(nn.Module):
    def __init__(self, n_components):
        super().__init__()
        self.n_components = n_components

    @torch.no_grad()
    def fit(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(0)
        elif x.ndim != 3:
            raise ValueError(f"Expected a 2D or 3D tensor, got shape {tuple(x.shape)}")

        _, _, dim = x.size()
        n_components = dim if self.n_components is None else min(self.n_components, dim)

        self.register_buffer("mean_", x.mean(dim=1, keepdim=True))
        centered = x - self.mean_
        u, _, vh = torch.linalg.svd(centered, full_matrices=False)
        u, vt = svd_flip(u, vh)
        self.register_buffer("components_", vt[:, :n_components])
        return self

    def forward(self, x):
        return self.transform(x)

    def transform(self, x):
        if not hasattr(self, "components_"):
            raise RuntimeError("PCA must be fit before transform.")
        return torch.matmul(x - self.mean_, self.components_.transpose(-2, -1))

    def fit_transform(self, x):
        return self.fit(x).transform(x)

    def inverse_transform(self, y):
        if not hasattr(self, "components_"):
            raise RuntimeError("PCA must be fit before inverse_transform.")
        return torch.matmul(y, self.components_) + self.mean_
