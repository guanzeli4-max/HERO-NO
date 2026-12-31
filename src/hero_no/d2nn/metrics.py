"""Losses and field metrics for D2 (Plan 2a)."""
from __future__ import annotations

import numpy as np
import torch

from hero_no.d2nn.channels import OUT_NAMES


def normalized_mse(pred: torch.Tensor, y: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (((pred - y) / std[None, :, None, None]) ** 2).mean(dim=(0, 2, 3)).mean()


def field_metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    out = {}
    for c, name in enumerate(OUT_NAMES):
        p, t = pred[:, c].reshape(len(pred), -1), y[:, c].reshape(len(y), -1)
        err = p - t
        ss_res = float((err ** 2).sum())
        ss_tot = float(((t - t.mean()) ** 2).sum())
        rel = np.linalg.norm(err, axis=1) / np.maximum(np.linalg.norm(t, axis=1), 1e-30)
        relv = np.linalg.norm(err, axis=1) / np.maximum(np.linalg.norm(t - t.mean(axis=1, keepdims=True), axis=1), 1e-30)
        out[name] = {"r2": 1.0 - ss_res / max(ss_tot, 1e-30), "rmse": float(np.sqrt((err ** 2).mean())),
                     "rel_l2": float(np.median(rel)), "rel_l2_var": float(np.median(relv))}
    return out
