from __future__ import annotations

import json
from pathlib import Path

import torch


def masked_distribution_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float]:
    masked_pred = prediction[mask]
    masked_target = target[mask]
    if masked_pred.numel() == 0:
        return {"mae": 0.0, "rmse": 0.0, "kl": 0.0}

    diff = masked_pred - masked_target
    mae = diff.abs().mean().item()
    rmse = torch.sqrt((diff * diff).mean()).item()
    eps = 1e-8
    kl = (
        masked_target
        * (torch.log(masked_target + eps) - torch.log(masked_pred + eps))
    ).sum(dim=-1).mean().item()
    return {"mae": mae, "rmse": rmse, "kl": kl}


def save_metrics(metrics: dict, output_path: Path) -> None:
    output_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
