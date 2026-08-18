"""多头损失：heatmap focal、正样本邻域类型 CE、重墨 BCE+Dice。"""

from __future__ import annotations

import torch
from torch import nn

from experiments.junction_unet.config import (
    FOCAL_GAMMA,
    HEATMAP_NEG_BETA,
    HEATMAP_NEG_HARD_K,
    HEATMAP_PEAK_THRESHOLD,
    LOSS_HEATMAP_WEIGHT,
    LOSS_OVERLAP_WEIGHT,
    LOSS_TYPE_WEIGHT,
    TYPE_IGNORE_INDEX,
)


def focal_heatmap_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float = FOCAL_GAMMA,
    beta: float = HEATMAP_NEG_BETA,
    peak_threshold: float = HEATMAP_PEAK_THRESHOLD,
    hard_k: int = HEATMAP_NEG_HARD_K,
) -> torch.Tensor:
    """CenterNet penalty-reduced focal：正样本计数归一化，负样本只取 top-k 难例。"""
    assert pred.shape == target.shape, f"heatmap 形状不一致 {tuple(pred.shape)} vs {tuple(target.shape)}"
    assert hard_k > 0, hard_k
    if pred.ndim == 2:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    assert pred.ndim == 3, pred.shape
    pred = pred.clamp(1e-6, 1.0 - 1e-6)
    positive = target >= peak_threshold
    negative = ~positive
    pos_map = -((1.0 - pred) ** alpha) * torch.log(pred)
    neg_map = -(pred ** alpha) * torch.log(1.0 - pred)
    neg_weight = (1.0 - target) ** beta
    batch = pred.shape[0]
    pos_count = positive.reshape(batch, -1).sum(dim=1)
    pos_sum = (pos_map * positive).reshape(batch, -1).sum(dim=1)
    pos_term = torch.where(pos_count > 0, pos_sum / pos_count.clamp_min(1.0), pred.new_zeros(batch))
    neg_flat = (neg_map * neg_weight * negative).reshape(batch, -1)
    top_k = min(int(hard_k), int(neg_flat.shape[1]))
    assert top_k > 0, top_k
    hard_neg, _ = torch.topk(neg_flat, top_k, dim=1)
    neg_term = hard_neg.mean(dim=1)
    return (pos_term + neg_term).mean()


def masked_type_ce(
    logits: torch.Tensor,
    target_index: torch.Tensor,
    weight: torch.Tensor,
    ignore_index: int = TYPE_IGNORE_INDEX,
) -> torch.Tensor:
    """类型 CE 只在正样本邻域计算。"""
    assert logits.ndim == 4, logits.shape
    assert target_index.shape == weight.shape == logits.shape[:1] + logits.shape[2:]
    per_pixel = nn.functional.cross_entropy(
        logits,
        target_index,
        ignore_index=ignore_index,
        reduction="none",
    )
    denom = weight.sum().clamp_min(1.0)
    return (per_pixel * weight).sum() / denom


def bce_dice_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    assert pred.shape == target.shape
    pred = pred.clamp(1e-6, 1.0 - 1e-6)
    bce = -(target * torch.log(pred) + (1.0 - target) * torch.log(1.0 - pred)).mean()
    intersection = (pred * target).sum()
    dice = 1.0 - (2.0 * intersection + 1.0) / (pred.sum() + target.sum() + 1.0)
    return bce + dice


def junction_losses(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    heatmap_weight: float = LOSS_HEATMAP_WEIGHT,
    type_weight: float = LOSS_TYPE_WEIGHT,
    overlap_weight: float = LOSS_OVERLAP_WEIGHT,
) -> dict[str, torch.Tensor]:
    heatmap_pred = outputs["heatmap"]
    if heatmap_pred.ndim == 4:
        heatmap_pred = heatmap_pred[:, 0]
    heatmap = focal_heatmap_loss(heatmap_pred, batch["heatmap"])
    types = masked_type_ce(outputs["type_logits"], batch["type_index"], batch["type_weight"])
    total = heatmap_weight * heatmap
    if type_weight > 0.0:
        total = total + type_weight * types
    losses = {"heatmap": heatmap, "type": types, "total": total}
    if "overlap" in outputs and "overlap" in batch:
        overlap_pred = outputs["overlap"]
        if overlap_pred.ndim == 4:
            overlap_pred = overlap_pred[:, 0]
        overlap = bce_dice_loss(overlap_pred, batch["overlap"])
        losses["overlap"] = overlap
        if overlap_weight > 0.0:
            losses["total"] = total + overlap_weight * overlap
    return losses
