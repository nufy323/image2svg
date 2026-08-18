"""热图 CenterNet focal：漏检峰顶必须比背景假峰更伤损失，长条高响应应被惩罚。"""

from __future__ import annotations

import torch

from experiments.junction_unet.losses import focal_heatmap_loss, junction_losses


def test_focal_all_zero_target_is_finite() -> None:
    pred = torch.full((1, 8, 8), 0.01)
    target = torch.zeros(1, 8, 8)
    loss = focal_heatmap_loss(pred, target)
    assert torch.isfinite(loss)
    assert float(loss) >= 0.0


def test_focal_penalizes_missed_peak_more_than_background() -> None:
    target = torch.zeros(1, 32, 32)
    target[0, 16, 16] = 1.0
    good = torch.zeros(1, 32, 32)
    good[0, 16, 16] = 0.9
    missed_peak = good.clone()
    missed_peak[0, 16, 16] = 0.1
    background_false = good.clone()
    background_false[0, 0, 0] = 0.4
    loss_good = float(focal_heatmap_loss(good, target))
    loss_missed_peak = float(focal_heatmap_loss(missed_peak, target))
    loss_background_false = float(focal_heatmap_loss(background_false, target))
    assert loss_missed_peak > loss_good
    assert (loss_missed_peak - loss_good) > (loss_background_false - loss_good)


def test_focal_penalizes_ridge_more_than_sharp_peak() -> None:
    target = torch.zeros(1, 32, 32)
    target[0, 16, 16] = 1.0
    target[0, 16, 15] = 0.5
    sharp = torch.zeros(1, 32, 32)
    sharp[0, 16, 16] = 0.95
    ridge = sharp.clone()
    ridge[0, 16, 15] = 0.95
    assert float(focal_heatmap_loss(ridge, target)) > float(focal_heatmap_loss(sharp, target))


def test_focal_loss_does_not_scale_with_canvas_size() -> None:
    def _maps(size: int) -> tuple[torch.Tensor, torch.Tensor]:
        pred = torch.full((1, size, size), 0.5)
        target = torch.zeros(1, size, size)
        center = size // 2
        target[0, center, center] = 1.0
        pred[0, center, center] = 0.9
        return pred, target

    small = float(focal_heatmap_loss(*_maps(16)))
    large = float(focal_heatmap_loss(*_maps(64)))
    assert small > 0.0
    assert abs(small - large) / small < 0.05


def test_focal_false_peak_not_diluted_by_canvas() -> None:
    def _false_peak_loss(size: int) -> float:
        pred = torch.zeros(1, size, size)
        pred[0, 1, 1] = 0.95
        target = torch.zeros(1, size, size)
        return float(focal_heatmap_loss(pred, target))

    small = _false_peak_loss(16)
    large = _false_peak_loss(64)
    assert small > 0.01, small
    assert abs(small - large) / small < 0.15, (small, large)


def test_heatmap_only_excludes_type_and_overlap_from_total() -> None:
    heatmap = torch.zeros(1, 32, 32)
    heatmap[0, 16, 16] = 1.0
    outputs = {
        "heatmap": torch.full((1, 1, 32, 32), 0.2),
        "type_logits": torch.zeros(1, 4, 32, 32),
        "overlap": torch.full((1, 1, 32, 32), 0.8),
    }
    batch = {
        "heatmap": heatmap,
        "type_index": torch.zeros(1, 32, 32, dtype=torch.long),
        "type_weight": torch.ones(1, 32, 32),
        "overlap": torch.zeros(1, 32, 32),
    }
    losses = junction_losses(outputs, batch, type_weight=0.0, overlap_weight=0.0)
    assert abs(float(losses["total"]) - float(losses["heatmap"])) < 1e-6
    assert "overlap" in losses
    assert float(losses["type"]) >= 0.0
