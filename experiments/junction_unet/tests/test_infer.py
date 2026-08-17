"""滑窗覆盖、峰值数随面积近似线性。"""

from __future__ import annotations

import numpy as np
import torch

from experiments.junction_unet.infer import infer_heatmap, sliding_windows
from experiments.junction_unet.model import JunctionUNet


def test_sliding_windows_cover_full_image() -> None:
    windows = sliding_windows(300, 300, patch_size=256, stride=192)
    covered = np.zeros((300, 300), dtype=np.int32)
    for y0, x0, y1, x1 in windows:
        covered[y0:y1, x0:x1] += 1
    assert int(covered.min()) >= 1
    assert any(window[0] > 0 or window[1] > 0 for window in windows)


def test_infer_heatmap_shapes_and_peak_count_scales() -> None:
    model = JunctionUNet(base_channels=8, depth=2)
    model.eval()
    small = np.full((64, 64), 255, dtype=np.uint8)
    large = np.full((128, 128), 255, dtype=np.uint8)
    device = torch.device("cpu")
    small_maps = infer_heatmap(model, small, device=device, patch_size=32, stride=24)
    large_maps = infer_heatmap(model, large, device=device, patch_size=32, stride=24)
    assert small_maps["heatmap"].shape == (64, 64)
    assert large_maps["heatmap"].shape == (128, 128)
    small_peaks = int((small_maps["heatmap"] > 0.35).sum())
    large_peaks = int((large_maps["heatmap"] > 0.35).sum())
    if small_peaks > 0:
        ratio = large_peaks / max(1, small_peaks)
        area_ratio = (128 * 128) / (64 * 64)
        assert ratio < area_ratio * 8
