"""整页重叠滑窗推理，峰值经 NMS 后交给几何后处理。"""

from __future__ import annotations

import numpy as np
import torch

from experiments.detector_probe.config import INK_THRESHOLD
from experiments.junction_unet.config import (
    DEFAULT_PATCH_SIZE,
    OVERLAP_MASK_RADIUS_MULTIPLE,
    SLIDING_WINDOW_STRIDE,
)
from experiments.junction_unet.model import JunctionUNet
from experiments.junction_unet.postprocess import (
    JunctionHint,
    Peak,
    apply_junction_hints,
    decode_peaks,
    peak_to_hint,
)


def sliding_windows(
    height: int,
    width: int,
    patch_size: int,
    stride: int,
) -> list[tuple[int, int, int, int]]:
    assert patch_size > 0 and stride > 0
    def _starts(size: int) -> list[int]:
        if size <= patch_size:
            return [0]
        values = list(range(0, size - patch_size + 1, stride))
        last = size - patch_size
        if values[-1] != last:
            values.append(last)
        return values
    windows: list[tuple[int, int, int, int]] = []
    for y0 in _starts(height):
        for x0 in _starts(width):
            y1 = min(height, y0 + patch_size)
            x1 = min(width, x0 + patch_size)
            windows.append((y0, x0, y1, x1))
    return windows


@torch.no_grad()
def infer_heatmap(
    model: JunctionUNet,
    image: np.ndarray,
    *,
    device: torch.device,
    patch_size: int = DEFAULT_PATCH_SIZE,
    stride: int = SLIDING_WINDOW_STRIDE,
) -> dict[str, np.ndarray]:
    assert image.ndim == 2, image.shape
    height, width = image.shape
    tensor = torch.from_numpy(image.astype(np.float32) / 255.0)[None, None]
    heatmap_sum = np.zeros((height, width), dtype=np.float64)
    heatmap_weight = np.zeros((height, width), dtype=np.float64)
    type_sum = np.zeros((4, height, width), dtype=np.float64)
    overlap_sum = np.zeros((height, width), dtype=np.float64)
    model.eval()
    for y0, x0, y1, x1 in sliding_windows(height, width, patch_size, stride):
        crop = tensor[:, :, y0:y1, x0:x1]
        pad_y = patch_size - crop.shape[-2]
        pad_x = patch_size - crop.shape[-1]
        if pad_y or pad_x:
            crop = torch.nn.functional.pad(crop, (0, pad_x, 0, pad_y), value=1.0)
        crop = crop.to(device)
        outputs = model(crop)
        crop_h = y1 - y0
        crop_w = x1 - x0
        heatmap_sum[y0:y1, x0:x1] += outputs["heatmap"][0, 0, :crop_h, :crop_w].cpu().numpy()
        heatmap_weight[y0:y1, x0:x1] += 1.0
        type_sum[:, y0:y1, x0:x1] += outputs["type_logits"][0, :, :crop_h, :crop_w].cpu().numpy()
        if "overlap" in outputs:
            overlap_sum[y0:y1, x0:x1] += outputs["overlap"][0, 0, :crop_h, :crop_w].cpu().numpy()
    heatmap = (heatmap_sum / np.maximum(heatmap_weight, 1e-6)).astype(np.float32)
    type_logits = (type_sum / np.maximum(heatmap_weight, 1e-6)).astype(np.float32)
    overlap = (overlap_sum / np.maximum(heatmap_weight, 1e-6)).astype(np.float32)
    return {"heatmap": heatmap, "type_logits": type_logits, "overlap": overlap}


def peaks_from_heatmap(
    maps: dict[str, np.ndarray],
    *,
    threshold: float | None = None,
    ink_mask: np.ndarray | None = None,
    decode_mode: str = "centroid",
    nms_radius: float | None = None,
) -> list[Peak]:
    if nms_radius is None:
        return decode_peaks(
            maps["heatmap"],
            mode=decode_mode,
            threshold=threshold,
            type_logits=maps.get("type_logits"),
            ink_mask=ink_mask,
        )
    return decode_peaks(
        maps["heatmap"],
        mode=decode_mode,
        threshold=threshold,
        nms_radius=nms_radius,
        type_logits=maps.get("type_logits"),
        ink_mask=ink_mask,
    )


def hints_from_peaks(
    peaks: list[Peak],
    *,
    stroke_width: float,
    overlap_mask: np.ndarray | None = None,
) -> list[JunctionHint]:
    radius = max(4.0, stroke_width * OVERLAP_MASK_RADIUS_MULTIPLE)
    return [
        peak_to_hint(peak, overlap_radius=radius, overlap_mask=overlap_mask)
        for peak in peaks
    ]


def infer_hints(
    model: JunctionUNet,
    image: np.ndarray,
    *,
    device: torch.device,
    stroke_width: float,
    patch_size: int = DEFAULT_PATCH_SIZE,
    stride: int = SLIDING_WINDOW_STRIDE,
    decode_mode: str = "centroid",
    nms_radius: float | None = None,
    threshold: float | None = None,
) -> tuple[list[JunctionHint], dict[str, np.ndarray], list[Peak]]:
    maps = infer_heatmap(model, image, device=device, patch_size=patch_size, stride=stride)
    ink_mask = image < INK_THRESHOLD
    peaks = peaks_from_heatmap(
        maps,
        threshold=threshold,
        ink_mask=ink_mask,
        decode_mode=decode_mode,
        nms_radius=nms_radius,
    )
    hints = hints_from_peaks(peaks, stroke_width=stroke_width, overlap_mask=maps.get("overlap"))
    return hints, maps, peaks


def make_junction_hint_fn(
    model: JunctionUNet,
    device: torch.device,
    *,
    patch_size: int = DEFAULT_PATCH_SIZE,
    stride: int = SLIDING_WINDOW_STRIDE,
):
    """给 detect.run_pipeline 用的可选适配器。模型不可用时不要构造它。"""

    def _apply(image: np.ndarray, result):
        stroke = max(1.0, float(result.config.estimated_stroke_width))
        hints, _maps, _peaks = infer_hints(
            model,
            image,
            device=device,
            stroke_width=stroke,
            patch_size=patch_size,
            stride=stride,
        )
        if not hints:
            return result
        return apply_junction_hints(image, result, hints)

    return _apply

