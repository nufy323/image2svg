"""由矢量真值生成交点热图、类型图和多图元重墨 mask。"""

from __future__ import annotations

import numpy as np

from experiments.detector_probe.geometry import TruthPrimitive
from experiments.detector_probe.render import BACKGROUND, render_primitives
from experiments.junction_unet.config import (
    HEATMAP_SIGMA_PX,
    OVERLAP_INK_THRESHOLD,
    TYPE_CLASS_TO_INDEX,
    TYPE_IGNORE_INDEX,
    TYPE_LABEL_RADIUS_PX,
)
from experiments.junction_unet.geometry_relations import TruthJunction


def _gaussian_kernel(height: int, width: int, point: tuple[float, float], sigma: float) -> np.ndarray:
    assert sigma > 0.0, f"sigma 必须为正，收到 {sigma}"
    ys = np.arange(height, dtype=np.float64)[:, None]
    xs = np.arange(width, dtype=np.float64)[None, :]
    dist_sq = (xs - point[0]) ** 2 + (ys - point[1]) ** 2
    return np.exp(-dist_sq / (2.0 * sigma * sigma))


def junction_heatmap(
    height: int,
    width: int,
    junctions: list[TruthJunction],
    sigma: float = HEATMAP_SIGMA_PX,
) -> np.ndarray:
    heatmap = np.zeros((height, width), dtype=np.float32)
    for junction in junctions:
        px, py = junction.point
        if px < -3.0 * sigma or py < -3.0 * sigma or px > width + 3.0 * sigma or py > height + 3.0 * sigma:
            continue
        heatmap = np.maximum(heatmap, _gaussian_kernel(height, width, junction.point, sigma).astype(np.float32))
    return heatmap


def type_target(
    height: int,
    width: int,
    junctions: list[TruthJunction],
    radius: float = TYPE_LABEL_RADIUS_PX,
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (type_index, type_weight)。背景像素 weight=0，不参与类型 CE。"""
    labels = np.full((height, width), TYPE_IGNORE_INDEX, dtype=np.int64)
    weights = np.zeros((height, width), dtype=np.float32)
    if not junctions:
        return labels, weights
    ys = np.arange(height, dtype=np.float64)[:, None]
    xs = np.arange(width, dtype=np.float64)[None, :]
    nearest_dist = np.full((height, width), np.inf, dtype=np.float64)
    for junction in junctions:
        dist = np.hypot(xs - junction.point[0], ys - junction.point[1])
        closer = dist < nearest_dist
        class_index = TYPE_CLASS_TO_INDEX[junction.kind.value]
        labels = np.where(closer, class_index, labels)
        nearest_dist = np.where(closer, dist, nearest_dist)
    in_radius = nearest_dist <= radius
    weights[in_radius] = 1.0
    labels = np.where(in_radius, labels, TYPE_IGNORE_INDEX)
    return labels, weights


def overlap_mask(
    primitives: list[TruthPrimitive],
    canvas_width: int,
    canvas_height: int | None = None,
    ink_threshold: int = OVERLAP_INK_THRESHOLD,
) -> np.ndarray:
    """每个图元单独渲染后按像素支持计数，>=2 记为重墨区域。"""
    height = canvas_width if canvas_height is None else canvas_height
    support = np.zeros((height, canvas_width), dtype=np.int32)
    for primitive in primitives:
        layer = render_primitives(
            [primitive],
            canvas_width=canvas_width,
            canvas_height=height,
            antialiased=False,
        )
        support += (layer < ink_threshold).astype(np.int32)
    return (support >= 2).astype(np.float32)


def build_targets(
    primitives: list[TruthPrimitive],
    junctions: list[TruthJunction],
    *,
    canvas_size: int,
    sigma: float = HEATMAP_SIGMA_PX,
    type_radius: float = TYPE_LABEL_RADIUS_PX,
) -> dict[str, np.ndarray]:
    heatmap = junction_heatmap(canvas_size, canvas_size, junctions, sigma=sigma)
    types, type_weight = type_target(canvas_size, canvas_size, junctions, radius=type_radius)
    overlap = overlap_mask(primitives, canvas_size, canvas_size)
    return {
        "heatmap": heatmap,
        "type_index": types,
        "type_weight": type_weight,
        "overlap": overlap,
    }
