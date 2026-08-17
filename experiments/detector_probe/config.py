"""分辨率自适应的检测器参数。

探针 1 的阈值按 1024 画布、w=3 硬编码。真实图是 2526×1785、w=1，绝对像素
阈值全面失配：RANSAC 半径上界 400 在 1024 上是「不超过图幅四成」，在 2526
上近乎不设限。本模块把所有长度量改成「相对量 × 参考尺度」。

两套参考尺度：
- extent_scale：图像对角线相对 1024×1024 对角线。管几何跨度（最大半径、
  合并缺口、短弦上界）。
- stroke_scale：估计线宽相对标定线宽 3。管边缘配对间距量程。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

REFERENCE_CANVAS_PX = 1024
REFERENCE_DIAGONAL_PX = REFERENCE_CANVAS_PX * math.sqrt(2.0)
REFERENCE_STROKE_WIDTH_PX = 3.0
INK_THRESHOLD = 128
COORDINATE_GRID = 1024

# 游程统计时排除「沿线」长划，只留横截面量级的短游程。
STROKE_RUN_LENGTH_MAX_PX = 20
STROKE_WIDTH_FALLBACK_PX = 1.0


def _short_run_lengths(ink: np.ndarray) -> list[int]:
    run_lengths: list[int] = []
    for row in ink:
        run = 0
        for pixel in row:
            if pixel:
                run += 1
            elif run:
                if run <= STROKE_RUN_LENGTH_MAX_PX:
                    run_lengths.append(run)
                run = 0
        if 0 < run <= STROKE_RUN_LENGTH_MAX_PX:
            run_lengths.append(run)
    return run_lengths


def estimate_stroke_width(image: np.ndarray) -> float:
    """用横、竖短游程中位数的较小值估计线宽。

    真线宽是最短横截面。只看水平游程会把浅角笔画的投影弦长当成线宽，
    配对间距下限跟着抬高后，对边会被滤掉。
    """
    assert image.ndim == 2, f"需要灰度图，收到 shape={image.shape}"
    ink = image < INK_THRESHOLD
    medians: list[float] = []
    for axis_ink in (ink, ink.T):
        runs = _short_run_lengths(axis_ink)
        if runs:
            medians.append(float(np.median(np.asarray(runs))))
    if not medians:
        return STROKE_WIDTH_FALLBACK_PX
    return float(max(STROKE_WIDTH_FALLBACK_PX, min(medians)))


@dataclass(frozen=True)
class DetectorConfig:
    """一次检测运行的全部阈值。frozen，保证同图两次构造结果一致。"""

    image_width: int
    image_height: int
    estimated_stroke_width: float
    extent_scale: float
    stroke_scale: float

    anti_parallel_cosine_max: float
    edge_pair_distance_min_px: float
    edge_pair_distance_max_px: float
    edge_pair_overlap_ratio_min: float

    collinear_cosine_min: float
    collinear_normal_tolerance_px: float
    merge_gap_max_px: float
    merge_gap_ink_ratio_min: float
    ink_threshold: int

    ransac_iterations: int
    ransac_inlier_tolerance_px: float
    ransac_min_inliers: int
    ransac_min_angular_spread_degrees: float
    ransac_max_radius_px: float
    ransac_min_radius_px: float
    ransac_min_line_deviation_px: float
    ransac_min_line_deviation_radius_ratio: float
    ransac_min_hull_area_ratio: float
    ransac_max_center_hull_distance_ratio: float

    arc_candidate_max_segment_length_px: float
    concentric_center_tolerance_px: float
    concentric_radius_difference_min_px: float
    concentric_radius_difference_max_px: float
    circle_refine_band_px: float
    max_circles: int
    min_circle_ink_occupancy: float
    min_circle_ink_run_ratio: float
    endpoint_refine_max_px: float
    min_edge_leftover_px: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)

    @property
    def coordinate_unit_scale(self) -> float:
        """像素 → 1024 归一化坐标单位。长边映射到 1024。"""
        longest = max(self.image_width, self.image_height)
        assert longest > 0, "图像尺寸必须为正"
        return COORDINATE_GRID / float(longest)


def build_config(
    image: np.ndarray,
    estimated_stroke_width: float | None = None,
    max_circles: int = 16,
) -> DetectorConfig:
    """从灰度图构造自适应配置。线宽可外部注入，缺省则从游程估计。"""
    assert image.ndim == 2, f"需要灰度图，收到 shape={image.shape}"
    height, width = image.shape
    assert width > 0 and height > 0
    stroke = (
        float(estimated_stroke_width)
        if estimated_stroke_width is not None
        else estimate_stroke_width(image)
    )
    assert stroke > 0.0, f"估计线宽必须为正，收到 {stroke}"
    diagonal = math.hypot(width, height)
    extent_scale = diagonal / REFERENCE_DIAGONAL_PX
    stroke_scale = stroke / REFERENCE_STROKE_WIDTH_PX
    assert extent_scale > 0.0
    assert stroke_scale > 0.0

    return DetectorConfig(
        image_width=width,
        image_height=height,
        estimated_stroke_width=stroke,
        extent_scale=extent_scale,
        stroke_scale=stroke_scale,
        anti_parallel_cosine_max=-0.98,
        edge_pair_distance_min_px=max(1.0, 1.5 * stroke_scale),
        edge_pair_distance_max_px=12.0 * max(stroke_scale, 1.0),
        edge_pair_overlap_ratio_min=0.5,
        collinear_cosine_min=0.999,
        collinear_normal_tolerance_px=2.0 * extent_scale,
        merge_gap_max_px=40.0 * extent_scale,
        merge_gap_ink_ratio_min=0.7,
        ink_threshold=INK_THRESHOLD,
        ransac_iterations=3000,
        ransac_inlier_tolerance_px=3.0 * extent_scale,
        ransac_min_inliers=12,
        ransac_min_angular_spread_degrees=60.0,
        ransac_max_radius_px=400.0 * extent_scale,
        ransac_min_radius_px=5.0 * extent_scale,
        ransac_min_line_deviation_px=6.0 * extent_scale,
        ransac_min_line_deviation_radius_ratio=0.05,
        ransac_min_hull_area_ratio=0.03,
        ransac_max_center_hull_distance_ratio=0.95,
        arc_candidate_max_segment_length_px=40.0 * extent_scale,
        concentric_center_tolerance_px=4.0 * extent_scale,
        concentric_radius_difference_min_px=1.0 * stroke_scale,
        concentric_radius_difference_max_px=12.0 * max(stroke_scale, 1.0),
        circle_refine_band_px=max(3.0, 4.0 * stroke),
        max_circles=max_circles,
        min_circle_ink_occupancy=0.25,
        min_circle_ink_run_ratio=0.15,
        endpoint_refine_max_px=64.0 * extent_scale,
        min_edge_leftover_px=max(4.0, 2.0 * extent_scale),
    )
