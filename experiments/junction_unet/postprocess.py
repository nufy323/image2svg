"""滑窗峰值、NMS、候选关联、外围线臂拟合与解析几何回退。"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from experiments.detector_probe.config import INK_THRESHOLD, DetectorConfig
from experiments.detector_probe.detect import Centerline, CircleHypothesis, PipelineResult
from experiments.detector_probe.geometry import (
    CrossingKind,
    TruthArc,
    TruthPrimitive,
    TruthSegment,
    as_point_array,
    left_normal,
    point_to_segment_distances,
    unit_direction,
)
from experiments.junction_unet.config import (
    ARM_SAMPLE_OUTER_MULTIPLE,
    ASSOCIATE_CIRCLE_DISTANCE_PX,
    ASSOCIATE_LINE_DISTANCE_PX,
    DIRECTION_HIST_BINS,
    FIT_RESIDUAL_MAX_PX,
    HINT_CONFIDENCE_MIN,
    MIN_ARM_INK_PIXELS,
    MIN_DIRECTION_SEPARATION_DEGREES,
    NMS_RADIUS_PX,
    OVERLAP_MASK_RADIUS_MULTIPLE,
    PEAK_ABS_MIN,
    PEAK_SCORE_FRACTION,
    PEAK_THRESHOLD,
    STRIP_HALF_WIDTH_MULTIPLE,
    TYPE_CLASS_NAMES,
)
from experiments.junction_unet.geometry_relations import (
    PairKind,
    TruthJunction,
    collect_truth_relations,
    intersect_line_circle_points,
    intersect_line_line,
)


@dataclass(frozen=True, kw_only=True)
class JunctionHint:
    """U-Net 或 oracle 给出的交点证据。最终坐标仍由解析几何产生。"""

    point: tuple[float, float]
    kind: CrossingKind
    pair_kind: PairKind
    confidence: float
    overlap_radius: float
    source: str = "hint"

    @property
    def point_array(self) -> np.ndarray:
        return as_point_array(self.point)


@dataclass(frozen=True)
class Peak:
    x: float
    y: float
    score: float
    type_index: int | None = None

    @property
    def point(self) -> tuple[float, float]:
        return (self.x, self.y)


def adaptive_peak_threshold(
    heatmap: np.ndarray,
    *,
    abs_min: float = PEAK_ABS_MIN,
    score_fraction: float = PEAK_SCORE_FRACTION,
) -> float:
    """相对热图最大值取阈，并设下限，避免整图过线或整图被滤掉。"""
    assert heatmap.ndim == 2, f"热图必须是二维，收到 {heatmap.shape}"
    assert 0.0 <= abs_min <= 1.0, abs_min
    assert 0.0 < score_fraction <= 1.0, score_fraction
    return max(abs_min, score_fraction * float(heatmap.max()))


def nms_peaks(
    heatmap: np.ndarray,
    *,
    threshold: float | None = None,
    radius: float = NMS_RADIUS_PX,
    type_logits: np.ndarray | None = None,
    ink_mask: np.ndarray | None = None,
) -> list[Peak]:
    """在热图上取局部极大值并按半径抑制。可限制在墨水像素上。"""
    assert heatmap.ndim == 2, f"热图必须是二维，收到 {heatmap.shape}"
    if ink_mask is not None:
        assert ink_mask.shape == heatmap.shape, f"ink_mask 形状不一致 {ink_mask.shape} vs {heatmap.shape}"
    height, width = heatmap.shape
    cutoff = PEAK_THRESHOLD if threshold is None else float(threshold)
    candidates: list[Peak] = []
    padded = np.pad(heatmap, 1, mode="constant")
    for row in range(height):
        for col in range(width):
            if ink_mask is not None and not bool(ink_mask[row, col]):
                continue
            value = float(heatmap[row, col])
            if value < cutoff:
                continue
            neighborhood = padded[row : row + 3, col : col + 3]
            if value < float(neighborhood.max()) - 1e-12:
                continue
            if value != float(neighborhood.max()):
                continue
            type_index = None
            if type_logits is not None:
                type_index = int(np.argmax(type_logits[:, row, col]))
            candidates.append(Peak(x=float(col), y=float(row), score=value, type_index=type_index))
    candidates.sort(key=lambda item: item.score, reverse=True)
    kept: list[Peak] = []
    radius_sq = radius * radius
    for peak in candidates:
        if any((peak.x - other.x) ** 2 + (peak.y - other.y) ** 2 <= radius_sq for other in kept):
            continue
        kept.append(peak)
    return kept


def component_centroid_peaks(
    heatmap: np.ndarray,
    *,
    threshold: float | None = None,
    type_logits: np.ndarray | None = None,
    ink_mask: np.ndarray | None = None,
) -> list[Peak]:
    """把同一高响应连通域合成一个 score 加权质心，避免锐角重叠带拆成多个局部极大。"""
    assert heatmap.ndim == 2, f"热图必须是二维，收到 {heatmap.shape}"
    if ink_mask is not None:
        assert ink_mask.shape == heatmap.shape, f"ink_mask 形状不一致 {ink_mask.shape} vs {heatmap.shape}"
    cutoff = PEAK_THRESHOLD if threshold is None else float(threshold)
    active = heatmap >= cutoff
    if ink_mask is not None:
        active = np.logical_and(active, ink_mask)
    if not bool(active.any()):
        return []
    component_count, labels = cv2.connectedComponents(active.astype(np.uint8), connectivity=8)
    assert component_count >= 1, component_count
    peaks: list[Peak] = []
    for label in range(1, component_count):
        ys, xs = np.where(labels == label)
        assert len(xs) > 0, label
        weights = heatmap[ys, xs].astype(np.float64)
        weight_sum = float(weights.sum())
        assert weight_sum > 0.0, weight_sum
        peak_index = int(np.argmax(weights))
        type_index = None
        if type_logits is not None:
            type_index = int(np.argmax(type_logits[:, int(ys[peak_index]), int(xs[peak_index])]))
        peaks.append(
            Peak(
                x=float((xs * weights).sum() / weight_sum),
                y=float((ys * weights).sum() / weight_sum),
                score=float(weights[peak_index]),
                type_index=type_index,
            )
        )
    peaks.sort(key=lambda item: item.score, reverse=True)
    return peaks


def nms_keep_peaks(peaks: list[Peak], radius: float = NMS_RADIUS_PX) -> list[Peak]:
    """按分数降序做半径抑制，保留已解码峰之间的间距。"""
    assert radius >= 0.0, radius
    ordered = sorted(peaks, key=lambda item: item.score, reverse=True)
    kept: list[Peak] = []
    radius_sq = radius * radius
    for peak in ordered:
        if any((peak.x - other.x) ** 2 + (peak.y - other.y) ** 2 <= radius_sq for other in kept):
            continue
        kept.append(peak)
    return kept


def decode_peaks(
    heatmap: np.ndarray,
    *,
    mode: str = "centroid",
    threshold: float | None = None,
    nms_radius: float = NMS_RADIUS_PX,
    type_logits: np.ndarray | None = None,
    ink_mask: np.ndarray | None = None,
) -> list[Peak]:
    """centroid=连通域质心；nms=局部极大+半径抑制；centroid_nms=质心后再抑制。"""
    assert mode in {"centroid", "nms", "centroid_nms"}, mode
    if mode == "nms":
        return nms_peaks(
            heatmap,
            threshold=threshold,
            radius=nms_radius,
            type_logits=type_logits,
            ink_mask=ink_mask,
        )
    peaks = component_centroid_peaks(
        heatmap,
        threshold=threshold,
        type_logits=type_logits,
        ink_mask=ink_mask,
    )
    if mode == "centroid_nms":
        return nms_keep_peaks(peaks, radius=nms_radius)
    return peaks


def peak_to_hint(
    peak: Peak,
    *,
    overlap_radius: float,
    overlap_mask: np.ndarray | None = None,
) -> JunctionHint:
    type_name = TYPE_CLASS_NAMES[peak.type_index] if peak.type_index is not None else "X"
    kind = CrossingKind(type_name)
    radius = overlap_radius
    if overlap_mask is not None:
        row = int(round(peak.y))
        col = int(round(peak.x))
        if 0 <= row < overlap_mask.shape[0] and 0 <= col < overlap_mask.shape[1]:
            if float(overlap_mask[row, col]) > 0.5:
                radius = max(radius, overlap_radius)
    return JunctionHint(
        point=(peak.x, peak.y),
        kind=kind,
        pair_kind=PairKind.LINE_LINE,
        confidence=peak.score,
        overlap_radius=radius,
        source="unet",
    )


def predicted_primitives_from_result(result: PipelineResult) -> list[TruthPrimitive]:
    primitives: list[TruthPrimitive] = []
    for line in result.centerlines_merged:
        primitives.append(
            TruthSegment(
                stroke_width=max(float(line.width_estimate), 1.0),
                start=(float(line.start[0]), float(line.start[1])),
                end=(float(line.end[0]), float(line.end[1])),
            )
        )
    for circle in result.circles:
        primitives.append(
            TruthArc(
                stroke_width=1.0,
                center=(float(circle.center[0]), float(circle.center[1])),
                radius=float(circle.radius),
                start_angle_degrees=float(circle.start_angle_degrees),
                sweep_angle_degrees=float(circle.sweep_degrees)
                if abs(circle.sweep_degrees) > 1e-6
                else 360.0,
            )
        )
    return primitives


def predicted_junctions_from_result(result: PipelineResult) -> list[TruthJunction]:
    primitives = predicted_primitives_from_result(result)
    junctions, _ = collect_truth_relations(primitives)
    return junctions


def _copy_result(
    result: PipelineResult,
    *,
    centerlines_merged: list[Centerline] | None = None,
    conflict_centerlines: list[Centerline] | None = None,
    circles: list[CircleHypothesis] | None = None,
) -> PipelineResult:
    return PipelineResult(
        edges=result.edges,
        unpaired_edges=result.unpaired_edges,
        unpaired_indices=result.unpaired_indices,
        centerlines_paired=result.centerlines_paired,
        centerlines_merged=list(result.centerlines_merged if centerlines_merged is None else centerlines_merged),
        circles=list(result.circles if circles is None else circles),
        circles_before_guards=result.circles_before_guards,
        circle_owned_edge_indices=result.circle_owned_edge_indices,
        occlusion_merges=result.occlusion_merges,
        blank_gaps_rejected=result.blank_gaps_rejected,
        ambiguous_edge_count=result.ambiguous_edge_count,
        config=result.config,
        conflict_centerlines=list(
            result.conflict_centerlines if conflict_centerlines is None else conflict_centerlines
        ),
        rejected_circles=result.rejected_circles,
    )


def _infinite_line_distance(start: np.ndarray, end: np.ndarray, point: np.ndarray) -> float:
    delta = end - start
    length = float(np.linalg.norm(delta))
    if length <= 1e-9:
        return float(np.linalg.norm(point - start))
    return abs(float(delta[0] * (start[1] - point[1]) - delta[1] * (start[0] - point[0]))) / length


def _associated_centerlines(
    centerlines: list[Centerline],
    point: np.ndarray,
    *,
    line_distance: float = ASSOCIATE_LINE_DISTANCE_PX,
) -> list[int]:
    indices: list[int] = []
    for index, line in enumerate(centerlines):
        segment_distance = float(
            point_to_segment_distances(point[None, :], line.start, line.end)[0]
        )
        infinite_distance = _infinite_line_distance(line.start, line.end, point)
        endpoint_distance = min(
            float(np.linalg.norm(line.start - point)),
            float(np.linalg.norm(line.end - point)),
        )
        if min(segment_distance, infinite_distance, endpoint_distance) <= line_distance:
            indices.append(index)
    return indices


def _associated_circles(
    circles: list[CircleHypothesis],
    point: np.ndarray,
    *,
    circle_distance: float = ASSOCIATE_CIRCLE_DISTANCE_PX,
) -> list[int]:
    indices: list[int] = []
    for index, circle in enumerate(circles):
        radial = abs(float(np.linalg.norm(point - circle.center) - circle.radius))
        if radial <= circle_distance:
            indices.append(index)
    return indices


def _annulus_ink_points(
    image: np.ndarray,
    origin: np.ndarray,
    inner_radius: float,
    outer_radius: float,
    ink_threshold: int = INK_THRESHOLD,
) -> np.ndarray:
    height, width = image.shape
    outer = int(math.ceil(outer_radius))
    x0 = max(0, int(origin[0]) - outer)
    x1 = min(width, int(origin[0]) + outer + 1)
    y0 = max(0, int(origin[1]) - outer)
    y1 = min(height, int(origin[1]) + outer + 1)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 2), dtype=np.float64)
    patch = image[y0:y1, x0:x1]
    ys, xs = np.mgrid[y0:y1, x0:x1]
    dist = np.hypot(xs.astype(np.float64) - origin[0], ys.astype(np.float64) - origin[1])
    mask = (patch < ink_threshold) & (dist >= inner_radius) & (dist <= outer_radius)
    if not np.any(mask):
        return np.zeros((0, 2), dtype=np.float64)
    return np.stack([xs[mask], ys[mask]], axis=1).astype(np.float64)


def _dominant_folded_angles(points: np.ndarray, origin: np.ndarray, count: int) -> list[float]:
    if len(points) < MIN_ARM_INK_PIXELS:
        return []
    vectors = points - origin
    folded = np.mod(np.arctan2(vectors[:, 1], vectors[:, 0]), math.pi)
    histogram, edges = np.histogram(folded, bins=DIRECTION_HIST_BINS, range=(0.0, math.pi))
    kernel = np.array([1.0, 2.0, 1.0], dtype=np.float64)
    smoothed = np.convolve(histogram.astype(np.float64), kernel, mode="same")
    peaks: list[tuple[float, float]] = []
    n_bins = len(smoothed)
    for index in range(n_bins):
        prev_value = smoothed[(index - 1) % n_bins]
        next_value = smoothed[(index + 1) % n_bins]
        if smoothed[index] >= prev_value and smoothed[index] >= next_value and smoothed[index] > 0.0:
            angle = 0.5 * (float(edges[index]) + float(edges[index + 1]))
            peaks.append((float(smoothed[index]), angle))
    peaks.sort(key=lambda item: item[0], reverse=True)
    min_sep = math.radians(MIN_DIRECTION_SEPARATION_DEGREES)
    selected: list[float] = []
    for _, angle in peaks:
        if all(
            min_sep <= abs(angle - other) <= math.pi - min_sep for other in selected
        ) or not selected:
            if not selected or all(
                min_sep <= abs(angle - other) <= math.pi - min_sep for other in selected
            ):
                selected.append(angle)
        if len(selected) >= count:
            break
    return selected


def _fit_direction(points: np.ndarray, origin: np.ndarray, seed_angle: float) -> np.ndarray:
    vectors = points - origin
    folded = np.mod(np.arctan2(vectors[:, 1], vectors[:, 0]), math.pi)
    delta = np.abs(folded - seed_angle)
    delta = np.minimum(delta, math.pi - delta)
    assigned = points[delta <= math.radians(12.0)]
    if len(assigned) < 4:
        return np.array([math.cos(seed_angle), math.sin(seed_angle)], dtype=np.float64)
    centered = assigned - origin
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    direction = vt[0]
    if direction[0] < -1e-9 or (abs(direction[0]) <= 1e-9 and direction[1] < 0.0):
        direction = -direction
    return direction


def _along_values(
    image: np.ndarray,
    origin: np.ndarray,
    direction: np.ndarray,
    strip_half_width: float,
    window: float,
    ink_threshold: int = INK_THRESHOLD,
) -> np.ndarray:
    points = _annulus_ink_points(image, origin, 0.0, window, ink_threshold)
    if len(points) == 0:
        return np.zeros((0,), dtype=np.float64)
    normal = left_normal(direction)
    offsets = (points - origin) @ normal
    along = (points - origin) @ direction
    return along[np.abs(offsets) <= strip_half_width]


def _sided_extent(along: np.ndarray, overlap_radius: float) -> tuple[str, float, float]:
    if len(along) == 0:
        return "none", 0.0, 0.0
    plus = along[along > overlap_radius * 0.25]
    minus = along[along < -overlap_radius * 0.25]
    plus_mass = int(len(plus))
    minus_mass = int(len(minus))
    total = plus_mass + minus_mass
    plus_end = float(np.max(plus)) if plus_mass else 0.0
    minus_end = float(np.min(minus)) if minus_mass else 0.0
    if total == 0:
        return "none", float(np.min(along)), float(np.max(along))
    if plus_mass / total >= 0.85:
        return "plus", 0.0, plus_end
    if minus_mass / total >= 0.85:
        return "minus", minus_end, 0.0
    return "both", minus_end if minus_mass else float(np.min(along)), plus_end if plus_mass else float(np.max(along))


def _centerline_from_extent(
    origin: np.ndarray,
    direction: np.ndarray,
    t_min: float,
    t_max: float,
    width_estimate: float,
) -> Centerline | None:
    if t_max - t_min < 2.0:
        return None
    start = origin + t_min * direction
    end = origin + t_max * direction
    return Centerline(
        start=start.astype(np.float64),
        end=end.astype(np.float64),
        width_estimate=width_estimate,
        source="junction_solver",
        gap_flags=("junction_hint",),
    )


def _strip_residual(
    image: np.ndarray,
    origin: np.ndarray,
    direction: np.ndarray,
    strip_half_width: float,
    window: float,
    overlap_radius: float,
) -> float:
    points = _annulus_ink_points(image, origin, overlap_radius, window)
    if len(points) < 4:
        return 0.0
    offsets = (points - origin) @ left_normal(direction)
    assigned = np.abs(offsets) <= strip_half_width
    if not np.any(assigned):
        return float("inf")
    return float(np.sqrt(np.mean(np.square(offsets[assigned]))))


def _span_from_centerlines(
    origin: np.ndarray,
    direction: np.ndarray,
    centerlines: list[Centerline],
    cosine_min: float = 0.92,
) -> tuple[float, float] | None:
    parameters: list[float] = []
    for line in centerlines:
        if abs(float(line.direction @ direction)) < cosine_min:
            continue
        parameters.append(float((line.start - origin) @ direction))
        parameters.append(float((line.end - origin) @ direction))
    if not parameters:
        return None
    return min(parameters), max(parameters)


def _merge_extent(
    side: str,
    t_min: float,
    t_max: float,
    associated_span: tuple[float, float] | None,
) -> tuple[str, float, float]:
    if associated_span is not None:
        t_min = min(t_min, associated_span[0])
        t_max = max(t_max, associated_span[1])
    return side, t_min, t_max


def reconstruct_line_pair(
    image: np.ndarray,
    hint: JunctionHint,
    width_estimate: float,
    associated_lines: list[Centerline] | None = None,
) -> tuple[list[Centerline], float] | None:
    origin = hint.point_array
    associated_lines = list(associated_lines or [])
    inner = max(1.5, hint.overlap_radius)
    local_outer = max(inner + 8.0, hint.overlap_radius * ARM_SAMPLE_OUTER_MULTIPLE / OVERLAP_MASK_RADIUS_MULTIPLE)
    extent_window = float(max(image.shape[0], image.shape[1]))
    points = _annulus_ink_points(image, origin, inner, local_outer)
    if len(points) < MIN_ARM_INK_PIXELS and len(associated_lines) < 2:
        return None
    if len(associated_lines) >= 2:
        seed_angles = [
            float(np.mod(math.atan2(float(line.direction[1]), float(line.direction[0])), math.pi))
            for line in associated_lines
        ]
        unique: list[float] = []
        min_sep = math.radians(MIN_DIRECTION_SEPARATION_DEGREES)
        for angle in seed_angles:
            if all(min_sep <= abs(angle - other) <= math.pi - min_sep for other in unique) or not unique:
                if not unique or all(
                    min_sep <= abs(angle - other) <= math.pi - min_sep for other in unique
                ):
                    unique.append(angle)
            if len(unique) >= 2:
                break
        angles = unique if len(unique) >= 2 else _dominant_folded_angles(points, origin, count=2)
    else:
        angles = _dominant_folded_angles(points, origin, count=2)
    if len(angles) < 2:
        return None
    fit_points = points if len(points) >= MIN_ARM_INK_PIXELS else np.vstack(
        [np.stack([line.start, line.end]) for line in associated_lines]
    )
    directions = [_fit_direction(fit_points, origin, angle) for angle in angles]
    cosine = abs(float(directions[0] @ directions[1]))
    if cosine > math.cos(math.radians(MIN_DIRECTION_SEPARATION_DEGREES)):
        return None
    strip = max(1.0, width_estimate * STRIP_HALF_WIDTH_MULTIPLE)
    extents = [
        _sided_extent(_along_values(image, origin, direction, strip, extent_window), inner)
        for direction in directions
    ]
    residual = max(
        _strip_residual(image, origin, direction, strip, local_outer, inner) for direction in directions
    )
    if residual > FIT_RESIDUAL_MAX_PX:
        return None
    merged = [
        _merge_extent(side, t_min, t_max, _span_from_centerlines(origin, direction, associated_lines))
        for direction, (side, t_min, t_max) in zip(directions, extents)
    ]
    sides = [item[0] for item in merged]
    if hint.kind == CrossingKind.X:
        chosen = [
            ("both", min(item[1], -inner), max(item[2], inner)) if item[0] != "none" else item
            for item in merged
        ]
    elif hint.kind == CrossingKind.L:
        chosen = []
        for side, t_min, t_max in merged:
            if side == "both":
                if abs(t_max) >= abs(t_min):
                    chosen.append(("plus", 0.0, t_max))
                else:
                    chosen.append(("minus", t_min, 0.0))
            else:
                chosen.append((side, t_min, t_max))
    elif hint.kind == CrossingKind.T:
        one_sided_index = None
        for index, side in enumerate(sides):
            if side in {"plus", "minus"}:
                one_sided_index = index
                break
        if one_sided_index is None:
            masses = []
            for direction in directions:
                along = _along_values(image, origin, direction, strip, extent_window)
                plus = float(np.sum(along > inner * 0.25))
                minus = float(np.sum(along < -inner * 0.25))
                masses.append(min(plus, minus) / max(1.0, plus + minus))
            one_sided_index = int(np.argmin(masses))
        chosen = []
        for index, (side, t_min, t_max) in enumerate(merged):
            if index == one_sided_index:
                if side == "both":
                    if abs(t_max) >= abs(t_min):
                        chosen.append(("plus", 0.0, t_max))
                    else:
                        chosen.append(("minus", t_min, 0.0))
                else:
                    chosen.append((side, t_min, t_max))
            else:
                chosen.append(("both", min(t_min, -inner), max(t_max, inner)))
    else:
        chosen = merged
    lines: list[Centerline] = []
    for direction, (_side, t_min, t_max) in zip(directions, chosen):
        line = _centerline_from_extent(origin, direction, t_min, t_max, width_estimate)
        if line is None:
            return None
        lines.append(line)
    if len(lines) != 2:
        return None
    if associated_lines:
        associated_length = sum(line.length for line in associated_lines)
        reconstructed_length = sum(line.length for line in lines)
        if associated_length > 8.0 and reconstructed_length < 0.85 * associated_length:
            return None
    solved = intersect_line_line(
        TruthSegment(
            stroke_width=width_estimate,
            start=(float(lines[0].start[0]), float(lines[0].start[1])),
            end=(float(lines[0].end[0]), float(lines[0].end[1])),
        ),
        TruthSegment(
            stroke_width=width_estimate,
            start=(float(lines[1].start[0]), float(lines[1].start[1])),
            end=(float(lines[1].end[0]), float(lines[1].end[1])),
        ),
        0,
        1,
    )
    if solved is None:
        return None
    drift = float(np.linalg.norm(solved.point_array - origin))
    if drift > max(2.0, hint.overlap_radius):
        return None
    return lines, residual


def _extend_or_trim_line(
    line: Centerline,
    point: np.ndarray,
    kind: CrossingKind,
    at_endpoint: bool,
) -> Centerline:
    start = line.start.astype(np.float64)
    end = line.end.astype(np.float64)
    direction = unit_direction(start, end)
    axial = float((point - start) @ direction)
    if kind in {CrossingKind.X, CrossingKind.TANGENT} or not at_endpoint:
        t_min = min(0.0, axial)
        t_max = max(line.length, axial)
        return replace(
            line,
            start=start + t_min * direction,
            end=start + t_max * direction,
            source="junction_solver",
            gap_flags=tuple(dict.fromkeys(line.gap_flags + ("junction_hint",))),
        )
    start_dist = float(np.linalg.norm(start - point))
    end_dist = float(np.linalg.norm(end - point))
    if start_dist <= end_dist:
        return replace(
            line,
            start=point.astype(np.float64),
            source="junction_solver",
            gap_flags=tuple(dict.fromkeys(line.gap_flags + ("junction_hint",))),
        )
    return replace(
        line,
        end=point.astype(np.float64),
        source="junction_solver",
        gap_flags=tuple(dict.fromkeys(line.gap_flags + ("junction_hint",))),
    )


def _apply_line_circle_hint(
    hint: JunctionHint,
    centerlines: list[Centerline],
    circles: list[CircleHypothesis],
) -> tuple[list[Centerline], list[int]] | None:
    origin = hint.point_array
    line_indices = _associated_centerlines(centerlines, origin)
    circle_indices = _associated_circles(circles, origin)
    if len(line_indices) != 1 or len(circle_indices) != 1:
        return None
    line = centerlines[line_indices[0]]
    circle = circles[circle_indices[0]]
    hits = intersect_line_circle_points(
        line.start,
        line.end,
        circle.center,
        circle.radius,
        start_angle_degrees=circle.start_angle_degrees,
        sweep_angle_degrees=circle.sweep_degrees if abs(circle.sweep_degrees) > 1e-6 else 360.0,
    )
    on_arc = [hit for hit in hits if hit.on_arc]
    if not on_arc:
        return None
    best = min(on_arc, key=lambda hit: float(np.linalg.norm(hit.point_array - origin)))
    if float(np.linalg.norm(best.point_array - origin)) > max(FIT_RESIDUAL_MAX_PX * 2.0, hint.overlap_radius):
        return None
    if hint.kind == CrossingKind.TANGENT and not best.is_tangent:
        if abs(float(np.linalg.norm(best.point_array - circle.center) - circle.radius)) > 1.0:
            return None
    updated = _extend_or_trim_line(
        line,
        best.point_array,
        hint.kind,
        at_endpoint=best.at_line_endpoint or hint.kind in {CrossingKind.T, CrossingKind.L},
    )
    working = list(centerlines)
    working[line_indices[0]] = updated
    return working, line_indices


def apply_junction_hints(
    image: np.ndarray,
    result: PipelineResult,
    hints: list[JunctionHint],
    *,
    confidence_min: float = HINT_CONFIDENCE_MIN,
) -> PipelineResult:
    """用交点提示精修检测器中心线。无法唯一关联时保留冲突并回退该提示。"""
    assert image.ndim == 2, f"需要灰度图，收到 {image.shape}"
    working = list(result.centerlines_merged)
    conflicts = list(result.conflict_centerlines)
    circles = list(result.circles)
    stroke = max(1.0, float(result.config.estimated_stroke_width))
    ordered = sorted(hints, key=lambda item: item.confidence, reverse=True)
    for hint in ordered:
        if hint.confidence < confidence_min:
            continue
        associated = _associated_centerlines(working, hint.point_array)
        circle_hits = _associated_circles(circles, hint.point_array)
        pair_kind = hint.pair_kind
        if circle_hits and associated:
            sweep = abs(float(circles[circle_hits[0]].sweep_degrees))
            pair_kind = PairKind.LINE_CIRCLE if abs(sweep - 360.0) <= 1.0 or sweep == 0.0 else PairKind.LINE_ARC
        if pair_kind in {PairKind.LINE_CIRCLE, PairKind.LINE_ARC}:
            updated = _apply_line_circle_hint(
                JunctionHint(
                    point=hint.point,
                    kind=hint.kind,
                    pair_kind=pair_kind,
                    confidence=hint.confidence,
                    overlap_radius=hint.overlap_radius,
                    source=hint.source,
                ),
                working,
                circles,
            )
            if updated is None:
                continue
            working, _ = updated
            continue
        if hint.pair_kind in {PairKind.LINE_CIRCLE, PairKind.LINE_ARC} and not circle_hits:
            continue
        if len(associated) > 4:
            for index in associated:
                conflicts.append(working[index])
            continue
        associated_lines = [working[index] for index in associated]
        reconstructed = reconstruct_line_pair(
            image, hint, stroke, associated_lines=associated_lines
        )
        if reconstructed is None:
            continue
        lines, _residual = reconstructed
        remaining = [line for index, line in enumerate(working) if index not in associated]
        remaining.extend(lines)
        working = remaining
    return _copy_result(result, centerlines_merged=working, conflict_centerlines=conflicts, circles=circles)


def default_overlap_radius(config: DetectorConfig) -> float:
    return max(4.0, float(config.estimated_stroke_width) * OVERLAP_MASK_RADIUS_MULTIPLE)
