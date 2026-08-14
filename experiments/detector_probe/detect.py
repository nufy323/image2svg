"""四级检测管线：边缘 → 圆/弧分组与精定位 → 反向平行配对 → 缺口墨迹合并。

方向约定（必须用测试钉住，不是 OpenCV 公开承诺）：
同一笔画的两条边缘，第二条中点在第一条左法向上的投影为正。
left_normal(d) = (-dy, dx)，见 geometry.py。标定常数 SAME_STROKE_OFFSET_SIGN。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from experiments.detector_probe.config import DetectorConfig, build_config
from experiments.detector_probe.geometry import left_normal, unit_direction

# 探针 0 标定：同一笔画两条边在对方左法向上的投影为正。翻转时测试失败。
SAME_STROKE_OFFSET_SIGN = 1.0


@dataclass(frozen=True)
class Centerline:
    start: np.ndarray
    end: np.ndarray
    width_estimate: float
    member_edge_indices: tuple[int, ...] = ()

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))

    @property
    def direction(self) -> np.ndarray:
        return unit_direction(self.start, self.end)


@dataclass(frozen=True)
class CircleHypothesis:
    center: np.ndarray
    radius: float
    source: str
    member_edge_indices: tuple[int, ...]
    fit_residual: float
    support_px: int
    sweep_degrees: float = 360.0
    start_angle_degrees: float = 0.0


@dataclass(frozen=True)
class PipelineResult:
    edges: np.ndarray
    unpaired_edges: np.ndarray
    unpaired_indices: list[int]
    centerlines_paired: list[Centerline]
    centerlines_merged: list[Centerline]
    circles: list[CircleHypothesis]
    circles_before_guards: int
    circle_owned_edge_indices: set[int]
    occlusion_merges: int
    blank_gaps_rejected: int
    ambiguous_edge_count: int
    config: DetectorConfig


def detect_lsd(image: np.ndarray) -> np.ndarray:
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines, *_ = detector.detect(image)
    if lines is None:
        return np.zeros((0, 4), dtype=np.float32)
    return lines.reshape(-1, 4).astype(np.float32)


def detect_fld(image: np.ndarray) -> np.ndarray:
    detector = cv2.ximgproc.createFastLineDetector()
    lines = detector.detect(image)
    if lines is None:
        return np.zeros((0, 4), dtype=np.float32)
    return lines.reshape(-1, 4).astype(np.float32)


def canonical_direction(direction: np.ndarray) -> np.ndarray:
    if direction[0] < -1e-9 or (abs(direction[0]) <= 1e-9 and direction[1] < 0.0):
        return -direction
    return direction


def axial_overlap_ratio(
    first_start: np.ndarray,
    first_end: np.ndarray,
    second_start: np.ndarray,
    second_end: np.ndarray,
) -> float:
    delta = first_end - first_start
    length = float(np.linalg.norm(delta))
    if length < 1e-9:
        return 0.0
    direction = delta / length
    projections = sorted(
        float((point - first_start) @ direction) for point in (second_start, second_end)
    )
    overlap = min(length, projections[1]) - max(0.0, projections[0])
    return max(0.0, overlap) / length


def _signed_left_offset(
    first_start: np.ndarray,
    first_end: np.ndarray,
    second_mid: np.ndarray,
) -> float:
    direction = unit_direction(first_start, first_end)
    first_mid = (first_start + first_end) / 2.0
    return float((second_mid - first_mid) @ left_normal(direction))


def pair_edges_into_centerlines(
    segments: np.ndarray,
    config: DetectorConfig,
    original_indices: np.ndarray | None = None,
) -> tuple[list[Centerline], list[int], int]:
    """反向平行边缘配对。返回中心线、未配对下标（相对 segments）、歧义边缘数。

    四个条件全部要满足：反平行、左法向投影为正、间距落在线宽量程、沿轴重叠。
    """
    if len(segments) == 0:
        return [], [], 0
    starts = segments[:, 0:2].astype(np.float64)
    ends = segments[:, 2:4].astype(np.float64)
    count = len(segments)
    owners = (
        np.arange(count)
        if original_indices is None
        else np.asarray(original_indices, dtype=int)
    )
    directions = []
    for index in range(count):
        delta = ends[index] - starts[index]
        norm = float(np.linalg.norm(delta))
        directions.append(delta / norm if norm > 1e-9 else np.array([1.0, 0.0]))

    proposals: list[tuple[float, int, int]] = []
    feasible_counts = np.zeros(count, dtype=int)
    for first in range(count):
        for second in range(first + 1, count):
            cosine = float(directions[first] @ directions[second])
            if cosine > config.anti_parallel_cosine_max:
                continue
            midpoint_second = (starts[second] + ends[second]) / 2.0
            signed = _signed_left_offset(starts[first], ends[first], midpoint_second)
            if signed * SAME_STROKE_OFFSET_SIGN <= 0.0:
                continue
            distance = abs(signed)
            if not (
                config.edge_pair_distance_min_px
                <= distance
                <= config.edge_pair_distance_max_px
            ):
                continue
            overlap = axial_overlap_ratio(
                starts[first], ends[first], starts[second], ends[second]
            )
            if overlap < config.edge_pair_overlap_ratio_min:
                continue
            proposals.append((distance, first, second))
            feasible_counts[first] += 1
            feasible_counts[second] += 1

    ambiguous_edge_count = int(np.sum(feasible_counts > 1))
    proposals.sort()
    used = [False] * count
    centerlines: list[Centerline] = []
    for distance, first, second in proposals:
        if used[first] or used[second]:
            continue
        used[first] = used[second] = True
        start = (starts[first] + ends[second]) / 2.0
        end = (ends[first] + starts[second]) / 2.0
        centerlines.append(
            Centerline(
                start=start,
                end=end,
                width_estimate=distance,
                member_edge_indices=(int(owners[first]), int(owners[second])),
            )
        )
    unpaired = [index for index in range(count) if not used[index]]
    return centerlines, unpaired, ambiguous_edge_count


def gap_ink_ratio(image: np.ndarray, first: np.ndarray, second: np.ndarray, threshold: int) -> float:
    distance = float(np.linalg.norm(second - first))
    if distance < 1e-6:
        return 1.0
    sample_count = max(3, int(distance))
    parameters = np.linspace(0.0, 1.0, sample_count)
    points = first + parameters[:, None] * (second - first)
    rows = np.clip(np.round(points[:, 1]).astype(int), 0, image.shape[0] - 1)
    cols = np.clip(np.round(points[:, 0]).astype(int), 0, image.shape[1] - 1)
    return float(np.mean(image[rows, cols] < threshold))


def merge_collinear(
    centerlines: list[Centerline], image: np.ndarray, config: DetectorConfig
) -> tuple[list[Centerline], int, int]:
    remaining = list(centerlines)
    occlusion_merges = 0
    blank_gaps_rejected = 0
    changed = True
    while changed:
        changed = False
        for first_index in range(len(remaining)):
            for second_index in range(first_index + 1, len(remaining)):
                first, second = remaining[first_index], remaining[second_index]
                cosine = abs(float(first.direction @ second.direction))
                if cosine < config.collinear_cosine_min:
                    continue
                direction = canonical_direction(first.direction)
                normal = left_normal(direction)
                normal_offset = abs(float((second.start - first.start) @ normal))
                normal_offset = max(
                    normal_offset, abs(float((second.end - first.start) @ normal))
                )
                if normal_offset > config.collinear_normal_tolerance_px:
                    continue
                points = [first.start, first.end, second.start, second.end]
                projections = [float(point @ direction) for point in points]
                order = np.argsort(projections)
                span_low, span_high = points[order[0]], points[order[3]]
                inner_low, inner_high = points[order[1]], points[order[2]]
                gap = float(np.linalg.norm(inner_high - inner_low))
                overlapping = (
                    projections[order[1]] > projections[order[2]] - 1e-9 and gap < 1e-6
                )
                if not overlapping and gap > config.merge_gap_max_px:
                    continue
                if not overlapping and gap > 1.0:
                    ink_ratio = gap_ink_ratio(
                        image, inner_low, inner_high, config.ink_threshold
                    )
                    if ink_ratio < config.merge_gap_ink_ratio_min:
                        blank_gaps_rejected += 1
                        continue
                    occlusion_merges += 1
                merged = Centerline(
                    start=span_low,
                    end=span_high,
                    width_estimate=(first.width_estimate + second.width_estimate) / 2.0,
                    member_edge_indices=first.member_edge_indices
                    + second.member_edge_indices,
                )
                remaining = [
                    line
                    for index, line in enumerate(remaining)
                    if index not in (first_index, second_index)
                ]
                remaining.append(merged)
                changed = True
                break
            if changed:
                break
    return remaining, occlusion_merges, blank_gaps_rejected


def kasa_circle_fit(points: np.ndarray) -> tuple[np.ndarray, float]:
    assert len(points) >= 3, "圆拟合至少需要三个点"
    x, y = points[:, 0], points[:, 1]
    design = np.stack([x, y, np.ones_like(x)], axis=1)
    target = x**2 + y**2
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    center = np.array([solution[0] / 2.0, solution[1] / 2.0])
    radius = math.sqrt(max(0.0, solution[2] + center @ center))
    return center, radius


def taubin_circle_fit(points: np.ndarray) -> tuple[np.ndarray, float]:
    assert len(points) >= 3, "圆拟合至少需要三个点"
    centroid = points.mean(axis=0)
    u, v = points[:, 0] - centroid[0], points[:, 1] - centroid[1]
    z = u**2 + v**2
    mean_z = float(z.mean())
    mean_uu, mean_vv, mean_uv = float((u * u).mean()), float((v * v).mean()), float((u * v).mean())
    mean_uz, mean_vz, mean_zz = float((u * z).mean()), float((v * z).mean()), float((z * z).mean())
    mean_sum = mean_uu + mean_vv
    covariance = mean_uu * mean_vv - mean_uv**2
    variance_z = mean_zz - mean_z**2
    a3 = 4.0 * mean_z
    a2 = -3.0 * mean_z**2 - mean_zz
    a1 = variance_z * mean_z + 4.0 * covariance * mean_z - mean_uz**2 - mean_vz**2
    a0 = (
        mean_uz * (mean_uz * mean_vv - mean_vz * mean_uv)
        + mean_vz * (mean_vz * mean_uu - mean_uz * mean_uv)
        - variance_z * covariance
    )
    root = 0.0
    previous = float("inf")
    for _ in range(64):
        value = a0 + root * (a1 + root * (a2 + root * a3))
        if abs(value) >= abs(previous):
            break
        derivative = a1 + root * (2.0 * a2 + root * 3.0 * a3)
        if abs(derivative) < 1e-12:
            break
        previous = value
        root = root - value / derivative
    determinant = root**2 - root * mean_z + covariance
    if abs(determinant) < 1e-12:
        return kasa_circle_fit(points)
    center_local = np.array(
        [
            (mean_uz * (mean_vv - root) - mean_vz * mean_uv) / determinant / 2.0,
            (mean_vz * (mean_uu - root) - mean_uz * mean_uv) / determinant / 2.0,
        ]
    )
    radius = math.sqrt(max(0.0, float(center_local @ center_local) + mean_sum))
    return center_local + centroid, radius


def max_deviation_from_best_fit_line(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    centered = points - points.mean(axis=0)
    _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
    if len(right_vectors) < 2:
        return 0.0
    normal = right_vectors[1]
    return float(np.max(np.abs(centered @ normal)))


def angular_spread_degrees(points: np.ndarray, center: np.ndarray) -> float:
    angles = np.sort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))
    if len(angles) < 2:
        return 0.0
    gaps = np.diff(np.concatenate([angles, angles[:1] + 2.0 * math.pi]))
    return math.degrees(2.0 * math.pi - float(np.max(gaps)))


def hull_area_and_center_distance(points: np.ndarray, center: np.ndarray) -> tuple[float, float]:
    """内点凸包面积，以及圆心到凸包的距离（内部为 0）。"""
    if len(points) < 3:
        return 0.0, float(np.linalg.norm(points.mean(axis=0) - center)) if len(points) else 0.0
    hull = cv2.convexHull(points.astype(np.float32))
    area = float(cv2.contourArea(hull))
    distance = float(cv2.pointPolygonTest(hull, (float(center[0]), float(center[1])), True))
    outside = max(0.0, -distance)
    return area, outside


def circle_ink_occupancy(
    image: np.ndarray,
    center: np.ndarray,
    radius: float,
    config: DetectorConfig,
    sweep_degrees: float = 360.0,
    start_angle_degrees: float = 0.0,
) -> float:
    """沿圆周采样墨迹占比。真圆在正确半径上接近 1，伪圆只在零星交点处有墨。"""
    if radius < 2.0:
        return 0.0
    n_samples = max(48, int(abs(math.radians(sweep_degrees)) * radius))
    angles = np.radians(
        start_angle_degrees + np.linspace(0.0, sweep_degrees, n_samples, endpoint=False)
    )
    cosine, sine = np.cos(angles), np.sin(angles)
    band = max(config.estimated_stroke_width, 1.0)
    best = 0.0
    for offset in (-band, 0.0, band):
        rr = radius + offset
        if rr <= 1.0:
            continue
        cols = np.clip(np.round(center[0] + rr * cosine).astype(int), 0, image.shape[1] - 1)
        rows = np.clip(np.round(center[1] + rr * sine).astype(int), 0, image.shape[0] - 1)
        ratio = float(np.mean(image[rows, cols] < config.ink_threshold))
        best = max(best, ratio)
    return best


def circle_passes_guards(
    center: np.ndarray,
    radius: float,
    inliers: np.ndarray,
    config: DetectorConfig,
) -> bool:
    if not config.ransac_min_radius_px < radius < config.ransac_max_radius_px:
        return False
    if angular_spread_degrees(inliers, center) < config.ransac_min_angular_spread_degrees:
        return False
    minimum_deviation = max(
        config.ransac_min_line_deviation_px,
        config.ransac_min_line_deviation_radius_ratio * radius,
    )
    if max_deviation_from_best_fit_line(inliers) < minimum_deviation:
        return False
    area, hull_distance = hull_area_and_center_distance(inliers, center)
    if area < config.ransac_min_hull_area_ratio * math.pi * radius * radius:
        return False
    if hull_distance > config.ransac_max_center_hull_distance_ratio * radius:
        return False
    return True


def refine_circle_by_ink(
    image: np.ndarray,
    center: np.ndarray,
    radius: float,
    config: DetectorConfig,
) -> tuple[np.ndarray, float, int, float]:
    """墨迹灰度加权几何拟合。二值图上权重退化为 0/1。

    返回 (圆心, 半径, 支持像素数, RMS 径向残差)。
    """
    band = config.circle_refine_band_px
    y0 = max(0, int(center[1] - radius - band))
    y1 = min(image.shape[0], int(center[1] + radius + band) + 1)
    x0 = max(0, int(center[0] - radius - band))
    x1 = min(image.shape[1], int(center[0] + radius + band) + 1)
    patch = image[y0:y1, x0:x1]
    if patch.size == 0:
        return center, radius, 0, float("inf")
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.hypot(xx - center[0], yy - center[1])
    annulus = np.abs(dist - radius) <= band
    ink_weight = np.clip(255.0 - patch.astype(np.float64), 0.0, 255.0)
    mask = annulus & (ink_weight > 1.0)
    if int(np.sum(mask)) < 12:
        return center, radius, int(np.sum(mask)), float("inf")
    points = np.stack([xx[mask].astype(np.float64), yy[mask].astype(np.float64)], axis=1)
    weights = ink_weight[mask]
    weights = weights / float(np.sum(weights))
    cx, cy, rr = float(center[0]), float(center[1]), float(radius)
    for _ in range(12):
        dx = points[:, 0] - cx
        dy = points[:, 1] - cy
        dist_i = np.hypot(dx, dy)
        dist_i = np.maximum(dist_i, 1e-6)
        residual = dist_i - rr
        # Gauss-Newton：参数 (cx, cy, r)，残差 = ||p-c|| - r
        jacobian = np.stack([-dx / dist_i, -dy / dist_i, -np.ones_like(dist_i)], axis=1)
        weighted_j = jacobian * np.sqrt(weights)[:, None]
        weighted_r = residual * np.sqrt(weights)
        try:
            delta, *_ = np.linalg.lstsq(weighted_j, weighted_r, rcond=None)
        except np.linalg.LinAlgError:
            break
        cx -= float(delta[0])
        cy -= float(delta[1])
        rr -= float(delta[2])
        if float(np.linalg.norm(delta)) < 1e-4:
            break
    refined_center = np.array([cx, cy], dtype=np.float64)
    refined_radius = abs(rr)
    final_residual = np.hypot(points[:, 0] - cx, points[:, 1] - cy) - refined_radius
    rms = float(np.sqrt(np.average(final_residual**2, weights=weights)))
    return refined_center, refined_radius, int(np.sum(mask)), rms


def merge_concentric_circles(
    circles: list[CircleHypothesis], config: DetectorConfig
) -> list[CircleHypothesis]:
    remaining = list(circles)
    merged: list[CircleHypothesis] = []
    while remaining:
        first = remaining.pop(0)
        partner_index = None
        for index, other in enumerate(remaining):
            if float(np.linalg.norm(other.center - first.center)) > config.concentric_center_tolerance_px:
                continue
            difference = abs(other.radius - first.radius)
            if (
                config.concentric_radius_difference_min_px
                <= difference
                <= config.concentric_radius_difference_max_px
            ):
                partner_index = index
                break
        if partner_index is None:
            merged.append(first)
            continue
        other = remaining.pop(partner_index)
        merged.append(
            CircleHypothesis(
                center=(first.center + other.center) / 2.0,
                radius=(first.radius + other.radius) / 2.0,
                source=f"{first.source}+{other.source}",
                member_edge_indices=tuple(
                    sorted(set(first.member_edge_indices + other.member_edge_indices))
                ),
                fit_residual=(first.fit_residual + other.fit_residual) / 2.0,
                support_px=first.support_px + other.support_px,
                sweep_degrees=max(first.sweep_degrees, other.sweep_degrees),
            )
        )
    return merged


def ransac_circle(
    points: np.ndarray,
    config: DetectorConfig,
    seed: int = 0,
    min_inliers: int | None = None,
    image: np.ndarray | None = None,
) -> tuple[np.ndarray, float, np.ndarray] | None:
    if len(points) < 3:
        return None
    min_inliers = config.ransac_min_inliers if min_inliers is None else min_inliers
    generator = np.random.default_rng(seed)
    best: tuple[np.ndarray, float, np.ndarray] | None = None
    best_count = 0
    for _ in range(config.ransac_iterations):
        sample = points[generator.choice(len(points), size=3, replace=False)]
        try:
            center, radius = kasa_circle_fit(sample)
        except np.linalg.LinAlgError:
            continue
        residual = np.abs(np.linalg.norm(points - center, axis=1) - radius)
        inlier_mask = residual < config.ransac_inlier_tolerance_px
        inlier_count = int(np.sum(inlier_mask))
        if inlier_count < min_inliers or inlier_count <= best_count:
            continue
        inliers = points[inlier_mask]
        if not circle_passes_guards(center, radius, inliers, config):
            continue
        if image is not None:
            occupancy = circle_ink_occupancy(
                image, center, radius, config, angular_spread_degrees(inliers, center)
            )
            if occupancy < config.min_circle_ink_occupancy:
                continue
        refined_center, refined_radius = taubin_circle_fit(inliers)
        if not circle_passes_guards(refined_center, refined_radius, inliers, config):
            continue
        best = (refined_center, refined_radius, inlier_mask)
        best_count = inlier_count
    return best


def segment_endpoints(segments: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(segments) == 0:
        return np.zeros((0, 2)), np.zeros((0,), dtype=int)
    points = np.concatenate(
        [segments[:, 0:2].astype(np.float64), segments[:, 2:4].astype(np.float64)]
    )
    owners = np.concatenate([np.arange(len(segments)), np.arange(len(segments))])
    return points, owners


def extract_circles_ransac(
    segments: np.ndarray, image: np.ndarray, config: DetectorConfig
) -> tuple[list[CircleHypothesis], set[int], int]:
    """短弦 RANSAC 抽圆。返回（假设, 占用边缘下标, 护栏拒绝前的候选数）。"""
    if len(segments) == 0:
        return [], set(), 0
    lengths = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
    short_indices = np.flatnonzero(lengths <= config.arc_candidate_max_segment_length_px)
    if len(short_indices) < config.ransac_min_inliers:
        return [], set(), 0
    points, local_owners = segment_endpoints(segments[short_indices])
    owners = short_indices[local_owners]
    available = np.ones(len(points), dtype=bool)
    circles: list[CircleHypothesis] = []
    consumed: set[int] = set()
    unguarded = 0
    for _ in range(config.max_circles):
        candidate_points = points[available]
        if len(candidate_points) < config.ransac_min_inliers:
            break
        result = ransac_circle(candidate_points, config, image=image)
        if result is None:
            break
        center, radius, inlier_mask = result
        unguarded += 1
        global_indices = np.flatnonzero(available)[inlier_mask]
        inliers = points[global_indices]
        sweep = angular_spread_degrees(inliers, center)
        occupancy = circle_ink_occupancy(image, center, radius, config, sweep)
        if occupancy < config.min_circle_ink_occupancy:
            continue
        if not circle_passes_guards(center, radius, inliers, config):
            continue
        available[global_indices] = False
        member = tuple(sorted({int(owners[index]) for index in global_indices}))
        residual = float(np.mean(np.abs(np.linalg.norm(inliers - center, axis=1) - radius)))
        circles.append(
            CircleHypothesis(
                center=center,
                radius=radius,
                source="ransac",
                member_edge_indices=member,
                fit_residual=residual,
                support_px=len(inliers),
                sweep_degrees=sweep,
            )
        )
        consumed.update(member)
    return circles, consumed, unguarded


def extract_circles_edcircles(
    image: np.ndarray, config: DetectorConfig
) -> list[CircleHypothesis]:
    """EDCircles 路。detectEllipses 必须先调 detectLines，否则恒返回空。"""
    try:
        edge_drawing = cv2.ximgproc.createEdgeDrawing()
    except cv2.error:
        return []
    params = cv2.ximgproc.EdgeDrawing.Params()
    params.MinPathLength = 10
    params.PFmode = True
    edge_drawing.setParams(params)
    edge_drawing.detectEdges(image)
    # API 陷阱：不先 detectLines，detectEllipses 恒为空。
    edge_drawing.detectLines()
    ellipses = edge_drawing.detectEllipses()
    if ellipses is None:
        return []
    hypotheses: list[CircleHypothesis] = []
    for row in np.atleast_2d(ellipses):
        values = np.asarray(row, dtype=np.float64).reshape(-1)
        if len(values) < 5:
            continue
        center = values[0:2]
        axis_a, axis_b = float(values[2]), float(values[3])
        radius = 0.5 * (axis_a + axis_b)
        if abs(axis_a - axis_b) > 0.25 * max(axis_a, axis_b, 1.0):
            continue
        occupancy = circle_ink_occupancy(image, center, radius, config, 360.0)
        if occupancy < config.min_circle_ink_occupancy:
            continue
        hypotheses.append(
            CircleHypothesis(
                center=center,
                radius=radius,
                source="edcircles",
                member_edge_indices=(),
                fit_residual=abs(axis_a - axis_b),
                support_px=int(occupancy * 2.0 * math.pi * radius),
                sweep_degrees=360.0,
            )
        )
        if len(hypotheses) >= config.max_circles:
            break
    return hypotheses


def _dedupe_circles(
    circles: list[CircleHypothesis], config: DetectorConfig
) -> list[CircleHypothesis]:
    kept: list[CircleHypothesis] = []
    for candidate in sorted(circles, key=lambda item: -item.support_px):
        duplicate = False
        for existing in kept:
            center_close = (
                float(np.linalg.norm(existing.center - candidate.center))
                < config.concentric_center_tolerance_px
            )
            radius_close = abs(existing.radius - candidate.radius) < config.concentric_center_tolerance_px
            if center_close and radius_close:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


def assign_edges_to_circles(
    segments: np.ndarray, circles: list[CircleHypothesis], config: DetectorConfig
) -> set[int]:
    """把落在圆上的短弦从直线池扣除。"""
    consumed: set[int] = set()
    if len(segments) == 0 or not circles:
        return consumed
    for index, segment in enumerate(segments):
        start = segment[0:2].astype(np.float64)
        end = segment[2:4].astype(np.float64)
        length = float(np.linalg.norm(end - start))
        if length > config.arc_candidate_max_segment_length_px:
            continue
        midpoint = (start + end) / 2.0
        for circle in circles:
            residual = abs(float(np.linalg.norm(midpoint - circle.center) - circle.radius))
            if residual < config.ransac_inlier_tolerance_px:
                consumed.add(index)
                break
    return consumed


def run_pipeline(image: np.ndarray, config: DetectorConfig | None = None) -> PipelineResult:
    """完整四级管线。圆弧一路排在直线配对之前。"""
    assert image.ndim == 2, f"需要灰度图，收到 {image.shape}"
    if config is None:
        config = build_config(image)
    edges = detect_lsd(image)
    ransac_circles, ransac_owned, unguarded = extract_circles_ransac(edges, image, config)
    ed_circles = extract_circles_edcircles(image, config)
    combined = _dedupe_circles(ransac_circles + ed_circles, config)
    refined: list[CircleHypothesis] = []
    for hypothesis in combined:
        center, radius, support, rms = refine_circle_by_ink(
            image, hypothesis.center, hypothesis.radius, config
        )
        if support < 12 or rms == float("inf"):
            center, radius, rms = hypothesis.center, hypothesis.radius, hypothesis.fit_residual
        occupancy = circle_ink_occupancy(
            image, center, radius, config, max(hypothesis.sweep_degrees, 90.0)
        )
        if occupancy < config.min_circle_ink_occupancy:
            continue
        refined.append(
            CircleHypothesis(
                center=center,
                radius=radius,
                source=f"{hypothesis.source}+ink",
                member_edge_indices=hypothesis.member_edge_indices,
                fit_residual=rms,
                support_px=max(hypothesis.support_px, support),
                sweep_degrees=hypothesis.sweep_degrees,
            )
        )
    circles = merge_concentric_circles(refined, config)
    owned = set(ransac_owned) | assign_edges_to_circles(edges, circles, config)
    line_mask = np.ones(len(edges), dtype=bool)
    if owned:
        line_mask[list(owned)] = False
    line_segments = edges[line_mask]
    original_indices = np.flatnonzero(line_mask)
    centerlines, unpaired_local, ambiguous = pair_edges_into_centerlines(
        line_segments, config, original_indices=original_indices
    )
    merged, occlusion_merges, blank_rejected = merge_collinear(centerlines, image, config)
    unpaired_indices = [int(original_indices[i]) for i in unpaired_local]
    unpaired_edges = (
        edges[unpaired_indices] if unpaired_indices else np.zeros((0, 4), dtype=np.float32)
    )
    return PipelineResult(
        edges=edges,
        unpaired_edges=unpaired_edges,
        unpaired_indices=unpaired_indices,
        centerlines_paired=centerlines,
        centerlines_merged=merged,
        circles=circles,
        circles_before_guards=unguarded + len(ed_circles),
        circle_owned_edge_indices=owned,
        occlusion_merges=occlusion_merges,
        blank_gaps_rejected=blank_rejected,
        ambiguous_edge_count=ambiguous,
        config=config,
    )
