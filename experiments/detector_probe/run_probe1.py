"""探针 1：交叉碎片能否合并回中心线，圆弧碎线段能否拟合回圆参数。

回答两个问题（docs/候选检测验证方案.md §5.2「可选碎片合并」与 §6.1 圆弧候选形态）：

1. 探针 0 的 8 段 X 交叉，经「反向平行边缘配对 → 共线碎片合并」后能否回到
   2 条完整中心线，精度如何。合并的关键判据是**缺口处有没有墨迹**：交叉造成
   的缺口底下是有墨的，虚线的缺口底下是白的，用这一条把「合并交叉」与
   「点划线分组」分开，后者是语义决策，不在此处做。
2. 整圆的 60 段、圆弧的 21 段折线，用 RANSAC 圆拟合能否给出比 HoughCircles
   更可信的圆心与半径。

用法（仓库根目录）:
    python -m experiments.detector_probe.run_probe1
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from experiments.detector_probe.run_probe0 import (
    blank_canvas,
    detect_lsd,
    draw_arc,
    draw_circle,
    draw_dashed_segment,
    draw_segment,
)

# 边缘配对：两条边缘方向应反平行，余弦低于此值才认为成立。
ANTI_PARALLEL_COSINE_MAX = -0.98
# 边缘配对的法向间距量程。下界排除同一条边缘的重复检测，上界是唯一能排除
# 「两条不同笔画的外侧两边」的条件，见 §5.2 的实现纪律其二。
EDGE_PAIR_DISTANCE_MIN_PX = 1.5
EDGE_PAIR_DISTANCE_MAX_PX = 12.0
# 沿轴重叠比例下界，防止同一直线上前后两段互不相干的边缘被配成一对。
EDGE_PAIR_OVERLAP_RATIO_MIN = 0.5

# 共线合并：方向余弦、法向偏移、缺口长度上界。
COLLINEAR_COSINE_MIN = 0.999
COLLINEAR_NORMAL_TOLERANCE_PX = 2.0
MERGE_GAP_MAX_PX = 40.0
# 缺口处的墨迹占比下界。高于它判为「被遮挡」（交叉），可以合并；低于它判为
# 真实空白（虚线间隔），留给语义分组，不在几何层合并。
MERGE_GAP_INK_RATIO_MIN = 0.7
INK_THRESHOLD = 128

# RANSAC 圆拟合。拟合点用线段**端点**而不是中点：短线段是圆的弦，弦中点
# 落在圆内（矢高偏差），用中点拟合会系统性低估半径；端点在圆上。
RANSAC_ITERATIONS = 3000
RANSAC_INLIER_TOLERANCE_PX = 3.0
RANSAC_MIN_INLIERS = 12
# 防止一串近共线的点被拟合成一个巨大的伪圆。角展条件不够用：一条 724px 的
# 直线在半径 392 的圆上角展也有 135°，实测确实被当成圆吃掉了。真正的判据是
# 内点相对其自身最佳拟合**直线**的偏离——真圆弧偏离很大，直线偏离约 1px。
RANSAC_MIN_ANGULAR_SPREAD_DEGREES = 60.0
RANSAC_MAX_RADIUS_PX = 400.0
RANSAC_MIN_LINE_DEVIATION_PX = 6.0
RANSAC_MIN_LINE_DEVIATION_RADIUS_RATIO = 0.05

# 只有短弦才有资格参与圆拟合。这是圆/弧与直线唯一按构造成立的区分：曲线被
# LSD 切成一串短折线，直线不会。缺这条过滤时实测长直线的端点会被拟成
# r=394 的伪圆，把 118/134 段全吃掉，直线召回率崩到 0.158。
ARC_CANDIDATE_MAX_SEGMENT_LENGTH_PX = 40.0

# 同心圆合并：圆同样是双边缘，内外两圈会各拟一个，需按与直线配对同样的道理
# 取中。圆心容差与半径差量程对应笔画线宽。
CONCENTRIC_CENTER_TOLERANCE_PX = 4.0
CONCENTRIC_RADIUS_DIFFERENCE_MIN_PX = 1.0
CONCENTRIC_RADIUS_DIFFERENCE_MAX_PX = 12.0

# 召回率口径：沿真值每像素采样，采样点到最近候选 ≤ τ 记为被覆盖。
RECALL_SAMPLE_SPACING_PX = 1.0
RECALL_COVERAGE_RATIO_MIN = 0.90


@dataclass(frozen=True)
class Centerline:
    start: np.ndarray
    end: np.ndarray
    width_estimate: float

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))

    @property
    def direction(self) -> np.ndarray:
        delta = self.end - self.start
        norm = float(np.linalg.norm(delta))
        assert norm > 1e-9, "零长度中心线"
        return delta / norm


def canonical_direction(direction: np.ndarray) -> np.ndarray:
    """把方向统一到半平面，避免同一条线因朝向相反被判为不共线。"""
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


def pair_edges_into_centerlines(segments: np.ndarray) -> tuple[list[Centerline], list[int]]:
    """反向平行边缘配对，返回中心线与未被配对的边缘下标。

    贪心一对一：按间距从小到大接受配对，避免一条边缘被多次使用。
    """
    starts = segments[:, 0:2].astype(np.float64)
    ends = segments[:, 2:4].astype(np.float64)
    count = len(segments)
    directions = []
    for index in range(count):
        delta = ends[index] - starts[index]
        norm = float(np.linalg.norm(delta))
        directions.append(delta / norm if norm > 1e-9 else np.array([1.0, 0.0]))

    proposals: list[tuple[float, int, int]] = []
    for first in range(count):
        for second in range(first + 1, count):
            cosine = float(directions[first] @ directions[second])
            if cosine > ANTI_PARALLEL_COSINE_MAX:
                continue
            midpoint_first = (starts[first] + ends[first]) / 2.0
            midpoint_second = (starts[second] + ends[second]) / 2.0
            normal = np.array([-directions[first][1], directions[first][0]])
            distance = abs(float((midpoint_second - midpoint_first) @ normal))
            if not EDGE_PAIR_DISTANCE_MIN_PX <= distance <= EDGE_PAIR_DISTANCE_MAX_PX:
                continue
            overlap = axial_overlap_ratio(
                starts[first], ends[first], starts[second], ends[second]
            )
            if overlap < EDGE_PAIR_OVERLAP_RATIO_MIN:
                continue
            proposals.append((distance, first, second))

    proposals.sort()
    used = [False] * count
    centerlines: list[Centerline] = []
    for distance, first, second in proposals:
        if used[first] or used[second]:
            continue
        used[first] = used[second] = True
        # 反平行时 second 的首尾与 first 相反，取中要按对应端点配。
        start = (starts[first] + ends[second]) / 2.0
        end = (ends[first] + starts[second]) / 2.0
        centerlines.append(Centerline(start=start, end=end, width_estimate=distance))
    unpaired = [index for index in range(count) if not used[index]]
    return centerlines, unpaired


def gap_ink_ratio(image: np.ndarray, first: np.ndarray, second: np.ndarray) -> float:
    """两点之间连线上的墨迹占比。用于区分「被遮挡的缺口」与「真实空白」。"""
    distance = float(np.linalg.norm(second - first))
    if distance < 1e-6:
        return 1.0
    sample_count = max(3, int(distance))
    parameters = np.linspace(0.0, 1.0, sample_count)
    points = first + parameters[:, None] * (second - first)
    rows = np.clip(np.round(points[:, 1]).astype(int), 0, image.shape[0] - 1)
    cols = np.clip(np.round(points[:, 0]).astype(int), 0, image.shape[1] - 1)
    return float(np.mean(image[rows, cols] < INK_THRESHOLD))


def merge_collinear(
    centerlines: list[Centerline], image: np.ndarray
) -> tuple[list[Centerline], int, int]:
    """合并共线且缺口处有墨迹的碎片，返回合并结果与两类缺口计数。"""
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
                if cosine < COLLINEAR_COSINE_MIN:
                    continue
                direction = canonical_direction(first.direction)
                normal = np.array([-direction[1], direction[0]])
                normal_offset = abs(float((second.start - first.start) @ normal))
                normal_offset = max(
                    normal_offset, abs(float((second.end - first.start) @ normal))
                )
                if normal_offset > COLLINEAR_NORMAL_TOLERANCE_PX:
                    continue
                points = [first.start, first.end, second.start, second.end]
                projections = [float(point @ direction) for point in points]
                order = np.argsort(projections)
                span_low, span_high = points[order[0]], points[order[3]]
                inner_low, inner_high = points[order[1]], points[order[2]]
                gap = float(np.linalg.norm(inner_high - inner_low))
                overlapping = (
                    projections[order[1]] > projections[order[2]] - 1e-9
                    and gap < 1e-6
                )
                if not overlapping and gap > MERGE_GAP_MAX_PX:
                    continue
                if not overlapping and gap > 1.0:
                    ink_ratio = gap_ink_ratio(image, inner_low, inner_high)
                    if ink_ratio < MERGE_GAP_INK_RATIO_MIN:
                        blank_gaps_rejected += 1
                        continue
                    occlusion_merges += 1
                merged = Centerline(
                    start=span_low,
                    end=span_high,
                    width_estimate=(first.width_estimate + second.width_estimate) / 2.0,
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
    """代数最小二乘圆拟合，返回（圆心, 半径）。"""
    assert len(points) >= 3, "圆拟合至少需要三个点"
    x, y = points[:, 0], points[:, 1]
    design = np.stack([x, y, np.ones_like(x)], axis=1)
    target = x**2 + y**2
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    center = np.array([solution[0] / 2.0, solution[1] / 2.0])
    radius = math.sqrt(max(0.0, solution[2] + center @ center))
    return center, radius


def taubin_circle_fit(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Taubin 代数圆拟合。

    Kasa 对**部分圆弧**有已知的系统偏差（实测 140° 弧上半径偏 6px），Taubin
    对弧段稳定得多，因此精修一律走它，最小样本（三点定圆）仍用 Kasa。
    """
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
    radius = math.sqrt(float(center_local @ center_local) + mean_sum)
    return center_local + centroid, radius


def max_deviation_from_best_fit_line(points: np.ndarray) -> float:
    """内点到自身最佳拟合直线的最大垂距。直线约 1px，圆弧远大于此。"""
    if len(points) < 2:
        return 0.0
    centered = points - points.mean(axis=0)
    _, _, right_vectors = np.linalg.svd(centered, full_matrices=False)
    normal = right_vectors[1]
    return float(np.max(np.abs(centered @ normal)))


def merge_concentric_circles(
    circles: list[tuple[np.ndarray, float]],
) -> list[tuple[np.ndarray, float]]:
    """把同一笔画的内外两圈合并成一个中心圆。"""
    remaining = list(circles)
    merged: list[tuple[np.ndarray, float]] = []
    while remaining:
        center, radius = remaining.pop(0)
        partner_index = None
        for index, (other_center, other_radius) in enumerate(remaining):
            if float(np.linalg.norm(other_center - center)) > CONCENTRIC_CENTER_TOLERANCE_PX:
                continue
            difference = abs(other_radius - radius)
            if CONCENTRIC_RADIUS_DIFFERENCE_MIN_PX <= difference <= CONCENTRIC_RADIUS_DIFFERENCE_MAX_PX:
                partner_index = index
                break
        if partner_index is None:
            merged.append((center, radius))
            continue
        other_center, other_radius = remaining.pop(partner_index)
        merged.append(((center + other_center) / 2.0, (radius + other_radius) / 2.0))
    return merged


def angular_spread_degrees(points: np.ndarray, center: np.ndarray) -> float:
    """内点相对圆心的角度覆盖跨度，用于排除近共线点拟出的伪圆。"""
    angles = np.sort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))
    if len(angles) < 2:
        return 0.0
    gaps = np.diff(np.concatenate([angles, angles[:1] + 2.0 * math.pi]))
    return math.degrees(2.0 * math.pi - float(np.max(gaps)))


def ransac_circle(
    points: np.ndarray, seed: int = 0, min_inliers: int = RANSAC_MIN_INLIERS
) -> tuple[np.ndarray, float, np.ndarray] | None:
    """RANSAC 圆拟合，返回（圆心, 半径, 内点布尔掩码）。"""
    if len(points) < 3:
        return None
    generator = np.random.default_rng(seed)
    best: tuple[np.ndarray, float, np.ndarray] | None = None
    best_count = 0
    for _ in range(RANSAC_ITERATIONS):
        sample = points[generator.choice(len(points), size=3, replace=False)]
        try:
            center, radius = kasa_circle_fit(sample)
        except np.linalg.LinAlgError:
            continue
        if not 5.0 < radius < RANSAC_MAX_RADIUS_PX:
            continue
        residual = np.abs(np.linalg.norm(points - center, axis=1) - radius)
        inlier_mask = residual < RANSAC_INLIER_TOLERANCE_PX
        inlier_count = int(np.sum(inlier_mask))
        if inlier_count < min_inliers or inlier_count <= best_count:
            continue
        inliers = points[inlier_mask]
        if angular_spread_degrees(inliers, center) < RANSAC_MIN_ANGULAR_SPREAD_DEGREES:
            continue
        minimum_deviation = max(
            RANSAC_MIN_LINE_DEVIATION_PX, RANSAC_MIN_LINE_DEVIATION_RADIUS_RATIO * radius
        )
        if max_deviation_from_best_fit_line(inliers) < minimum_deviation:
            continue
        refined_center, refined_radius = taubin_circle_fit(inliers)
        best = (refined_center, refined_radius, inlier_mask)
        best_count = inlier_count
    return best


def segment_endpoints(segments: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回（端点数组 (2N,2), 每个端点所属线段下标 (2N,)）。"""
    if len(segments) == 0:
        return np.zeros((0, 2)), np.zeros((0,), dtype=int)
    points = np.concatenate(
        [segments[:, 0:2].astype(np.float64), segments[:, 2:4].astype(np.float64)]
    )
    owners = np.concatenate([np.arange(len(segments)), np.arange(len(segments))])
    return points, owners


def extract_circles(
    segments: np.ndarray, max_circles: int = 6, min_inliers: int = 10
) -> tuple[list[tuple[np.ndarray, float]], set[int]]:
    """迭代抽取圆/弧，返回（圆参数列表, 被圆占用的线段下标集合）。

    先提圆再配直线，是因为圆的折线近似段同样是双边缘，若先做直线配对，它们
    会被配成一堆短中心线并混进候选表，冒充成不存在的短直线。
    """
    lengths = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
    short_indices = np.flatnonzero(lengths <= ARC_CANDIDATE_MAX_SEGMENT_LENGTH_PX)
    if len(short_indices) < min_inliers:
        return [], set()
    points, local_owners = segment_endpoints(segments[short_indices])
    owners = short_indices[local_owners]
    available = np.ones(len(points), dtype=bool)
    circles: list[tuple[np.ndarray, float]] = []
    consumed: set[int] = set()
    for _ in range(max_circles):
        candidate_points = points[available]
        if len(candidate_points) < min_inliers:
            break
        result = ransac_circle(candidate_points, min_inliers=min_inliers)
        if result is None:
            break
        center, radius, inlier_mask = result
        circles.append((center, radius))
        global_indices = np.flatnonzero(available)[inlier_mask]
        consumed.update(int(owners[index]) for index in global_indices)
        available[global_indices] = False
    return circles, consumed


def segment_midpoints(segments: np.ndarray) -> np.ndarray:
    if len(segments) == 0:
        return np.zeros((0, 2))
    return np.stack(
        [(segments[:, 0] + segments[:, 2]) / 2.0, (segments[:, 1] + segments[:, 3]) / 2.0],
        axis=1,
    ).astype(np.float64)


def sample_truth_line(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(end - start))
    count = max(2, int(length / RECALL_SAMPLE_SPACING_PX) + 1)
    parameters = np.linspace(0.0, 1.0, count)
    return start + parameters[:, None] * (end - start)


def point_to_segment_distance(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    delta = end - start
    length_squared = float(delta @ delta)
    if length_squared < 1e-9:
        return np.linalg.norm(points - start, axis=1)
    projection = np.clip(((points - start) @ delta) / length_squared, 0.0, 1.0)
    closest = start + projection[:, None] * delta
    return np.linalg.norm(points - closest, axis=1)


def coverage_ratio(
    truth_start: np.ndarray,
    truth_end: np.ndarray,
    candidates: list[Centerline],
    tolerance: float,
) -> float:
    samples = sample_truth_line(truth_start, truth_end)
    if not candidates:
        return 0.0
    best = np.full(len(samples), np.inf)
    for candidate in candidates:
        best = np.minimum(best, point_to_segment_distance(samples, candidate.start, candidate.end))
    return float(np.mean(best <= tolerance))


def normal_error_statistics(
    truth_start: np.ndarray, truth_end: np.ndarray, candidate: Centerline
) -> tuple[float, float]:
    delta = truth_end - truth_start
    direction = delta / float(np.linalg.norm(delta))
    normal = np.array([-direction[1], direction[0]])
    offsets = [
        abs(float((candidate.start - truth_start) @ normal)),
        abs(float((candidate.end - truth_start) @ normal)),
    ]
    along = [
        float((candidate.start - truth_start) @ direction),
        float((candidate.end - truth_start) @ direction),
    ]
    truth_length = float(np.linalg.norm(delta))
    endpoint_error = max(abs(min(along) - 0.0), abs(max(along) - truth_length))
    return max(offsets), endpoint_error


def draw_overlay(
    image: np.ndarray,
    centerlines: list[Centerline],
    circles: list[tuple[np.ndarray, float]],
    title: str,
) -> np.ndarray:
    color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for line in centerlines:
        cv2.line(
            color,
            (int(round(line.start[0])), int(round(line.start[1]))),
            (int(round(line.end[0])), int(round(line.end[1]))),
            (0, 170, 0),
            2,
            cv2.LINE_AA,
        )
    for center, radius in circles:
        cv2.circle(
            color,
            (int(round(center[0])), int(round(center[1]))),
            int(round(radius)),
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    cv2.putText(
        color,
        title,
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )
    return color


def scene_x_cross() -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    image = blank_canvas()
    truths = [
        (np.array([200.0, 512.0]), np.array([824.0, 512.0])),
        (np.array([512.0, 200.0]), np.array([512.0, 824.0])),
    ]
    for start, end in truths:
        draw_segment(image, tuple(start), tuple(end), 3)
    return image, truths


def scene_dashed() -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    image = blank_canvas()
    draw_dashed_segment(image, (100.0, 512.0), (924.0, 512.0), 3, (40.0, 20.0, 8.0, 20.0))
    return image, [(np.array([100.0, 512.0]), np.array([924.0, 512.0]))]


def scene_complex() -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, float]]]:
    """一张密集一点的合成图：外框 + 两个孔 + 点划中心线 + 剖面线 + 尺寸线。"""
    image = blank_canvas()
    truth_lines: list[tuple[np.ndarray, np.ndarray]] = []
    truth_circles: list[tuple[np.ndarray, float]] = []

    rectangle = [
        ((150.0, 200.0), (874.0, 200.0)),
        ((874.0, 200.0), (874.0, 700.0)),
        ((874.0, 700.0), (150.0, 700.0)),
        ((150.0, 700.0), (150.0, 200.0)),
    ]
    for start, end in rectangle:
        draw_segment(image, start, end, 3)
        truth_lines.append((np.array(start), np.array(end)))

    for center in ((350.0, 420.0), (674.0, 420.0)):
        draw_circle(image, center, 60.0, 3)
        truth_circles.append((np.array(center), 60.0))

    # 点划中心线：真值一个图元，渲染成多段墨迹
    draw_dashed_segment(image, (250.0, 420.0), (780.0, 420.0), 1, (30.0, 12.0, 6.0, 12.0))
    truth_lines.append((np.array([250.0, 420.0]), np.array([780.0, 420.0])))

    # 剖面线：间距落在配对量程附近，用来暴露配对歧义
    hatch_spacing = 14.0
    for index in range(12):
        offset = 220.0 + index * hatch_spacing
        start = (offset, 560.0)
        end = (offset + 90.0, 650.0)
        draw_segment(image, start, end, 1)
        truth_lines.append((np.array(start), np.array(end)))

    # 尺寸线
    for y in (760.0, 790.0):
        draw_segment(image, (150.0, y), (874.0, y), 1)
        truth_lines.append((np.array([150.0, y]), np.array([874.0, y])))

    return image, truth_lines, truth_circles


def best_matching_candidate(
    truth_start: np.ndarray, truth_end: np.ndarray, candidates: list[Centerline]
) -> Centerline | None:
    """按「覆盖真值的采样点最多」挑最佳候选。

    不能按中点距离挑：X 交叉合并后的两条中心线中点重合，按中点会挑到垂直的
    那一条，量出一个毫无意义的巨大法向误差。
    """
    if not candidates:
        return None
    samples = sample_truth_line(truth_start, truth_end)
    best_candidate = None
    best_covered = -1.0
    for candidate in candidates:
        distances = point_to_segment_distance(samples, candidate.start, candidate.end)
        covered = float(np.sum(distances <= 2.0))
        if covered > best_covered:
            best_covered, best_candidate = covered, candidate
    return best_candidate


def report_hatch_spacing_sweep(out_dir: Path) -> None:
    """平行线束间距扫描：配对歧义从哪个间距开始造出不存在的中心线。

    §5.1 把平行线间距列为难度轴，理由是间距落进线宽量程时，两条不同笔画的
    外侧边缘也满足反平行与符号条件，只能靠间距上界排除。
    """
    print("[hatch_spacing_sweep] w=1，10 条平行竖线")
    stroke_width = 1
    line_count = 10
    for spacing in (4.0, 6.0, 8.0, 10.0, 14.0, 20.0):
        image = blank_canvas()
        truths = []
        for index in range(line_count):
            x = 300.0 + index * spacing
            draw_segment(image, (x, 300.0), (x, 700.0), stroke_width)
            truths.append((np.array([x, 300.0]), np.array([x, 700.0])))
        segments = detect_lsd(image)
        centerlines, unpaired = pair_edges_into_centerlines(segments)
        false_count = 0
        for candidate in centerlines:
            samples = sample_truth_line(candidate.start, candidate.end)
            best = np.full(len(samples), np.inf)
            for start, end in truths:
                best = np.minimum(best, point_to_segment_distance(samples, start, end))
            if float(np.mean(best <= 1.0)) < 0.5:
                false_count += 1
        covered = sum(
            1
            for start, end in truths
            if coverage_ratio(start, end, centerlines, tolerance=1.0) >= RECALL_COVERAGE_RATIO_MIN
        )
        print(
            f"  间距={spacing:>5.1f}px  边缘={len(segments):>3}  中心线={len(centerlines):>3}"
            f"  未配对={len(unpaired):>3}  recall@90(τ=1)={covered}/{line_count}"
            f"  虚假中心线={false_count}"
        )
        cv2.imwrite(
            str(out_dir / f"hatch_spacing_{int(spacing)}.png"),
            draw_overlay(image, centerlines, [], f"hatch spacing={spacing} false={false_count}"),
        )


def report_line_scene(
    name: str,
    image: np.ndarray,
    truths: list[tuple[np.ndarray, np.ndarray]],
    out_dir: Path,
    verbose: bool = True,
    circles: list[tuple[np.ndarray, float]] | None = None,
    segments_override: np.ndarray | None = None,
) -> list[Centerline]:
    segments = detect_lsd(image) if segments_override is None else segments_override
    centerlines, unpaired = pair_edges_into_centerlines(segments)
    merged, occlusion_merges, blank_rejected = merge_collinear(centerlines, image)

    print(f"[{name}]")
    print(f"  真值直线={len(truths)}  参与配对的边缘={len(segments)}  配对中心线={len(centerlines)}"
          f"  未配对边缘={len(unpaired)}  合并后={len(merged)}")
    print(f"  跨墨迹缺口合并={occlusion_merges}  空白缺口被拒={blank_rejected}")
    for index, (start, end) in enumerate(truths):
        coverage = coverage_ratio(start, end, merged, tolerance=2.0)
        best = best_matching_candidate(start, end, merged)
        if best is None:
            print(f"  真值{index}: 覆盖率=0")
            continue
        if not verbose:
            continue
        normal_error, endpoint_error = normal_error_statistics(start, end, best)
        print(
            f"  真值{index}: 覆盖率@τ=2 为 {coverage:.3f}"
            f"  法向误差={normal_error:.3f}px  端点误差={endpoint_error:.2f}px"
            f"  候选长度={best.length:.1f} / 真值 {float(np.linalg.norm(end - start)):.1f}"
        )
    cv2.imwrite(
        str(out_dir / f"{name}_merged.png"),
        draw_overlay(image, merged, circles or [], f"{name} lines={len(merged)}"),
    )
    return merged


def report_circle_scene(name: str, image: np.ndarray, truth: tuple[np.ndarray, float], out_dir: Path) -> None:
    segments = detect_lsd(image)
    endpoints, _ = segment_endpoints(segments)
    midpoints = segment_midpoints(segments)
    hough = cv2.HoughCircles(
        image,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=80,
        param1=100,
        param2=40,
        minRadius=int(truth[1] * 0.6),
        maxRadius=int(truth[1] * 1.5),
    )
    print(f"[{name}]")
    print(f"  LSD 段数={len(segments)}  真值圆心={truth[0].tolist()} r={truth[1]}")
    circles_to_draw: list[tuple[np.ndarray, float]] = []
    for label, points in (("端点+Taubin", endpoints), ("中点+Taubin", midpoints)):
        result = ransac_circle(points)
        if result is None:
            print(f"  RANSAC {label}: 失败")
            continue
        center, radius, inlier_mask = result
        print(
            f"  RANSAC {label}: 圆心=({center[0]:.2f}, {center[1]:.2f}) r={radius:.2f}"
            f"  圆心误差={float(np.linalg.norm(center - truth[0])):.3f}px"
            f"  半径误差={abs(radius - truth[1]):.3f}px  内点={int(inlier_mask.sum())}/{len(points)}"
        )
        if label == "端点+Taubin":
            circles_to_draw.append((center, radius))
    if hough is None:
        print("  HoughCircles: 无解")
    else:
        found = np.round(hough[0], 2)
        first = found[0]
        print(
            f"  HoughCircles: n={len(found)} 首解=({first[0]}, {first[1]}, r={first[2]})"
            f"  圆心误差={float(np.linalg.norm(first[:2] - truth[0])):.2f}px"
            f"  半径误差={abs(float(first[2]) - truth[1]):.2f}px"
        )
    cv2.imwrite(str(out_dir / f"{name}_fit.png"), draw_overlay(image, [], circles_to_draw, f"{name} ransac fit"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/detector_probe/output_probe1"),
    )
    args = parser.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"OpenCV {cv2.__version__} | out={out_dir.resolve()}")
    print("=" * 78)

    image, truths = scene_x_cross()
    report_line_scene("x_cross_90", image, truths, out_dir)
    print("-" * 78)

    image, truths = scene_dashed()
    report_line_scene("dashed_centerline", image, truths, out_dir)
    print("-" * 78)

    circle_image = blank_canvas()
    draw_circle(circle_image, (512.0, 512.0), 200.0, 3)
    report_circle_scene("full_circle", circle_image, (np.array([512.0, 512.0]), 200.0), out_dir)
    print("-" * 78)

    arc_image = blank_canvas()
    draw_arc(arc_image, (512.0, 512.0), 200.0, -70.0, 140.0, 3)
    report_circle_scene("arc_140", arc_image, (np.array([512.0, 512.0]), 200.0), out_dir)
    print("-" * 78)

    complex_image, complex_lines, complex_circles = scene_complex()
    all_segments = detect_lsd(complex_image)
    raw_circles, circle_owned = extract_circles(all_segments)
    found_circles = merge_concentric_circles(raw_circles)
    line_segments = np.array(
        [segment for index, segment in enumerate(all_segments) if index not in circle_owned],
        dtype=np.float32,
    )
    print("[complex_plate · 先提圆]")
    print(f"  LSD 总段数={len(all_segments)}  被圆吃掉={len(circle_owned)}  余下进直线配对={len(line_segments)}")
    print(f"  同心合并前={len(raw_circles)}  合并后={len(found_circles)}")
    for center, radius in found_circles:
        nearest = min(
            complex_circles,
            key=lambda truth: float(np.linalg.norm(truth[0] - center)),
        )
        print(
            f"  圆: ({center[0]:.2f}, {center[1]:.2f}) r={radius:.2f}"
            f"  圆心误差={float(np.linalg.norm(center - nearest[0])):.3f}px"
            f"  半径误差={abs(radius - nearest[1]):.3f}px"
        )
    print(f"  真值圆={len(complex_circles)}  检出圆={len(found_circles)}")

    merged = report_line_scene(
        "complex_plate",
        complex_image,
        complex_lines,
        out_dir,
        verbose=False,
        circles=found_circles,
        segments_override=line_segments,
    )
    covered = sum(
        1
        for start, end in complex_lines
        if coverage_ratio(start, end, merged, tolerance=2.0) >= RECALL_COVERAGE_RATIO_MIN
    )
    print(f"  recall@90 (τ=2) = {covered}/{len(complex_lines)} = {covered / len(complex_lines):.3f}")
    false_lines = 0
    for candidate in merged:
        samples = sample_truth_line(candidate.start, candidate.end)
        best = np.full(len(samples), np.inf)
        for start, end in complex_lines:
            best = np.minimum(best, point_to_segment_distance(samples, start, end))
        for center, radius in complex_circles:
            best = np.minimum(best, np.abs(np.linalg.norm(samples - center, axis=1) - radius))
        if float(np.mean(best <= 2.0)) < 0.5:
            false_lines += 1
    print(f"  虚假中心线 = {false_lines} / 真值图元 {len(complex_lines) + len(complex_circles)}"
          f" = {false_lines / (len(complex_lines) + len(complex_circles)):.2f}")
    print("-" * 78)

    report_hatch_spacing_sweep(out_dir)


if __name__ == "__main__":
    main()
