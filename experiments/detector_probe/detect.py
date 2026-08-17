"""四级检测管线：边缘 → 圆/弧分组与精定位 → 反向平行配对 → 缺口墨迹合并。

方向约定（必须用测试钉住，不是 OpenCV 公开承诺）：
同一笔画的两条边缘，第二条中点在第一条左法向上的投影为正。
left_normal(d) = (-dy, dx)，见 geometry.py。标定常数 SAME_STROKE_OFFSET_SIGN。
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from experiments.detector_probe.config import DetectorConfig, build_config
from experiments.detector_probe.geometry import left_normal, point_to_segment_distances, unit_direction

# 探针 0 标定：同一笔画两条边在对方左法向上的投影为正。翻转时测试失败。
SAME_STROKE_OFFSET_SIGN = 1.0
# 端点精修：硬墨仍用 ink_threshold；抗锯齿灰边插值到此灰度。
ENDPOINT_SOFT_INK_THRESHOLD = 192.0
# 下一像素已是纸面，不再往纸里插值。
ENDPOINT_PAPER_GRAY = 240.0
# 拟中心线相对两条边都偏过该角，视为角平分线，不独占。
BISECTOR_EDGE_ANGLE_DEGREES = 12.0
# 交叉口有墨缺口时允许的共线余弦（约 5.7°）。无墨缺口仍用 config.collinear_cosine_min。
OCCLUSION_COLLINEAR_COSINE_MIN = 0.995
# 条带两侧有墨、中间明显更白，视为两笔画夹缝。
SLAB_EDGE_INK_MIN = 0.7
SLAB_GUTTER_DIP = 0.25
# 间距明显高于中线处实测线宽、且条带被墨填满，视为跨笔画假配对。
CROSS_STROKE_WIDTH_RATIO = 1.25
SLAB_FILLED_INK_MIN = 0.85
# 短于此张角的弧不进 primary。
MIN_PRIMARY_ARC_SWEEP_DEGREES = 60.0
# 短于此倍数×线宽的中心线降到 residue，不进 primary。
RESIDUE_SHORT_STROKE_MULTIPLE = 8.0
# RANSAC 最小内点数下限；入口按端点数自适应，不再用短弦段数与 12 比较。
RANSAC_MIN_INLIERS_FLOOR = 8
# 端点沿连续硬墨至少走到这么远，覆盖 LSD 缺口略超旧 32px 上限的情况。
ENDPOINT_REFINE_MIN_MAX_PX = 64.0
# 角展接近整圆时才做 360° 径向峰重拟合，避免把短弧抬成整圆。
FULL_CIRCLE_REFIT_SWEEP_DEGREES = 250.0
# 合并后墨迹覆盖相对成员下降超过该值则放弃合并。
MERGE_COVERAGE_DROP_MAX = 0.05


@dataclass(frozen=True)
class Centerline:
    start: np.ndarray
    end: np.ndarray
    width_estimate: float
    member_edge_indices: tuple[int, ...] = ()
    source: str = "paired"
    gap_flags: tuple[str, ...] = ()

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))

    @property
    def direction(self) -> np.ndarray:
        return unit_direction(self.start, self.end)


@dataclass(frozen=True)
class EdgeFragment:
    start: np.ndarray
    end: np.ndarray
    owner: int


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
    reject_reason: str | None = None
    occupancy: float = 0.0
    longest_ink_run_ratio: float = 0.0
    path_deviation: float = 0.0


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
    conflict_centerlines: list[Centerline]
    rejected_circles: list[CircleHypothesis]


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


def _edge_length(start: np.ndarray, end: np.ndarray) -> float:
    return float(np.linalg.norm(end - start))


def _project_interval(
    start: np.ndarray, end: np.ndarray, origin: np.ndarray, direction: np.ndarray
) -> tuple[float, float]:
    first = float((start - origin) @ direction)
    second = float((end - origin) @ direction)
    return (first, second) if first <= second else (second, first)


def _pair_distance(
    start_a: np.ndarray,
    end_a: np.ndarray,
    start_b: np.ndarray,
    end_b: np.ndarray,
    config: DetectorConfig,
) -> float | None:
    """反平行、符号、间距、相对短边的重叠。重叠按短边量，长边剩余交给切段。"""
    direction_a = unit_direction(start_a, end_a)
    direction_b = unit_direction(start_b, end_b)
    if float(direction_a @ direction_b) > config.anti_parallel_cosine_max:
        return None
    signed = _signed_left_offset(start_a, end_a, (start_b + end_b) / 2.0)
    if signed * SAME_STROKE_OFFSET_SIGN <= 0.0:
        return None
    distance = abs(signed)
    if not (
        config.edge_pair_distance_min_px <= distance <= config.edge_pair_distance_max_px
    ):
        return None
    length_a = _edge_length(start_a, end_a)
    length_b = _edge_length(start_b, end_b)
    if min(length_a, length_b) < 1e-9:
        return None
    start_interval = _project_interval(start_a, end_a, start_a, direction_a)
    other_interval = _project_interval(start_b, end_b, start_a, direction_a)
    overlap = min(start_interval[1], other_interval[1]) - max(
        start_interval[0], other_interval[0]
    )
    if overlap < config.edge_pair_overlap_ratio_min * min(length_a, length_b):
        return None
    return distance


def _leftover_parts(
    start: np.ndarray,
    end: np.ndarray,
    other_start: np.ndarray,
    other_end: np.ndarray,
    min_leftover: float,
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """本边相对另一边的重叠窗口；两侧剩余够长则切成多段。"""
    length = _edge_length(start, end)
    if length < 1e-9:
        return None
    direction = unit_direction(start, end)
    self_lo, self_hi = 0.0, length
    other_lo, other_hi = _project_interval(other_start, other_end, start, direction)
    overlap_lo = max(self_lo, other_lo)
    overlap_hi = min(self_hi, other_hi)
    if overlap_hi - overlap_lo < 1e-6:
        return None
    before = overlap_lo - self_lo
    after = self_hi - overlap_hi
    if before < min_leftover and after < min_leftover:
        return None
    parts: list[tuple[np.ndarray, np.ndarray]] = []
    if before >= min_leftover:
        parts.append((start.copy(), start + direction * overlap_lo))
    parts.append((start + direction * overlap_lo, start + direction * overlap_hi))
    if after >= min_leftover:
        parts.append((start + direction * overlap_hi, end.copy()))
    return parts if len(parts) > 1 else None


def _split_partial_overlaps(
    starts: list[np.ndarray],
    ends: list[np.ndarray],
    owners: list[int],
    config: DetectorConfig,
) -> tuple[list[np.ndarray], list[np.ndarray], list[int]]:
    """部分重叠的长边切成重叠段+剩余段并回池。不识别构型。"""
    changed = True
    while changed:
        changed = False
        count = len(starts)
        for first in range(count):
            for second in range(first + 1, count):
                if (
                    _pair_distance(
                        starts[first], ends[first], starts[second], ends[second], config
                    )
                    is None
                ):
                    continue
                parts_first = _leftover_parts(
                    starts[first],
                    ends[first],
                    starts[second],
                    ends[second],
                    config.min_edge_leftover_px,
                )
                parts_second = _leftover_parts(
                    starts[second],
                    ends[second],
                    starts[first],
                    ends[first],
                    config.min_edge_leftover_px,
                )
                if parts_first is None and parts_second is None:
                    continue
                extra_first = 0.0 if parts_first is None else _edge_length(
                    starts[first], ends[first]
                ) - _edge_length(parts_first[0][0], parts_first[-1][1])
                extra_second = 0.0 if parts_second is None else _edge_length(
                    starts[second], ends[second]
                ) - _edge_length(parts_second[0][0], parts_second[-1][1])
                if extra_first >= extra_second and parts_first is not None:
                    replace_at, parts = first, parts_first
                else:
                    assert parts_second is not None
                    replace_at, parts = second, parts_second
                owner = owners[replace_at]
                del starts[replace_at]
                del ends[replace_at]
                del owners[replace_at]
                for part_start, part_end in reversed(parts):
                    starts.insert(replace_at, part_start)
                    ends.insert(replace_at, part_end)
                    owners.insert(replace_at, owner)
                changed = True
                break
            if changed:
                break
    return starts, ends, owners


def _proposed_centerline(
    start_a: np.ndarray, end_a: np.ndarray, start_b: np.ndarray, end_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return (start_a + end_b) / 2.0, (end_a + start_b) / 2.0


def residue_short_stroke_max_px(config: DetectorConfig) -> float:
    return RESIDUE_SHORT_STROKE_MULTIPLE * max(config.estimated_stroke_width, 1.0)


def _is_bisector_pairing(
    start_a: np.ndarray,
    end_a: np.ndarray,
    start_b: np.ndarray,
    end_b: np.ndarray,
    line_start: np.ndarray,
    line_end: np.ndarray,
) -> bool:
    """拟中心线相对两条边都偏过阈值，则是角平分线而不是任一条边的中线。"""
    if float(np.linalg.norm(line_end - line_start)) < 1e-9:
        return False
    center_dir = unit_direction(line_start, line_end)
    cosine_limit = math.cos(math.radians(BISECTOR_EDGE_ANGLE_DEGREES))
    cosine_a = abs(float(center_dir @ unit_direction(start_a, end_a)))
    cosine_b = abs(float(center_dir @ unit_direction(start_b, end_b)))
    return cosine_a < cosine_limit and cosine_b < cosine_limit


def _slab_has_white_gutter(
    image: np.ndarray,
    start_a: np.ndarray,
    end_a: np.ndarray,
    start_b: np.ndarray,
    end_b: np.ndarray,
    threshold: int,
) -> bool:
    """两条边之间的条带：两侧有墨、中间明显更白 → 两笔画夹缝，不是同一笔画。"""
    edge_hits: list[bool] = []
    middle_hits: list[bool] = []
    for parameter in np.linspace(0.2, 0.8, 7):
        point_a = start_a + parameter * (end_a - start_a)
        point_b = end_b + parameter * (start_b - end_b)
        delta = point_b - point_a
        if float(np.linalg.norm(delta)) < 1e-6:
            continue
        for fraction in (0.05, 0.10, 0.90, 0.95):
            sample = point_a + fraction * delta
            edge_hits.append(_sample_gray(image, sample) < float(threshold))
        for fraction in (0.40, 0.50, 0.60):
            sample = point_a + fraction * delta
            middle_hits.append(_sample_gray(image, sample) < float(threshold))
    if not edge_hits or not middle_hits:
        return False
    edge_ratio = float(np.mean(edge_hits))
    middle_ratio = float(np.mean(middle_hits))
    return edge_ratio >= SLAB_EDGE_INK_MIN and middle_ratio <= edge_ratio - SLAB_GUTTER_DIP


def _slab_filled_ink_ratio(
    image: np.ndarray,
    start_a: np.ndarray,
    end_a: np.ndarray,
    start_b: np.ndarray,
    end_b: np.ndarray,
    threshold: int,
) -> float:
    """两条边之间整条条带的墨占比。满墨说明夹的是笔画内部而不是白缝。"""
    hits: list[bool] = []
    for parameter in np.linspace(0.2, 0.8, 7):
        point_a = start_a + parameter * (end_a - start_a)
        point_b = end_b + parameter * (start_b - end_b)
        delta = point_b - point_a
        if float(np.linalg.norm(delta)) < 1e-6:
            continue
        for fraction in np.linspace(0.1, 0.9, 9):
            sample = point_a + fraction * delta
            hits.append(_sample_gray(image, sample) < float(threshold))
    if not hits:
        return 0.0
    return float(np.mean(hits))


def _is_cross_stroke_pair(
    image: np.ndarray,
    start_a: np.ndarray,
    end_a: np.ndarray,
    start_b: np.ndarray,
    end_b: np.ndarray,
    line_start: np.ndarray,
    line_end: np.ndarray,
    distance: float,
    config: DetectorConfig,
) -> bool:
    """间距明显高于中线处实测线宽、且条带被墨填满 → 跨笔画假配对。"""
    if distance <= 0.0 or float(np.linalg.norm(line_end - line_start)) < 1e-9:
        return False
    direction = unit_direction(line_start, line_end)
    midpoint = 0.5 * (line_start + line_end)
    half_limit = max(distance * 2.0, 8.0)
    measured_width = _normal_ink_width_px(
        image, midpoint, direction, config.ink_threshold, half_limit
    )
    estimated = max(config.estimated_stroke_width, 1.0)
    local_width = min(max(measured_width, 1.0), estimated * 1.5)
    if distance <= CROSS_STROKE_WIDTH_RATIO * local_width:
        return False
    filled = _slab_filled_ink_ratio(
        image, start_a, end_a, start_b, end_b, config.ink_threshold
    )
    return filled >= SLAB_FILLED_INK_MIN


def pair_edges_into_centerlines(
    segments: np.ndarray,
    config: DetectorConfig,
    original_indices: np.ndarray | None = None,
    image: np.ndarray | None = None,
) -> tuple[list[Centerline], list[EdgeFragment], int, list[Centerline]]:
    """反向平行边缘配对。返回主中心线、未用碎片、歧义边数、互斥中心线。

    几何四条件保留。部分重叠切段回池；拟中心线须压在墨上；多解不独占。
    配对三态：可信同笔画进 primary；竞争解释进 conflict（边视为已代表）；
    跨笔画假配对两者都不进，边继续留给单边中心线。
    """
    if len(segments) == 0:
        return [], [], 0, []
    starts = [segments[i, 0:2].astype(np.float64) for i in range(len(segments))]
    ends = [segments[i, 2:4].astype(np.float64) for i in range(len(segments))]
    owners = (
        list(range(len(segments)))
        if original_indices is None
        else [int(index) for index in original_indices]
    )
    starts, ends, owners = _split_partial_overlaps(starts, ends, owners, config)
    count = len(starts)
    proposals: list[tuple[float, int, int]] = []
    for first in range(count):
        for second in range(first + 1, count):
            distance = _pair_distance(
                starts[first], ends[first], starts[second], ends[second], config
            )
            if distance is None:
                continue
            line_start, line_end = _proposed_centerline(
                starts[first], ends[first], starts[second], ends[second]
            )
            if image is not None:
                ink_ratio = gap_ink_ratio(
                    image, line_start, line_end, config.ink_threshold
                )
                if ink_ratio < config.merge_gap_ink_ratio_min:
                    continue
            proposals.append((distance, first, second))
    feasible_counts = np.zeros(count, dtype=int)
    for _, first, second in proposals:
        feasible_counts[first] += 1
        feasible_counts[second] += 1
    ambiguous_edge_count = int(np.sum(feasible_counts > 1))
    proposals.sort()
    used = [False] * count
    centerlines: list[Centerline] = []
    conflict_centerlines: list[Centerline] = []
    cross_rejected_pairs: set[tuple[int, int]] = set()
    stroke = max(config.estimated_stroke_width, 1.0)
    for distance, first, second in proposals:
        if used[first] or used[second]:
            continue
        line_start, line_end = _proposed_centerline(
            starts[first], ends[first], starts[second], ends[second]
        )
        candidate = Centerline(
            start=line_start,
            end=line_end,
            width_estimate=distance,
            member_edge_indices=(int(owners[first]), int(owners[second])),
        )
        rival_gap = math.inf
        for other_distance, other_first, other_second in proposals:
            if (other_first, other_second) == (first, second):
                continue
            if other_first not in (first, second) and other_second not in (first, second):
                continue
            rival_gap = min(rival_gap, abs(other_distance - distance))
        exclusive = rival_gap >= stroke
        bisector = _is_bisector_pairing(
            starts[first],
            ends[first],
            starts[second],
            ends[second],
            line_start,
            line_end,
        )
        gutter = False
        cross_stroke = False
        if image is not None:
            gutter = _slab_has_white_gutter(
                image,
                starts[first],
                ends[first],
                starts[second],
                ends[second],
                config.ink_threshold,
            )
            cross_stroke = _is_cross_stroke_pair(
                image,
                starts[first],
                ends[first],
                starts[second],
                ends[second],
                line_start,
                line_end,
                distance,
                config,
            )
        if exclusive and not bisector and not gutter and not cross_stroke:
            used[first] = used[second] = True
            centerlines.append(candidate)
        elif cross_stroke:
            cross_rejected_pairs.add((first, second))
        else:
            conflict_centerlines.append(candidate)
    represented = [False] * count
    for _, first, second in proposals:
        if used[first] or used[second]:
            continue
        if (first, second) in cross_rejected_pairs:
            continue
        represented[first] = represented[second] = True
    leftovers: list[EdgeFragment] = []
    for index in range(count):
        if used[index] or represented[index]:
            continue
        leftovers.append(
            EdgeFragment(
                start=starts[index],
                end=ends[index],
                owner=int(owners[index]),
            )
        )
    return centerlines, leftovers, ambiguous_edge_count, conflict_centerlines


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


def _sample_gray(image: np.ndarray, point: np.ndarray) -> float:
    """双线性灰度。越界视为纸面。"""
    x = float(point[0])
    y = float(point[1])
    height, width = image.shape[0], image.shape[1]
    if x < 0.0 or y < 0.0 or x > width - 1.0 or y > height - 1.0:
        return 255.0
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = min(x0 + 1, width - 1)
    y1 = min(y0 + 1, height - 1)
    x0 = min(max(x0, 0), width - 1)
    y0 = min(max(y0, 0), height - 1)
    tx = x - math.floor(x)
    ty = y - math.floor(y)
    top = (1.0 - tx) * float(image[y0, x0]) + tx * float(image[y0, x1])
    bottom = (1.0 - tx) * float(image[y1, x0]) + tx * float(image[y1, x1])
    return (1.0 - ty) * top + ty * bottom


def _is_ink(image: np.ndarray, point: np.ndarray, threshold: int) -> bool:
    column = int(round(float(point[0])))
    row = int(round(float(point[1])))
    if row < 0 or column < 0 or row >= image.shape[0] or column >= image.shape[1]:
        return False
    return bool(image[row, column] < threshold)


def _is_hard_ink_gray(image: np.ndarray, point: np.ndarray, threshold: int) -> bool:
    return _sample_gray(image, point) < float(threshold)


def _normal_ink_width_px(
    image: np.ndarray,
    point: np.ndarray,
    direction: np.ndarray,
    threshold: int,
    half_limit: float,
) -> float:
    normal = left_normal(direction)
    width = 0.0
    for sign in (1.0, -1.0):
        distance = 0.0
        while distance <= half_limit:
            sample = point + sign * normal * distance
            if not _is_ink(image, sample, threshold):
                break
            distance += 1.0
        width += distance
    return width


def _inward_stroke_width_px(
    image: np.ndarray,
    point: np.ndarray,
    direction: np.ndarray,
    threshold: int,
    half_limit: float,
) -> tuple[float, float]:
    """从边缘点沿法向量到墨尽。返回 (宽度, 指向墨侧的符号)。"""
    normal = left_normal(direction)
    best_width = 0.0
    best_sign = 1.0
    for sign in (1.0, -1.0):
        distance = 0.0
        while distance <= half_limit:
            sample = point + sign * normal * (distance + 0.5)
            if not _is_ink(image, sample, threshold):
                break
            distance += 1.0
        if distance > best_width:
            best_width = distance
            best_sign = sign
    return best_width, best_sign


def _soft_endpoint(
    image: np.ndarray,
    last_ink: np.ndarray,
    outward: np.ndarray,
    width_estimate: float,
    config: DetectorConfig,
) -> np.ndarray:
    """从最后硬墨点沿 outward 最多 1px，插值到软灰度阈值。不走进法向变宽的相交墨。"""
    nxt = last_ink + outward
    if not (
        0.0 <= nxt[0] < float(image.shape[1]) and 0.0 <= nxt[1] < float(image.shape[0])
    ):
        return last_ink
    half_limit = max(width_estimate * 2.0, 6.0)
    widen = max(width_estimate * 1.8, width_estimate + 2.0)
    if _is_hard_ink_gray(image, nxt, config.ink_threshold):
        ink_width = _normal_ink_width_px(
            image, nxt, outward, config.ink_threshold, half_limit
        )
        if ink_width > widen:
            return last_ink
    gray_here = _sample_gray(image, last_ink)
    gray_next = _sample_gray(image, nxt)
    if gray_next >= ENDPOINT_PAPER_GRAY:
        return last_ink
    if gray_next < float(config.ink_threshold):
        return last_ink
    if gray_here >= ENDPOINT_SOFT_INK_THRESHOLD:
        return last_ink
    if gray_next < ENDPOINT_SOFT_INK_THRESHOLD:
        return nxt
    span = gray_next - gray_here
    if abs(span) < 1e-6:
        return last_ink
    parameter = (ENDPOINT_SOFT_INK_THRESHOLD - gray_here) / span
    parameter = min(max(parameter, 0.0), 1.0)
    return last_ink + outward * parameter


def _extend_endpoint(
    image: np.ndarray,
    point: np.ndarray,
    outward: np.ndarray,
    width_estimate: float,
    config: DetectorConfig,
) -> np.ndarray:
    """沿 outward 走到墨尽或法向带宽突然变宽。连续 2px 空白则停。"""
    max_steps = max(
        1,
        int(round(max(config.endpoint_refine_max_px, ENDPOINT_REFINE_MIN_MAX_PX))),
    )
    half_limit = max(width_estimate * 2.0, 6.0)
    widen = max(width_estimate * 1.8, width_estimate + 2.0)
    blank_run = 0
    current = point.astype(np.float64).copy()
    last_ink = current.copy()
    for _ in range(max_steps):
        nxt = current + outward
        if not (
            0.0 <= nxt[0] < float(image.shape[1]) and 0.0 <= nxt[1] < float(image.shape[0])
        ):
            break
        if _is_ink(image, nxt, config.ink_threshold):
            ink_width = _normal_ink_width_px(
                image, nxt, outward, config.ink_threshold, half_limit
            )
            if ink_width > widen:
                break
            blank_run = 0
            last_ink = nxt
            current = nxt
            continue
        blank_run += 1
        if blank_run >= 2:
            break
        current = nxt
    return _soft_endpoint(image, last_ink, outward, width_estimate, config)


def refine_centerline_by_ink(
    image: np.ndarray, line: Centerline, config: DetectorConfig
) -> Centerline:
    """沿轴跟着墨走，不法向重拟合。每条中心线同样执行。"""
    if line.length < 1e-9:
        return line
    direction = line.direction
    width = max(line.width_estimate, 1.0)
    inward = min(3.0, line.length / 2.0)
    half_limit = max(width * 2.0, 6.0)
    baseline = max(
        _normal_ink_width_px(
            image,
            line.start + direction * inward,
            direction,
            config.ink_threshold,
            half_limit,
        ),
        _normal_ink_width_px(
            image,
            line.end - direction * inward,
            direction,
            config.ink_threshold,
            half_limit,
        ),
        width,
    )
    new_start = _extend_endpoint(image, line.start, -direction, baseline, config)
    new_end = _extend_endpoint(image, line.end, direction, baseline, config)
    return Centerline(
        start=new_start,
        end=new_end,
        width_estimate=line.width_estimate,
        member_edge_indices=line.member_edge_indices,
        source=line.source,
        gap_flags=line.gap_flags,
    )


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
                if cosine < OCCLUSION_COLLINEAR_COSINE_MIN:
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
                merged_across_ink = False
                if not overlapping and gap > 1.0:
                    ink_ratio = gap_ink_ratio(
                        image, inner_low, inner_high, config.ink_threshold
                    )
                    if ink_ratio < config.merge_gap_ink_ratio_min:
                        blank_gaps_rejected += 1
                        continue
                    merged_across_ink = True
                elif cosine < config.collinear_cosine_min:
                    continue
                flags = tuple(
                    dict.fromkeys(
                        first.gap_flags
                        + second.gap_flags
                        + (("occlusion_merged",) if merged_across_ink else ())
                    )
                )
                merged = _fitted_merged_centerline(first, second, flags)
                if _merge_worsens_coverage(image, first, second, merged, config):
                    continue
                if merged_across_ink:
                    occlusion_merges += 1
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


def _fitted_merged_centerline(
    first: Centerline,
    second: Centerline,
    flags: tuple[str, ...],
) -> Centerline:
    """用成员端点的主轴拟合合并线，避免取极端端点造成倾斜。"""
    points = np.stack(
        [first.start, first.end, second.start, second.end], axis=0
    ).astype(np.float64)
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=True)
    direction = vh[0]
    if float(np.linalg.norm(direction)) < 1e-9:
        direction = first.direction
    direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
    projections = centered @ direction
    return Centerline(
        start=centroid + direction * float(np.min(projections)),
        end=centroid + direction * float(np.max(projections)),
        width_estimate=(first.width_estimate + second.width_estimate) / 2.0,
        member_edge_indices=first.member_edge_indices + second.member_edge_indices,
        source="merged",
        gap_flags=flags,
    )


def _member_alignment_error_px(member: Centerline, merged: Centerline) -> float:
    if member.length < 1e-9 or merged.length < 1e-9:
        return 0.0
    count = max(3, int(member.length))
    parameters = np.linspace(0.0, 1.0, count)
    samples = member.start + parameters[:, None] * (member.end - member.start)
    return float(np.mean(point_to_segment_distances(samples, merged.start, merged.end)))


def _merge_worsens_coverage(
    image: np.ndarray,
    first: Centerline,
    second: Centerline,
    merged: Centerline,
    config: DetectorConfig,
) -> bool:
    """合并线相对成员对不齐或墨迹覆盖下降时，保留较优成员。"""
    alignment = max(
        _member_alignment_error_px(first, merged),
        _member_alignment_error_px(second, merged),
    )
    if alignment > config.collinear_normal_tolerance_px:
        return True
    merged_ink = gap_ink_ratio(image, merged.start, merged.end, config.ink_threshold)
    member_ink = min(
        gap_ink_ratio(image, first.start, first.end, config.ink_threshold),
        gap_ink_ratio(image, second.start, second.end, config.ink_threshold),
    )
    return merged_ink + MERGE_COVERAGE_DROP_MAX < member_ink


def _directions_aligned(
    first: np.ndarray, second: np.ndarray, config: DetectorConfig
) -> bool:
    cosine = float(first @ second)
    return abs(cosine) >= abs(config.anti_parallel_cosine_max)


def _fragment_relation(
    fragment: EdgeFragment, line: Centerline, config: DetectorConfig
) -> tuple[str | None, float]:
    """碎片相对中心线：covered / extend / 无关。法向用无限直线，不用 τ=2。"""
    if line.length < 1e-9:
        return None, math.inf
    frag_dir = unit_direction(fragment.start, fragment.end)
    if not _directions_aligned(frag_dir, line.direction, config):
        return None, math.inf
    direction = canonical_direction(line.direction)
    normal = left_normal(direction)
    offset = max(
        abs(float((fragment.start - line.start) @ normal)),
        abs(float((fragment.end - line.start) @ normal)),
    )
    if offset > config.edge_pair_distance_max_px:
        return None, offset
    line_lo, line_hi = _project_interval(line.start, line.end, line.start, direction)
    frag_lo, frag_hi = _project_interval(
        fragment.start, fragment.end, line.start, direction
    )
    overlap = min(line_hi, frag_hi) - max(line_lo, frag_lo)
    frag_len = max(frag_hi - frag_lo, 1e-9)
    beyond = max(0.0, line_lo - frag_lo) + max(0.0, frag_hi - line_hi)
    if frag_hi < line_lo:
        gap = line_lo - frag_hi
    elif frag_lo > line_hi:
        gap = frag_lo - line_hi
    else:
        gap = 0.0
    touching = gap <= 1.0
    if overlap > 0.0 or touching:
        if beyond >= config.min_edge_leftover_px or (
            touching and frag_len >= config.min_edge_leftover_px
        ):
            return "extend", offset
        return "covered", offset
    return None, offset


def _extend_centerline_axially(line: Centerline, fragment: EdgeFragment) -> Centerline:
    direction = canonical_direction(line.direction)
    origin = line.start
    values = [
        float((line.start - origin) @ direction),
        float((line.end - origin) @ direction),
        float((fragment.start - origin) @ direction),
        float((fragment.end - origin) @ direction),
    ]
    return Centerline(
        start=origin + direction * min(values),
        end=origin + direction * max(values),
        width_estimate=line.width_estimate,
        member_edge_indices=line.member_edge_indices + (fragment.owner,),
        source=line.source,
        gap_flags=line.gap_flags,
    )


def _midline_from_fragment(
    fragment: EdgeFragment, image: np.ndarray, config: DetectorConfig
) -> Centerline | None:
    length = _edge_length(fragment.start, fragment.end)
    if length < config.min_edge_leftover_px:
        return None
    direction = unit_direction(fragment.start, fragment.end)
    normal = left_normal(direction)
    midpoint = 0.5 * (fragment.start + fragment.end)
    half_limit = max(config.estimated_stroke_width * 2.0, 8.0)
    local_width, ink_sign = _inward_stroke_width_px(
        image, midpoint, direction, config.ink_threshold, half_limit
    )
    typical = max(config.estimated_stroke_width, 1.0)
    if local_width >= 1.0:
        local_width = min(local_width, max(typical, 3.0) * 1.25)
    else:
        local_width = typical
    half = 0.5 * local_width if local_width >= 1.0 else 0.5 * max(config.estimated_stroke_width, 1.0)
    signs = (ink_sign,) if local_width >= 1.0 else (1.0, -1.0)
    best_start: np.ndarray | None = None
    best_end: np.ndarray | None = None
    best_ink = -1.0
    for sign in signs:
        offset = sign * normal * half
        start = fragment.start + offset
        end = fragment.end + offset
        ink_ratio = gap_ink_ratio(image, start, end, config.ink_threshold)
        if ink_ratio > best_ink:
            best_ink = ink_ratio
            best_start, best_end = start, end
    if (
        best_start is None
        or best_end is None
        or best_ink < config.merge_gap_ink_ratio_min
    ):
        return None
    return Centerline(
        start=best_start,
        end=best_end,
        width_estimate=max(local_width, 1.0),
        member_edge_indices=(fragment.owner,),
        source="unpaired_midline",
    )


def _fragment_on_circle(
    fragment: EdgeFragment, circles: list[CircleHypothesis], config: DetectorConfig
) -> bool:
    if not circles:
        return False
    midpoint = (fragment.start + fragment.end) / 2.0
    for circle in circles:
        residual = abs(float(np.linalg.norm(midpoint - circle.center) - circle.radius))
        if residual < config.ransac_inlier_tolerance_px:
            return True
    return False


def _hypothesis_already_represented(
    line: Centerline,
    others: list[Centerline],
    circles: list[CircleHypothesis],
    config: DetectorConfig,
) -> bool:
    """拟中心线的墨是否已被可 ref 假设盖住。比的是中线到已有假设，不是裸边。"""
    if line.length < 1e-9:
        return True
    sample_count = max(3, int(line.length))
    parameters = np.linspace(0.0, 1.0, sample_count)
    samples = line.start + parameters[:, None] * (line.end - line.start)
    tolerance = max(config.estimated_stroke_width, config.ransac_inlier_tolerance_px)
    best = np.full(sample_count, np.inf)
    for other in others:
        if other.length < 1e-9:
            continue
        delta = other.end - other.start
        length = float(np.linalg.norm(delta))
        direction = delta / length
        axial = (samples - other.start) @ direction
        normal = samples - other.start - axial[:, None] * direction
        dist = np.linalg.norm(normal, axis=1)
        dist = np.where((axial >= -1.0) & (axial <= length + 1.0), dist, np.inf)
        best = np.minimum(best, dist)
    for circle in circles:
        radial = np.abs(np.linalg.norm(samples - circle.center, axis=1) - circle.radius)
        best = np.minimum(best, radial)
    return float(np.mean(best <= tolerance)) >= 0.5


def promote_unpaired_fragments(
    fragments: list[EdgeFragment],
    centerlines: list[Centerline],
    conflict_centerlines: list[Centerline],
    image: np.ndarray,
    config: DetectorConfig,
    circles: list[CircleHypothesis] | None = None,
) -> tuple[list[Centerline], list[EdgeFragment], int, int]:
    """未用碎片：已被代表则丢，轴向更长则并进，否则收成中线代理。"""
    primaries = list(centerlines)
    remaining: list[EdgeFragment] = []
    midlines: list[Centerline] = []
    known_circles = circles or []
    for fragment in fragments:
        if _fragment_on_circle(fragment, known_circles, config):
            continue
        best_kind: str | None = None
        best_offset = math.inf
        best_index: int | None = None
        best_is_primary = False
        for index, line in enumerate(primaries):
            kind, offset = _fragment_relation(fragment, line, config)
            if kind is None or offset >= best_offset:
                continue
            best_kind, best_offset, best_index, best_is_primary = (
                kind,
                offset,
                index,
                True,
            )
        for line in conflict_centerlines:
            kind, offset = _fragment_relation(fragment, line, config)
            if kind is None or offset >= best_offset:
                continue
            best_kind, best_offset, best_index, best_is_primary = (
                kind,
                offset,
                None,
                False,
            )
        if best_kind == "covered":
            continue
        if best_kind == "extend" and best_is_primary:
            assert best_index is not None
            primaries[best_index] = _extend_centerline_axially(
                primaries[best_index], fragment
            )
            continue
        if best_kind == "extend" and not best_is_primary:
            continue
        midline = _midline_from_fragment(fragment, image, config)
        if midline is None:
            remaining.append(fragment)
            continue
        represented_by = primaries + midlines + conflict_centerlines
        if _hypothesis_already_represented(
            midline, represented_by, known_circles, config
        ):
            continue
        midlines.append(midline)
    combined = primaries + midlines
    if midlines:
        combined, occlusion_merges, blank_rejected = merge_collinear(
            combined, image, config
        )
    else:
        occlusion_merges, blank_rejected = 0, 0
    combined = [refine_centerline_by_ink(image, line, config) for line in combined]
    return combined, remaining, occlusion_merges, blank_rejected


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
    offsets = np.linspace(-band, band, max(3, int(2.0 * band) + 1))
    best = 0.0
    for offset in offsets:
        rr = radius + float(offset)
        if rr <= 1.0:
            continue
        cols = np.clip(np.round(center[0] + rr * cosine).astype(int), 0, image.shape[1] - 1)
        rows = np.clip(np.round(center[1] + rr * sine).astype(int), 0, image.shape[0] - 1)
        ratio = float(np.mean(image[rows, cols] < config.ink_threshold))
        best = max(best, ratio)
    return best


def _circle_ink_flags(
    image: np.ndarray,
    center: np.ndarray,
    radius: float,
    config: DetectorConfig,
    sweep_degrees: float = 360.0,
    start_angle_degrees: float = 0.0,
) -> np.ndarray:
    if radius < 2.0:
        return np.zeros(0, dtype=bool)
    n_samples = max(48, int(abs(math.radians(sweep_degrees)) * radius))
    angles = np.radians(
        start_angle_degrees + np.linspace(0.0, sweep_degrees, n_samples, endpoint=False)
    )
    cosine, sine = np.cos(angles), np.sin(angles)
    band = max(config.estimated_stroke_width, 1.0)
    offsets = np.linspace(-band, band, max(3, int(2.0 * band) + 1))
    best_flags = np.zeros(n_samples, dtype=bool)
    best_count = -1
    for offset in offsets:
        rr = radius + float(offset)
        if rr <= 1.0:
            continue
        cols = np.clip(np.round(center[0] + rr * cosine).astype(int), 0, image.shape[1] - 1)
        rows = np.clip(np.round(center[1] + rr * sine).astype(int), 0, image.shape[0] - 1)
        flags = image[rows, cols] < config.ink_threshold
        count = int(np.sum(flags))
        if count > best_count:
            best_count = count
            best_flags = flags
    return best_flags


def circle_longest_ink_run_ratio(
    image: np.ndarray,
    center: np.ndarray,
    radius: float,
    config: DetectorConfig,
    sweep_degrees: float = 360.0,
    start_angle_degrees: float = 0.0,
) -> float:
    """圆周上最长连续墨迹段 / 采样数。真弧连续，伪圆零散。"""
    flags = _circle_ink_flags(
        image, center, radius, config, sweep_degrees, start_angle_degrees
    )
    if len(flags) == 0:
        return 0.0
    if bool(np.all(flags)):
        return 1.0
    if not bool(np.any(flags)):
        return 0.0
    wrapped = np.concatenate([flags, flags])
    longest = 0
    run = 0
    for ink in wrapped:
        if ink:
            run += 1
            longest = max(longest, run)
        else:
            run = 0
    return float(min(1.0, longest / len(flags)))


def circle_path_deviation(
    image: np.ndarray,
    center: np.ndarray,
    radius: float,
    config: DetectorConfig,
    sweep_degrees: float = 360.0,
    start_angle_degrees: float = 0.0,
) -> float:
    """沿扫角在带宽内找最黑像素，返回其径向偏离的 RMS。"""
    if radius < 2.0:
        return 0.0
    n_samples = max(24, int(abs(math.radians(sweep_degrees)) * radius))
    angles = np.radians(
        start_angle_degrees + np.linspace(0.0, sweep_degrees, n_samples, endpoint=False)
    )
    band = max(config.estimated_stroke_width, 1.0)
    offsets = np.linspace(-band, band, max(5, int(2.0 * band) + 1))
    deviations: list[float] = []
    for angle in angles:
        cosine, sine = math.cos(float(angle)), math.sin(float(angle))
        best_weight = -1.0
        best_offset = 0.0
        for offset in offsets:
            rr = radius + float(offset)
            if rr <= 1.0:
                continue
            sample = np.array(
                [center[0] + rr * cosine, center[1] + rr * sine], dtype=np.float64
            )
            weight = 255.0 - _sample_gray(image, sample)
            if weight > best_weight:
                best_weight = weight
                best_offset = abs(float(offset))
        if best_weight > 1.0:
            deviations.append(best_offset)
    if not deviations:
        return 0.0
    values = np.asarray(deviations, dtype=np.float64)
    return float(np.sqrt(np.mean(values * values)))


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


def _circle_refine_band_px(radius: float, config: DetectorConfig) -> float:
    configured = float(config.circle_refine_band_px)
    radial_cap = max(2.5, 0.1 * float(radius))
    return min(configured, radial_cap, 8.0)


def _fit_circle_weighted(
    points: np.ndarray,
    weights: np.ndarray,
    center: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, float, int, float]:
    """灰度加权 Gauss-Newton 圆拟合。返回 (圆心, 半径, 点数, RMS)。"""
    assert len(points) >= 3, f"拟合至少需要 3 点，收到 {len(points)}"
    weight_sum = float(np.sum(weights))
    if weight_sum <= 1e-9:
        return center, radius, len(points), float("inf")
    normalized = weights / weight_sum
    cx, cy, rr = float(center[0]), float(center[1]), float(radius)
    for _ in range(12):
        dx = points[:, 0] - cx
        dy = points[:, 1] - cy
        dist_i = np.hypot(dx, dy)
        dist_i = np.maximum(dist_i, 1e-6)
        residual = dist_i - rr
        jacobian = np.stack([-dx / dist_i, -dy / dist_i, -np.ones_like(dist_i)], axis=1)
        weighted_j = jacobian * np.sqrt(normalized)[:, None]
        weighted_r = residual * np.sqrt(normalized)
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
    rms = float(np.sqrt(np.average(final_residual**2, weights=normalized)))
    return refined_center, refined_radius, len(points), rms


def refine_circle_by_ink(
    image: np.ndarray,
    center: np.ndarray,
    radius: float,
    config: DetectorConfig,
) -> tuple[np.ndarray, float, int, float]:
    """墨迹灰度加权几何拟合。二值图上权重退化为 0/1。

    返回 (圆心, 半径, 支持像素数, RMS 径向残差)。
    """
    band = _circle_refine_band_px(radius, config)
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
    return _fit_circle_weighted(points, weights, center, radius)


def refine_circle_by_angular_peaks(
    image: np.ndarray,
    center: np.ndarray,
    radius: float,
    config: DetectorConfig,
) -> tuple[np.ndarray, float, int, float]:
    """每个角度只取最强径向墨峰，避免 annulus 把相交线和双边缘一起带入。"""
    if radius < 2.0:
        return center, radius, 0, float("inf")
    band = _circle_refine_band_px(radius, config)
    n_angles = max(72, int(2.0 * math.pi * radius))
    angles = np.linspace(0.0, 2.0 * math.pi, n_angles, endpoint=False)
    offsets = np.linspace(-band, band, max(5, int(2.0 * band) + 1))
    points: list[np.ndarray] = []
    weights: list[float] = []
    ink_floor = 255.0 - float(config.ink_threshold)
    for angle in angles:
        cosine, sine = math.cos(float(angle)), math.sin(float(angle))
        best_weight = -1.0
        best_point: np.ndarray | None = None
        for offset in offsets:
            rr = radius + float(offset)
            if rr <= 1.0:
                continue
            sample = np.array(
                [center[0] + rr * cosine, center[1] + rr * sine], dtype=np.float64
            )
            weight = 255.0 - _sample_gray(image, sample)
            if weight > best_weight:
                best_weight = weight
                best_point = sample
        if best_point is None or best_weight < ink_floor:
            continue
        points.append(best_point)
        weights.append(best_weight)
    if len(points) < 12:
        return center, radius, len(points), float("inf")
    point_array = np.stack(points, axis=0)
    weight_array = np.asarray(weights, dtype=np.float64)
    return _fit_circle_weighted(point_array, weight_array, center, radius)


def _circle_refit_is_better(
    image: np.ndarray,
    old_center: np.ndarray,
    old_radius: float,
    new_center: np.ndarray,
    new_radius: float,
    config: DetectorConfig,
) -> bool:
    """全周径向残差必须严格变好，占用率和最长游程不得变差。"""
    old_path = circle_path_deviation(image, old_center, old_radius, config, 360.0)
    new_path = circle_path_deviation(image, new_center, new_radius, config, 360.0)
    old_occ = circle_ink_occupancy(image, old_center, old_radius, config, 360.0)
    new_occ = circle_ink_occupancy(image, new_center, new_radius, config, 360.0)
    old_run = circle_longest_ink_run_ratio(image, old_center, old_radius, config, 360.0)
    new_run = circle_longest_ink_run_ratio(image, new_center, new_radius, config, 360.0)
    if new_occ + 0.02 < old_occ:
        return False
    if new_run + 0.02 < old_run:
        return False
    return new_path + 1e-6 < old_path


def merge_concentric_circles(
    circles: list[CircleHypothesis], config: DetectorConfig
) -> list[CircleHypothesis]:
    remaining = list(circles)
    merged: list[CircleHypothesis] = []
    while remaining:
        first = remaining.pop(0)
        partner_index = None
        duplicate = False
        for index, other in enumerate(remaining):
            if float(np.linalg.norm(other.center - first.center)) > config.concentric_center_tolerance_px:
                continue
            difference = abs(other.radius - first.radius)
            if difference < config.concentric_radius_difference_min_px:
                partner_index = index
                duplicate = True
                break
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
        if duplicate:
            better = first if first.support_px >= other.support_px else other
            merged.append(
                CircleHypothesis(
                    center=better.center,
                    radius=better.radius,
                    source=better.source,
                    member_edge_indices=tuple(
                        sorted(set(first.member_edge_indices + other.member_edge_indices))
                    ),
                    fit_residual=better.fit_residual,
                    support_px=first.support_px + other.support_px,
                    sweep_degrees=max(first.sweep_degrees, other.sweep_degrees),
                    start_angle_degrees=better.start_angle_degrees,
                    occupancy=max(first.occupancy, other.occupancy),
                    longest_ink_run_ratio=max(
                        first.longest_ink_run_ratio, other.longest_ink_run_ratio
                    ),
                    path_deviation=min(first.path_deviation, other.path_deviation),
                )
            )
            continue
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
                occupancy=max(first.occupancy, other.occupancy),
                longest_ink_run_ratio=max(
                    first.longest_ink_run_ratio, other.longest_ink_run_ratio
                ),
                path_deviation=max(first.path_deviation, other.path_deviation),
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
    if len(short_indices) == 0:
        return [], set(), 0
    points, local_owners = segment_endpoints(segments[short_indices])
    if len(points) < 3:
        return [], set(), 0
    owners = short_indices[local_owners]
    available = np.ones(len(points), dtype=bool)
    circles: list[CircleHypothesis] = []
    consumed: set[int] = set()
    unguarded = 0
    for _ in range(config.max_circles):
        candidate_points = points[available]
        effective_min = min(
            config.ransac_min_inliers,
            max(RANSAC_MIN_INLIERS_FLOOR, len(candidate_points) - 2),
        )
        if len(candidate_points) < effective_min:
            break
        result = ransac_circle(
            candidate_points, config, image=image, min_inliers=effective_min
        )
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


def _line_on_short_arc(
    line: Centerline, short_arcs: list[CircleHypothesis], config: DetectorConfig
) -> bool:
    if not short_arcs or line.length < 1e-9:
        return False
    midpoint = (line.start + line.end) / 2.0
    tolerance = max(config.estimated_stroke_width, config.ransac_inlier_tolerance_px)
    for arc in short_arcs:
        if set(line.member_edge_indices) & set(arc.member_edge_indices):
            return True
        residual = abs(float(np.linalg.norm(midpoint - arc.center) - arc.radius))
        if residual < tolerance:
            return True
    return False


def _demote_short_arc_polylines(
    centerlines: list[Centerline],
    conflict_centerlines: list[Centerline],
    short_arcs: list[CircleHypothesis],
    config: DetectorConfig,
) -> tuple[list[Centerline], list[Centerline]]:
    if not short_arcs:
        return centerlines, conflict_centerlines
    kept: list[Centerline] = []
    demoted = list(conflict_centerlines)
    for line in centerlines:
        if _line_on_short_arc(line, short_arcs, config):
            demoted.append(line)
        else:
            kept.append(line)
    return kept, demoted


def run_pipeline(
    image: np.ndarray,
    config: DetectorConfig | None = None,
    junction_hint_fn: Callable[[np.ndarray, PipelineResult], PipelineResult] | None = None,
) -> PipelineResult:
    """完整四级管线。圆弧一路排在直线配对之前。

    `junction_hint_fn` 默认关闭：不传入时结果与原规则管线一致。
    """
    assert image.ndim == 2, f"需要灰度图，收到 {image.shape}"
    if config is None:
        config = build_config(image)
    edges = detect_lsd(image)
    ransac_circles, _ransac_owned, unguarded = extract_circles_ransac(edges, image, config)
    ed_circles = extract_circles_edcircles(image, config)
    combined = _dedupe_circles(ransac_circles + ed_circles, config)
    refined: list[CircleHypothesis] = []
    rejected_circles: list[CircleHypothesis] = []
    for hypothesis in combined:
        center, radius, support, rms = refine_circle_by_ink(
            image, hypothesis.center, hypothesis.radius, config
        )
        if support < 12 or rms == float("inf"):
            center, radius, rms = hypothesis.center, hypothesis.radius, hypothesis.fit_residual
        if hypothesis.sweep_degrees >= FULL_CIRCLE_REFIT_SWEEP_DEGREES:
            peak_center, peak_radius, peak_support, peak_rms = refine_circle_by_angular_peaks(
                image, center, radius, config
            )
            if (
                peak_support >= 12
                and peak_rms != float("inf")
                and _circle_refit_is_better(
                    image, center, radius, peak_center, peak_radius, config
                )
            ):
                center, radius, support, rms = (
                    peak_center,
                    peak_radius,
                    peak_support,
                    peak_rms,
                )
        if hypothesis.sweep_degrees < MIN_PRIMARY_ARC_SWEEP_DEGREES:
            sweep = max(hypothesis.sweep_degrees, 1.0)
        else:
            sweep = max(hypothesis.sweep_degrees, 90.0)
        occupancy = circle_ink_occupancy(image, center, radius, config, sweep)
        run_ratio = circle_longest_ink_run_ratio(image, center, radius, config, sweep)
        path_deviation = circle_path_deviation(
            image, center, radius, config, sweep, hypothesis.start_angle_degrees
        )
        reject_reason = None
        if hypothesis.sweep_degrees < MIN_PRIMARY_ARC_SWEEP_DEGREES:
            reject_reason = "short_sweep"
        elif occupancy < config.min_circle_ink_occupancy:
            reject_reason = "occupancy"
        elif run_ratio < config.min_circle_ink_run_ratio:
            reject_reason = "continuity"
        record = CircleHypothesis(
            center=center,
            radius=radius,
            source=f"{hypothesis.source}+ink",
            member_edge_indices=hypothesis.member_edge_indices,
            fit_residual=rms,
            support_px=max(hypothesis.support_px, support),
            sweep_degrees=hypothesis.sweep_degrees,
            start_angle_degrees=hypothesis.start_angle_degrees,
            reject_reason=reject_reason,
            occupancy=occupancy,
            longest_ink_run_ratio=run_ratio,
            path_deviation=path_deviation,
        )
        if reject_reason is None:
            refined.append(record)
        else:
            rejected_circles.append(record)
    circles = merge_concentric_circles(refined, config)
    owned = assign_edges_to_circles(edges, circles, config)
    line_mask = np.ones(len(edges), dtype=bool)
    if owned:
        line_mask[list(owned)] = False
    line_segments = edges[line_mask]
    original_indices = np.flatnonzero(line_mask)
    centerlines, leftovers, ambiguous, conflict_centerlines = pair_edges_into_centerlines(
        line_segments, config, original_indices=original_indices, image=image
    )
    merged, occlusion_merges, blank_rejected = merge_collinear(centerlines, image, config)
    merged = [refine_centerline_by_ink(image, line, config) for line in merged]
    if leftovers:
        merged, leftovers, extra_occ, extra_blank = promote_unpaired_fragments(
            leftovers, merged, conflict_centerlines, image, config, circles=circles
        )
        occlusion_merges += extra_occ
        blank_rejected += extra_blank
    short_arcs = [
        circle
        for circle in rejected_circles
        if circle.reject_reason == "short_sweep"
    ]
    merged, conflict_centerlines = _demote_short_arc_polylines(
        merged, conflict_centerlines, short_arcs, config
    )
    unpaired_indices = [int(fragment.owner) for fragment in leftovers]
    if leftovers:
        unpaired_edges = np.stack(
            [
                np.concatenate([fragment.start, fragment.end]).astype(np.float32)
                for fragment in leftovers
            ]
        )
    else:
        unpaired_edges = np.zeros((0, 4), dtype=np.float32)
    result = PipelineResult(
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
        conflict_centerlines=conflict_centerlines,
        rejected_circles=rejected_circles,
    )
    if junction_hint_fn is not None:
        result = junction_hint_fn(image, result)
    return result
