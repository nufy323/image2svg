"""直线-直线、直线-圆、直线-圆弧的交切点真值与解析求解。

复用 detector_probe 的 TruthSegment / TruthArc / CrossingKind。圆-圆与弧-弧
不在首版范围内：遇到这类配对直接跳过。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from experiments.detector_probe.geometry import (
    CROSSING_ENDPOINT_TOLERANCE_PX,
    EPSILON,
    CrossingKind,
    TruthArc,
    TruthCrossing,
    TruthPrimitive,
    TruthSegment,
    as_point_array,
    cross_2d,
    left_normal,
    point_to_segment_distances,
    segment_crossing,
    unit_direction,
)
from experiments.junction_unet.config import (
    ARC_ANGLE_TOLERANCE_DEGREES,
    FULL_CIRCLE_SWEEP_TOLERANCE_DEGREES,
    NEAR_MISS_GAP_MAX_PX,
    TANGENT_GAP_TOLERANCE_PX,
)


class PairKind(str, Enum):
    LINE_LINE = "line_line"
    LINE_CIRCLE = "line_circle"
    LINE_ARC = "line_arc"


@dataclass(frozen=True, kw_only=True)
class TruthJunction:
    """一个正样本交切点。"""

    point: tuple[float, float]
    kind: CrossingKind
    pair_kind: PairKind
    primitive_indices: tuple[int, int]
    angle_degrees: float
    endpoint_on: tuple[bool, bool]

    @property
    def point_array(self) -> np.ndarray:
        return as_point_array(self.point)


@dataclass(frozen=True, kw_only=True)
class TruthClearance:
    """近切或不在弧段上的负样本。没有正交点热图。"""

    pair_kind: PairKind
    primitive_indices: tuple[int, int]
    nearest_on_first: tuple[float, float]
    nearest_on_second: tuple[float, float]
    signed_gap: float
    reason: str

    @property
    def nearest_on_first_array(self) -> np.ndarray:
        return as_point_array(self.nearest_on_first)

    @property
    def nearest_on_second_array(self) -> np.ndarray:
        return as_point_array(self.nearest_on_second)


@dataclass(frozen=True)
class LineCircleHit:
    """直线与支撑圆的一次解析交点，再标出是否落在线段和弧段上。"""

    point: tuple[float, float]
    line_parameter: float
    on_segment: bool
    on_arc: bool
    at_line_endpoint: bool
    at_arc_endpoint: bool
    is_tangent: bool
    angle_degrees: float

    @property
    def point_array(self) -> np.ndarray:
        return as_point_array(self.point)


def is_full_circle(
    arc: TruthArc,
    tolerance_degrees: float = FULL_CIRCLE_SWEEP_TOLERANCE_DEGREES,
) -> bool:
    return abs(abs(arc.sweep_angle_degrees) - 360.0) <= tolerance_degrees


def pair_kind_for_arc(arc: TruthArc) -> PairKind:
    return PairKind.LINE_CIRCLE if is_full_circle(arc) else PairKind.LINE_ARC


def normalize_degrees(angle_degrees: float) -> float:
    return float(angle_degrees % 360.0)


def point_angle_degrees(center: np.ndarray, point: np.ndarray) -> float:
    delta = as_point_array(point) - as_point_array(center)
    return math.degrees(math.atan2(float(delta[1]), float(delta[0])))


def is_angle_on_arc(
    angle_degrees: float,
    start_angle_degrees: float,
    sweep_angle_degrees: float,
    tolerance_degrees: float = ARC_ANGLE_TOLERANCE_DEGREES,
) -> bool:
    if abs(abs(sweep_angle_degrees) - 360.0) <= tolerance_degrees:
        return True
    start = normalize_degrees(start_angle_degrees)
    angle = normalize_degrees(angle_degrees)
    if sweep_angle_degrees >= 0.0:
        delta = (angle - start) % 360.0
        return delta <= sweep_angle_degrees + tolerance_degrees
    delta = (start - angle) % 360.0
    return delta <= abs(sweep_angle_degrees) + tolerance_degrees


def arc_endpoint_points(arc: TruthArc) -> tuple[np.ndarray, np.ndarray]:
    start_radians = math.radians(arc.start_angle_degrees)
    end_radians = math.radians(arc.start_angle_degrees + arc.sweep_angle_degrees)
    offsets = np.stack(
        [
            np.array([math.cos(start_radians), math.sin(start_radians)], dtype=np.float64),
            np.array([math.cos(end_radians), math.sin(end_radians)], dtype=np.float64),
        ]
    )
    return arc.center_array + arc.radius * offsets[0], arc.center_array + arc.radius * offsets[1]


def _point_tuple(point: np.ndarray) -> tuple[float, float]:
    array = as_point_array(point)
    return (float(array[0]), float(array[1]))


def _acute_angle_degrees(first_direction: np.ndarray, second_direction: np.ndarray) -> float:
    cosine = abs(float(first_direction @ second_direction))
    cosine = min(1.0, max(0.0, cosine))
    return math.degrees(math.acos(cosine))


def _line_circle_angle_degrees(segment: TruthSegment, center: np.ndarray, point: np.ndarray) -> float:
    radial = as_point_array(point) - as_point_array(center)
    radial_norm = float(np.linalg.norm(radial))
    if radial_norm <= EPSILON:
        return 90.0
    tangent = left_normal(radial / radial_norm)
    return _acute_angle_degrees(segment.direction, tangent)


def _parameter_on_segment(segment: TruthSegment, point: np.ndarray) -> float:
    delta = segment.end_array - segment.start_array
    length_squared = float(delta @ delta)
    assert length_squared > EPSILON, "零长度线段不能求参数"
    return float((as_point_array(point) - segment.start_array) @ delta) / length_squared


def _at_line_endpoint(
    segment: TruthSegment,
    parameter: float,
    endpoint_tolerance: float,
) -> bool:
    along = parameter * segment.length
    return min(along, segment.length - along) <= endpoint_tolerance


def _at_arc_endpoint(
    arc: TruthArc,
    point: np.ndarray,
    endpoint_tolerance: float,
) -> bool:
    if is_full_circle(arc):
        return False
    start_point, end_point = arc_endpoint_points(arc)
    return min(
        float(np.linalg.norm(point - start_point)),
        float(np.linalg.norm(point - end_point)),
    ) <= endpoint_tolerance


def _closest_point_on_segment(segment: TruthSegment, point: np.ndarray) -> tuple[np.ndarray, float]:
    parameter = float(np.clip(_parameter_on_segment(segment, point), 0.0, 1.0))
    closest = segment.start_array + parameter * (segment.end_array - segment.start_array)
    return closest, parameter


def _closest_point_on_arc(arc: TruthArc, point: np.ndarray) -> np.ndarray:
    angle = point_angle_degrees(arc.center_array, point)
    if is_angle_on_arc(angle, arc.start_angle_degrees, arc.sweep_angle_degrees):
        radial = as_point_array(point) - arc.center_array
        radial_norm = float(np.linalg.norm(radial))
        if radial_norm <= EPSILON:
            start_point, _ = arc_endpoint_points(arc)
            return start_point
        return arc.center_array + arc.radius * radial / radial_norm
    start_point, end_point = arc_endpoint_points(arc)
    if float(np.linalg.norm(point - start_point)) <= float(np.linalg.norm(point - end_point)):
        return start_point
    return end_point


def infinite_line_center_distance(segment: TruthSegment, center: np.ndarray) -> float:
    delta = segment.end_array - segment.start_array
    length = float(np.linalg.norm(delta))
    assert length > EPSILON, "零长度线段没有到圆心的距离"
    return abs(cross_2d(delta, as_point_array(center) - segment.start_array)) / length


def signed_line_circle_gap(segment: TruthSegment, arc: TruthArc) -> float:
    """圆心到直线的距离减半径。正值表示分离，零附近表示相切，负值表示割线。"""
    return infinite_line_center_distance(segment, arc.center_array) - arc.radius


def line_circle_hits(
    segment: TruthSegment,
    arc: TruthArc,
    *,
    endpoint_tolerance: float = CROSSING_ENDPOINT_TOLERANCE_PX,
    tangent_gap_tolerance: float = TANGENT_GAP_TOLERANCE_PX,
) -> list[LineCircleHit]:
    """解析直线与支撑圆的 0/1/2 个交点。

    弧段范围只影响 `on_arc` / `at_arc_endpoint`，不改变支撑圆求解。
    """
    delta = segment.end_array - segment.start_array
    length = float(np.linalg.norm(delta))
    assert length > EPSILON, "零长度线段不能与圆求交"
    direction = delta / length
    center = arc.center_array
    start_to_center = center - segment.start_array
    axial = float(start_to_center @ direction)
    closest = segment.start_array + axial * direction
    dist = float(np.linalg.norm(center - closest))
    gap = dist - arc.radius
    is_tangent = abs(gap) <= tangent_gap_tolerance
    if gap > tangent_gap_tolerance:
        return []
    if is_tangent:
        parameters = [axial / length]
        points = [closest]
    else:
        half_chord = math.sqrt(max(0.0, arc.radius * arc.radius - dist * dist))
        points = [closest - half_chord * direction, closest + half_chord * direction]
        parameters = [(axial - half_chord) / length, (axial + half_chord) / length]
    hits: list[LineCircleHit] = []
    for point, parameter in zip(points, parameters):
        on_segment = -endpoint_tolerance / length <= parameter <= 1.0 + endpoint_tolerance / length
        clamped_on_segment = 0.0 <= parameter <= 1.0
        angle = point_angle_degrees(center, point)
        on_arc = is_angle_on_arc(angle, arc.start_angle_degrees, arc.sweep_angle_degrees)
        hits.append(
            LineCircleHit(
                point=_point_tuple(point),
                line_parameter=float(parameter),
                on_segment=bool(clamped_on_segment or on_segment),
                on_arc=bool(on_arc),
                at_line_endpoint=_at_line_endpoint(segment, parameter, endpoint_tolerance),
                at_arc_endpoint=_at_arc_endpoint(arc, as_point_array(point), endpoint_tolerance),
                is_tangent=bool(is_tangent),
                angle_degrees=_line_circle_angle_degrees(segment, center, as_point_array(point)),
            )
        )
    return hits


def intersect_line_line(
    first: TruthSegment,
    second: TruthSegment,
    first_index: int,
    second_index: int,
    endpoint_tolerance: float = CROSSING_ENDPOINT_TOLERANCE_PX,
) -> TruthJunction | None:
    crossing = segment_crossing(
        first, second, first_index, second_index, endpoint_tolerance
    )
    if crossing is None:
        return None
    return _junction_from_line_line_crossing(crossing, first, second, endpoint_tolerance)


def _junction_from_line_line_crossing(
    crossing: TruthCrossing,
    first: TruthSegment,
    second: TruthSegment,
    endpoint_tolerance: float,
) -> TruthJunction:
    point = crossing.point_array
    first_parameter = _parameter_on_segment(first, point)
    second_parameter = _parameter_on_segment(second, point)
    endpoint_on = (
        _at_line_endpoint(first, first_parameter, endpoint_tolerance),
        _at_line_endpoint(second, second_parameter, endpoint_tolerance),
    )
    return TruthJunction(
        point=crossing.point,
        kind=crossing.kind,
        pair_kind=PairKind.LINE_LINE,
        primitive_indices=crossing.primitive_indices,
        angle_degrees=crossing.angle_degrees,
        endpoint_on=endpoint_on,
    )


def _kind_from_endpoints(
    at_first_endpoint: bool,
    at_second_endpoint: bool,
    is_tangent: bool,
) -> CrossingKind:
    if is_tangent:
        return CrossingKind.TANGENT
    if at_first_endpoint and at_second_endpoint:
        return CrossingKind.L
    if at_first_endpoint or at_second_endpoint:
        return CrossingKind.T
    return CrossingKind.X


def _junction_from_hit(
    hit: LineCircleHit,
    pair_kind: PairKind,
    primitive_indices: tuple[int, int],
    line_is_first: bool,
) -> TruthJunction:
    if line_is_first:
        endpoint_on = (hit.at_line_endpoint, hit.at_arc_endpoint)
    else:
        endpoint_on = (hit.at_arc_endpoint, hit.at_line_endpoint)
    return TruthJunction(
        point=hit.point,
        kind=_kind_from_endpoints(hit.at_line_endpoint, hit.at_arc_endpoint, hit.is_tangent),
        pair_kind=pair_kind,
        primitive_indices=primitive_indices,
        angle_degrees=hit.angle_degrees,
        endpoint_on=endpoint_on,
    )


def closest_points_segments(
    first: TruthSegment,
    second: TruthSegment,
) -> tuple[np.ndarray, np.ndarray, float]:
    """两条线段的最近点对。平行时退化为端点到线段距离。"""
    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    for point in (first.start_array, first.end_array):
        closest, _ = _closest_point_on_segment(second, point)
        candidates.append((point, closest))
    for point in (second.start_array, second.end_array):
        closest, _ = _closest_point_on_segment(first, point)
        candidates.append((closest, point))
    intersection = segment_crossing(first, second, 0, 1)
    if intersection is not None:
        point = intersection.point_array
        return point, point, 0.0
    first_delta = first.end_array - first.start_array
    second_delta = second.end_array - second.start_array
    denominator = cross_2d(first_delta, second_delta)
    if abs(denominator) > EPSILON:
        first_parameter = cross_2d(second.start_array - first.start_array, second_delta) / denominator
        second_parameter = cross_2d(second.start_array - first.start_array, first_delta) / denominator
        if 0.0 <= first_parameter <= 1.0 and 0.0 <= second_parameter <= 1.0:
            point = first.start_array + first_parameter * first_delta
            return point, point, 0.0
        if 0.0 <= first_parameter <= 1.0:
            first_point = first.start_array + first_parameter * first_delta
            second_point, _ = _closest_point_on_segment(second, first_point)
            candidates.append((first_point, second_point))
        if 0.0 <= second_parameter <= 1.0:
            second_point = second.start_array + second_parameter * second_delta
            first_point, _ = _closest_point_on_segment(first, second_point)
            candidates.append((first_point, second_point))
    best_first, best_second = candidates[0]
    best_dist = float(np.linalg.norm(best_first - best_second))
    for left, right in candidates[1:]:
        dist = float(np.linalg.norm(left - right))
        if dist < best_dist:
            best_first, best_second, best_dist = left, right, dist
    return best_first, best_second, best_dist


def closest_points_segment_arc(
    segment: TruthSegment,
    arc: TruthArc,
) -> tuple[np.ndarray, np.ndarray, float]:
    hits = line_circle_hits(segment, arc)
    on_arc_hits = [hit for hit in hits if hit.on_segment and hit.on_arc]
    if on_arc_hits:
        point = on_arc_hits[0].point_array
        return point, point, 0.0
    closest_on_line, _ = _closest_point_on_segment(segment, arc.center_array)
    radial = closest_on_line - arc.center_array
    radial_norm = float(np.linalg.norm(radial))
    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    if radial_norm > EPSILON:
        on_circle = arc.center_array + arc.radius * radial / radial_norm
        on_arc = _closest_point_on_arc(arc, on_circle)
        on_segment, _ = _closest_point_on_segment(segment, on_arc)
        candidates.append((on_segment, on_arc))
        candidates.append((closest_on_line, _closest_point_on_arc(arc, closest_on_line)))
    for endpoint in (segment.start_array, segment.end_array):
        candidates.append((endpoint, _closest_point_on_arc(arc, endpoint)))
    if not is_full_circle(arc):
        for arc_end in arc_endpoint_points(arc):
            on_segment, _ = _closest_point_on_segment(segment, arc_end)
            candidates.append((on_segment, arc_end))
    assert candidates, "线段与圆弧必须能给出最近点对"
    best_seg, best_arc = candidates[0]
    best_dist = float(np.linalg.norm(best_seg - best_arc))
    for left, right in candidates[1:]:
        dist = float(np.linalg.norm(left - right))
        if dist < best_dist:
            best_seg, best_arc, best_dist = left, right, dist
    return best_seg, best_arc, best_dist


def _maybe_line_line_clearance(
    first: TruthSegment,
    second: TruthSegment,
    indices: tuple[int, int],
    near_miss_gap_max: float,
) -> TruthClearance | None:
    left, right, dist = closest_points_segments(first, second)
    if dist <= EPSILON or dist > near_miss_gap_max:
        return None
    return TruthClearance(
        pair_kind=PairKind.LINE_LINE,
        primitive_indices=indices,
        nearest_on_first=_point_tuple(left),
        nearest_on_second=_point_tuple(right),
        signed_gap=float(dist),
        reason="near_miss",
    )


def _line_arc_relations(
    segment: TruthSegment,
    arc: TruthArc,
    segment_index: int,
    arc_index: int,
    *,
    endpoint_tolerance: float,
    tangent_gap_tolerance: float,
    near_miss_gap_max: float,
) -> tuple[list[TruthJunction], list[TruthClearance]]:
    pair_kind = pair_kind_for_arc(arc)
    indices = (segment_index, arc_index) if segment_index < arc_index else (arc_index, segment_index)
    line_is_first = indices[0] == segment_index
    hits = line_circle_hits(
        segment,
        arc,
        endpoint_tolerance=endpoint_tolerance,
        tangent_gap_tolerance=tangent_gap_tolerance,
    )
    junctions: list[TruthJunction] = []
    clearances: list[TruthClearance] = []
    for hit in hits:
        if hit.on_segment and hit.on_arc:
            junctions.append(_junction_from_hit(hit, pair_kind, indices, line_is_first))
        elif hit.on_segment and not hit.on_arc:
            nearest_arc = _closest_point_on_arc(arc, hit.point_array)
            gap = float(np.linalg.norm(hit.point_array - nearest_arc))
            clearances.append(
                TruthClearance(
                    pair_kind=pair_kind,
                    primitive_indices=indices,
                    nearest_on_first=_point_tuple(hit.point_array if line_is_first else nearest_arc),
                    nearest_on_second=_point_tuple(nearest_arc if line_is_first else hit.point_array),
                    signed_gap=gap,
                    reason="arc_extension_miss",
                )
            )
    if junctions:
        return junctions, clearances
    signed_gap = signed_line_circle_gap(segment, arc)
    closest_seg, closest_arc, euclid = closest_points_segment_arc(segment, arc)
    if EPSILON < euclid <= near_miss_gap_max:
        reason = "near_tangent" if abs(signed_gap) <= near_miss_gap_max else "near_miss"
        clearances.append(
            TruthClearance(
                pair_kind=pair_kind,
                primitive_indices=indices,
                nearest_on_first=_point_tuple(closest_seg if line_is_first else closest_arc),
                nearest_on_second=_point_tuple(closest_arc if line_is_first else closest_seg),
                signed_gap=float(signed_gap if reason == "near_tangent" else euclid),
                reason=reason,
            )
        )
    return junctions, clearances


def collect_truth_relations(
    primitives: list[TruthPrimitive],
    *,
    endpoint_tolerance: float = CROSSING_ENDPOINT_TOLERANCE_PX,
    tangent_gap_tolerance: float = TANGENT_GAP_TOLERANCE_PX,
    near_miss_gap_max: float = NEAR_MISS_GAP_MAX_PX,
) -> tuple[list[TruthJunction], list[TruthClearance]]:
    """枚举首版范围内全部交切点与近切负样本。"""
    junctions: list[TruthJunction] = []
    clearances: list[TruthClearance] = []
    for first_index, first in enumerate(primitives):
        for second_index in range(first_index + 1, len(primitives)):
            second = primitives[second_index]
            if isinstance(first, TruthSegment) and isinstance(second, TruthSegment):
                junction = intersect_line_line(
                    first, second, first_index, second_index, endpoint_tolerance
                )
                if junction is not None:
                    junctions.append(junction)
                else:
                    clearance = _maybe_line_line_clearance(
                        first, second, (first_index, second_index), near_miss_gap_max
                    )
                    if clearance is not None:
                        clearances.append(clearance)
                continue
            if isinstance(first, TruthSegment) and isinstance(second, TruthArc):
                pair_junctions, pair_clearances = _line_arc_relations(
                    first,
                    second,
                    first_index,
                    second_index,
                    endpoint_tolerance=endpoint_tolerance,
                    tangent_gap_tolerance=tangent_gap_tolerance,
                    near_miss_gap_max=near_miss_gap_max,
                )
                junctions.extend(pair_junctions)
                clearances.extend(pair_clearances)
                continue
            if isinstance(first, TruthArc) and isinstance(second, TruthSegment):
                pair_junctions, pair_clearances = _line_arc_relations(
                    second,
                    first,
                    second_index,
                    first_index,
                    endpoint_tolerance=endpoint_tolerance,
                    tangent_gap_tolerance=tangent_gap_tolerance,
                    near_miss_gap_max=near_miss_gap_max,
                )
                junctions.extend(pair_junctions)
                clearances.extend(pair_clearances)
    return junctions, clearances


def intersect_centerlines(
    first_start: np.ndarray,
    first_end: np.ndarray,
    second_start: np.ndarray,
    second_end: np.ndarray,
    endpoint_tolerance: float = CROSSING_ENDPOINT_TOLERANCE_PX,
) -> TruthJunction | None:
    """检测器中心线之间的解析求交，复用真值线段逻辑。"""
    width = 1.0
    first = TruthSegment(
        stroke_width=width,
        start=_point_tuple(first_start),
        end=_point_tuple(first_end),
    )
    second = TruthSegment(
        stroke_width=width,
        start=_point_tuple(second_start),
        end=_point_tuple(second_end),
    )
    return intersect_line_line(first, second, 0, 1, endpoint_tolerance)


def intersect_line_circle_points(
    line_start: np.ndarray,
    line_end: np.ndarray,
    center: np.ndarray,
    radius: float,
    *,
    start_angle_degrees: float = 0.0,
    sweep_angle_degrees: float = 360.0,
    endpoint_tolerance: float = CROSSING_ENDPOINT_TOLERANCE_PX,
    tangent_gap_tolerance: float = TANGENT_GAP_TOLERANCE_PX,
) -> list[LineCircleHit]:
    segment = TruthSegment(
        stroke_width=1.0,
        start=_point_tuple(line_start),
        end=_point_tuple(line_end),
    )
    arc = TruthArc(
        stroke_width=1.0,
        center=_point_tuple(center),
        radius=float(radius),
        start_angle_degrees=float(start_angle_degrees),
        sweep_angle_degrees=float(sweep_angle_degrees),
    )
    return line_circle_hits(
        segment,
        arc,
        endpoint_tolerance=endpoint_tolerance,
        tangent_gap_tolerance=tangent_gap_tolerance,
    )
