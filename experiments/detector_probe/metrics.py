"""§5.3 七项度量。先写死口径再动手。

所有距离同时以像素和 1024 归一化坐标单位报出。合成图画布 1024 时两口径
相同；真实图 2526 宽边时像素口径不可与门 D 阈值直接比。
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np

from experiments.detector_probe.config import COORDINATE_GRID, DetectorConfig
from experiments.detector_probe.detect import Centerline, PipelineResult
from experiments.detector_probe.geometry import (
    CROSSING_ENDPOINT_TOLERANCE_PX,
    EPSILON,
    TruthArc,
    TruthCrossing,
    TruthPrimitive,
    TruthSegment,
    collect_truth_crossings,
    left_normal,
    point_to_segment_distances,
)

RECALL_TAUS_PX = (1.0, 2.0, 4.0)
RECALL_COVERAGE_MIN = 0.90
QUANTIZE_GRID = COORDINATE_GRID

# 候选归属与虚假判据共用的容差和份额门槛。两项必须同源：一条候选要么被判给
# 某个真值（计入该真值的碎片数），要么被判为虚假，不能既不算碎片又不算虚假，
# 也不能两头都算。
ATTRIBUTION_TOLERANCE_PX = 2.0
ATTRIBUTION_MIN_SHARE = 0.5
# 弧只匹配空间、半径、扫角都兼容的候选；短弧不得配到远端整圆。
ARC_MATCH_CENTER_MIN_PX = 24.0
ARC_MATCH_CENTER_RADIUS_RATIO = 0.35
ARC_MATCH_RADIUS_MIN_PX = 12.0
ARC_MATCH_RADIUS_RATIO = 0.25
ARC_MATCH_SHORT_SWEEP_DEGREES = 60.0
ARC_MATCH_FULL_SWEEP_DEGREES = 270.0


def _to_units(pixels: float, unit_scale: float) -> float:
    return float(pixels) * unit_scale


def _edge_centerlines(edges: np.ndarray) -> list[Centerline]:
    result: list[Centerline] = []
    for edge in edges:
        result.append(
            Centerline(
                start=np.array([edge[0], edge[1]], dtype=np.float64),
                end=np.array([edge[2], edge[3]], dtype=np.float64),
                width_estimate=0.0,
            )
        )
    return result


def _nearest_distance(samples: np.ndarray, candidates: list[Centerline]) -> np.ndarray:
    if not candidates or len(samples) == 0:
        return np.full(len(samples), np.inf)
    best = np.full(len(samples), np.inf)
    for candidate in candidates:
        best = np.minimum(
            best, point_to_segment_distances(samples, candidate.start, candidate.end)
        )
    return best


def _circle_distance(samples: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
    return np.abs(np.linalg.norm(samples - center, axis=1) - radius)


def _truth_arc_distance(samples: np.ndarray, arc: TruthArc) -> np.ndarray:
    """点到真值圆弧本身的距离，不是到它所在整圆的距离。

    张角之外的点按到最近弧端点算。用整圆会把落在「圆的缺口」上的候选也算成
    有真值可解释，30° 短弧场景里那段虚构的圆周有 330°，误差不可忽略。
    """
    relative = samples - arc.center_array
    radial = np.abs(np.linalg.norm(relative, axis=1) - arc.radius)
    sweep = arc.sweep_angle_degrees
    if abs(sweep) >= 360.0 - EPSILON:
        return radial
    angles = np.degrees(np.arctan2(relative[:, 1], relative[:, 0]))
    start = arc.start_angle_degrees
    delta = (angles - start) % 360.0 if sweep > 0 else (start - angles) % 360.0
    inside = delta <= abs(sweep)
    end_angles = np.radians([start, start + sweep])
    endpoints = arc.center_array + arc.radius * np.stack(
        [np.cos(end_angles), np.sin(end_angles)], axis=1
    )
    to_endpoints = np.minimum(
        np.linalg.norm(samples - endpoints[0], axis=1),
        np.linalg.norm(samples - endpoints[1], axis=1),
    )
    return np.where(inside, radial, to_endpoints)


def distance_to_truth(samples: np.ndarray, primitive: TruthPrimitive) -> np.ndarray:
    """一批点到某个真值图元的距离。直线按线段算，圆弧按弧算。"""
    if isinstance(primitive, TruthSegment):
        return point_to_segment_distances(
            samples, primitive.start_array, primitive.end_array
        )
    assert isinstance(primitive, TruthArc), f"未知真值类型 {type(primitive)}"
    return _truth_arc_distance(samples, primitive)


def coverage_of_primitive(
    primitive: TruthPrimitive,
    lines: list[Centerline],
    circles: list[tuple[np.ndarray, float]],
    tolerance: float,
    inked_only: bool,
) -> float:
    samples = primitive.sample_points(inked_only=inked_only)
    best = np.full(len(samples), np.inf)
    if lines:
        best = np.minimum(best, _nearest_distance(samples, lines))
    for center, radius in circles:
        best = np.minimum(best, _circle_distance(samples, center, radius))
    return float(np.mean(best <= tolerance))


def _candidate_sample_points(candidate: Centerline) -> np.ndarray:
    count = max(2, int(candidate.length) + 1)
    parameters = np.linspace(0.0, 1.0, count)[:, None]
    return candidate.start + parameters * (candidate.end - candidate.start)


def attribute_candidates(
    candidates: list[Centerline],
    primitives: list[TruthPrimitive],
    tolerance: float = ATTRIBUTION_TOLERANCE_PX,
) -> list[int | None]:
    """把每条候选中心线判给一个真值图元，判不出来的记 None（虚假候选）。

    先按「所有真值合起来能解释多少采样点」判虚假，门槛 50%，与 §5.3 第 5 项
    的虚假中心线定义逐字一致；不虚假的再归给单独解释得最多的那个真值。两条
    真值联手才解释得了的候选仍会有归属，不会漏进虚假里。
    """
    owners: list[int | None] = []
    for candidate in candidates:
        if not primitives:
            owners.append(None)
            continue
        samples = _candidate_sample_points(candidate)
        distances = np.stack([distance_to_truth(samples, p) for p in primitives])
        within = distances <= tolerance
        explained = float(np.mean(np.any(within, axis=0)))
        if explained < ATTRIBUTION_MIN_SHARE:
            owners.append(None)
            continue
        owners.append(int(np.argmax(within.mean(axis=1))))
    return owners


@dataclass(frozen=True)
class DualValue:
    px: float
    units: float

    def to_dict(self) -> dict[str, float]:
        return {"px": self.px, "units": self.units}


@dataclass
class RecallReport:
    tau_px: float
    tau_units: float
    recall_at_90_edges: float
    recall_at_90_centerlines: float
    coverage_mean_centerlines: float
    coverage_median_centerlines: float
    coverage_p10_centerlines: float
    dashed_inked_recall: float | None = None
    dashed_extent_recall: float | None = None


@dataclass
class FragmentationReport:
    """§5.3 第 2 项。分母一律是真值**直线**条数，圆弧另立一栏。

    圆走圆那条路，不产出中心线；把圆算进分母会让碎片倍数凭空变小，且圆越多
    压得越狠，场景之间不可比。
    """

    edge_multiplicity: float
    centerline_fragments_per_segment: float
    residual_mean: float
    residual_positive_mean: float
    over_broken_segment_ratio: float
    arc_residue_lines_per_arc: float


@dataclass
class EndpointReport:
    normal_abs_mean: DualValue
    normal_abs_p90: DualValue
    axial_abs_mean: DualValue
    axial_abs_p90: DualValue


@dataclass
class CrossingStageReport:
    traversal_rate: float
    break_drift_mean: DualValue
    by_angle: dict[str, float]


@dataclass
class PairingReport:
    unpaired_ratio: float
    false_centerlines_per_truth: float
    pairing_ambiguity_rate: float
    edge_spacing_by_width: dict[str, float]


@dataclass
class ArcReport:
    center_error: DualValue
    radius_error: DualValue
    path_max: DualValue
    path_rms: DualValue
    by_sweep: dict[str, dict[str, float]]


@dataclass
class MetricsReport:
    n_truth: int
    n_truth_segments: int
    n_truth_arcs: int
    n_edges: int
    n_centerlines_paired: int
    n_centerlines_merged: int
    n_circles: int
    n_unpaired: int
    unit_scale: float
    recall: list[RecallReport]
    fragmentation: FragmentationReport
    endpoints: EndpointReport
    crossing_edges: CrossingStageReport
    crossing_paired: CrossingStageReport
    crossing_merged: CrossingStageReport
    pairing: PairingReport
    quantization_collision_rate: float
    arcs: ArcReport | None
    circles_before_guards: int

    def to_dict(self) -> dict:
        payload = asdict(self)
        return payload


def _angle_bucket(angle_degrees: float) -> str:
    if angle_degrees <= 30.0:
        return "le30"
    if angle_degrees <= 60.0:
        return "30to60"
    return "gt60"


def _match_line(
    truth: TruthSegment, candidates: list[Centerline]
) -> Centerline | None:
    if not candidates:
        return None
    samples = truth.sample_points()
    best = None
    best_covered = -1.0
    for candidate in candidates:
        distances = point_to_segment_distances(samples, candidate.start, candidate.end)
        covered = float(np.sum(distances <= 2.0))
        if covered > best_covered:
            best_covered, best = covered, candidate
    if best is None or best_covered <= 0.0:
        return None
    return best


def _false_centerline_count(owners: list[int | None]) -> int:
    return sum(1 for owner in owners if owner is None)


def _crossing_stage(
    crossings: list[TruthCrossing],
    candidates: list[Centerline],
    unit_scale: float,
    tau_px: float = 2.0,
) -> CrossingStageReport:
    if not crossings:
        return CrossingStageReport(
            traversal_rate=float("nan"),
            break_drift_mean=DualValue(0.0, 0.0),
            by_angle={"le30": float("nan"), "30to60": float("nan"), "gt60": float("nan")},
        )
    traversed = 0
    drifts: list[float] = []
    bucket_hits = {"le30": [0, 0], "30to60": [0, 0], "gt60": [0, 0]}
    for crossing in crossings:
        point = crossing.point_array
        spanned = False
        nearest_end = math.inf
        for candidate in candidates:
            distances = point_to_segment_distances(point[None, :], candidate.start, candidate.end)
            if float(distances[0]) > tau_px:
                continue
            axial = float((point - candidate.start) @ candidate.direction)
            if 2.0 < axial < candidate.length - 2.0:
                spanned = True
            nearest_end = min(
                nearest_end,
                float(np.linalg.norm(point - candidate.start)),
                float(np.linalg.norm(point - candidate.end)),
            )
        if spanned:
            traversed += 1
        if nearest_end < math.inf:
            drifts.append(nearest_end)
        bucket = _angle_bucket(crossing.angle_degrees)
        bucket_hits[bucket][1] += 1
        if spanned:
            bucket_hits[bucket][0] += 1
    drift_mean = float(np.mean(drifts)) if drifts else 0.0
    by_angle = {}
    for key, (hit, total) in bucket_hits.items():
        by_angle[key] = hit / total if total else float("nan")
    return CrossingStageReport(
        traversal_rate=traversed / len(crossings),
        break_drift_mean=DualValue(drift_mean, _to_units(drift_mean, unit_scale)),
        by_angle=by_angle,
    )


def _endpoint_report(
    segments: list[TruthSegment],
    candidates: list[Centerline],
    unit_scale: float,
) -> EndpointReport:
    normals: list[float] = []
    axials: list[float] = []
    for truth in segments:
        best = _match_line(truth, candidates)
        if best is None:
            continue
        _, normal_offsets = truth.decompose_offsets(
            np.stack([best.start, best.end])
        )
        normals.extend(abs(float(v)) for v in normal_offsets)
        along, _ = truth.decompose_offsets(np.stack([best.start, best.end]))
        axial_error = max(abs(float(np.min(along)) - 0.0), abs(float(np.max(along)) - truth.length))
        axials.append(axial_error)
    if not normals:
        zero = DualValue(0.0, 0.0)
        return EndpointReport(zero, zero, zero, zero)

    def summary(values: list[float]) -> tuple[DualValue, DualValue]:
        mean = float(np.mean(values))
        p90 = float(np.percentile(values, 90))
        return (
            DualValue(mean, _to_units(mean, unit_scale)),
            DualValue(p90, _to_units(p90, unit_scale)),
        )

    n_mean, n_p90 = summary(normals)
    a_mean, a_p90 = summary(axials)
    return EndpointReport(n_mean, n_p90, a_mean, a_p90)


def _interior_crossing_count(
    index: int, segment: TruthSegment, crossings: list[TruthCrossing]
) -> int:
    """落在这条直线内部的交点数。端点上的交点不算。

    L 拐角和 T 型里当「竖笔」的那条，交点就在自己端点上，墨迹并没有被从中
    截断，不该给它记一次期望打断。
    """
    count = 0
    for crossing in crossings:
        if index not in crossing.primitive_indices:
            continue
        point = crossing.point_array
        to_endpoint = min(
            float(np.linalg.norm(point - segment.start_array)),
            float(np.linalg.norm(point - segment.end_array)),
        )
        if to_endpoint > CROSSING_ENDPOINT_TOLERANCE_PX:
            count += 1
    return count


def _fragmentation(
    primitives: list[TruthPrimitive],
    crossings: list[TruthCrossing],
    result: PipelineResult,
    owners: list[int | None],
) -> FragmentationReport:
    """碎片按图元归属统计，并减掉本来就该有的打断。

    期望打断 = 内部交点数 + 墨迹段数。虚线自带的空档和交叉口的遮挡都是几何
    决定的，不减掉就会把「设计如此」当成「配对失败」；残差才是可优化的那一份。
    """
    counts = Counter(owner for owner in owners if owner is not None)
    segment_indices = [
        index for index, p in enumerate(primitives) if isinstance(p, TruthSegment)
    ]
    arc_indices = [
        index for index, p in enumerate(primitives) if isinstance(p, TruthArc)
    ]

    residuals: list[float] = []
    for index in segment_indices:
        segment = primitives[index]
        assert isinstance(segment, TruthSegment)
        expected = _interior_crossing_count(index, segment, crossings) + len(
            segment.inked_spans()
        )
        assert expected >= 1, f"期望打断数至少为 1，图元 {index} 得到 {expected}"
        residuals.append(float(counts[index] - expected))

    n_segments = len(segment_indices)
    n_arcs = len(arc_indices)
    non_circle_edges = len(result.edges) - len(result.circle_owned_edge_indices)
    assert non_circle_edges >= 0, "被圆占有的边缘数不可能超过边缘总数"
    segment_lines = sum(counts[index] for index in segment_indices)
    arc_lines = sum(counts[index] for index in arc_indices)
    nan = float("nan")
    return FragmentationReport(
        edge_multiplicity=non_circle_edges / n_segments if n_segments else nan,
        centerline_fragments_per_segment=segment_lines / n_segments if n_segments else nan,
        residual_mean=float(np.mean(residuals)) if residuals else nan,
        residual_positive_mean=float(np.mean([max(0.0, r) for r in residuals]))
        if residuals
        else nan,
        over_broken_segment_ratio=float(np.mean([r > 0 for r in residuals]))
        if residuals
        else nan,
        arc_residue_lines_per_arc=arc_lines / n_arcs if n_arcs else nan,
    )


def _quantization_collision(result: PipelineResult, unit_scale: float) -> float:
    keys: list[tuple] = []
    scale_to_grid = QUANTIZE_GRID / max(result.config.image_width, result.config.image_height)
    for line in result.centerlines_merged:
        x1 = int(round(float(line.start[0]) * scale_to_grid))
        y1 = int(round(float(line.start[1]) * scale_to_grid))
        x2 = int(round(float(line.end[0]) * scale_to_grid))
        y2 = int(round(float(line.end[1]) * scale_to_grid))
        keys.append(tuple(sorted(((x1, y1), (x2, y2)))))
    for circle in result.circles:
        cx = int(round(float(circle.center[0]) * scale_to_grid))
        cy = int(round(float(circle.center[1]) * scale_to_grid))
        r = int(round(float(circle.radius) * scale_to_grid))
        keys.append(("c", cx, cy, r))
    if not keys:
        return 0.0
    unique = len(set(keys))
    return 1.0 - unique / len(keys)


def _arc_candidate_compatible(
    truth: TruthArc,
    center: np.ndarray,
    radius: float,
    sweep_degrees: float,
) -> bool:
    center_error = float(np.linalg.norm(np.asarray(center, dtype=np.float64) - truth.center_array))
    radius_error = abs(float(radius) - truth.radius)
    max_center = max(ARC_MATCH_CENTER_MIN_PX, ARC_MATCH_CENTER_RADIUS_RATIO * truth.radius)
    max_radius = max(ARC_MATCH_RADIUS_MIN_PX, ARC_MATCH_RADIUS_RATIO * truth.radius)
    if center_error > max_center or radius_error > max_radius:
        return False
    truth_sweep = abs(float(truth.sweep_angle_degrees))
    candidate_sweep = abs(float(sweep_degrees))
    if truth_sweep < ARC_MATCH_FULL_SWEEP_DEGREES and candidate_sweep >= ARC_MATCH_FULL_SWEEP_DEGREES:
        return False
    if truth_sweep >= ARC_MATCH_FULL_SWEEP_DEGREES and candidate_sweep < ARC_MATCH_SHORT_SWEEP_DEGREES:
        return False
    return True


def _arc_report(
    primitives: list[TruthPrimitive],
    result: PipelineResult,
    unit_scale: float,
) -> ArcReport | None:
    truths = [p for p in primitives if isinstance(p, TruthArc)]
    if not truths:
        return None
    candidates = list(result.circles) + list(result.rejected_circles)
    if not candidates:
        return None
    center_errors: list[float] = []
    radius_errors: list[float] = []
    path_maxes: list[float] = []
    path_rmses: list[float] = []
    by_sweep: dict[str, list[float]] = {}
    for truth in truths:
        compatible = [
            circle
            for circle in candidates
            if _arc_candidate_compatible(
                truth, circle.center, circle.radius, circle.sweep_degrees
            )
        ]
        key = str(int(round(abs(truth.sweep_angle_degrees))))
        if not compatible:
            by_sweep.setdefault(key, []).append(float("nan"))
            continue
        nearest = min(
            compatible,
            key=lambda c: float(np.linalg.norm(c.center - truth.center_array)),
        )
        center_err = float(np.linalg.norm(nearest.center - truth.center_array))
        radius_err = abs(float(nearest.radius) - truth.radius)
        samples = truth.sample_points()
        path = _circle_distance(samples, nearest.center, nearest.radius)
        center_errors.append(center_err)
        radius_errors.append(radius_err)
        path_maxes.append(float(np.max(path)))
        path_rmses.append(float(np.sqrt(np.mean(path**2))))
        by_sweep.setdefault(key, []).append(center_err)

    def dual_mean(values: list[float]) -> DualValue:
        mean = float(np.mean(values))
        return DualValue(mean, _to_units(mean, unit_scale))

    if not center_errors:
        return None

    return ArcReport(
        center_error=dual_mean(center_errors),
        radius_error=dual_mean(radius_errors),
        path_max=dual_mean(path_maxes),
        path_rms=dual_mean(path_rmses),
        by_sweep={
            key: {
                "center_error_px": float(np.nanmean(vals))
                if any(not math.isnan(value) for value in vals)
                else float("nan")
            }
            for key, vals in by_sweep.items()
        },
    )


def evaluate(
    primitives: list[TruthPrimitive],
    result: PipelineResult,
    config: DetectorConfig | None = None,
) -> MetricsReport:
    config = result.config if config is None else config
    unit_scale = config.coordinate_unit_scale
    segments = [p for p in primitives if isinstance(p, TruthSegment)]
    arcs = [p for p in primitives if isinstance(p, TruthArc)]
    crossings = collect_truth_crossings(primitives)
    edge_lines = _edge_centerlines(result.edges)
    merged = result.centerlines_merged
    paired = result.centerlines_paired
    circle_params = [(c.center, c.radius) for c in result.circles]

    recall_reports: list[RecallReport] = []
    for tau in RECALL_TAUS_PX:
        coverages_merged = [
            coverage_of_primitive(p, merged, circle_params, tau, inked_only=True)
            for p in primitives
        ]
        coverages_edges = [
            coverage_of_primitive(p, edge_lines, [], tau, inked_only=True) for p in primitives
        ]
        dashed = [p for p in segments if p.dash_pattern is not None]
        dashed_inked = dashed_extent = None
        if dashed:
            dashed_inked = float(
                np.mean(
                    [
                        coverage_of_primitive(p, merged, circle_params, tau, True) >= RECALL_COVERAGE_MIN
                        for p in dashed
                    ]
                )
            )
            dashed_extent = float(
                np.mean(
                    [
                        coverage_of_primitive(p, merged, circle_params, tau, False) >= RECALL_COVERAGE_MIN
                        for p in dashed
                    ]
                )
            )
        recall_reports.append(
            RecallReport(
                tau_px=tau,
                tau_units=_to_units(tau, unit_scale),
                recall_at_90_edges=float(np.mean([c >= RECALL_COVERAGE_MIN for c in coverages_edges]))
                if coverages_edges
                else 0.0,
                recall_at_90_centerlines=float(
                    np.mean([c >= RECALL_COVERAGE_MIN for c in coverages_merged])
                )
                if coverages_merged
                else 0.0,
                coverage_mean_centerlines=float(np.mean(coverages_merged)) if coverages_merged else 0.0,
                coverage_median_centerlines=float(np.median(coverages_merged)) if coverages_merged else 0.0,
                coverage_p10_centerlines=float(np.percentile(coverages_merged, 10))
                if coverages_merged
                else 0.0,
                dashed_inked_recall=dashed_inked,
                dashed_extent_recall=dashed_extent,
            )
        )

    n_truth = max(1, len(primitives))
    n_edges = len(result.edges)
    spacing_by_width: dict[str, float] = {}
    for width in sorted({p.stroke_width for p in segments}):
        members = [p for p in segments if abs(p.stroke_width - width) < 1e-6]
        spacings = []
        for truth in members:
            best = _match_line(truth, paired)
            if best is not None:
                spacings.append(best.width_estimate)
        if spacings:
            spacing_by_width[f"w{width:g}"] = float(np.mean(spacings))

    owners = attribute_candidates(merged, primitives)
    pairing = PairingReport(
        unpaired_ratio=(len(result.unpaired_indices) / n_edges) if n_edges else 0.0,
        false_centerlines_per_truth=_false_centerline_count(owners) / n_truth,
        pairing_ambiguity_rate=(result.ambiguous_edge_count / n_edges) if n_edges else 0.0,
        edge_spacing_by_width=spacing_by_width,
    )

    return MetricsReport(
        n_truth=len(primitives),
        n_truth_segments=len(segments),
        n_truth_arcs=len(arcs),
        n_edges=n_edges,
        n_centerlines_paired=len(paired),
        n_centerlines_merged=len(merged),
        n_circles=len(result.circles),
        n_unpaired=len(result.unpaired_indices),
        unit_scale=unit_scale,
        recall=recall_reports,
        fragmentation=_fragmentation(primitives, crossings, result, owners),
        endpoints=_endpoint_report(segments, merged, unit_scale),
        crossing_edges=_crossing_stage(crossings, edge_lines, unit_scale),
        crossing_paired=_crossing_stage(crossings, paired, unit_scale),
        crossing_merged=_crossing_stage(crossings, merged, unit_scale),
        pairing=pairing,
        quantization_collision_rate=_quantization_collision(result, unit_scale),
        arcs=_arc_report(primitives, result, unit_scale),
        circles_before_guards=result.circles_before_guards,
    )


def recall_at_tau(report: MetricsReport, tau_px: float = 2.0) -> float:
    for item in report.recall:
        if abs(item.tau_px - tau_px) < 1e-9:
            return item.recall_at_90_centerlines
    raise KeyError(f"没有 τ={tau_px} 的召回率")


def rerender_consistency(
    image: np.ndarray, result: PipelineResult, stroke: int = 1
) -> dict[str, float]:
    """无真值时的代理指标：候选表画回位图，与原图比墨迹 IoU 和对称 chamfer。"""
    import cv2

    from experiments.detector_probe.config import INK_THRESHOLD

    canvas = np.full(image.shape, 255, dtype=np.uint8)
    for line in result.centerlines_merged:
        cv2.line(
            canvas,
            (int(round(line.start[0])), int(round(line.start[1]))),
            (int(round(line.end[0])), int(round(line.end[1]))),
            0,
            stroke,
            cv2.LINE_8,
        )
    for circle in result.circles:
        cv2.circle(
            canvas,
            (int(round(circle.center[0])), int(round(circle.center[1]))),
            max(1, int(round(circle.radius))),
            0,
            stroke,
            cv2.LINE_8,
        )
    ink_src = image < INK_THRESHOLD
    ink_dst = canvas < INK_THRESHOLD
    intersection = float(np.sum(ink_src & ink_dst))
    union = float(np.sum(ink_src | ink_dst))
    iou = intersection / union if union else 1.0
    src_pts = np.argwhere(ink_src)
    dst_pts = np.argwhere(ink_dst)
    if len(src_pts) == 0 or len(dst_pts) == 0:
        chamfer = float("inf")
    else:
        # 下采样避免 Chamfer 在整页上爆炸。
        src_sample = src_pts[:: max(1, len(src_pts) // 4000)]
        dst_sample = dst_pts[:: max(1, len(dst_pts) // 4000)]
        d1 = _chamfer_mean(src_sample, dst_sample)
        d2 = _chamfer_mean(dst_sample, src_sample)
        chamfer = 0.5 * (d1 + d2)
    return {"ink_iou": iou, "chamfer_px": chamfer}


def _chamfer_mean(from_points: np.ndarray, to_points: np.ndarray) -> float:
    """from_points / to_points 是 (row, col) = (y, x)。"""
    to_xy = to_points[:, ::-1].astype(np.float32)
    from_xy = from_points[:, ::-1].astype(np.float32)
    # 分块避免 N×M 矩阵。
    chunk = 512
    mins = np.empty(len(from_xy), dtype=np.float64)
    for start in range(0, len(from_xy), chunk):
        piece = from_xy[start : start + chunk]
        delta = piece[:, None, :] - to_xy[None, :, :]
        mins[start : start + chunk] = np.sqrt((delta**2).sum(axis=2)).min(axis=1)
    return float(mins.mean())
