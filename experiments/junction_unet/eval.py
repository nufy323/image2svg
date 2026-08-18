"""模型层交点指标与系统层拓扑指标，按关系/难度分桶，并给出配对 bootstrap CI。"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from experiments.detector_probe.detect import PipelineResult
from experiments.detector_probe.geometry import CrossingKind, TruthPrimitive
from experiments.detector_probe.metrics import evaluate
from experiments.junction_unet.config import (
    JUNCTION_F1_RADIUS_PX,
    MATCH_RADII_VIEWBOX_UNITS,
    TYPE_CLASS_NAMES,
    angle_bucket_name,
    gap_bucket_name,
)
from experiments.junction_unet.geometry_relations import TruthClearance, TruthJunction, collect_truth_relations
from experiments.junction_unet.postprocess import Peak, predicted_junctions_from_result


@dataclass
class BinaryCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    def f1(self) -> float:
        precision = self.precision()
        recall = self.recall()
        if precision + recall == 0.0:
            return 0.0
        return 2.0 * precision * recall / (precision + recall)


@dataclass
class TopologyReport:
    radius_units: float
    overall: dict[str, float]
    by_kind: dict[str, dict[str, float]]
    by_pair_kind: dict[str, dict[str, float]]
    by_angle_bucket: dict[str, dict[str, float]]
    confusion: dict[str, dict[str, int]]


@dataclass
class ModelLayerReport:
    f1_at: dict[str, dict[str, float]]
    type_macro_f1: float
    type_confusion: dict[str, dict[str, int]]
    near_miss_fp_rate: float
    overlap_dice: float
    overlap_iou: float


def greedy_match(
    truth_points: np.ndarray,
    pred_points: np.ndarray,
    radius: float,
) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    """按距离升序一对一匹配，半径外的点保持未匹配。"""
    if len(truth_points) == 0 or len(pred_points) == 0:
        return [], set(range(len(truth_points))), set(range(len(pred_points)))
    pairs: list[tuple[float, int, int]] = []
    for truth_index, truth in enumerate(truth_points):
        delta = pred_points - truth
        dist = np.sqrt(np.sum(delta * delta, axis=1))
        for pred_index, value in enumerate(dist):
            if value <= radius:
                pairs.append((float(value), truth_index, pred_index))
    pairs.sort()
    used_truth: set[int] = set()
    used_pred: set[int] = set()
    matched: list[tuple[int, int]] = []
    for _dist, truth_index, pred_index in pairs:
        if truth_index in used_truth or pred_index in used_pred:
            continue
        used_truth.add(truth_index)
        used_pred.add(pred_index)
        matched.append((truth_index, pred_index))
    unmatched_truth = set(range(len(truth_points))) - used_truth
    unmatched_pred = set(range(len(pred_points))) - used_pred
    return matched, unmatched_truth, unmatched_pred


def _prf_from_counts(counts: BinaryCounts) -> dict[str, float]:
    return {
        "precision": counts.precision(),
        "recall": counts.recall(),
        "f1": counts.f1(),
        "tp": float(counts.tp),
        "fp": float(counts.fp),
        "fn": float(counts.fn),
    }


def _kind_key(kind: CrossingKind | str) -> str:
    return kind.value if isinstance(kind, CrossingKind) else str(kind)


def topology_report(
    truth_junctions: list[TruthJunction],
    pred_junctions: list[TruthJunction],
    *,
    radius_units: float,
    unit_scale: float = 1.0,
    angle_bucket_fn=None,
) -> TopologyReport:
    radius_px = radius_units / unit_scale if unit_scale not in {0.0} else radius_units
    truth_points = (
        np.stack([item.point_array for item in truth_junctions])
        if truth_junctions
        else np.zeros((0, 2))
    )
    pred_points = (
        np.stack([item.point_array for item in pred_junctions])
        if pred_junctions
        else np.zeros((0, 2))
    )
    matched, unmatched_truth, unmatched_pred = greedy_match(truth_points, pred_points, radius_px)
    overall = BinaryCounts()
    by_kind: dict[str, BinaryCounts] = defaultdict(BinaryCounts)
    by_pair: dict[str, BinaryCounts] = defaultdict(BinaryCounts)
    by_angle: dict[str, BinaryCounts] = defaultdict(BinaryCounts)
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    matched_truth = {truth_index for truth_index, _ in matched}
    matched_pred = {pred_index for _, pred_index in matched}
    for truth_index, pred_index in matched:
        truth = truth_junctions[truth_index]
        pred = pred_junctions[pred_index]
        truth_kind = _kind_key(truth.kind)
        pred_kind = _kind_key(pred.kind)
        confusion[truth_kind][pred_kind] += 1
        type_ok = truth.kind == pred.kind
        if type_ok:
            overall.tp += 1
            by_kind[truth_kind].tp += 1
            by_pair[truth.pair_kind.value].tp += 1
            if angle_bucket_fn is not None:
                by_angle[angle_bucket_fn(truth.angle_degrees)].tp += 1
        else:
            overall.fp += 1
            overall.fn += 1
            by_kind[truth_kind].fn += 1
            by_kind[pred_kind].fp += 1
            by_pair[truth.pair_kind.value].fn += 1
            by_pair[pred.pair_kind.value].fp += 1
    for truth_index in unmatched_truth:
        truth = truth_junctions[truth_index]
        overall.fn += 1
        by_kind[_kind_key(truth.kind)].fn += 1
        by_pair[truth.pair_kind.value].fn += 1
        if angle_bucket_fn is not None:
            by_angle[angle_bucket_fn(truth.angle_degrees)].fn += 1
    for pred_index in unmatched_pred:
        pred = pred_junctions[pred_index]
        overall.fp += 1
        by_kind[_kind_key(pred.kind)].fp += 1
        by_pair[pred.pair_kind.value].fp += 1
    _ = matched_truth, matched_pred
    kinds = [name for name in ("X", "T", "L", "tangent")]
    supported = [
        by_kind[name].f1()
        for name in kinds
        if by_kind[name].tp + by_kind[name].fp + by_kind[name].fn > 0
    ]
    overall_metrics = _prf_from_counts(overall)
    overall_metrics["macro_f1"] = float(np.mean(supported)) if supported else 0.0
    return TopologyReport(
        radius_units=radius_units,
        overall=overall_metrics,
        by_kind={name: _prf_from_counts(by_kind[name]) for name in kinds},
        by_pair_kind={name: _prf_from_counts(counts) for name, counts in by_pair.items()},
        by_angle_bucket={name: _prf_from_counts(counts) for name, counts in by_angle.items()},
        confusion={src: dict(dst) for src, dst in confusion.items()},
    )


def topology_from_pipeline(
    primitives: list[TruthPrimitive],
    result: PipelineResult,
    *,
    radii_units: tuple[float, ...] = MATCH_RADII_VIEWBOX_UNITS,
    angle_bucket_fn=None,
) -> dict[str, TopologyReport]:
    truth, _ = collect_truth_relations(primitives)
    predicted = predicted_junctions_from_result(result)
    unit_scale = float(result.config.coordinate_unit_scale)
    return {
        f"r{int(radius)}": topology_report(
            truth,
            predicted,
            radius_units=radius,
            unit_scale=unit_scale,
            angle_bucket_fn=angle_bucket_fn,
        )
        for radius in radii_units
    }


def junction_detection_counts(
    truth_junctions: list[TruthJunction],
    peaks: list[Peak],
    radius_px: float = JUNCTION_F1_RADIUS_PX,
) -> BinaryCounts:
    truth_points = (
        np.stack([item.point_array for item in truth_junctions])
        if truth_junctions
        else np.zeros((0, 2))
    )
    pred_points = (
        np.stack([np.array([peak.x, peak.y], dtype=np.float64) for peak in peaks])
        if peaks
        else np.zeros((0, 2))
    )
    matched, unmatched_truth, unmatched_pred = greedy_match(truth_points, pred_points, radius_px)
    return BinaryCounts(tp=len(matched), fp=len(unmatched_pred), fn=len(unmatched_truth))


def peak_detection_counts(
    truth_peaks: list[Peak],
    pred_peaks: list[Peak],
    radius_px: float = JUNCTION_F1_RADIUS_PX,
) -> BinaryCounts:
    truth_points = (
        np.stack([np.array([peak.x, peak.y], dtype=np.float64) for peak in truth_peaks])
        if truth_peaks
        else np.zeros((0, 2))
    )
    pred_points = (
        np.stack([np.array([peak.x, peak.y], dtype=np.float64) for peak in pred_peaks])
        if pred_peaks
        else np.zeros((0, 2))
    )
    matched, unmatched_truth, unmatched_pred = greedy_match(truth_points, pred_points, radius_px)
    return BinaryCounts(tp=len(matched), fp=len(unmatched_pred), fn=len(unmatched_truth))


def type_confusion_and_macro_f1(
    truth_junctions: list[TruthJunction],
    peaks: list[Peak],
    radius_px: float = JUNCTION_F1_RADIUS_PX,
) -> tuple[float, dict[str, dict[str, int]]]:
    truth_points = (
        np.stack([item.point_array for item in truth_junctions])
        if truth_junctions
        else np.zeros((0, 2))
    )
    pred_points = (
        np.stack([np.array([peak.x, peak.y], dtype=np.float64) for peak in peaks])
        if peaks
        else np.zeros((0, 2))
    )
    matched, _, _ = greedy_match(truth_points, pred_points, radius_px)
    confusion: dict[str, dict[str, int]] = {
        src: {dst: 0 for dst in TYPE_CLASS_NAMES} for src in TYPE_CLASS_NAMES
    }
    by_kind: dict[str, BinaryCounts] = {name: BinaryCounts() for name in TYPE_CLASS_NAMES}
    for truth_index, pred_index in matched:
        truth_name = _kind_key(truth_junctions[truth_index].kind)
        pred_name = (
            TYPE_CLASS_NAMES[peaks[pred_index].type_index]
            if peaks[pred_index].type_index is not None
            else "X"
        )
        confusion[truth_name][pred_name] += 1
        if truth_name == pred_name:
            by_kind[truth_name].tp += 1
        else:
            by_kind[truth_name].fn += 1
            by_kind[pred_name].fp += 1
    macro = float(np.mean([by_kind[name].f1() for name in TYPE_CLASS_NAMES]))
    return macro, confusion


def near_miss_false_positive_counts(
    clearances: list[TruthClearance],
    peaks: list[Peak],
    radius_px: float = JUNCTION_F1_RADIUS_PX,
) -> tuple[int, int]:
    if not clearances:
        return 0, 0
    if not peaks:
        return 0, len(clearances)
    hits = 0
    for clearance in clearances:
        midpoint = 0.5 * (clearance.nearest_on_first_array + clearance.nearest_on_second_array)
        if any(
            math.hypot(peak.x - float(midpoint[0]), peak.y - float(midpoint[1])) <= radius_px
            for peak in peaks
        ):
            hits += 1
    return hits, len(clearances)


def near_miss_false_positive_rate(
    clearances: list[TruthClearance],
    peaks: list[Peak],
    radius_px: float = JUNCTION_F1_RADIUS_PX,
) -> float:
    hits, total = near_miss_false_positive_counts(clearances, peaks, radius_px)
    return 0.0 if total == 0 else hits / total


def mask_dice_iou(pred: np.ndarray, truth: np.ndarray, threshold: float = 0.5) -> tuple[float, float]:
    pred_bin = pred >= threshold
    truth_bin = truth >= threshold
    intersection = float(np.logical_and(pred_bin, truth_bin).sum())
    pred_sum = float(pred_bin.sum())
    truth_sum = float(truth_bin.sum())
    union = pred_sum + truth_sum - intersection
    dice = (2.0 * intersection / (pred_sum + truth_sum)) if pred_sum + truth_sum else 1.0
    iou = (intersection / union) if union else 1.0
    return dice, iou


def model_layer_report(
    truth_junctions: list[TruthJunction],
    clearances: list[TruthClearance],
    peaks: list[Peak],
    pred_overlap: np.ndarray | None = None,
    truth_overlap: np.ndarray | None = None,
    radii_px: tuple[float, ...] = (1.0, 2.0, 4.0),
) -> ModelLayerReport:
    f1_at: dict[str, dict[str, float]] = {}
    for radius in radii_px:
        counts = junction_detection_counts(truth_junctions, peaks, radius)
        f1_at[f"{radius:g}px"] = _prf_from_counts(counts)
    type_macro, confusion = type_confusion_and_macro_f1(truth_junctions, peaks)
    fp_rate = near_miss_false_positive_rate(clearances, peaks)
    dice = iou = float("nan")
    if pred_overlap is not None and truth_overlap is not None:
        dice, iou = mask_dice_iou(pred_overlap, truth_overlap)
    return ModelLayerReport(
        f1_at=f1_at,
        type_macro_f1=type_macro,
        type_confusion=confusion,
        near_miss_fp_rate=fp_rate,
        overlap_dice=dice,
        overlap_iou=iou,
    )


def paired_bootstrap_ci(
    baseline: np.ndarray,
    experiment: np.ndarray,
    *,
    n_bootstrap: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """同一批 seed 上 experiment - baseline 的配对 bootstrap 95% CI。"""
    assert baseline.shape == experiment.shape, "配对 bootstrap 要求逐图对齐"
    assert len(baseline) > 0, "至少需要一张图"
    rng = np.random.default_rng(seed)
    diffs = experiment - baseline
    samples = np.empty(n_bootstrap, dtype=np.float64)
    n = len(diffs)
    for index in range(n_bootstrap):
        draw = rng.integers(0, n, size=n)
        samples[index] = float(np.mean(diffs[draw]))
    lower = float(np.quantile(samples, alpha / 2.0))
    upper = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return {
        "mean_diff": float(np.mean(diffs)),
        "ci_low": lower,
        "ci_high": upper,
        "n": float(n),
    }


def system_primitive_metrics(
    primitives: list[TruthPrimitive],
    result: PipelineResult,
) -> dict[str, float]:
    report = evaluate(primitives, result)
    recall_tau2 = report.recall[1].recall_at_90_centerlines
    payload = {
        "recall_at_90_tau2": float(recall_tau2),
        "normal_mean_px": float(report.endpoints.normal_abs_mean.px),
        "axial_mean_px": float(report.endpoints.axial_abs_mean.px),
        "n_centerlines_merged": float(report.n_centerlines_merged),
        "n_circles": float(report.n_circles),
        "fragmentation_mean": float(report.fragmentation.centerline_fragments_per_segment),
        "traversal_rate": float(report.crossing_merged.traversal_rate),
    }
    if report.arcs is not None:
        payload["arc_center_error_px"] = float(report.arcs.center_error.px)
        payload["arc_radius_error_px"] = float(report.arcs.radius_error.px)
        payload["arc_path_rms_px"] = float(report.arcs.path_rms.px)
    return payload


def report_to_dict(report: TopologyReport | ModelLayerReport) -> dict:
    return asdict(report)


def score_system_case(
    name: str,
    primitives: list[TruthPrimitive],
    result: PipelineResult,
    *,
    buckets: dict[str, str] | None = None,
) -> dict[str, object]:
    topology = topology_from_pipeline(
        primitives, result, angle_bucket_fn=angle_bucket_name
    )
    primitive_metrics = system_primitive_metrics(primitives, result)
    primary = topology["r8"]
    return {
        "name": name,
        "buckets": buckets or {},
        "topology_macro_f1": primary.overall["macro_f1"],
        "topology_f1": primary.overall["f1"],
        "by_kind": primary.by_kind,
        "by_pair_kind": primary.by_pair_kind,
        "primitive": primitive_metrics,
        "topology": {key: report_to_dict(value) for key, value in topology.items()},
    }


def mean_by_bucket(rows: list[dict[str, object]], bucket_key: str, metric_key: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        buckets = row.get("buckets") or {}
        label = str(buckets.get(bucket_key, "all")) if isinstance(buckets, dict) else "all"
        value = row.get(metric_key)
        if isinstance(value, (int, float)) and not math.isnan(float(value)):
            grouped[label].append(float(value))
    return {key: float(np.mean(values)) for key, values in grouped.items() if values}


def score_model_case(
    name: str,
    primitives: list[TruthPrimitive],
    peaks: list[Peak],
    *,
    pred_overlap: np.ndarray | None = None,
    truth_overlap: np.ndarray | None = None,
    buckets: dict[str, str] | None = None,
) -> dict[str, object]:
    junctions, clearances = collect_truth_relations(primitives)
    report = model_layer_report(
        junctions,
        clearances,
        peaks,
        pred_overlap=pred_overlap,
        truth_overlap=truth_overlap,
    )
    return {
        "name": name,
        "buckets": buckets or {},
        "f1_2px": report.f1_at["2px"]["f1"],
        "type_macro_f1": report.type_macro_f1,
        "near_miss_fp_rate": report.near_miss_fp_rate,
        "overlap_dice": report.overlap_dice,
        "model": report_to_dict(report),
        "near_miss_fp_by_gap": near_miss_fp_by_gap_bucket(clearances, peaks),
    }


def near_miss_fp_by_gap_bucket(
    clearances: list[TruthClearance],
    peaks: list[Peak],
    radius_px: float = JUNCTION_F1_RADIUS_PX,
) -> dict[str, float]:
    grouped: dict[str, list[TruthClearance]] = defaultdict(list)
    for clearance in clearances:
        grouped[gap_bucket_name(abs(clearance.signed_gap))].append(clearance)
    return {
        bucket: near_miss_false_positive_rate(items, peaks, radius_px)
        for bucket, items in grouped.items()
    }


def ablation_configs() -> dict[str, dict[str, object]]:
    """必跑消融：无重墨 head、无 L3、256 vs 384 patch。"""
    return {
        "full": {"include_overlap_head": True, "include_l3": True, "patch_size": 256},
        "no_overlap_head": {"include_overlap_head": False, "include_l3": True, "patch_size": 256},
        "no_l3": {"include_overlap_head": True, "include_l3": False, "patch_size": 256},
        "patch_384": {"include_overlap_head": True, "include_l3": True, "patch_size": 384},
    }
