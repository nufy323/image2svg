"""评测口径：一对一匹配、类型混淆、近切 FP、配对 bootstrap。"""

from __future__ import annotations

import numpy as np

from experiments.detector_probe.geometry import CrossingKind
from experiments.junction_unet.eval import (
    greedy_match,
    junction_detection_counts,
    mask_dice_iou,
    near_miss_false_positive_counts,
    near_miss_false_positive_rate,
    paired_bootstrap_ci,
    topology_report,
)
from experiments.junction_unet.geometry_relations import PairKind, TruthClearance, TruthJunction
from experiments.junction_unet.postprocess import Peak


def _junction(x: float, y: float, kind: CrossingKind = CrossingKind.X) -> TruthJunction:
    return TruthJunction(
        point=(x, y),
        kind=kind,
        pair_kind=PairKind.LINE_LINE,
        primitive_indices=(0, 1),
        angle_degrees=90.0,
        endpoint_on=(False, False),
    )


def test_greedy_match_one_to_one() -> None:
    truth = np.array([[10.0, 10.0], [50.0, 50.0]])
    pred = np.array([[10.4, 10.1], [11.0, 10.0], [50.2, 50.1]])
    matched, unmatched_truth, unmatched_pred = greedy_match(truth, pred, radius=2.0)
    assert len(matched) == 2
    assert unmatched_truth == set()
    assert len(unmatched_pred) == 1


def test_topology_type_mismatch_is_not_tp() -> None:
    truth = [_junction(10.0, 10.0, CrossingKind.X)]
    pred = [_junction(10.2, 10.1, CrossingKind.T)]
    report = topology_report(truth, pred, radius_units=4.0)
    assert report.by_kind["X"]["tp"] == 0.0
    assert report.by_kind["X"]["fn"] == 1.0
    assert report.by_kind["T"]["fp"] == 1.0


def test_macro_f1_ignores_absent_kinds() -> None:
    truth = [_junction(10.0, 10.0, CrossingKind.X)]
    pred = [_junction(10.2, 10.1, CrossingKind.X)]
    report = topology_report(truth, pred, radius_units=4.0)
    assert report.overall["macro_f1"] >= 0.99
    assert report.by_kind["T"]["tp"] == 0.0
    assert report.by_kind["T"]["fn"] == 0.0


def test_near_miss_fp_and_overlap_dice() -> None:
    clearances = [
        TruthClearance(
            pair_kind=PairKind.LINE_CIRCLE,
            primitive_indices=(0, 1),
            nearest_on_first=(20.0, 20.0),
            nearest_on_second=(20.0, 22.0),
            signed_gap=2.0,
            reason="near_tangent",
        )
    ]
    far_peaks = [Peak(x=80.0, y=80.0, score=0.9)]
    near_peaks = [Peak(x=20.0, y=21.0, score=0.9)]
    assert near_miss_false_positive_rate(clearances, far_peaks) == 0.0
    assert near_miss_false_positive_rate(clearances, near_peaks) == 1.0
    assert near_miss_false_positive_counts(clearances, far_peaks) == (0, 1)
    assert near_miss_false_positive_counts(clearances, near_peaks) == (1, 1)
    assert near_miss_false_positive_counts([], far_peaks) == (0, 0)
    truth = np.zeros((8, 8), dtype=np.float32)
    pred = np.zeros((8, 8), dtype=np.float32)
    truth[2:5, 2:5] = 1.0
    pred[2:5, 2:6] = 1.0
    dice, iou = mask_dice_iou(pred, truth)
    assert 0.7 < dice < 1.0
    assert 0.5 < iou < dice + 1e-9


def test_paired_bootstrap_recovers_positive_gain() -> None:
    baseline = np.array([0.2, 0.3, 0.25, 0.4])
    experiment = baseline + 0.15
    stats = paired_bootstrap_ci(baseline, experiment, n_bootstrap=200, seed=0)
    assert stats["mean_diff"] > 0.1
    assert stats["ci_low"] > 0.0


def test_score_model_case_and_gap_buckets() -> None:
    from experiments.detector_probe.geometry import TruthSegment
    from experiments.junction_unet.eval import mean_by_bucket, score_model_case

    primitives = [
        TruthSegment(stroke_width=3.0, start=(0.0, 10.0), end=(40.0, 10.0)),
        TruthSegment(stroke_width=3.0, start=(20.0, 0.0), end=(20.0, 40.0)),
    ]
    peaks = [Peak(x=20.0, y=10.0, score=0.9, type_index=0)]
    scored = score_model_case("x", primitives, peaks, buckets={"relation": "line_line_x"})
    assert scored["f1_2px"] >= 0.99
    assert scored["near_miss_fp_rate"] == 0.0
    rows = [
        {"buckets": {"angle_bucket": "5to15"}, "topology_macro_f1": 0.2},
        {"buckets": {"angle_bucket": "5to15"}, "topology_macro_f1": 0.4},
        {"buckets": {"angle_bucket": "60to90"}, "topology_macro_f1": 0.8},
    ]
    by_angle = mean_by_bucket(rows, "angle_bucket", "topology_macro_f1")
    assert abs(by_angle["5to15"] - 0.3) < 1e-9
    assert abs(by_angle["60to90"] - 0.8) < 1e-9
