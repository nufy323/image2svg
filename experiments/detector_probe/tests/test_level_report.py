"""整档聚合、分档阈值边界、每档报告落盘。

构造已知数值的 `MetricsReport`，避免把跑管线的随机性混进阈值判定的测试里。
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

from experiments.detector_probe.level_report import (
    ImageRecord,
    level_inventory_row,
    write_level_report,
)
from experiments.detector_probe.metrics import (
    ArcReport,
    CrossingStageReport,
    DualValue,
    EndpointReport,
    FragmentationReport,
    MetricsReport,
    PairingReport,
    RecallReport,
)
from experiments.detector_probe.scenes import (
    IMAGES_PER_LEVEL,
    graded_levels,
    indexed_name,
    l3_levels,
    qualitative_level,
    seeds_for_level,
)
from experiments.detector_probe.verdict import (
    FRAGMENT_PASS_MULTIPLE,
    GATE_D_FALSE_RATIO,
    GATE_D_RECALL,
    QUANTIZATION_FLOOR_UNITS,
    RecallRole,
    aggregate_reports,
    judge_level,
    recall_role_for,
    tier_for_coordinate,
    tier_for_false,
    tier_for_fragment,
    tier_for_recall,
)

TAUS = (1.0, 2.0, 4.0)


def _dual(value: float) -> DualValue:
    return DualValue(px=value, units=value)


def _crossing(traversal: float = 1.0) -> CrossingStageReport:
    return CrossingStageReport(
        traversal_rate=traversal, break_drift_mean=_dual(0.0), by_angle={}
    )


def _report(
    recall: float = 1.0,
    normal_units: float = 0.2,
    false_ratio: float = 0.0,
    fragments: float = 1.0,
    residual: float = 0.0,
    arc_center_units: float | None = None,
    n_centerlines_merged: int = 10,
    n_circles: int = 0,
) -> MetricsReport:
    return MetricsReport(
        n_truth=10,
        n_truth_segments=10,
        n_truth_arcs=0,
        n_edges=20,
        n_centerlines_paired=n_centerlines_merged,
        n_centerlines_merged=n_centerlines_merged,
        n_circles=n_circles,
        n_unpaired=0,
        unit_scale=1.0,
        recall=[
            RecallReport(
                tau_px=tau,
                tau_units=tau,
                recall_at_90_edges=recall,
                recall_at_90_centerlines=recall,
                coverage_mean_centerlines=recall,
                coverage_median_centerlines=recall,
                coverage_p10_centerlines=recall,
            )
            for tau in TAUS
        ],
        fragmentation=FragmentationReport(
            edge_multiplicity=2.0,
            centerline_fragments_per_segment=fragments,
            residual_mean=residual,
            residual_positive_mean=max(residual, 0.0),
            over_broken_segment_ratio=0.0,
            arc_residue_lines_per_arc=float("nan"),
        ),
        endpoints=EndpointReport(
            normal_abs_mean=_dual(normal_units),
            normal_abs_p90=_dual(normal_units),
            axial_abs_mean=_dual(normal_units),
            axial_abs_p90=_dual(normal_units),
        ),
        crossing_edges=_crossing(0.2),
        crossing_paired=_crossing(0.5),
        crossing_merged=_crossing(0.9),
        pairing=PairingReport(
            unpaired_ratio=0.0,
            false_centerlines_per_truth=false_ratio,
            pairing_ambiguity_rate=0.0,
            edge_spacing_by_width={},
        ),
        quantization_collision_rate=0.0,
        arcs=None
        if arc_center_units is None
        else ArcReport(
            center_error=_dual(arc_center_units),
            radius_error=_dual(0.0),
            path_max=_dual(0.0),
            path_rms=_dual(0.0),
            by_sweep={},
        ),
        circles_before_guards=n_circles,
    )


def test_seeds_for_level_boundaries() -> None:
    assert seeds_for_level(0, 1) == (0,), seeds_for_level(0, 1)
    assert seeds_for_level(7, 3) == (7, 8, 9), seeds_for_level(7, 3)
    for bad_args in ((0, 0), (-1, 5)):
        try:
            seeds_for_level(*bad_args)
        except AssertionError:
            continue
        raise AssertionError(f"seeds_for_level{bad_args} 应该断言失败")


def test_indexed_name_is_zero_padded() -> None:
    assert indexed_name("L0", 0) == "L0_s00", indexed_name("L0", 0)
    assert indexed_name("L0", 19) == "L0_s19", indexed_name("L0", 19)


def test_graded_levels_shape() -> None:
    levels = graded_levels(0, 4)
    assert levels[0][0] == "L0", levels[0][0]
    assert len(levels) == 34, len(levels)
    assert all(len(jobs) == 4 for _, jobs in levels), [len(j) for _, j in levels]
    names = [name for name, _ in levels]
    assert len(set(names)) == len(names), "档名必须唯一"


def test_l3_levels_pair_each_preset_with_every_seed() -> None:
    levels = l3_levels(0, 3)
    assert len(levels) == 7, [name for name, _ in levels]
    for level_name, jobs in levels:
        assert all(job.degradation is not None for job in jobs), level_name
        assert [job.scene.params.seed for job in jobs] == [0, 1, 2], level_name
        assert [job.scene.name for job in jobs] == [
            indexed_name(level_name, index) for index in range(3)
        ], level_name


def test_qualitative_level_is_one_level() -> None:
    name, jobs = qualitative_level()
    assert name == "qualitative", name
    assert len(jobs) == 27, len(jobs)
    assert all(job.degradation is None for job in jobs), name


def test_images_per_level_default_is_twenty() -> None:
    assert IMAGES_PER_LEVEL == 20, IMAGES_PER_LEVEL


def test_recall_role_by_level_name() -> None:
    assert recall_role_for("L0") is RecallRole.BASELINE
    assert recall_role_for("binary_L0") is RecallRole.BASELINE
    assert recall_role_for("L3_jpeg_q40") is RecallRole.GATE_D
    assert recall_role_for("L1_crossing_density_high") is RecallRole.REFERENCE
    assert recall_role_for("L2") is RecallRole.REFERENCE
    assert recall_role_for("qualitative") is RecallRole.REFERENCE


def test_tier_thresholds_are_inclusive() -> None:
    assert tier_for_coordinate(QUANTIZATION_FLOOR_UNITS)[0] == "通过"
    assert tier_for_coordinate(QUANTIZATION_FLOOR_UNITS + 1e-6)[0] == "V-a受损"
    assert tier_for_coordinate(3.0)[0] == "临界"
    assert tier_for_coordinate(3.0 + 1e-6)[0] == "失败"
    assert tier_for_coordinate(float("nan"))[0] == "不适用"

    assert tier_for_false(GATE_D_FALSE_RATIO, guards_applied=True)[0] == "通过"
    assert tier_for_false(GATE_D_FALSE_RATIO + 1e-6, guards_applied=True)[0] == "门D否决"
    assert tier_for_false(2.0, guards_applied=False)[0] == "可修"

    assert tier_for_fragment(FRAGMENT_PASS_MULTIPLE, 22500.0)[0] == "通过"
    assert tier_for_fragment(FRAGMENT_PASS_MULTIPLE + 1e-6, 22500.0)[0] == "可接受"
    assert tier_for_fragment(20.0, 90000.0)[0] == "告警"
    assert tier_for_fragment(float("nan"), 0.0)[0] == "不适用"


def test_gate_d_recall_boundary() -> None:
    """恰好 0.90 且相对 L0 没掉够，不算门 D。"""
    tier, _, triggered = tier_for_recall(GATE_D_RECALL, 0.95, RecallRole.GATE_D)
    assert (tier, triggered) == ("通过", False), (tier, triggered)
    tier, _, triggered = tier_for_recall(
        GATE_D_RECALL - 1e-6, 0.90, RecallRole.GATE_D
    )
    assert (tier, triggered) == ("门D", True), (tier, triggered)
    tier, _, triggered = tier_for_recall(0.80, 0.96, RecallRole.GATE_D)
    assert (tier, triggered) == ("门D", True), "相对 L0 降 0.16 应触发门 D"


def test_baseline_below_threshold_is_not_gate_d() -> None:
    tier, _, triggered = tier_for_recall(0.85, None, RecallRole.BASELINE)
    assert (tier, triggered) == ("L0未达标", False), (tier, triggered)


def test_reference_level_never_gate_d() -> None:
    """L1/L2 是单轴归因，召回再低也不能标成门 D。"""
    tier, _, triggered = tier_for_recall(0.20, 0.95, RecallRole.REFERENCE)
    assert (tier, triggered) == ("参考", False), (tier, triggered)
    verdict = judge_level(
        "L1_crossing_density_high",
        [("a", _report(recall=0.2)), ("b", _report(recall=0.3))],
        RecallRole.REFERENCE,
        l0_recall_mean=0.95,
    )
    assert not verdict.table.gate_d_triggered, verdict.table.rows
    assert verdict.tier_counts["召回率"] == {"参考": 2}, verdict.tier_counts


def test_aggregate_picks_correct_extremes() -> None:
    named = [
        ("a", _report(recall=0.90, normal_units=0.2, false_ratio=0.1, fragments=1.0)),
        ("b", _report(recall=0.70, normal_units=0.9, false_ratio=0.5, fragments=4.0)),
        ("c", _report(recall=0.80, normal_units=0.4, false_ratio=0.3, fragments=2.0)),
    ]
    aggregate = aggregate_reports(named)
    assert aggregate.n_images == 3, aggregate.n_images
    assert abs(aggregate.recall_mean - 0.80) < 1e-9, aggregate.recall_mean
    assert aggregate.recall_min == 0.70, aggregate.recall_min
    assert aggregate.normal_units_max == 0.9, aggregate.normal_units_max
    assert aggregate.false_max == 0.5, aggregate.false_max
    assert abs(aggregate.fragments_mean - 7.0 / 3.0) < 1e-9, aggregate.fragments_mean
    assert aggregate.fragments_max == 4.0, aggregate.fragments_max
    assert aggregate.worst_by_category["召回率"] == "b", aggregate.worst_by_category
    assert aggregate.worst_by_category["坐标精度"] == "b", aggregate.worst_by_category
    assert aggregate.worst_by_category["碎片化"] == "b", aggregate.worst_by_category
    assert abs(aggregate.tokens_mean - 150.0) < 1e-9, aggregate.tokens_mean
    assert abs(aggregate.traversal_merged_mean - 0.9) < 1e-9, aggregate.traversal_merged_mean


def test_aggregate_ignores_nan_and_uses_arc_center_for_coordinate() -> None:
    named = [
        ("a", _report(fragments=float("nan"), arc_center_units=5.0, normal_units=0.2)),
        ("b", _report(fragments=3.0, normal_units=0.3)),
    ]
    aggregate = aggregate_reports(named)
    assert aggregate.fragments_mean == 3.0, aggregate.fragments_mean
    assert aggregate.arc_center_units_mean == 5.0, aggregate.arc_center_units_mean
    # 判定取值 = 逐图 max(法向, 圆心)，即 (5.0 + 0.3) / 2。
    assert abs(aggregate.coordinate_error_units_mean - 2.65) < 1e-9, aggregate
    assert aggregate.coordinate_error_units_max == 5.0, aggregate
    assert math.isnan(aggregate.arc_residue_mean), aggregate.arc_residue_mean


def test_judge_level_requires_l0_baseline_for_gate_d() -> None:
    try:
        judge_level("L3_jpeg_q40", [("a", _report())], RecallRole.GATE_D)
    except AssertionError:
        return
    raise AssertionError("门 D 档缺 L0 对照应该断言失败")


def test_judge_level_counts_tiers_per_image() -> None:
    named = [
        ("a", _report(recall=0.95, normal_units=0.2)),
        ("b", _report(recall=0.60, normal_units=4.0)),
    ]
    verdict = judge_level("L3_jpeg_q40", named, RecallRole.GATE_D, l0_recall_mean=0.95)
    assert verdict.tier_counts["召回率"] == {"通过": 1, "门D": 1}, verdict.tier_counts
    assert verdict.tier_counts["坐标精度"] == {"通过": 1, "失败": 1}, verdict.tier_counts
    assert verdict.table.gate_d_triggered, "均值 0.775 相对 L0 降 0.175，应触发门 D"


def test_write_level_report_lands_md_and_json() -> None:
    named = [("s00", _report(recall=1.0)), ("s01", _report(recall=0.95))]
    records = [
        ImageRecord(
            name=name,
            image_file=f"seed_{index:02d}.png",
            n_primitives=10,
            report=report,
        )
        for index, (name, report) in enumerate(named)
    ]
    verdict = judge_level("L0", named, RecallRole.BASELINE)
    with tempfile.TemporaryDirectory() as tmp:
        level_dir = Path(tmp) / "L0"
        markdown_path, json_path = write_level_report(
            level_dir, verdict, records, {"seed 范围": "0–1"}
        )
        assert markdown_path.exists() and json_path.exists(), (markdown_path, json_path)
        text = markdown_path.read_text(encoding="utf-8")
        assert "# L0" in text, text[:200]
        assert "## 四类失效判定" in text, text[:200]
        assert "seed 范围" in text, text[:200]
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert payload["level"] == "L0", payload["level"]
        assert len(payload["images"]) == 2, payload["images"]
        assert payload["images"][0]["image_file"] == "seed_00.png", payload["images"][0]
        assert payload["aggregate"]["n_images"] == 2, payload["aggregate"]
        assert payload["images"][0]["metrics"]["n_truth"] == 10, payload["images"][0]


def test_inventory_row_carries_tiers_and_conclusion() -> None:
    named = [("s00", _report(recall=1.0)), ("s01", _report(recall=0.95))]
    row = level_inventory_row(judge_level("L0", named, RecallRole.BASELINE))
    assert row["level"] == "L0", row
    assert row["n_images"] == 2, row
    assert abs(row["recall_mean"] - 0.975) < 1e-9, row
    assert row["tiers"]["召回率"] == "通过", row
    assert row["gate_d_triggered"] is False, row
    assert row["conclusion"], row


if __name__ == "__main__":
    test_seeds_for_level_boundaries()
    test_indexed_name_is_zero_padded()
    test_graded_levels_shape()
    test_l3_levels_pair_each_preset_with_every_seed()
    test_qualitative_level_is_one_level()
    test_images_per_level_default_is_twenty()
    test_recall_role_by_level_name()
    test_tier_thresholds_are_inclusive()
    test_gate_d_recall_boundary()
    test_baseline_below_threshold_is_not_gate_d()
    test_reference_level_never_gate_d()
    test_aggregate_picks_correct_extremes()
    test_aggregate_ignores_nan_and_uses_arc_center_for_coordinate()
    test_judge_level_requires_l0_baseline_for_gate_d()
    test_judge_level_counts_tiers_per_image()
    test_write_level_report_lands_md_and_json()
    test_inventory_row_carries_tiers_and_conclusion()
    print("level_report: ok")
