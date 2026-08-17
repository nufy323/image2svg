"""圆质量门：占用率且连续段；只有存活圆才能扣边。"""

from __future__ import annotations

import numpy as np

from experiments.detector_probe.candidates import records_from_pipeline
from experiments.detector_probe.config import build_config
from experiments.detector_probe.detect import (
    CircleHypothesis,
    PipelineResult,
    assign_edges_to_circles,
    circle_ink_occupancy,
    circle_longest_ink_run_ratio,
    detect_lsd,
    merge_concentric_circles,
    run_pipeline,
)
from experiments.detector_probe.geometry import TruthArc, TruthSegment
from experiments.detector_probe.metrics import coverage_of_primitive, evaluate, recall_at_tau
from experiments.detector_probe.render import blank_canvas, draw_circle, draw_segment
from experiments.detector_probe.scenes import l0_scene


def _rectangle_frame() -> np.ndarray:
    image = blank_canvas(600)
    draw_segment(image, (80.0, 80.0), (520.0, 80.0), 3)
    draw_segment(image, (520.0, 80.0), (520.0, 520.0), 3)
    draw_segment(image, (520.0, 520.0), (80.0, 520.0), 3)
    draw_segment(image, (80.0, 520.0), (80.0, 80.0), 3)
    return image


def test_closed_frame_does_not_keep_half_canvas_circle() -> None:
    image = _rectangle_frame()
    result = run_pipeline(image)
    giants = [circle for circle in result.circles if circle.radius > 150.0]
    assert giants == [], f"闭合框不应留下半幅级存活圆，收到 {[c.radius for c in giants]}"
    edges = detect_lsd(image)
    assert len(result.circle_owned_edge_indices) < max(1, len(edges) // 2), (
        f"直线边被扣光了：owned={len(result.circle_owned_edge_indices)} edges={len(edges)}"
    )


def test_full_circle_passes_occupancy_and_run() -> None:
    image = blank_canvas(1024)
    draw_circle(image, (512.0, 512.0), 200.0, 3)
    config = build_config(image, estimated_stroke_width=3.0)
    occupancy = circle_ink_occupancy(
        image, np.array([512.0, 512.0]), 200.0, config, 360.0
    )
    run_ratio = circle_longest_ink_run_ratio(
        image, np.array([512.0, 512.0]), 200.0, config, 360.0
    )
    assert occupancy >= config.min_circle_ink_occupancy, occupancy
    assert run_ratio >= config.min_circle_ink_run_ratio, run_ratio
    result = run_pipeline(image)
    assert any(abs(circle.radius - 200.0) < 8.0 for circle in result.circles), (
        f"整圆应进 circles，收到 {[(c.center, c.radius) for c in result.circles]}"
    )


def test_sparse_hits_rejected_and_not_owned() -> None:
    image = _rectangle_frame()
    config = build_config(image, estimated_stroke_width=3.0)
    center = np.array([300.0, 300.0], dtype=np.float64)
    radius = 220.0
    occupancy = circle_ink_occupancy(image, center, radius, config, 360.0)
    run_ratio = circle_longest_ink_run_ratio(image, center, radius, config, 360.0)
    assert occupancy < 0.5 or run_ratio < config.min_circle_ink_run_ratio
    rejected = CircleHypothesis(
        center=center,
        radius=radius,
        source="synthetic",
        member_edge_indices=(),
        fit_residual=1.0,
        support_px=20,
        reject_reason="continuity" if run_ratio < config.min_circle_ink_run_ratio else "occupancy",
        occupancy=occupancy,
        longest_ink_run_ratio=run_ratio,
    )
    edges = detect_lsd(image)
    owned = assign_edges_to_circles(edges, [], config)
    assert owned == set()
    result = PipelineResult(
        edges=edges,
        unpaired_edges=np.zeros((0, 4), dtype=np.float32),
        unpaired_indices=[],
        centerlines_paired=[],
        centerlines_merged=[],
        circles=[],
        circles_before_guards=1,
        circle_owned_edge_indices=set(),
        occlusion_merges=0,
        blank_gaps_rejected=0,
        ambiguous_edge_count=0,
        config=config,
        conflict_centerlines=[],
        rejected_circles=[rejected],
    )
    records = records_from_pipeline(result)
    conflict = [record for record in records if record.tier == "conflict"]
    assert len(conflict) == 1, conflict
    assert conflict[0].reject_reason in {"occupancy", "continuity"}


def test_near_duplicate_circles_keep_one() -> None:
    image = blank_canvas(1024)
    config = build_config(image, estimated_stroke_width=3.0)
    first = CircleHypothesis(
        center=np.array([512.0, 512.0], dtype=np.float64),
        radius=100.0,
        source="a",
        member_edge_indices=(),
        fit_residual=0.1,
        support_px=80,
    )
    second = CircleHypothesis(
        center=np.array([512.2, 511.8], dtype=np.float64),
        radius=100.36,
        source="b",
        member_edge_indices=(),
        fit_residual=0.2,
        support_px=40,
    )
    merged = merge_concentric_circles([first, second], config)
    assert len(merged) == 1, merged
    assert abs(merged[0].radius - 100.0) < 0.5, merged[0].radius


def test_l0_hard_seeds_circle_coverage_and_recall() -> None:
    recalls: list[float] = []
    for seed in (3, 5, 8, 18):
        scene = l0_scene(seed=seed)
        result = run_pipeline(scene.render())
        circles = [(circle.center, circle.radius) for circle in result.circles]
        for primitive in scene.primitives:
            if isinstance(primitive, TruthArc):
                coverage = coverage_of_primitive(
                    primitive, result.centerlines_merged, circles, 2.0, True
                )
                assert coverage >= 0.90, f"seed={seed} 圆覆盖 {coverage:.3f}"
            if isinstance(primitive, TruthSegment):
                paired = coverage_of_primitive(
                    primitive, result.centerlines_paired, [], 2.0, True
                )
                merged = coverage_of_primitive(
                    primitive, result.centerlines_merged, circles, 2.0, True
                )
                assert merged + 0.02 >= paired, (
                    f"seed={seed} 合并后覆盖下降 {paired:.3f} → {merged:.3f}"
                )
        report = evaluate(scene.primitives, result)
        recalls.append(recall_at_tau(report, 2.0))
    assert float(np.mean(recalls)) >= 0.90, recalls


if __name__ == "__main__":
    test_closed_frame_does_not_keep_half_canvas_circle()
    test_full_circle_passes_occupancy_and_run()
    test_sparse_hits_rejected_and_not_owned()
    test_near_duplicate_circles_keep_one()
    test_l0_hard_seeds_circle_coverage_and_recall()
    print("circle guards: ok")
