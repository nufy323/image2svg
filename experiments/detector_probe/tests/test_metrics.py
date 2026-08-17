"""用构造已知答案的样例反查度量口径。"""

from __future__ import annotations

import numpy as np

from experiments.detector_probe.config import build_config
from experiments.detector_probe.detect import Centerline, CircleHypothesis, PipelineResult
from experiments.detector_probe.geometry import TruthArc, TruthSegment
from experiments.detector_probe.metrics import (
    attribute_candidates,
    coverage_of_primitive,
    evaluate,
    recall_at_tau,
)


def _result_with(
    centerlines: list[Centerline],
    n_edges: int = 0,
    image_shape: tuple[int, int] = (1024, 1024),
) -> PipelineResult:
    image = np.full(image_shape, 255, dtype=np.uint8)
    config = build_config(image, estimated_stroke_width=3.0)
    return PipelineResult(
        edges=np.zeros((n_edges, 4), dtype=np.float32),
        unpaired_edges=np.zeros((0, 4), dtype=np.float32),
        unpaired_indices=[],
        centerlines_paired=list(centerlines),
        centerlines_merged=list(centerlines),
        circles=[],
        circles_before_guards=0,
        circle_owned_edge_indices=set(),
        occlusion_merges=0,
        blank_gaps_rejected=0,
        ambiguous_edge_count=0,
        config=config,
        conflict_centerlines=[],
        rejected_circles=[],
    )


def _empty_result(image_shape: tuple[int, int] = (1024, 1024)) -> PipelineResult:
    return _result_with([], image_shape=image_shape)


def _line(x1: float, y1: float, x2: float, y2: float) -> Centerline:
    return Centerline(
        start=np.array([x1, y1], dtype=np.float64),
        end=np.array([x2, y2], dtype=np.float64),
        width_estimate=3.0,
    )


def test_coverage_perfect_match() -> None:
    truth = TruthSegment(stroke_width=3.0, start=(100.0, 200.0), end=(500.0, 200.0))
    candidate = Centerline(
        start=np.array([100.0, 200.0]),
        end=np.array([500.0, 200.0]),
        width_estimate=5.0,
    )
    ratio = coverage_of_primitive(truth, [candidate], [], tolerance=1.0, inked_only=True)
    assert ratio >= 0.99, f"完全重合覆盖率应接近 1，收到 {ratio}"


def test_recall_not_by_endpoints() -> None:
    """碎片化后两端对不上，按覆盖率仍应召回。"""
    truth = TruthSegment(stroke_width=3.0, start=(0.0, 10.0), end=(100.0, 10.0))
    left = Centerline(start=np.array([0.0, 10.0]), end=np.array([48.0, 10.0]), width_estimate=3.0)
    right = Centerline(start=np.array([52.0, 10.0]), end=np.array([100.0, 10.0]), width_estimate=3.0)
    ratio = coverage_of_primitive(truth, [left, right], [], tolerance=1.0, inked_only=True)
    assert ratio >= 0.90, f"两段碎片按覆盖率应召回，收到 {ratio}"


def test_normal_and_axial_split() -> None:
    image = np.full((1024, 1024), 255, dtype=np.uint8)
    config = build_config(image, estimated_stroke_width=3.0)
    truth = TruthSegment(stroke_width=3.0, start=(100.0, 200.0), end=(500.0, 200.0))
    shifted = Centerline(
        start=np.array([102.0, 200.4]),
        end=np.array([498.0, 200.4]),
        width_estimate=5.0,
    )
    result = _empty_result()
    result = PipelineResult(
        edges=np.array([[100, 198, 500, 198], [100, 202, 500, 202]], dtype=np.float32),
        unpaired_edges=np.zeros((0, 4), dtype=np.float32),
        unpaired_indices=[],
        centerlines_paired=[shifted],
        centerlines_merged=[shifted],
        circles=[],
        circles_before_guards=0,
        circle_owned_edge_indices=set(),
        occlusion_merges=0,
        blank_gaps_rejected=0,
        ambiguous_edge_count=0,
        config=config,
        conflict_centerlines=[],
        rejected_circles=[],
    )
    report = evaluate([truth], result)
    assert report.endpoints.normal_abs_mean.px < 0.6
    assert report.endpoints.axial_abs_mean.px >= 1.5
    assert abs(report.unit_scale - 1.0) < 1e-9


def test_unit_scale_on_wide_image() -> None:
    image = np.full((1785, 2526), 255, dtype=np.uint8)
    config = build_config(image, estimated_stroke_width=1.0)
    expected = 1024.0 / 2526.0
    assert abs(config.coordinate_unit_scale - expected) < 1e-9


def test_empty_candidates_zero_recall() -> None:
    truth = TruthSegment(stroke_width=3.0, start=(0.0, 0.0), end=(100.0, 0.0))
    report = evaluate([truth], _empty_result())
    assert recall_at_tau(report, 2.0) == 0.0


def test_fragmentation_clean_line_has_zero_residual() -> None:
    truth = TruthSegment(stroke_width=3.0, start=(100.0, 200.0), end=(500.0, 200.0))
    report = evaluate([truth], _result_with([_line(100.0, 200.0, 500.0, 200.0)]))
    frag = report.fragmentation
    assert frag.centerline_fragments_per_segment == 1.0, frag
    assert frag.residual_mean == 0.0, frag
    assert frag.over_broken_segment_ratio == 0.0, frag


def test_fragmentation_crossing_break_is_expected() -> None:
    """一个 X 交叉把两条线各切成两段，属于几何决定的打断，残差应为 0。"""
    horizontal = TruthSegment(stroke_width=3.0, start=(0.0, 100.0), end=(200.0, 100.0))
    vertical = TruthSegment(stroke_width=3.0, start=(100.0, 0.0), end=(100.0, 200.0))
    candidates = [
        _line(0.0, 100.0, 98.0, 100.0),
        _line(102.0, 100.0, 200.0, 100.0),
        _line(100.0, 0.0, 100.0, 98.0),
        _line(100.0, 102.0, 100.0, 200.0),
    ]
    report = evaluate([horizontal, vertical], _result_with(candidates))
    frag = report.fragmentation
    assert frag.centerline_fragments_per_segment == 2.0, frag
    assert frag.residual_mean == 0.0, frag


def test_fragmentation_dashed_spans_are_expected() -> None:
    """虚线自带的空档不是配对失败，残差应为 0 而不是碎片倍数减一。"""
    truth = TruthSegment(
        stroke_width=3.0,
        start=(0.0, 300.0),
        end=(200.0, 300.0),
        dash_pattern=(40.0, 20.0),
    )
    spans = truth.inked_spans()
    assert len(spans) == 4, spans
    candidates = [_line(start, 300.0, end, 300.0) for start, end in spans]
    report = evaluate([truth], _result_with(candidates))
    frag = report.fragmentation
    assert frag.centerline_fragments_per_segment == 4.0, frag
    assert frag.residual_mean == 0.0, frag


def test_fragmentation_extra_break_shows_up_as_residual() -> None:
    truth = TruthSegment(stroke_width=3.0, start=(0.0, 400.0), end=(300.0, 400.0))
    candidates = [
        _line(0.0, 400.0, 95.0, 400.0),
        _line(105.0, 400.0, 195.0, 400.0),
        _line(205.0, 400.0, 300.0, 400.0),
    ]
    report = evaluate([truth], _result_with(candidates))
    frag = report.fragmentation
    assert frag.residual_mean == 2.0, frag
    assert frag.over_broken_segment_ratio == 1.0, frag


def test_fragmentation_denominator_excludes_arcs() -> None:
    """圆不产出中心线，进了分母会把碎片倍数凭空压小。"""
    segment = TruthSegment(stroke_width=3.0, start=(100.0, 100.0), end=(400.0, 100.0))
    arc = TruthArc(
        stroke_width=3.0,
        center=(512.0, 512.0),
        radius=200.0,
        start_angle_degrees=0.0,
        sweep_angle_degrees=360.0,
    )
    report = evaluate([segment, arc], _result_with([_line(100.0, 100.0, 400.0, 100.0)]))
    frag = report.fragmentation
    assert frag.centerline_fragments_per_segment == 1.0, frag
    assert frag.arc_residue_lines_per_arc == 0.0, frag


def test_arc_residue_lines_do_not_count_as_segment_fragments() -> None:
    arc = TruthArc(
        stroke_width=3.0,
        center=(512.0, 512.0),
        radius=200.0,
        start_angle_degrees=0.0,
        sweep_angle_degrees=360.0,
    )
    segment = TruthSegment(stroke_width=3.0, start=(100.0, 100.0), end=(400.0, 100.0))
    chord = _line(712.0, 502.0, 712.0, 522.0)
    report = evaluate([segment, arc], _result_with([chord]))
    frag = report.fragmentation
    assert frag.centerline_fragments_per_segment == 0.0, frag
    assert frag.arc_residue_lines_per_arc == 1.0, frag


def test_candidate_on_phantom_arc_completion_is_false() -> None:
    """真值只有 90° 弧，落在剩下 270° 虚构圆周上的候选必须判虚假。"""
    arc = TruthArc(
        stroke_width=3.0,
        center=(500.0, 500.0),
        radius=200.0,
        start_angle_degrees=0.0,
        sweep_angle_degrees=90.0,
    )
    phantom = _line(300.0, 490.0, 300.0, 510.0)
    owners = attribute_candidates([phantom], [arc])
    assert owners == [None], owners
    report = evaluate([arc], _result_with([phantom]))
    assert report.pairing.false_centerlines_per_truth == 1.0, report.pairing


def test_ink_occupancy_rejects_line_circle() -> None:
    from experiments.detector_probe.detect import circle_ink_occupancy
    from experiments.detector_probe.render import blank_canvas, draw_segment

    image = blank_canvas(400)
    draw_segment(image, (20.0, 200.0), (380.0, 200.0), 3)
    config = build_config(image, estimated_stroke_width=3.0)
    occupancy = circle_ink_occupancy(
        image, np.array([200.0, 0.0]), 200.0, config, 360.0
    )
    assert occupancy < config.min_circle_ink_occupancy, occupancy


def _result_with_circles(circles: list[CircleHypothesis]) -> PipelineResult:
    image = np.full((1024, 1024), 255, dtype=np.uint8)
    config = build_config(image, estimated_stroke_width=3.0)
    return PipelineResult(
        edges=np.zeros((0, 4), dtype=np.float32),
        unpaired_edges=np.zeros((0, 4), dtype=np.float32),
        unpaired_indices=[],
        centerlines_paired=[],
        centerlines_merged=[],
        circles=list(circles),
        circles_before_guards=len(circles),
        circle_owned_edge_indices=set(),
        occlusion_merges=0,
        blank_gaps_rejected=0,
        ambiguous_edge_count=0,
        config=config,
        conflict_centerlines=[],
        rejected_circles=[],
    )


def test_unmatched_line_does_not_inflate_normal_error() -> None:
    truth = TruthSegment(stroke_width=3.0, start=(100.0, 200.0), end=(500.0, 200.0))
    distant = _line(100.0, 800.0, 500.0, 800.0)
    report = evaluate([truth], _result_with([distant]))
    assert report.endpoints.normal_abs_mean.px == 0.0, report.endpoints
    assert recall_at_tau(report, 2.0) == 0.0


def test_short_arc_does_not_match_distant_full_circle() -> None:
    truth = TruthArc(
        stroke_width=3.0,
        center=(200.0, 200.0),
        radius=40.0,
        start_angle_degrees=-15.0,
        sweep_angle_degrees=30.0,
    )
    distant = CircleHypothesis(
        center=np.array([800.0, 800.0], dtype=np.float64),
        radius=200.0,
        source="synthetic",
        member_edge_indices=(),
        fit_residual=0.1,
        support_px=100,
        sweep_degrees=360.0,
    )
    report = evaluate([truth], _result_with_circles([distant]))
    assert report.arcs is None, report.arcs


def test_arc_report_matches_compatible_circle() -> None:
    truth = TruthArc(
        stroke_width=3.0,
        center=(512.0, 512.0),
        radius=200.0,
        start_angle_degrees=-45.0,
        sweep_angle_degrees=90.0,
    )
    hit = CircleHypothesis(
        center=np.array([513.0, 512.0], dtype=np.float64),
        radius=201.0,
        source="synthetic",
        member_edge_indices=(),
        fit_residual=0.2,
        support_px=40,
        sweep_degrees=90.0,
    )
    report = evaluate([truth], _result_with_circles([hit]))
    assert report.arcs is not None
    assert report.arcs.center_error.px < 5.0, report.arcs.center_error
    assert report.arcs.radius_error.px < 5.0, report.arcs.radius_error


if __name__ == "__main__":
    test_coverage_perfect_match()
    test_recall_not_by_endpoints()
    test_normal_and_axial_split()
    test_unit_scale_on_wide_image()
    test_empty_candidates_zero_recall()
    test_fragmentation_clean_line_has_zero_residual()
    test_fragmentation_crossing_break_is_expected()
    test_fragmentation_dashed_spans_are_expected()
    test_fragmentation_extra_break_shows_up_as_residual()
    test_fragmentation_denominator_excludes_arcs()
    test_arc_residue_lines_do_not_count_as_segment_fragments()
    test_candidate_on_phantom_arc_completion_is_false()
    test_ink_occupancy_rejects_line_circle()
    test_unmatched_line_does_not_inflate_normal_error()
    test_short_arc_does_not_match_distant_full_circle()
    test_arc_report_matches_compatible_circle()
    print("metrics: ok")
