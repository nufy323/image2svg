"""后处理：NMS、线臂拟合、解析交切点、低置信回退、冲突保留。"""

from __future__ import annotations

import numpy as np

from experiments.detector_probe.geometry import CrossingKind, TruthArc, TruthSegment
from experiments.detector_probe.render import render_primitives
from experiments.junction_unet.geometry_relations import PairKind, collect_truth_relations
from experiments.junction_unet.oracle import (
    hints_from_junctions,
    pipeline_from_truth_primitives,
    run_oracle_hint_pipeline,
)
from experiments.junction_unet.postprocess import (
    JunctionHint,
    adaptive_peak_threshold,
    apply_junction_hints,
    component_centroid_peaks,
    decode_peaks,
    nms_peaks,
    predicted_junctions_from_result,
    reconstruct_line_pair,
)
from experiments.detector_probe.detect import run_pipeline
from experiments.junction_unet.eval import topology_from_pipeline


def test_nms_keeps_separated_peaks_and_suppresses_neighbors() -> None:
    heatmap = np.zeros((32, 32), dtype=np.float32)
    heatmap[8, 8] = 0.9
    heatmap[8, 9] = 0.8
    heatmap[24, 24] = 0.7
    peaks = nms_peaks(heatmap, threshold=0.35, radius=3.0)
    assert len(peaks) == 2
    points = {(round(peak.x), round(peak.y)) for peak in peaks}
    assert (8, 8) in points
    assert (24, 24) in points


def test_adaptive_peak_threshold_uses_max_and_floor() -> None:
    sharp = np.zeros((16, 16), dtype=np.float32)
    sharp[8, 8] = 0.8
    assert abs(adaptive_peak_threshold(sharp) - 0.4) < 1e-6
    flat = np.full((16, 16), 0.3, dtype=np.float32)
    assert abs(adaptive_peak_threshold(flat) - 0.2) < 1e-6


def test_default_peak_cutoff_is_absolute_high() -> None:
    heatmap = np.zeros((16, 16), dtype=np.float32)
    heatmap[8, 8] = 0.95
    heatmap[4, 4] = 0.5
    centroid_peaks = component_centroid_peaks(heatmap)
    assert len(centroid_peaks) == 1
    assert (round(centroid_peaks[0].x), round(centroid_peaks[0].y)) == (8, 8)
    nms = nms_peaks(heatmap)
    assert len(nms) == 1
    assert (round(nms[0].x), round(nms[0].y)) == (8, 8)


def test_nms_ink_mask_drops_background_corners() -> None:
    heatmap = np.zeros((16, 16), dtype=np.float32)
    heatmap[0, 0] = 0.9
    heatmap[8, 8] = 0.8
    ink_mask = np.zeros((16, 16), dtype=bool)
    ink_mask[8, 8] = True
    peaks = nms_peaks(heatmap, threshold=0.35, ink_mask=ink_mask)
    assert len(peaks) == 1
    assert (round(peaks[0].x), round(peaks[0].y)) == (8, 8)


def test_component_centroid_merges_connected_ridge() -> None:
    heatmap = np.zeros((32, 32), dtype=np.float32)
    heatmap[10, 8:17] = 0.6
    heatmap[10, 10] = 0.99
    heatmap[10, 14] = 0.98
    peaks = component_centroid_peaks(heatmap, threshold=0.5)
    assert len(peaks) == 1
    assert 10.0 <= peaks[0].x <= 14.0
    assert abs(peaks[0].y - 10.0) < 1e-6


def test_component_centroid_keeps_separated_blobs() -> None:
    heatmap = np.zeros((32, 32), dtype=np.float32)
    heatmap[8, 8] = 0.9
    heatmap[24, 24] = 0.7
    peaks = component_centroid_peaks(heatmap, threshold=0.35)
    assert len(peaks) == 2
    points = {(round(peak.x), round(peak.y)) for peak in peaks}
    assert (8, 8) in points
    assert (24, 24) in points


def test_component_centroid_ink_mask_drops_background_corners() -> None:
    heatmap = np.zeros((16, 16), dtype=np.float32)
    heatmap[0, 0] = 0.9
    heatmap[8, 8] = 0.8
    ink_mask = np.zeros((16, 16), dtype=bool)
    ink_mask[8, 8] = True
    peaks = component_centroid_peaks(heatmap, threshold=0.35, ink_mask=ink_mask)
    assert len(peaks) == 1
    assert (round(peaks[0].x), round(peaks[0].y)) == (8, 8)


def test_centroid_nms_suppresses_nearby_satellite() -> None:
    heatmap = np.zeros((32, 32), dtype=np.float32)
    heatmap[8, 8] = 0.99
    heatmap[8, 16] = 0.95
    heatmap[24, 24] = 0.93
    peaks = decode_peaks(heatmap, mode="centroid_nms", threshold=0.9, nms_radius=10.0)
    assert len(peaks) == 2
    points = {(round(peak.x), round(peak.y)) for peak in peaks}
    assert (8, 8) in points
    assert (24, 24) in points
    assert (16, 8) not in points


def test_reconstruct_line_pair_recovers_right_angle_x() -> None:
    primitives = [
        TruthSegment(stroke_width=3.0, start=(20.0, 128.0), end=(236.0, 128.0)),
        TruthSegment(stroke_width=3.0, start=(128.0, 20.0), end=(128.0, 236.0)),
    ]
    image = render_primitives(primitives, canvas_width=256, canvas_height=256, antialiased=True)
    junctions, _ = collect_truth_relations(primitives)
    assert len(junctions) == 1
    hint = JunctionHint(
        point=junctions[0].point,
        kind=CrossingKind.X,
        pair_kind=PairKind.LINE_LINE,
        confidence=1.0,
        overlap_radius=12.0,
    )
    reconstructed = reconstruct_line_pair(image, hint, width_estimate=3.0)
    assert reconstructed is not None
    lines, residual = reconstructed
    assert len(lines) == 2
    assert residual <= 2.0
    predicted = pipeline_from_truth_primitives(
        [
            TruthSegment(
                stroke_width=3.0,
                start=(float(line.start[0]), float(line.start[1])),
                end=(float(line.end[0]), float(line.end[1])),
            )
            for line in lines
        ],
        image,
    )
    reports = topology_from_pipeline(primitives, predicted)
    assert reports["r4"].overall["f1"] >= 0.99
    assert reports["r4"].by_kind["X"]["f1"] >= 0.99


def test_line_circle_solver_rejects_arc_extension() -> None:
    primitives = [
        TruthSegment(stroke_width=3.0, start=(20.0, 128.0), end=(236.0, 128.0)),
        TruthArc(
            stroke_width=3.0,
            center=(128.0, 128.0),
            radius=48.0,
            start_angle_degrees=0.0,
            sweep_angle_degrees=90.0,
        ),
    ]
    image = render_primitives(primitives, canvas_width=256, antialiased=True)
    result = pipeline_from_truth_primitives(primitives, image)
    predicted = predicted_junctions_from_result(result)
    assert len(predicted) == 1
    assert predicted[0].pair_kind == PairKind.LINE_ARC
    assert abs(predicted[0].point[0] - 176.0) < 1.5


def test_low_confidence_hint_falls_back() -> None:
    primitives = [
        TruthSegment(stroke_width=3.0, start=(20.0, 128.0), end=(236.0, 128.0)),
        TruthSegment(stroke_width=3.0, start=(128.0, 20.0), end=(128.0, 236.0)),
    ]
    image = render_primitives(primitives, canvas_width=256, antialiased=True)
    baseline = run_pipeline(image)
    hint = JunctionHint(
        point=(128.0, 128.0),
        kind=CrossingKind.X,
        pair_kind=PairKind.LINE_LINE,
        confidence=0.01,
        overlap_radius=12.0,
    )
    refined = apply_junction_hints(image, baseline, [hint], confidence_min=0.25)
    assert len(refined.centerlines_merged) == len(baseline.centerlines_merged)
    for left, right in zip(refined.centerlines_merged, baseline.centerlines_merged):
        assert np.allclose(left.start, right.start)
        assert np.allclose(left.end, right.end)


def test_conflict_keeps_original_when_too_many_lines() -> None:
    primitives = [
        TruthSegment(stroke_width=3.0, start=(20.0, 128.0), end=(236.0, 128.0)),
        TruthSegment(stroke_width=3.0, start=(128.0, 20.0), end=(128.0, 236.0)),
        TruthSegment(stroke_width=3.0, start=(40.0, 40.0), end=(216.0, 216.0)),
        TruthSegment(stroke_width=3.0, start=(40.0, 216.0), end=(216.0, 40.0)),
        TruthSegment(stroke_width=3.0, start=(64.0, 20.0), end=(192.0, 236.0)),
    ]
    image = render_primitives(primitives, canvas_width=256, antialiased=True)
    result = pipeline_from_truth_primitives(primitives, image)
    hint = JunctionHint(
        point=(128.0, 128.0),
        kind=CrossingKind.X,
        pair_kind=PairKind.LINE_LINE,
        confidence=1.0,
        overlap_radius=12.0,
    )
    refined = apply_junction_hints(image, result, [hint])
    assert len(refined.conflict_centerlines) >= 1 or len(refined.centerlines_merged) >= 2
