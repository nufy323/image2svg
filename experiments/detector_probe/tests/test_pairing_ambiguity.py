"""配对通用规则：部分重叠切段、墨迹门、多解不独占。定性几何只验收后果。"""

from __future__ import annotations

import math

import numpy as np

from experiments.detector_probe.config import estimate_stroke_width
from experiments.detector_probe.detect import run_pipeline
from experiments.detector_probe.geometry import TruthSegment
from experiments.detector_probe.metrics import evaluate
from experiments.detector_probe.render import blank_canvas, draw_segment


def _draw_truth(primitives: list[TruthSegment]) -> np.ndarray:
    image = blank_canvas(1024)
    for segment in primitives:
        draw_segment(image, segment.start, segment.end, 3, antialiased=True)
    return image


def _near_right_cross() -> list[TruthSegment]:
    half = 312.0
    return [
        TruthSegment(stroke_width=3.0, start=(512.0 - half, 512.0), end=(512.0 + half, 512.0)),
        TruthSegment(stroke_width=3.0, start=(512.0, 512.0 - half), end=(512.0, 512.0 + half)),
    ]


def _small_angle_cross(angle_degrees: float) -> list[TruthSegment]:
    half = 312.0
    rad = math.radians(angle_degrees / 2.0)
    return [
        TruthSegment(stroke_width=3.0, start=(512.0 - half, 512.0), end=(512.0 + half, 512.0)),
        TruthSegment(
            stroke_width=3.0,
            start=(512.0 - half * math.cos(rad), 512.0 - half * math.sin(rad)),
            end=(512.0 + half * math.cos(rad), 512.0 + half * math.sin(rad)),
        ),
    ]


def test_complete_overlap_yields_two_primaries() -> None:
    primitives = _near_right_cross()
    result = run_pipeline(_draw_truth(primitives))
    report = evaluate(primitives, result)
    recall = report.recall[1].recall_at_90_centerlines
    assert len(result.centerlines_merged) >= 2, len(result.centerlines_merged)
    assert recall >= 0.9, recall


def test_partial_overlap_does_not_eat_both_truths() -> None:
    primitives = _small_angle_cross(30.0)
    result = run_pipeline(_draw_truth(primitives))
    report = evaluate(primitives, result)
    recall = report.recall[1].recall_at_90_centerlines
    one_wrong = (
        len(result.centerlines_merged) == 1
        and recall < 0.1
        and report.crossing_merged.traversal_rate > 0.5
    )
    assert not one_wrong, (
        f"一条错中心线吃掉两条真值：merged={len(result.centerlines_merged)} "
        f"recall={recall} traversal={report.crossing_merged.traversal_rate}"
    )
    if len(result.centerlines_merged) == 1:
        direction = result.centerlines_merged[0].direction
        angle = abs(math.degrees(math.atan2(float(direction[1]), float(direction[0]))))
        assert not (5.0 < angle < 10.0), (
            f"不得把角平分线收成唯一 exclusive primary，方向 {angle:.1f}°"
        )


def test_endpoint_on_interior_keeps_own_direction() -> None:
    primitives = [
        TruthSegment(stroke_width=3.0, start=(512.0, 200.0), end=(512.0, 824.0)),
        TruthSegment(stroke_width=3.0, start=(200.0, 200.0), end=(824.0, 200.0)),
    ]
    result = run_pipeline(_draw_truth(primitives))
    candidates = result.centerlines_merged + result.conflict_centerlines
    vertical = [
        line
        for line in candidates
        if abs(float(line.direction[0])) < 0.35
        and abs((float(line.start[0]) + float(line.end[0])) / 2.0 - 512.0) < 4.0
    ]
    assert vertical, (
        f"被落上的竖线应能配出沿自身方向的中心线，"
        f"merged={[(tuple(c.start), tuple(c.end)) for c in result.centerlines_merged]}"
    )


def test_stroke_width_uses_shortest_cross_section() -> None:
    axis_image = blank_canvas(1024)
    draw_segment(axis_image, (120.0, 512.0), (904.0, 512.0), 3, antialiased=True)
    axis_width = estimate_stroke_width(axis_image)
    assert abs(axis_width - 3.0) <= 2.0, axis_width
    rad = math.radians(15.0)
    shallow_image = blank_canvas(1024)
    draw_segment(
        shallow_image,
        (512.0 - 300.0 * math.cos(rad), 512.0 - 300.0 * math.sin(rad)),
        (512.0 + 300.0 * math.cos(rad), 512.0 + 300.0 * math.sin(rad)),
        3,
        antialiased=True,
    )
    shallow_width = estimate_stroke_width(shallow_image)
    assert shallow_width <= 6.0, (
        f"浅角投影不得抬高线宽估计，收到 {shallow_width}"
    )


def test_corner_stays_two_centerlines() -> None:
    primitives = [
        TruthSegment(stroke_width=3.0, start=(300.0, 300.0), end=(300.0, 750.0)),
        TruthSegment(stroke_width=3.0, start=(300.0, 750.0), end=(750.0, 750.0)),
    ]
    result = run_pipeline(_draw_truth(primitives))
    report = evaluate(primitives, result)
    assert report.recall[1].recall_at_90_centerlines >= 0.9, report.recall[1]
    assert len(result.centerlines_merged) == 2, len(result.centerlines_merged)


if __name__ == "__main__":
    test_complete_overlap_yields_two_primaries()
    test_partial_overlap_does_not_eat_both_truths()
    test_endpoint_on_interior_keeps_own_direction()
    test_stroke_width_uses_shortest_cross_section()
    test_corner_stays_two_centerlines()
    print("pairing ambiguity: ok")
