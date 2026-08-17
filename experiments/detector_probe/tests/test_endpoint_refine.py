"""沿轴墨迹延伸：跟着墨走，不跨空档，法向变宽则停。"""

from __future__ import annotations

import numpy as np

from experiments.detector_probe.config import build_config
from experiments.detector_probe.detect import (
    Centerline,
    refine_centerline_by_ink,
    run_pipeline,
)
from experiments.detector_probe.geometry import unit_direction
from experiments.detector_probe.render import blank_canvas, draw_dashed_segment, draw_segment


def _axial_shortfall(
    truth_start: tuple[float, float],
    truth_end: tuple[float, float],
    line: Centerline,
) -> float:
    origin = np.array(truth_start, dtype=np.float64)
    finish = np.array(truth_end, dtype=np.float64)
    direction = unit_direction(origin, finish)
    length = float(np.linalg.norm(finish - origin))
    first = float((line.start - origin) @ direction)
    second = float((line.end - origin) @ direction)
    low, high = (first, second) if first <= second else (second, first)
    return max(0.0, low) + max(0.0, length - high)


def _overshoot(
    truth_start: tuple[float, float],
    truth_end: tuple[float, float],
    line: Centerline,
) -> float:
    origin = np.array(truth_start, dtype=np.float64)
    finish = np.array(truth_end, dtype=np.float64)
    direction = unit_direction(origin, finish)
    length = float(np.linalg.norm(finish - origin))
    first = float((line.start - origin) @ direction)
    second = float((line.end - origin) @ direction)
    low, high = (first, second) if first <= second else (second, first)
    return max(0.0, -low) + max(0.0, high - length)


def test_single_stroke_extends_toward_truth() -> None:
    truth = (120.0, 512.0), (904.0, 512.0)
    image = blank_canvas(1024)
    draw_segment(image, truth[0], truth[1], 3, antialiased=True)
    config = build_config(image, estimated_stroke_width=3.0)
    shortened = Centerline(
        start=np.array([140.0, 512.0], dtype=np.float64),
        end=np.array([880.0, 512.0], dtype=np.float64),
        width_estimate=3.0,
    )
    before = _axial_shortfall(truth[0], truth[1], shortened)
    refined = refine_centerline_by_ink(image, shortened, config)
    after = _axial_shortfall(truth[0], truth[1], refined)
    assert after < before - 5.0, f"精修应明显补长，{before:.1f} → {after:.1f}"
    assert after <= 4.0, f"灰阶精修后沿轴短边应到个位数像素，收到 {after:.1f}"
    assert _overshoot(truth[0], truth[1], refined) <= 5.0, (
        f"不得越过真值超过抗锯齿余量，收到 {_overshoot(truth[0], truth[1], refined):.2f}"
    )


def test_dashed_gap_not_bridged() -> None:
    image = blank_canvas(1024)
    draw_dashed_segment(
        image, (100.0, 512.0), (900.0, 512.0), 3, (40.0, 20.0, 8.0, 20.0)
    )
    result = run_pipeline(image)
    assert len(result.centerlines_merged) >= 4, (
        f"点划线空档不得被接成少数实线，收到 {len(result.centerlines_merged)}"
    )
    assert result.blank_gaps_rejected >= 1 or len(result.centerlines_merged) >= 8


def test_abutting_stroke_stops_at_wider_ink() -> None:
    image = blank_canvas(1024)
    draw_segment(image, (512.0, 200.0), (512.0, 824.0), 3, antialiased=True)
    draw_segment(image, (200.0, 200.0), (824.0, 200.0), 3, antialiased=True)
    config = build_config(image, estimated_stroke_width=3.0)
    stem = Centerline(
        start=np.array([512.0, 220.0], dtype=np.float64),
        end=np.array([512.0, 800.0], dtype=np.float64),
        width_estimate=3.0,
    )
    refined = refine_centerline_by_ink(image, stem, config)
    top_y = min(float(refined.start[1]), float(refined.end[1]))
    assert top_y >= 200.0 - 6.0, f"不得穿过横梁，顶 y={top_y:.1f}"
    assert abs(refined.direction[0]) < 0.2, "不得沿横梁拐弯"


def test_endpoint_extends_past_old_32px_cap() -> None:
    truth = (120.0, 512.0), (904.0, 512.0)
    image = blank_canvas(1024)
    draw_segment(image, truth[0], truth[1], 3, antialiased=True)
    config = build_config(image, estimated_stroke_width=3.0)
    shortened = Centerline(
        start=np.array([160.0, 512.0], dtype=np.float64),
        end=np.array([880.0, 512.0], dtype=np.float64),
        width_estimate=3.0,
    )
    before = _axial_shortfall(truth[0], truth[1], shortened)
    assert before > 32.0, before
    refined = refine_centerline_by_ink(image, shortened, config)
    after = _axial_shortfall(truth[0], truth[1], refined)
    assert after <= 4.0, f"40px 缺口应补到个位数像素，收到 {after:.1f}"
    assert _overshoot(truth[0], truth[1], refined) <= 5.0


if __name__ == "__main__":
    test_single_stroke_extends_toward_truth()
    test_dashed_gap_not_bridged()
    test_abutting_stroke_stops_at_wider_ink()
    test_endpoint_extends_past_old_32px_cap()
    print("endpoint refine: ok")
