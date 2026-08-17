"""密集平行线：夹缝中心线不得作为唯一 primary。"""

from __future__ import annotations

from experiments.detector_probe.config import build_config
from experiments.detector_probe.detect import (
    _pair_distance,
    _slab_has_white_gutter,
    detect_lsd,
    run_pipeline,
)
from experiments.detector_probe.render import blank_canvas, draw_segment
from experiments.detector_probe.scenes import qualitative_scenes

STROKE_WIDTH = 3


def _two_horizontals(spacing: float, antialiased: bool = True):
    first_y = 500.0
    second_y = first_y + spacing
    image = blank_canvas(1024)
    draw_segment(image, (120.0, first_y), (904.0, first_y), STROKE_WIDTH, antialiased=antialiased)
    draw_segment(image, (120.0, second_y), (904.0, second_y), STROKE_WIDTH, antialiased=antialiased)
    return image, first_y, second_y


def test_slab_flags_outer_pair_as_gutter() -> None:
    image, first_y, second_y = _two_horizontals(3.0 * STROKE_WIDTH)
    edges = detect_lsd(image)
    assert len(edges) >= 4, len(edges)
    config = build_config(image)
    starts = [edges[index, 0:2].astype(float) for index in range(len(edges))]
    ends = [edges[index, 2:4].astype(float) for index in range(len(edges))]
    gutter_hits = 0
    same_stroke_hits = 0
    for first in range(len(edges)):
        for second in range(first + 1, len(edges)):
            distance = _pair_distance(
                starts[first], ends[first], starts[second], ends[second], config
            )
            if distance is None:
                continue
            gutter = _slab_has_white_gutter(
                image,
                starts[first],
                ends[first],
                starts[second],
                ends[second],
                config.ink_threshold,
            )
            if gutter:
                gutter_hits += 1
            elif abs(distance - float(STROKE_WIDTH)) < 4.0:
                same_stroke_hits += 1
    assert gutter_hits >= 1, "外侧夹缝对应的条带应被标成 gutter"
    assert same_stroke_hits >= 1, "同笔画条带不得被标成 gutter"


def test_close_parallels_do_not_keep_gutter_as_only_primary() -> None:
    for factor in (1.5, 2.0, 3.0):
        spacing = factor * STROKE_WIDTH
        image, first_y, second_y = _two_horizontals(spacing)
        gutter_y = 0.5 * (first_y + second_y)
        n_edges = len(detect_lsd(image))
        result = run_pipeline(image)
        primaries = result.centerlines_merged
        if n_edges < 4:
            continue
        if len(primaries) == 1:
            mid_y = 0.5 * (float(primaries[0].start[1]) + float(primaries[0].end[1]))
            assert abs(mid_y - gutter_y) > 1.0, (
                f"factor={factor}: 夹缝中心线不得作为唯一 primary，"
                f"mid_y={mid_y:.2f} gutter={gutter_y:.2f}"
            )
        near_truth = [
            line
            for line in primaries
            if abs(0.5 * (float(line.start[1]) + float(line.end[1])) - first_y) < 2.5
            or abs(0.5 * (float(line.start[1]) + float(line.end[1])) - second_y) < 2.5
        ]
        assert len(near_truth) >= 2, (
            f"factor={factor}: 可分离平行线应各有一条 primary，"
            f"merged={[(round(float(0.5*(c.start[1]+c.end[1])),2), round(c.width_estimate,2)) for c in primaries]}"
        )


def test_dense_hatch_does_not_keep_cross_stroke_as_only_primary() -> None:
    spacing = 4.5
    image = blank_canvas(1024)
    truth_ys = [400.0 + index * spacing for index in range(8)]
    for y in truth_ys:
        draw_segment(image, (120.0, y), (904.0, y), STROKE_WIDTH, antialiased=True)
    result = run_pipeline(image)
    primaries = result.centerlines_merged
    assert primaries, "密集平行线应产出中心线"
    blob_center = 0.5 * (truth_ys[0] + truth_ys[-1])
    if len(primaries) == 1:
        mid_y = 0.5 * (float(primaries[0].start[1]) + float(primaries[0].end[1]))
        assert abs(mid_y - blob_center) > 2.0, (
            f"跨笔画假配对不得作为唯一 primary，mid_y={mid_y:.2f} blob={blob_center:.2f}"
        )
    matched = 0
    for y in (truth_ys[0], truth_ys[-1], truth_ys[len(truth_ys) // 2]):
        if any(
            abs(0.5 * (float(line.start[1]) + float(line.end[1])) - y) < 2.5
            for line in primaries
        ):
            matched += 1
    assert matched >= 2, (
        f"单边中心线应落到外缘真值上，matched={matched} "
        f"ys={[round(0.5 * (float(c.start[1]) + float(c.end[1])), 2) for c in primaries]}"
    )


def test_isolated_stroke_still_one_primary() -> None:
    image = blank_canvas(1024)
    draw_segment(image, (120.0, 512.0), (904.0, 512.0), STROKE_WIDTH, antialiased=True)
    result = run_pipeline(image)
    assert len(result.centerlines_merged) == 1, result.centerlines_merged


def test_acute_cross_still_emits_primaries() -> None:
    scene = next(item for item in qualitative_scenes() if item.name == "qual_x_15")
    result = run_pipeline(scene.render())
    assert len(result.centerlines_merged) >= 2, len(result.centerlines_merged)


if __name__ == "__main__":
    test_slab_flags_outer_pair_as_gutter()
    test_close_parallels_do_not_keep_gutter_as_only_primary()
    test_dense_hatch_does_not_keep_cross_stroke_as_only_primary()
    test_isolated_stroke_still_one_primary()
    test_acute_cross_still_emits_primaries()
    print("parallel gutter: ok")
