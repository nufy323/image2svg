"""未配对碎片：已代表则丢，未覆盖墨升级为中心线，不进 residue。"""

from __future__ import annotations

import numpy as np

from experiments.detector_probe.candidates import records_from_pipeline
from experiments.detector_probe.config import build_config
from experiments.detector_probe.detect import (
    detect_lsd,
    pair_edges_into_centerlines,
    promote_unpaired_fragments,
    run_pipeline,
)
from experiments.detector_probe.geometry import TruthSegment
from experiments.detector_probe.metrics import coverage_of_primitive
from experiments.detector_probe.render import blank_canvas, draw_segment


def test_single_stroke_has_no_residue() -> None:
    image = blank_canvas(1024)
    draw_segment(image, (120.0, 512.0), (904.0, 512.0), 3, antialiased=True)
    result = run_pipeline(image)
    records = records_from_pipeline(result)
    primaries = [record for record in records if record.tier == "primary" and record.kind == "line"]
    residues = [record for record in records if record.tier == "residue"]
    assert len(primaries) == 1, len(primaries)
    assert residues == [], residues
    assert not any(record.source == "lsd_unpaired" for record in records)


def test_opposite_edge_does_not_add_parallel_primary() -> None:
    image = blank_canvas(1024)
    draw_segment(image, (120.0, 512.0), (904.0, 512.0), 3, antialiased=True)
    result = run_pipeline(image)
    assert len(result.centerlines_merged) == 1, len(result.centerlines_merged)
    records = records_from_pipeline(result)
    lines = [record for record in records if record.kind == "line"]
    assert len(lines) == 1, lines


def test_thick_stroke_stays_one_primary() -> None:
    image = blank_canvas(1024)
    draw_segment(image, (120.0, 512.0), (904.0, 512.0), 7, antialiased=True)
    result = run_pipeline(image)
    records = records_from_pipeline(result)
    primaries = [record for record in records if record.tier == "primary" and record.kind == "line"]
    assert len(primaries) == 1, len(primaries)
    assert not any(record.tier == "residue" for record in records)


def test_single_side_edge_becomes_midline() -> None:
    image = blank_canvas(1024)
    truth = TruthSegment(stroke_width=3.0, start=(120.0, 512.0), end=(904.0, 512.0))
    draw_segment(image, truth.start, truth.end, 3, antialiased=True)
    config = build_config(image, estimated_stroke_width=3.0)
    edges = detect_lsd(image)
    assert len(edges) >= 1, len(edges)
    one_side = edges[:1]
    centerlines, leftovers, _, conflict = pair_edges_into_centerlines(
        one_side, config, image=image
    )
    assert centerlines == []
    assert leftovers, "单侧边应留下未用碎片"
    promoted, remaining, _, _ = promote_unpaired_fragments(
        leftovers, centerlines, conflict, image, config
    )
    assert len(promoted) == 1, len(promoted)
    assert remaining == []
    coverage = coverage_of_primitive(truth, promoted, [], tolerance=2.0, inked_only=True)
    assert coverage >= 0.9, coverage


def test_short_tick_goes_to_residue() -> None:
    image = blank_canvas(1024)
    draw_segment(image, (120.0, 512.0), (904.0, 512.0), 3, antialiased=True)
    draw_segment(image, (200.0, 200.0), (215.0, 200.0), 3, antialiased=True)
    result = run_pipeline(image)
    records = records_from_pipeline(result)
    residues = [record for record in records if record.tier == "residue"]
    primaries = [record for record in records if record.tier == "primary" and record.kind == "line"]
    assert len(primaries) >= 1, primaries
    assert any(
        record.reject_reason in {"short_stroke", "unpaired_edge"} for record in residues
    ), residues


if __name__ == "__main__":
    test_single_stroke_has_no_residue()
    test_opposite_edge_does_not_add_parallel_primary()
    test_thick_stroke_stays_one_primary()
    test_single_side_edge_becomes_midline()
    test_short_tick_goes_to_residue()
    print("unpaired promotion: ok")
