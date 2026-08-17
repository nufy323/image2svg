"""几何关系单测：直线-圆/弧 0/1/2 交点、切点、弧端点、延长圆假交点、gap 边界。"""

from __future__ import annotations

import math

from experiments.detector_probe.geometry import CrossingKind, TruthArc, TruthSegment
from experiments.junction_unet.geometry_relations import (
    PairKind,
    collect_truth_relations,
    is_angle_on_arc,
    line_circle_hits,
    signed_line_circle_gap,
)


def _horizontal(y: float, x0: float = 0.0, x1: float = 200.0, width: float = 3.0) -> TruthSegment:
    return TruthSegment(stroke_width=width, start=(x0, y), end=(x1, y))


def _circle(
    center: tuple[float, float] = (100.0, 100.0),
    radius: float = 50.0,
    start: float = 0.0,
    sweep: float = 360.0,
) -> TruthArc:
    return TruthArc(
        stroke_width=3.0,
        center=center,
        radius=radius,
        start_angle_degrees=start,
        sweep_angle_degrees=sweep,
    )


def test_line_circle_two_intersections() -> None:
    segment = _horizontal(100.0)
    arc = _circle()
    hits = line_circle_hits(segment, arc)
    assert len(hits) == 2, hits
    xs = sorted(hit.point[0] for hit in hits)
    assert abs(xs[0] - 50.0) < 1e-6
    assert abs(xs[1] - 150.0) < 1e-6
    assert all(hit.on_segment and hit.on_arc and not hit.is_tangent for hit in hits)
    junctions, clearances = collect_truth_relations([segment, arc])
    assert len(junctions) == 2
    assert all(item.kind == CrossingKind.X for item in junctions)
    assert all(item.pair_kind == PairKind.LINE_CIRCLE for item in junctions)
    assert clearances == []


def test_line_circle_tangent() -> None:
    segment = _horizontal(50.0)
    arc = _circle()
    hits = line_circle_hits(segment, arc)
    assert len(hits) == 1
    assert hits[0].is_tangent
    assert abs(hits[0].point[0] - 100.0) < 1e-6
    assert abs(hits[0].point[1] - 50.0) < 1e-6
    junctions, _ = collect_truth_relations([segment, arc])
    assert len(junctions) == 1
    assert junctions[0].kind == CrossingKind.TANGENT
    assert abs(signed_line_circle_gap(segment, arc)) < 1e-6


def test_line_circle_zero_intersections() -> None:
    segment = _horizontal(10.0)
    arc = _circle()
    assert line_circle_hits(segment, arc) == []
    junctions, _ = collect_truth_relations([segment, arc])
    assert junctions == []


def test_gap_zero_is_tangent_gap_eps_is_clearance() -> None:
    arc = _circle()
    touching = _horizontal(50.0)
    junctions, clearances = collect_truth_relations([touching, arc])
    assert len(junctions) == 1
    assert junctions[0].kind == CrossingKind.TANGENT
    assert clearances == []

    epsilon = 0.75
    separated = _horizontal(50.0 - epsilon)
    junctions, clearances = collect_truth_relations([separated, arc])
    assert junctions == []
    assert len(clearances) == 1
    assert clearances[0].reason in {"near_tangent", "near_miss"}
    assert clearances[0].signed_gap > 0.0
    assert abs(abs(clearances[0].signed_gap) - epsilon) < 0.1


def test_line_circle_endpoint_contact_is_t() -> None:
    arc = _circle()
    segment = TruthSegment(stroke_width=3.0, start=(0.0, 100.0), end=(50.0, 100.0))
    junctions, _ = collect_truth_relations([segment, arc])
    assert len(junctions) == 1
    assert junctions[0].kind == CrossingKind.T
    assert True in junctions[0].endpoint_on


def test_line_arc_keeps_on_arc_and_rejects_extension() -> None:
    arc = _circle(start=0.0, sweep=90.0)
    segment = _horizontal(100.0)
    hits = line_circle_hits(segment, arc)
    assert len(hits) == 2
    on_arc = [hit for hit in hits if hit.on_arc]
    off_arc = [hit for hit in hits if not hit.on_arc]
    assert len(on_arc) == 1
    assert abs(on_arc[0].point[0] - 150.0) < 1e-6
    assert len(off_arc) == 1
    assert abs(off_arc[0].point[0] - 50.0) < 1e-6
    junctions, clearances = collect_truth_relations([segment, arc])
    assert len(junctions) == 1
    assert junctions[0].pair_kind == PairKind.LINE_ARC
    assert abs(junctions[0].point[0] - 150.0) < 1e-6
    extension = [item for item in clearances if item.reason == "arc_extension_miss"]
    assert len(extension) == 1


def test_line_arc_endpoint_contact() -> None:
    arc = _circle(start=0.0, sweep=90.0)
    start_point = (150.0, 100.0)
    segment = TruthSegment(stroke_width=3.0, start=(150.0, 20.0), end=start_point)
    junctions, _ = collect_truth_relations([segment, arc])
    assert len(junctions) == 1
    assert junctions[0].kind in {CrossingKind.T, CrossingKind.L, CrossingKind.TANGENT}
    assert True in junctions[0].endpoint_on


def test_line_arc_tangent_inside_sweep() -> None:
    arc = _circle(start=180.0, sweep=180.0)
    segment = _horizontal(50.0)
    junctions, clearances = collect_truth_relations([segment, arc])
    assert len(junctions) == 1
    assert junctions[0].kind == CrossingKind.TANGENT
    assert junctions[0].pair_kind == PairKind.LINE_ARC
    assert clearances == []


def test_angle_and_sweep_boundaries() -> None:
    assert is_angle_on_arc(0.0, 0.0, 90.0)
    assert is_angle_on_arc(90.0, 0.0, 90.0)
    assert not is_angle_on_arc(91.5, 0.0, 90.0)
    assert is_angle_on_arc(10.0, 0.0, 360.0)
    assert is_angle_on_arc(350.0, 300.0, 90.0)
    assert is_angle_on_arc(20.0, 300.0, 90.0)
    assert not is_angle_on_arc(40.0, 300.0, 90.0)


def test_line_line_x_t_l_preserved() -> None:
    x_first = TruthSegment(stroke_width=3.0, start=(0.0, 50.0), end=(100.0, 50.0))
    x_second = TruthSegment(stroke_width=3.0, start=(50.0, 0.0), end=(50.0, 100.0))
    t_stem = TruthSegment(stroke_width=3.0, start=(50.0, 50.0), end=(50.0, 100.0))
    t_bar = TruthSegment(stroke_width=3.0, start=(0.0, 50.0), end=(100.0, 50.0))
    l_first = TruthSegment(stroke_width=3.0, start=(0.0, 0.0), end=(0.0, 80.0))
    l_second = TruthSegment(stroke_width=3.0, start=(0.0, 80.0), end=(80.0, 80.0))
    x_j, _ = collect_truth_relations([x_first, x_second])
    t_j, _ = collect_truth_relations([t_stem, t_bar])
    l_j, _ = collect_truth_relations([l_first, l_second])
    assert len(x_j) == 1 and x_j[0].kind == CrossingKind.X
    assert abs(x_j[0].angle_degrees - 90.0) < 1e-6
    assert len(t_j) == 1 and t_j[0].kind == CrossingKind.T
    assert len(l_j) == 1 and l_j[0].kind == CrossingKind.L


def test_acute_angle_bucket_source() -> None:
    half = 80.0
    angle = 15.0
    rad = math.radians(angle)
    first = TruthSegment(stroke_width=3.0, start=(0.0, 80.0), end=(160.0, 80.0))
    second = TruthSegment(
        stroke_width=3.0,
        start=(80.0 - half * math.cos(rad), 80.0 - half * math.sin(rad)),
        end=(80.0 + half * math.cos(rad), 80.0 + half * math.sin(rad)),
    )
    junctions, _ = collect_truth_relations([first, second])
    assert len(junctions) == 1
    assert abs(junctions[0].angle_degrees - angle) < 1e-3


def test_primitive_index_order_stable() -> None:
    segment = _horizontal(100.0)
    arc = _circle()
    junctions, _ = collect_truth_relations([arc, segment])
    assert all(item.primitive_indices == (0, 1) for item in junctions)
    junctions_rev, _ = collect_truth_relations([segment, arc])
    assert all(item.primitive_indices == (0, 1) for item in junctions_rev)
