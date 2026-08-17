"""短弧不进 primary；若有弧假设则与折线同 conflict 组并带 path_deviation。"""

from __future__ import annotations

from experiments.detector_probe.candidates import records_from_pipeline
from experiments.detector_probe.detect import MIN_PRIMARY_ARC_SWEEP_DEGREES, run_pipeline
from experiments.detector_probe.render import blank_canvas, draw_arc

CENTER = (512.0, 512.0)
RADIUS = 200.0
SWEEP = 30.0


def test_short_arc_is_not_primary_circle() -> None:
    image = blank_canvas(1024)
    draw_arc(image, CENTER, RADIUS, -SWEEP / 2.0, SWEEP, 3, antialiased=True)
    result = run_pipeline(image)
    short_primary = [
        circle
        for circle in result.circles
        if circle.sweep_degrees < MIN_PRIMARY_ARC_SWEEP_DEGREES
    ]
    assert short_primary == [], short_primary
    wild = [
        circle
        for circle in result.circles
        if abs(float(circle.center[0]) - CENTER[0]) > 80.0
        or abs(float(circle.radius) - RADIUS) > 80.0
    ]
    assert wild == [], [(circle.center, circle.radius) for circle in wild]
    records = records_from_pipeline(result)
    primary_arcs = [
        record
        for record in records
        if record.tier == "primary" and record.kind in {"circle", "arc"}
    ]
    assert all(
        float(record.params["sweep"]) >= MIN_PRIMARY_ARC_SWEEP_DEGREES
        for record in primary_arcs
    ), primary_arcs
    short_conflicts = [
        record
        for record in records
        if record.tier == "conflict"
        and record.kind in {"circle", "arc"}
        and record.reject_reason == "short_sweep"
    ]
    if not short_conflicts:
        return
    for record in short_conflicts:
        assert record.path_deviation is not None, record
        members = [
            other
            for other in records
            if other.tier == "conflict"
            and other.kind == "line"
            and other.conflict_group == record.conflict_group
        ]
        assert members, (
            f"短弧 conflict 组应含折线，group={record.conflict_group} record={record.id}"
        )


def test_mid_arcs_have_primary_with_bounded_error() -> None:
    for sweep in (90.0, 140.0):
        image = blank_canvas(1024)
        draw_arc(image, CENTER, RADIUS, -sweep / 2.0, sweep, 3, antialiased=True)
        result = run_pipeline(image)
        hits = [
            circle
            for circle in result.circles
            if abs(float(circle.center[0]) - CENTER[0]) < 20.0
            and abs(float(circle.center[1]) - CENTER[1]) < 20.0
            and abs(float(circle.radius) - RADIUS) < 20.0
        ]
        assert hits, (
            f"{int(sweep)}° 应有 primary arc，"
            f"circles={[(c.center.tolist(), round(c.radius, 2), round(c.sweep_degrees, 1)) for c in result.circles]}"
        )
        best = min(
            hits,
            key=lambda circle: abs(float(circle.radius) - RADIUS)
            + abs(float(circle.center[0]) - CENTER[0])
            + abs(float(circle.center[1]) - CENTER[1]),
        )
        assert abs(float(best.radius) - RADIUS) < 12.0, (sweep, best.radius)
        assert abs(float(best.center[0]) - CENTER[0]) < 12.0, (sweep, best.center)


if __name__ == "__main__":
    test_short_arc_is_not_primary_circle()
    test_mid_arcs_have_primary_with_bounded_error()
    print("short arc conflict: ok")
