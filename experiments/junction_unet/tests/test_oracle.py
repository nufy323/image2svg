"""Oracle 上界：真值图元与真值交点提示都能给出可评测的拓扑。"""

from __future__ import annotations

import math

from experiments.detector_probe.geometry import TruthSegment
from experiments.detector_probe.render import render_primitives
from experiments.detector_probe.scenes import qualitative_scenes
from experiments.junction_unet.eval import topology_from_pipeline
from experiments.junction_unet.geometry_relations import collect_truth_relations
from experiments.junction_unet.oracle import (
    pipeline_from_truth_primitives,
    run_baseline_pipeline,
    run_oracle_hint_pipeline,
)


def _x_primitives(angle_degrees: float, canvas: int = 256) -> list[TruthSegment]:
    half = canvas * 0.38
    center = canvas / 2.0
    rad = math.radians(angle_degrees)
    return [
        TruthSegment(
            stroke_width=3.0,
            start=(center - half, center),
            end=(center + half, center),
        ),
        TruthSegment(
            stroke_width=3.0,
            start=(center - half * math.cos(rad), center - half * math.sin(rad)),
            end=(center + half * math.cos(rad), center + half * math.sin(rad)),
        ),
    ]


def test_truth_pipeline_is_perfect_topology_upper_bound() -> None:
    primitives = _x_primitives(30.0)
    image = render_primitives(primitives, canvas_width=256, antialiased=True)
    result = pipeline_from_truth_primitives(primitives, image)
    report = topology_from_pipeline(primitives, result)["r4"]
    assert report.overall["f1"] >= 0.99
    assert report.by_kind["X"]["f1"] >= 0.99
    assert report.overall["macro_f1"] >= 0.99


def test_oracle_hints_match_truth_on_clean_x() -> None:
    primitives = _x_primitives(90.0)
    image = render_primitives(primitives, canvas_width=256, antialiased=True)
    oracle = run_oracle_hint_pipeline(image, primitives)
    report = topology_from_pipeline(primitives, oracle)["r4"]
    assert report.by_kind["X"]["recall"] >= 0.99
    junctions, _ = collect_truth_relations(primitives)
    assert len(junctions) == 1


def test_oracle_hints_not_worse_than_baseline_on_acute_x() -> None:
    primitives = _x_primitives(15.0, canvas=1024)
    image = render_primitives(primitives, canvas_width=1024, antialiased=True)
    baseline = run_baseline_pipeline(image)
    oracle = run_oracle_hint_pipeline(image, primitives, baseline=baseline)
    base_report = topology_from_pipeline(primitives, baseline)["r8"]
    oracle_report = topology_from_pipeline(primitives, oracle)["r8"]
    assert oracle_report.overall["macro_f1"] + 1e-9 >= base_report.overall["macro_f1"]
    assert oracle_report.by_kind["X"]["f1"] + 1e-9 >= base_report.by_kind["X"]["f1"]


def test_qualitative_gold_has_expected_junctions() -> None:
    scenes = {scene.name: scene for scene in qualitative_scenes()}
    for name in ("qual_x_90", "qual_t", "qual_l", "qual_tangent"):
        scene = scenes[name]
        junctions, _ = collect_truth_relations(list(scene.primitives))
        assert junctions, name
