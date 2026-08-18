"""关系场景覆盖割线双交点、短弧切点、弧外假交点和近切负样本。"""

from __future__ import annotations

from experiments.detector_probe.geometry import CrossingKind
from experiments.junction_unet.geometry_relations import PairKind
from experiments.junction_unet.relation_scenes import (
    RelationName,
    RelationSceneSpec,
    SampleRole,
    clean_probe_specs,
    materialize_spec,
)


def test_secant_has_two_line_circle_junctions() -> None:
    spec = RelationSceneSpec(
        relation=RelationName.LINE_CIRCLE_SECANT.value,
        pair_kind=PairKind.LINE_CIRCLE.value,
        sample_role=SampleRole.POSITIVE.value,
        canvas_size=96,
        stroke_width=3.0,
        seed=1,
        rotation_degrees=0.0,
    )
    scene = materialize_spec(spec)
    assert len(scene.junctions) == 2
    assert all(item.kind == CrossingKind.X for item in scene.junctions)
    assert all(item.pair_kind == PairKind.LINE_CIRCLE for item in scene.junctions)


def test_short_arc_tangent_stays_on_arc() -> None:
    spec = RelationSceneSpec(
        relation=RelationName.LINE_ARC_TANGENT.value,
        pair_kind=PairKind.LINE_ARC.value,
        sample_role=SampleRole.POSITIVE.value,
        canvas_size=96,
        stroke_width=3.0,
        seed=2,
        sweep_degrees=30.0,
        rotation_degrees=0.0,
    )
    scene = materialize_spec(spec)
    assert len(scene.junctions) == 1
    assert scene.junctions[0].kind == CrossingKind.TANGENT
    assert scene.junctions[0].pair_kind == PairKind.LINE_ARC


def test_false_extension_and_near_miss_are_negative() -> None:
    false_spec = RelationSceneSpec(
        relation=RelationName.LINE_ARC_FALSE_EXTENSION.value,
        pair_kind=PairKind.LINE_ARC.value,
        sample_role=SampleRole.NEAR_MISS.value,
        canvas_size=96,
        stroke_width=3.0,
        seed=3,
        sweep_degrees=60.0,
        rotation_degrees=0.0,
    )
    near_spec = RelationSceneSpec(
        relation=RelationName.LINE_CIRCLE_NEAR.value,
        pair_kind=PairKind.LINE_CIRCLE.value,
        sample_role=SampleRole.NEAR_MISS.value,
        canvas_size=96,
        stroke_width=3.0,
        seed=4,
        gap_px=2.0,
        rotation_degrees=0.0,
    )
    false_scene = materialize_spec(false_spec)
    near_scene = materialize_spec(near_spec)
    assert false_scene.junctions == []
    assert any(item.reason == "arc_extension_miss" for item in false_scene.clearances)
    assert near_scene.junctions == []
    assert near_scene.clearances


def test_clean_probe_specs_have_no_distractors_and_expected_roles() -> None:
    specs = clean_probe_specs()
    assert specs
    assert all(spec.n_distractors == 0 for spec in specs)
    roles = {spec.sample_role for spec in specs}
    assert SampleRole.POSITIVE.value in roles
    assert SampleRole.NEAR_MISS.value in roles
    near = [spec for spec in specs if spec.sample_role == SampleRole.NEAR_MISS.value]
    assert len(near) == 1
    assert materialize_spec(near[0]).junctions == []
    secant = next(spec for spec in specs if spec.relation == RelationName.LINE_CIRCLE_SECANT.value)
    assert len(materialize_spec(secant).junctions) == 2
