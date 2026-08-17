"""标签、场景与 split：峰值、重墨、近切无正标签、baseSceneId 不泄漏。"""

from __future__ import annotations

import numpy as np

from experiments.detector_probe.geometry import CrossingKind
from experiments.junction_unet.manifest import build_manifest, split_for_base_scene_id
from experiments.junction_unet.relation_scenes import (
    RelationName,
    RelationSceneSpec,
    SampleRole,
    enumerate_base_specs,
    materialize_spec,
    render_scene,
)
from experiments.junction_unet.targets import build_targets, overlap_mask


def test_gaussian_peak_at_junction() -> None:
    spec = RelationSceneSpec(
        relation=RelationName.LINE_LINE_X.value,
        pair_kind="line_line",
        sample_role=SampleRole.POSITIVE.value,
        canvas_size=64,
        stroke_width=3.0,
        seed=0,
        angle_degrees=90.0,
    )
    scene = materialize_spec(spec)
    assert len(scene.junctions) == 1
    targets = build_targets(scene.primitives, scene.junctions, canvas_size=64, sigma=2.0)
    peak = np.unravel_index(int(np.argmax(targets["heatmap"])), targets["heatmap"].shape)
    px, py = scene.junctions[0].point
    assert abs(peak[1] - px) <= 1.5
    assert abs(peak[0] - py) <= 1.5
    assert float(targets["heatmap"].max()) > 0.9


def test_heatmap_clipped_at_border() -> None:
    spec = RelationSceneSpec(
        relation=RelationName.LINE_LINE_L.value,
        pair_kind="line_line",
        sample_role=SampleRole.POSITIVE.value,
        canvas_size=64,
        stroke_width=3.0,
        seed=1,
        rotation_degrees=0.0,
    )
    scene = materialize_spec(spec)
    targets = build_targets(scene.primitives, scene.junctions, canvas_size=64)
    assert targets["heatmap"].shape == (64, 64)
    assert float(targets["heatmap"].min()) >= 0.0
    assert float(targets["heatmap"].max()) <= 1.0 + 1e-5


def test_overlap_mask_counts_multi_primitive_pixels() -> None:
    spec = RelationSceneSpec(
        relation=RelationName.LINE_LINE_X.value,
        pair_kind="line_line",
        sample_role=SampleRole.POSITIVE.value,
        canvas_size=64,
        stroke_width=5.0,
        seed=0,
        angle_degrees=90.0,
    )
    scene = materialize_spec(spec)
    mask = overlap_mask(scene.primitives, 64, 64)
    assert mask.sum() > 0
    assert mask.max() == 1.0


def test_near_miss_has_no_positive_heatmap() -> None:
    spec = RelationSceneSpec(
        relation=RelationName.LINE_CIRCLE_NEAR.value,
        pair_kind="line_circle",
        sample_role=SampleRole.NEAR_MISS.value,
        canvas_size=96,
        stroke_width=3.0,
        seed=3,
        gap_px=3.0,
    )
    scene = materialize_spec(spec)
    assert scene.junctions == []
    assert scene.clearances
    targets = build_targets(scene.primitives, scene.junctions, canvas_size=96)
    assert float(targets["heatmap"].max()) == 0.0
    assert float(targets["type_weight"].sum()) == 0.0


def test_false_arc_extension_is_negative() -> None:
    spec = RelationSceneSpec(
        relation=RelationName.LINE_ARC_FALSE_EXTENSION.value,
        pair_kind="line_arc",
        sample_role=SampleRole.NEAR_MISS.value,
        canvas_size=96,
        stroke_width=3.0,
        seed=4,
        sweep_degrees=60.0,
    )
    scene = materialize_spec(spec)
    on_arc = [item for item in scene.junctions if item.kind != CrossingKind.TANGENT]
    assert scene.junctions == [] or all(item.pair_kind.value == "line_arc" for item in on_arc)
    extension = [item for item in scene.clearances if item.reason == "arc_extension_miss"]
    assert extension, scene.clearances


def test_same_seed_is_reproducible() -> None:
    spec = RelationSceneSpec(
        relation=RelationName.LINE_CIRCLE_SECANT.value,
        pair_kind="line_circle",
        sample_role=SampleRole.POSITIVE.value,
        canvas_size=64,
        stroke_width=3.0,
        seed=9,
        n_distractors=2,
    )
    first = materialize_spec(spec)
    second = materialize_spec(spec)
    image_a, _ = render_scene(first)
    image_b, _ = render_scene(second)
    assert np.array_equal(image_a, image_b)
    assert first.base_scene_id == second.base_scene_id


def test_split_has_no_leakage_and_gold_is_test() -> None:
    specs = enumerate_base_specs(40, seed=0, canvas_size=64)
    records = build_manifest(specs, include_l3=True)
    by_id: dict[str, set[str]] = {}
    for record in records:
        by_id.setdefault(record.base_scene_id, set()).add(record.split)
        variants = {item.variant for item in records if item.base_scene_id == record.base_scene_id}
        assert "clean_aa" in variants
        assert "binary" in variants
        assert any(name.startswith("L3_") for name in variants)
    assert all(len(splits) == 1 for splits in by_id.values())
    gold = [record for record in records if record.is_qualitative_gold]
    assert gold
    assert all(record.split == "test" for record in gold)


def test_role_and_bucket_counts_meet_floor() -> None:
    specs = enumerate_base_specs(80, seed=1, canvas_size=64)
    roles = [spec.sample_role for spec in specs]
    assert roles.count(SampleRole.POSITIVE.value) == 40
    assert roles.count(SampleRole.NEAR_MISS.value) == 20
    assert roles.count(SampleRole.BACKGROUND.value) == 20
    relations = {spec.relation for spec in specs}
    assert RelationName.LINE_LINE_X.value in relations
    assert RelationName.LINE_CIRCLE_TANGENT.value in relations
    assert RelationName.LINE_ARC_FALSE_EXTENSION.value in relations


def test_split_function_is_deterministic() -> None:
    scene_id = "abc123"
    assert split_for_base_scene_id(scene_id) == split_for_base_scene_id(scene_id)
