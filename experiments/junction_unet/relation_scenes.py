"""受控关系场景：直线-直线 / 直线-圆 / 直线-圆弧，不含现有 L0-L3 语义。"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import Enum

import numpy as np

from experiments.detector_probe.degrade import Degradation, apply_degradation, transform_primitives
from experiments.detector_probe.geometry import (
    TruthArc,
    TruthPrimitive,
    TruthSegment,
)
from experiments.detector_probe.render import render_primitives
from experiments.detector_probe.scenes import qualitative_scenes
from experiments.junction_unet.config import (
    ANGLE_BUCKETS,
    DEFAULT_CANVAS_SIZE,
    GAP_BUCKETS,
    QUALITATIVE_GOLD_NAMES,
    STROKE_WIDTH_CHOICES,
    SWEEP_DEGREES_CHOICES,
    SYSTEM_CANVAS_SIZE,
    angle_bucket_name,
    gap_bucket_name,
)
from experiments.junction_unet.geometry_relations import (
    PairKind,
    TruthClearance,
    TruthJunction,
    collect_truth_relations,
)


class SampleRole(str, Enum):
    POSITIVE = "positive"
    NEAR_MISS = "near_miss"
    BACKGROUND = "background"


class RelationName(str, Enum):
    LINE_LINE_X = "line_line_x"
    LINE_LINE_T = "line_line_t"
    LINE_LINE_L = "line_line_l"
    LINE_CIRCLE_SECANT = "line_circle_secant"
    LINE_CIRCLE_TANGENT = "line_circle_tangent"
    LINE_CIRCLE_ENDPOINT = "line_circle_endpoint"
    LINE_CIRCLE_NEAR = "line_circle_near"
    LINE_ARC_INTERSECT = "line_arc_intersect"
    LINE_ARC_TANGENT = "line_arc_tangent"
    LINE_ARC_ENDPOINT = "line_arc_endpoint"
    LINE_ARC_FALSE_EXTENSION = "line_arc_false_extension"
    BACKGROUND = "background"


@dataclass(frozen=True)
class RelationSceneSpec:
    """基础几何描述。不含渲染模式与 L3 退化，用于 baseSceneId。"""

    relation: str
    pair_kind: str
    sample_role: str
    canvas_size: int
    stroke_width: float
    seed: int
    angle_degrees: float | None = None
    sweep_degrees: float | None = None
    gap_px: float | None = None
    rotation_degrees: float = 0.0
    n_distractors: int = 0
    qualitative_name: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RelationScene:
    spec: RelationSceneSpec
    primitives: list[TruthPrimitive]
    base_scene_id: str
    junctions: list[TruthJunction]
    clearances: list[TruthClearance]


def canonical_base_scene_id(spec: RelationSceneSpec) -> str:
    payload = json.dumps(spec.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _center(canvas_size: int) -> tuple[float, float]:
    half = canvas_size / 2.0
    return (half, half)


def _arm_length(canvas_size: int) -> float:
    return canvas_size * 0.36


def _canvas_margin(canvas_size: int) -> float:
    return max(4.0, min(18.0, canvas_size * 0.12))


def _rotate_point(
    point: tuple[float, float],
    center: tuple[float, float],
    degrees: float,
) -> tuple[float, float]:
    if abs(degrees) < 1e-9:
        return point
    radians = math.radians(degrees)
    cosine, sine = math.cos(radians), math.sin(radians)
    dx = point[0] - center[0]
    dy = point[1] - center[1]
    rx = cosine * dx + sine * dy
    ry = -sine * dx + cosine * dy
    return (center[0] + rx, center[1] + ry)


def _rotate_primitives(
    primitives: list[TruthPrimitive],
    canvas_size: int,
    degrees: float,
) -> list[TruthPrimitive]:
    if abs(degrees) < 1e-9:
        return primitives
    return transform_primitives(primitives, (canvas_size, canvas_size), degrees)


def _segment(
    start: tuple[float, float],
    end: tuple[float, float],
    width: float,
) -> TruthSegment:
    return TruthSegment(stroke_width=width, start=start, end=end)


def _full_circle(center: tuple[float, float], radius: float, width: float) -> TruthArc:
    return TruthArc(
        stroke_width=width,
        center=center,
        radius=radius,
        start_angle_degrees=0.0,
        sweep_angle_degrees=360.0,
    )


def _arc(
    center: tuple[float, float],
    radius: float,
    start: float,
    sweep: float,
    width: float,
) -> TruthArc:
    return TruthArc(
        stroke_width=width,
        center=center,
        radius=radius,
        start_angle_degrees=start,
        sweep_angle_degrees=sweep,
    )


def _add_distractors(
    rng: np.random.Generator,
    primitives: list[TruthPrimitive],
    spec: RelationSceneSpec,
    forbidden: tuple[float, float],
    min_clearance: float = 24.0,
) -> list[TruthPrimitive]:
    extra: list[TruthPrimitive] = []
    canvas = spec.canvas_size
    margin = _canvas_margin(canvas)
    clearance = min(min_clearance, canvas * 0.35)
    attempts = 0
    while len(extra) < spec.n_distractors and attempts < 40:
        attempts += 1
        x0 = float(rng.uniform(margin, canvas - margin))
        y0 = float(rng.uniform(margin, canvas - margin))
        length = float(rng.uniform(canvas * 0.12, canvas * 0.22))
        angle = float(rng.uniform(0.0, math.pi))
        x1 = x0 + length * math.cos(angle)
        y1 = y0 + length * math.sin(angle)
        if not (margin <= x1 <= canvas - margin and margin <= y1 <= canvas - margin):
            continue
        mid = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        if math.hypot(mid[0] - forbidden[0], mid[1] - forbidden[1]) < clearance:
            continue
        extra.append(_segment((x0, y0), (x1, y1), spec.stroke_width))
    return primitives + extra


def _build_line_line_x(spec: RelationSceneSpec) -> list[TruthPrimitive]:
    assert spec.angle_degrees is not None
    cx, cy = _center(spec.canvas_size)
    half = _arm_length(spec.canvas_size)
    rad = math.radians(spec.angle_degrees)
    if spec.gap_px is not None and spec.gap_px > 0.0:
        gap = spec.gap_px
        primitives = [
            _segment((cx - half, cy), (cx - gap, cy), spec.stroke_width),
            _segment(
                (cx + gap * math.cos(rad), cy + gap * math.sin(rad)),
                (cx + half * math.cos(rad), cy + half * math.sin(rad)),
                spec.stroke_width,
            ),
        ]
    else:
        primitives = [
            _segment((cx - half, cy), (cx + half, cy), spec.stroke_width),
            _segment(
                (cx - half * math.cos(rad), cy - half * math.sin(rad)),
                (cx + half * math.cos(rad), cy + half * math.sin(rad)),
                spec.stroke_width,
            ),
        ]
    return _rotate_primitives(primitives, spec.canvas_size, spec.rotation_degrees)


def _build_line_line_t(spec: RelationSceneSpec) -> list[TruthPrimitive]:
    cx, cy = _center(spec.canvas_size)
    half = _arm_length(spec.canvas_size)
    primitives = [
        _segment((cx - half, cy - half * 0.35), (cx + half, cy - half * 0.35), spec.stroke_width),
        _segment((cx, cy - half * 0.35), (cx, cy + half), spec.stroke_width),
    ]
    return _rotate_primitives(primitives, spec.canvas_size, spec.rotation_degrees)


def _build_line_line_l(spec: RelationSceneSpec) -> list[TruthPrimitive]:
    cx, cy = _center(spec.canvas_size)
    half = _arm_length(spec.canvas_size)
    corner = (cx - half * 0.15, cy + half * 0.15)
    primitives = [
        _segment((corner[0], corner[1] - half), corner, spec.stroke_width),
        _segment(corner, (corner[0] + half, corner[1]), spec.stroke_width),
    ]
    return _rotate_primitives(primitives, spec.canvas_size, spec.rotation_degrees)


def _circle_radius(canvas_size: int) -> float:
    return canvas_size * 0.22


def _build_line_circle_secant(spec: RelationSceneSpec) -> list[TruthPrimitive]:
    cx, cy = _center(spec.canvas_size)
    radius = _circle_radius(spec.canvas_size)
    half = _arm_length(spec.canvas_size)
    primitives = [
        _segment((cx - half, cy), (cx + half, cy), spec.stroke_width),
        _full_circle((cx, cy), radius, spec.stroke_width),
    ]
    return _rotate_primitives(primitives, spec.canvas_size, spec.rotation_degrees)


def _build_line_circle_tangent(spec: RelationSceneSpec) -> list[TruthPrimitive]:
    cx, cy = _center(spec.canvas_size)
    radius = _circle_radius(spec.canvas_size)
    half = _arm_length(spec.canvas_size)
    y = cy - radius
    primitives = [
        _segment((cx - half, y), (cx + half, y), spec.stroke_width),
        _full_circle((cx, cy), radius, spec.stroke_width),
    ]
    return _rotate_primitives(primitives, spec.canvas_size, spec.rotation_degrees)


def _build_line_circle_near(spec: RelationSceneSpec) -> list[TruthPrimitive]:
    assert spec.gap_px is not None and spec.gap_px > 0.0
    cx, cy = _center(spec.canvas_size)
    radius = _circle_radius(spec.canvas_size)
    half = _arm_length(spec.canvas_size)
    y = cy - radius - spec.gap_px
    primitives = [
        _segment((cx - half, y), (cx + half, y), spec.stroke_width),
        _full_circle((cx, cy), radius, spec.stroke_width),
    ]
    return _rotate_primitives(primitives, spec.canvas_size, spec.rotation_degrees)


def _build_line_circle_endpoint(spec: RelationSceneSpec) -> list[TruthPrimitive]:
    cx, cy = _center(spec.canvas_size)
    radius = _circle_radius(spec.canvas_size)
    half = _arm_length(spec.canvas_size)
    primitives = [
        _segment((cx - half, cy), (cx - radius, cy), spec.stroke_width),
        _full_circle((cx, cy), radius, spec.stroke_width),
    ]
    return _rotate_primitives(primitives, spec.canvas_size, spec.rotation_degrees)


def _build_line_arc_intersect(spec: RelationSceneSpec) -> list[TruthPrimitive]:
    sweep = spec.sweep_degrees if spec.sweep_degrees is not None else 90.0
    cx, cy = _center(spec.canvas_size)
    radius = _circle_radius(spec.canvas_size)
    half = _arm_length(spec.canvas_size)
    start = -sweep / 2.0
    primitives = [
        _segment((cx - half, cy), (cx + half, cy), spec.stroke_width),
        _arc((cx, cy), radius, start, sweep, spec.stroke_width),
    ]
    return _rotate_primitives(primitives, spec.canvas_size, spec.rotation_degrees)


def _build_line_arc_tangent(spec: RelationSceneSpec) -> list[TruthPrimitive]:
    sweep = spec.sweep_degrees if spec.sweep_degrees is not None else 180.0
    cx, cy = _center(spec.canvas_size)
    radius = _circle_radius(spec.canvas_size)
    half = _arm_length(spec.canvas_size)
    y = cy - radius
    tangent_angle = -90.0
    start = tangent_angle - sweep / 2.0
    primitives = [
        _segment((cx - half, y), (cx + half, y), spec.stroke_width),
        _arc((cx, cy), radius, start, sweep, spec.stroke_width),
    ]
    return _rotate_primitives(primitives, spec.canvas_size, spec.rotation_degrees)


def _build_line_arc_endpoint(spec: RelationSceneSpec) -> list[TruthPrimitive]:
    sweep = spec.sweep_degrees if spec.sweep_degrees is not None else 90.0
    cx, cy = _center(spec.canvas_size)
    radius = _circle_radius(spec.canvas_size)
    half = _arm_length(spec.canvas_size)
    start = 0.0
    end_angle = math.radians(start)
    point = (cx + radius * math.cos(end_angle), cy + radius * math.sin(end_angle))
    primitives = [
        _segment((point[0], point[1] - half), point, spec.stroke_width),
        _arc((cx, cy), radius, start, sweep, spec.stroke_width),
    ]
    return _rotate_primitives(primitives, spec.canvas_size, spec.rotation_degrees)


def _build_line_arc_false_extension(spec: RelationSceneSpec) -> list[TruthPrimitive]:
    sweep = spec.sweep_degrees if spec.sweep_degrees is not None else 60.0
    cx, cy = _center(spec.canvas_size)
    radius = _circle_radius(spec.canvas_size)
    half = _arm_length(spec.canvas_size)
    primitives = [
        _segment((cx - half, cy), (cx + half, cy), spec.stroke_width),
        _arc((cx, cy), radius, 60.0, sweep, spec.stroke_width),
    ]
    return _rotate_primitives(primitives, spec.canvas_size, spec.rotation_degrees)


def _build_background(spec: RelationSceneSpec, rng: np.random.Generator) -> list[TruthPrimitive]:
    canvas = spec.canvas_size
    margin = _canvas_margin(canvas)
    primitives: list[TruthPrimitive] = []
    n_lines = 2 + int(rng.integers(0, 3))
    min_length = max(4.0, canvas * 0.12)
    for _ in range(n_lines):
        x0 = float(rng.uniform(margin, canvas - margin))
        y0 = float(rng.uniform(margin, canvas - margin))
        length = float(rng.uniform(canvas * 0.2, canvas * 0.4))
        angle = float(rng.uniform(0.0, math.pi))
        x1 = float(np.clip(x0 + length * math.cos(angle), margin, canvas - margin))
        y1 = float(np.clip(y0 + length * math.sin(angle), margin, canvas - margin))
        if math.hypot(x1 - x0, y1 - y0) < min_length:
            continue
        primitives.append(_segment((x0, y0), (x1, y1), spec.stroke_width))
    if rng.random() < 0.35:
        primitives.append(
            _full_circle(
                (float(rng.uniform(canvas * 0.3, canvas * 0.7)), float(rng.uniform(canvas * 0.3, canvas * 0.7))),
                canvas * 0.12,
                spec.stroke_width,
            )
        )
    return primitives


_BUILDERS = {
    RelationName.LINE_LINE_X.value: _build_line_line_x,
    RelationName.LINE_LINE_T.value: _build_line_line_t,
    RelationName.LINE_LINE_L.value: _build_line_line_l,
    RelationName.LINE_CIRCLE_SECANT.value: _build_line_circle_secant,
    RelationName.LINE_CIRCLE_TANGENT.value: _build_line_circle_tangent,
    RelationName.LINE_CIRCLE_ENDPOINT.value: _build_line_circle_endpoint,
    RelationName.LINE_CIRCLE_NEAR.value: _build_line_circle_near,
    RelationName.LINE_ARC_INTERSECT.value: _build_line_arc_intersect,
    RelationName.LINE_ARC_TANGENT.value: _build_line_arc_tangent,
    RelationName.LINE_ARC_ENDPOINT.value: _build_line_arc_endpoint,
    RelationName.LINE_ARC_FALSE_EXTENSION.value: _build_line_arc_false_extension,
}


def materialize_spec(spec: RelationSceneSpec) -> RelationScene:
    rng = np.random.default_rng(spec.seed)
    if spec.qualitative_name is not None:
        scenes = {scene.name: scene for scene in qualitative_scenes()}
        source = scenes[spec.qualitative_name]
        primitives = list(source.primitives)
    elif spec.relation == RelationName.BACKGROUND.value:
        primitives = _build_background(spec, rng)
    else:
        builder = _BUILDERS[spec.relation]
        primitives = builder(spec)
        cx, cy = _center(spec.canvas_size)
        primitives = _add_distractors(rng, primitives, spec, (cx, cy))
    junctions, clearances = collect_truth_relations(primitives)
    return RelationScene(
        spec=spec,
        primitives=primitives,
        base_scene_id=canonical_base_scene_id(spec),
        junctions=junctions,
        clearances=clearances,
    )


def render_scene(
    scene: RelationScene,
    *,
    antialiased: bool = True,
    degradation: Degradation | None = None,
) -> tuple[np.ndarray, list[TruthPrimitive]]:
    image = render_primitives(
        scene.primitives,
        canvas_width=scene.spec.canvas_size,
        canvas_height=scene.spec.canvas_size,
        antialiased=antialiased,
    )
    primitives = scene.primitives
    if degradation is not None:
        image = apply_degradation(image, degradation, seed=scene.spec.seed)
        if abs(degradation.rotate_degrees) > 1e-9:
            primitives = transform_primitives(
                primitives, image.shape, degradation.rotate_degrees
            )
    return image, primitives


def _angle_for_bucket(rng: np.random.Generator, bucket_index: int) -> float:
    _name, low, high = ANGLE_BUCKETS[bucket_index % len(ANGLE_BUCKETS)]
    return float(rng.uniform(low + 0.5, high - 0.5))


def _gap_for_bucket(rng: np.random.Generator, bucket_index: int) -> float:
    _name, low, high = GAP_BUCKETS[bucket_index % len(GAP_BUCKETS)]
    return float(rng.uniform(low + 0.05, high - 0.05))


def _stroke(rng: np.random.Generator) -> float:
    return float(STROKE_WIDTH_CHOICES[int(rng.integers(0, len(STROKE_WIDTH_CHOICES)))])


def enumerate_base_specs(
    n_total: int,
    *,
    seed: int = 0,
    canvas_size: int = DEFAULT_CANVAS_SIZE,
    positive_fraction: float = 0.50,
    near_miss_fraction: float = 0.25,
) -> list[RelationSceneSpec]:
    """按关系、角度、张角、间隙桶均衡抽样，角色比例约 50/25/25。"""
    assert n_total >= 8, "基础场景数量太少，无法覆盖关系桶"
    rng = np.random.default_rng(seed)
    n_positive = int(round(n_total * positive_fraction))
    n_near = int(round(n_total * near_miss_fraction))
    n_background = n_total - n_positive - n_near
    assert n_positive > 0 and n_near > 0 and n_background > 0

    positive_relations = (
        RelationName.LINE_LINE_X,
        RelationName.LINE_LINE_T,
        RelationName.LINE_LINE_L,
        RelationName.LINE_CIRCLE_SECANT,
        RelationName.LINE_CIRCLE_TANGENT,
        RelationName.LINE_CIRCLE_ENDPOINT,
        RelationName.LINE_ARC_INTERSECT,
        RelationName.LINE_ARC_TANGENT,
        RelationName.LINE_ARC_ENDPOINT,
    )
    near_relations = (
        RelationName.LINE_CIRCLE_NEAR,
        RelationName.LINE_ARC_FALSE_EXTENSION,
        RelationName.LINE_LINE_X,
    )
    specs: list[RelationSceneSpec] = []

    def _next_seed() -> int:
        return int(rng.integers(0, 2**31 - 1))

    for index in range(n_positive):
        relation = positive_relations[index % len(positive_relations)]
        pair_kind = (
            PairKind.LINE_LINE.value
            if relation.value.startswith("line_line")
            else PairKind.LINE_CIRCLE.value
            if relation.value.startswith("line_circle")
            else PairKind.LINE_ARC.value
        )
        angle = _angle_for_bucket(rng, index) if relation is RelationName.LINE_LINE_X else None
        sweep = SWEEP_DEGREES_CHOICES[index % len(SWEEP_DEGREES_CHOICES)]
        if relation.value.startswith("line_arc"):
            sweep_value = sweep
        else:
            sweep_value = None
        specs.append(
            RelationSceneSpec(
                relation=relation.value,
                pair_kind=pair_kind,
                sample_role=SampleRole.POSITIVE.value,
                canvas_size=canvas_size,
                stroke_width=_stroke(rng),
                seed=_next_seed(),
                angle_degrees=angle,
                sweep_degrees=sweep_value,
                rotation_degrees=float(rng.uniform(0.0, 180.0)),
                n_distractors=int(rng.integers(0, 3)),
            )
        )
    for index in range(n_near):
        relation = near_relations[index % len(near_relations)]
        if relation is RelationName.LINE_CIRCLE_NEAR:
            specs.append(
                RelationSceneSpec(
                    relation=relation.value,
                    pair_kind=PairKind.LINE_CIRCLE.value,
                    sample_role=SampleRole.NEAR_MISS.value,
                    canvas_size=canvas_size,
                    stroke_width=_stroke(rng),
                    seed=_next_seed(),
                    gap_px=_gap_for_bucket(rng, index),
                    rotation_degrees=float(rng.uniform(0.0, 180.0)),
                    n_distractors=int(rng.integers(0, 2)),
                )
            )
        elif relation is RelationName.LINE_ARC_FALSE_EXTENSION:
            partial_sweeps = tuple(value for value in SWEEP_DEGREES_CHOICES if value < 360.0)
            specs.append(
                RelationSceneSpec(
                    relation=relation.value,
                    pair_kind=PairKind.LINE_ARC.value,
                    sample_role=SampleRole.NEAR_MISS.value,
                    canvas_size=canvas_size,
                    stroke_width=_stroke(rng),
                    seed=_next_seed(),
                    sweep_degrees=partial_sweeps[index % len(partial_sweeps)],
                    rotation_degrees=float(rng.uniform(0.0, 180.0)),
                )
            )
        else:
            specs.append(
                RelationSceneSpec(
                    relation=RelationName.LINE_LINE_X.value,
                    pair_kind=PairKind.LINE_LINE.value,
                    sample_role=SampleRole.NEAR_MISS.value,
                    canvas_size=canvas_size,
                    stroke_width=_stroke(rng),
                    seed=_next_seed(),
                    angle_degrees=4.0,
                    gap_px=_gap_for_bucket(rng, index),
                    rotation_degrees=float(rng.uniform(0.0, 180.0)),
                )
            )
    for _index in range(n_background):
        specs.append(
            RelationSceneSpec(
                relation=RelationName.BACKGROUND.value,
                pair_kind=PairKind.LINE_LINE.value,
                sample_role=SampleRole.BACKGROUND.value,
                canvas_size=canvas_size,
                stroke_width=_stroke(rng),
                seed=_next_seed(),
                n_distractors=0,
            )
        )
    assert len(specs) == n_total, f"场景数应为 {n_total}，收到 {len(specs)}"
    return specs


def clean_probe_specs(canvas_size: int = DEFAULT_CANVAS_SIZE) -> list[RelationSceneSpec]:
    """无干扰物的固定评测集，不与带 distractor 的 hold-out 场景混算。"""
    assert canvas_size > 0, canvas_size
    stroke_width = 3.0
    specs = [
        RelationSceneSpec(
            relation=RelationName.LINE_LINE_X.value,
            pair_kind=PairKind.LINE_LINE.value,
            sample_role=SampleRole.POSITIVE.value,
            canvas_size=canvas_size,
            stroke_width=stroke_width,
            seed=0,
            angle_degrees=angle,
        )
        for angle in (90.0, 60.0, 30.0, 15.0)
    ]
    specs.append(
        RelationSceneSpec(
            relation=RelationName.LINE_LINE_T.value,
            pair_kind=PairKind.LINE_LINE.value,
            sample_role=SampleRole.POSITIVE.value,
            canvas_size=canvas_size,
            stroke_width=stroke_width,
            seed=0,
        )
    )
    specs.append(
        RelationSceneSpec(
            relation=RelationName.LINE_LINE_L.value,
            pair_kind=PairKind.LINE_LINE.value,
            sample_role=SampleRole.POSITIVE.value,
            canvas_size=canvas_size,
            stroke_width=stroke_width,
            seed=0,
        )
    )
    specs.append(
        RelationSceneSpec(
            relation=RelationName.LINE_CIRCLE_TANGENT.value,
            pair_kind=PairKind.LINE_CIRCLE.value,
            sample_role=SampleRole.POSITIVE.value,
            canvas_size=canvas_size,
            stroke_width=stroke_width,
            seed=0,
        )
    )
    specs.append(
        RelationSceneSpec(
            relation=RelationName.LINE_CIRCLE_SECANT.value,
            pair_kind=PairKind.LINE_CIRCLE.value,
            sample_role=SampleRole.POSITIVE.value,
            canvas_size=canvas_size,
            stroke_width=stroke_width,
            seed=0,
        )
    )
    specs.append(
        RelationSceneSpec(
            relation=RelationName.LINE_LINE_X.value,
            pair_kind=PairKind.LINE_LINE.value,
            sample_role=SampleRole.NEAR_MISS.value,
            canvas_size=canvas_size,
            stroke_width=stroke_width,
            seed=0,
            angle_degrees=30.0,
            gap_px=3.0,
        )
    )
    assert all(spec.n_distractors == 0 for spec in specs)
    return specs


def qualitative_gold_specs() -> list[RelationSceneSpec]:
    specs: list[RelationSceneSpec] = []
    for name in QUALITATIVE_GOLD_NAMES:
        pair_kind = PairKind.LINE_CIRCLE.value if name == "qual_tangent" else PairKind.LINE_LINE.value
        specs.append(
            RelationSceneSpec(
                relation=name,
                pair_kind=pair_kind,
                sample_role=SampleRole.POSITIVE.value,
                canvas_size=SYSTEM_CANVAS_SIZE,
                stroke_width=3.0,
                seed=0,
                qualitative_name=name,
            )
        )
    return specs


def scene_bucket_labels(scene: RelationScene) -> dict[str, str]:
    labels = {
        "relation": scene.spec.relation,
        "pair_kind": scene.spec.pair_kind,
        "sample_role": scene.spec.sample_role,
    }
    if scene.spec.angle_degrees is not None:
        labels["angle_bucket"] = angle_bucket_name(scene.spec.angle_degrees)
    if scene.spec.sweep_degrees is not None:
        labels["sweep_bucket"] = str(int(scene.spec.sweep_degrees))
    if scene.spec.gap_px is not None:
        labels["gap_bucket"] = gap_bucket_name(scene.spec.gap_px)
    if scene.junctions:
        labels["truth_kind"] = scene.junctions[0].kind.value
    return labels
