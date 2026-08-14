"""最小场景生成器：八个显式难度轴 + 定性回归场景。

画布锁 1024×1024（坐标编码网格 / Qwen3-VL 视觉 token 网格）。图元数对齐
真实图的几十个量级。L1 扫描每次只动一个轴，其余固定在基线值。每个难度
用连续 seed 合成 IMAGES_PER_LEVEL 张图，单张会把随机布局当成该档的性质。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from experiments.detector_probe.degrade import L3_PRESETS, Degradation
from experiments.detector_probe.geometry import (
    LineClass,
    TruthArc,
    TruthPrimitive,
    TruthSegment,
)
from experiments.detector_probe.render import DEFAULT_CANVAS, render_primitives

CANVAS = DEFAULT_CANVAS
MARGIN = 80.0
USABLE = CANVAS - 2.0 * MARGIN
IMAGES_PER_LEVEL = 20

# 定性回归场景是写死的固定几何，没有随机量，重复 seed 只会得到同一张图，
# 因此它们整体算一个「档」，每个场景一张。
QUALITATIVE_LEVEL_NAME = "qualitative"


class AxisLevel(str, Enum):
    LOW = "low"
    MID = "mid"
    HIGH = "high"


class DifficultyAxis(str, Enum):
    CROSSING_DENSITY = "crossing_density"
    CROSSING_ANGLE = "crossing_angle"
    CROSSING_KIND = "crossing_kind"
    STROKE_WIDTH_RATIO = "stroke_width_ratio"
    PARALLEL_SPACING = "parallel_spacing"
    DASH = "dash"
    ANGLE_RANDOM = "angle_random"
    ARC_SWEEP = "arc_sweep"


@dataclass(frozen=True)
class SceneParams:
    """生成器的全部显式参数。缺省值是 L1 基线（每轴 mid 之前的「其余固定」）。"""

    seed: int = 0
    canvas: int = CANVAS
    n_lines: int = 24
    n_circles: int = 3
    n_arcs: int = 3
    n_target_crossings: int = 4
    min_crossing_angle_degrees: float = 60.0
    crossing_kinds: tuple[str, ...] = ("X", "T")
    stroke_widths: tuple[float, ...] = (3.0,)
    parallel_spacing_factor: float = 6.0
    dash_pattern: tuple[float, ...] | None = None
    randomize_angles: bool = False
    arc_sweep_degrees: float = 360.0
    include_hatch: bool = False
    hatch_count: int = 8


BASELINE = SceneParams()

AXIS_LEVELS: dict[DifficultyAxis, dict[AxisLevel, SceneParams]] = {
    DifficultyAxis.CROSSING_DENSITY: {
        AxisLevel.LOW: replace(BASELINE, n_target_crossings=2),
        AxisLevel.MID: replace(BASELINE, n_target_crossings=8),
        AxisLevel.HIGH: replace(BASELINE, n_target_crossings=16),
    },
    DifficultyAxis.CROSSING_ANGLE: {
        AxisLevel.LOW: replace(BASELINE, min_crossing_angle_degrees=75.0),
        AxisLevel.MID: replace(BASELINE, min_crossing_angle_degrees=45.0),
        AxisLevel.HIGH: replace(BASELINE, min_crossing_angle_degrees=20.0),
    },
    DifficultyAxis.CROSSING_KIND: {
        AxisLevel.LOW: replace(BASELINE, crossing_kinds=("X",)),
        AxisLevel.MID: replace(BASELINE, crossing_kinds=("X", "T")),
        AxisLevel.HIGH: replace(BASELINE, crossing_kinds=("X", "T", "L")),
    },
    DifficultyAxis.STROKE_WIDTH_RATIO: {
        AxisLevel.LOW: replace(BASELINE, stroke_widths=(3.0,)),
        AxisLevel.MID: replace(BASELINE, stroke_widths=(1.0, 3.0)),
        AxisLevel.HIGH: replace(BASELINE, stroke_widths=(1.0, 3.0, 5.0)),
    },
    DifficultyAxis.PARALLEL_SPACING: {
        AxisLevel.LOW: replace(BASELINE, include_hatch=True, parallel_spacing_factor=6.0),
        AxisLevel.MID: replace(BASELINE, include_hatch=True, parallel_spacing_factor=3.0),
        AxisLevel.HIGH: replace(BASELINE, include_hatch=True, parallel_spacing_factor=1.5),
    },
    DifficultyAxis.DASH: {
        AxisLevel.LOW: replace(BASELINE, dash_pattern=None),
        AxisLevel.MID: replace(BASELINE, dash_pattern=(40.0, 20.0, 8.0, 20.0)),
        AxisLevel.HIGH: replace(BASELINE, dash_pattern=(20.0, 12.0, 4.0, 12.0)),
    },
    DifficultyAxis.ANGLE_RANDOM: {
        AxisLevel.LOW: replace(BASELINE, randomize_angles=False),
        AxisLevel.MID: replace(BASELINE, randomize_angles=True),
        AxisLevel.HIGH: replace(BASELINE, randomize_angles=True, n_lines=28),
    },
    DifficultyAxis.ARC_SWEEP: {
        AxisLevel.LOW: replace(BASELINE, arc_sweep_degrees=360.0, n_arcs=2, n_circles=4),
        AxisLevel.MID: replace(BASELINE, arc_sweep_degrees=140.0),
        AxisLevel.HIGH: replace(BASELINE, arc_sweep_degrees=30.0, n_arcs=6, n_circles=1),
    },
}


def _pick_stroke(rng: np.random.Generator, widths: tuple[float, ...]) -> float:
    return float(widths[int(rng.integers(0, len(widths)))])


def _clip_segment(
    start: np.ndarray, end: np.ndarray, lo: float, hi: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Liang-Barsky 裁进正方形 [lo, hi]²。完全在外返回 None。"""
    delta = end - start
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-delta[0], start[0] - lo),
        (delta[0], hi - start[0]),
        (-delta[1], start[1] - lo),
        (delta[1], hi - start[1]),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return None
            continue
        ratio = q / p
        if p < 0.0:
            t0 = max(t0, ratio)
        else:
            t1 = min(t1, ratio)
        if t0 > t1:
            return None
    clipped_start = start + t0 * delta
    clipped_end = start + t1 * delta
    if float(np.linalg.norm(clipped_end - clipped_start)) < 20.0:
        return None
    return clipped_start, clipped_end


def _make_line(
    rng: np.random.Generator,
    params: SceneParams,
    forced_angle_degrees: float | None = None,
    origin: np.ndarray | None = None,
) -> TruthSegment:
    stroke = _pick_stroke(rng, params.stroke_widths)
    if forced_angle_degrees is not None:
        angle = math.radians(forced_angle_degrees)
    elif params.randomize_angles:
        angle = float(rng.uniform(0.0, math.pi))
    else:
        angle = float(rng.choice([0.0, math.pi / 2.0]))
    direction = np.array([math.cos(angle), math.sin(angle)])
    length = float(rng.uniform(180.0, 520.0))
    if origin is None:
        origin = np.array(
            [
                float(rng.uniform(MARGIN + 40.0, CANVAS - MARGIN - 40.0)),
                float(rng.uniform(MARGIN + 40.0, CANVAS - MARGIN - 40.0)),
            ]
        )
    start = origin - 0.5 * length * direction
    end = origin + 0.5 * length * direction
    clipped = _clip_segment(start, end, MARGIN, CANVAS - MARGIN)
    if clipped is None:
        start = np.array([MARGIN + 40.0, 200.0 + float(rng.uniform(0, 400))])
        end = start + length * np.array([1.0, 0.0])
        clipped = _clip_segment(start, end, MARGIN, CANVAS - MARGIN)
        assert clipped is not None
    start, end = clipped
    dash = params.dash_pattern if stroke <= min(params.stroke_widths) + 1e-6 else None
    return TruthSegment(
        stroke_width=stroke,
        start=(float(start[0]), float(start[1])),
        end=(float(end[0]), float(end[1])),
        dash_pattern=dash,
        line_class=LineClass.CENTER if dash is not None else LineClass.OUTLINE,
    )


def _add_crossing(
    rng: np.random.Generator,
    params: SceneParams,
    existing: list[TruthSegment],
    kind: str,
) -> TruthSegment | None:
    """在已有线段上构造指定类型的交叉，失败返回 None。"""
    if not existing:
        return None
    host = existing[int(rng.integers(0, len(existing)))]
    host_dir = host.direction
    min_angle = math.radians(params.min_crossing_angle_degrees)
    # 从最小角到 90° 采样，保证交叉足够锐/钝可分。
    offset = float(rng.uniform(min_angle, math.pi / 2.0))
    sign = 1.0 if rng.random() < 0.5 else -1.0
    other_dir = np.array(
        [
            host_dir[0] * math.cos(sign * offset) - host_dir[1] * math.sin(sign * offset),
            host_dir[0] * math.sin(sign * offset) + host_dir[1] * math.cos(sign * offset),
        ]
    )
    other_dir = other_dir / float(np.linalg.norm(other_dir))
    t = float(rng.uniform(0.25, 0.75))
    junction = host.start_array + t * (host.end_array - host.start_array)
    half = float(rng.uniform(90.0, 220.0))
    if kind == "X":
        start = junction - half * other_dir
        end = junction + half * other_dir
    elif kind == "T":
        start = junction.copy()
        end = junction + 2.0 * half * other_dir * (1.0 if rng.random() < 0.5 else -1.0)
    elif kind == "L":
        # 端点相接：把 host 的一端当作拐角，另一条从该端点出发。
        junction = host.end_array if rng.random() < 0.5 else host.start_array
        start = junction.copy()
        end = junction + 2.0 * half * other_dir
    else:
        return None
    clipped = _clip_segment(start, end, MARGIN, CANVAS - MARGIN)
    if clipped is None:
        return None
    start, end = clipped
    return TruthSegment(
        stroke_width=_pick_stroke(rng, params.stroke_widths),
        start=(float(start[0]), float(start[1])),
        end=(float(end[0]), float(end[1])),
    )


def _make_circle(rng: np.random.Generator, params: SceneParams) -> TruthArc:
    radius = float(rng.uniform(18.0, 70.0))
    center = (
        float(rng.uniform(MARGIN + radius + 10.0, CANVAS - MARGIN - radius - 10.0)),
        float(rng.uniform(MARGIN + radius + 10.0, CANVAS - MARGIN - radius - 10.0)),
    )
    return TruthArc(
        stroke_width=_pick_stroke(rng, params.stroke_widths),
        center=center,
        radius=radius,
        start_angle_degrees=0.0,
        sweep_angle_degrees=360.0,
    )


def _make_arc(rng: np.random.Generator, params: SceneParams) -> TruthArc:
    radius = float(rng.uniform(30.0, 90.0))
    center = (
        float(rng.uniform(MARGIN + radius + 10.0, CANVAS - MARGIN - radius - 10.0)),
        float(rng.uniform(MARGIN + radius + 10.0, CANVAS - MARGIN - radius - 10.0)),
    )
    start_angle = float(rng.uniform(0.0, 360.0))
    return TruthArc(
        stroke_width=_pick_stroke(rng, params.stroke_widths),
        center=center,
        radius=radius,
        start_angle_degrees=start_angle,
        sweep_angle_degrees=params.arc_sweep_degrees,
    )


def _make_hatch(rng: np.random.Generator, params: SceneParams) -> list[TruthSegment]:
    stroke = min(params.stroke_widths)
    spacing = params.parallel_spacing_factor * stroke
    angle = 45.0 if params.randomize_angles else 90.0
    direction = np.array(
        [math.cos(math.radians(angle)), math.sin(math.radians(angle))],
        dtype=np.float64,
    )
    normal = np.array([-direction[1], direction[0]])
    origin = np.array([280.0, 720.0])
    segments: list[TruthSegment] = []
    for index in range(params.hatch_count):
        offset = origin + index * spacing * normal
        start = offset - 70.0 * direction
        end = offset + 70.0 * direction
        clipped = _clip_segment(start, end, MARGIN, CANVAS - MARGIN)
        if clipped is None:
            continue
        start, end = clipped
        segments.append(
            TruthSegment(
                stroke_width=stroke,
                start=(float(start[0]), float(start[1])),
                end=(float(end[0]), float(end[1])),
            )
        )
    return segments


def generate_primitives(params: SceneParams) -> list[TruthPrimitive]:
    """按参数生成真值图元列表。同 seed 两次调用必须逐元素一致。"""
    rng = np.random.default_rng(params.seed)
    lines: list[TruthSegment] = []
    n_base = max(4, params.n_lines - params.n_target_crossings)
    for _ in range(n_base):
        lines.append(_make_line(rng, params))
    kind_cycle = list(params.crossing_kinds) or ["X"]
    attempts = 0
    while len(lines) < n_base + params.n_target_crossings and attempts < 80:
        kind = kind_cycle[attempts % len(kind_cycle)]
        extra = _add_crossing(rng, params, lines, kind)
        if extra is not None:
            lines.append(extra)
        attempts += 1
    primitives: list[TruthPrimitive] = list(lines)
    if params.include_hatch:
        primitives.extend(_make_hatch(rng, params))
    for _ in range(params.n_circles):
        primitives.append(_make_circle(rng, params))
    if abs(params.arc_sweep_degrees - 360.0) > 1e-6:
        for _ in range(params.n_arcs):
            primitives.append(_make_arc(rng, params))
    elif params.n_arcs > 0 and params.n_circles == 0:
        for _ in range(params.n_arcs):
            primitives.append(_make_circle(rng, params))
    return primitives


@dataclass(frozen=True)
class Scene:
    name: str
    params: SceneParams
    primitives: list[TruthPrimitive]
    antialiased: bool = True

    def render(self) -> np.ndarray:
        return render_primitives(
            self.primitives,
            canvas_width=self.params.canvas,
            canvas_height=self.params.canvas,
            antialiased=self.antialiased,
        )


def make_scene(name: str, params: SceneParams, antialiased: bool = True) -> Scene:
    return Scene(
        name=name,
        params=params,
        primitives=generate_primitives(params),
        antialiased=antialiased,
    )


def l0_scene(seed: int = 0, antialiased: bool = True) -> Scene:
    """L0：少交叉、直线+圆，约二十来个图元。"""
    params = SceneParams(
        seed=seed,
        n_lines=12,
        n_circles=4,
        n_arcs=0,
        n_target_crossings=1,
        min_crossing_angle_degrees=80.0,
        crossing_kinds=("X",),
        stroke_widths=(3.0,),
        randomize_angles=False,
        arc_sweep_degrees=360.0,
        dash_pattern=None,
        include_hatch=False,
    )
    return make_scene("L0", params, antialiased=antialiased)


def l2_scene(seed: int = 0, antialiased: bool = True) -> Scene:
    """L2：在基线上加入点划线与线宽区分。"""
    params = replace(
        BASELINE,
        seed=seed,
        dash_pattern=(40.0, 20.0, 8.0, 20.0),
        stroke_widths=(1.0, 3.0),
        n_lines=20,
        n_circles=3,
        n_arcs=2,
        arc_sweep_degrees=140.0,
        n_target_crossings=6,
    )
    return make_scene("L2", params, antialiased=antialiased)


def seeds_for_level(base_seed: int, n_images: int) -> tuple[int, ...]:
    assert n_images >= 1, f"每个难度至少一张图，收到 {n_images}"
    assert base_seed >= 0, f"base_seed 必须非负，收到 {base_seed}"
    return tuple(base_seed + image_index for image_index in range(n_images))


def indexed_name(level_name: str, image_index: int) -> str:
    assert level_name, "level_name 不能为空"
    assert image_index >= 0, f"image_index 必须非负，收到 {image_index}"
    return f"{level_name}_s{image_index:02d}"


def _rename_scene(scene: Scene, name: str) -> Scene:
    return Scene(
        name=name,
        params=scene.params,
        primitives=scene.primitives,
        antialiased=scene.antialiased,
    )


def l0_scenes(
    base_seed: int = 0,
    n_images: int = IMAGES_PER_LEVEL,
    antialiased: bool = True,
) -> list[Scene]:
    level_name = "L0" if antialiased else "binary_L0"
    scenes: list[Scene] = []
    for image_index, seed in enumerate(seeds_for_level(base_seed, n_images)):
        generated = l0_scene(seed=seed, antialiased=antialiased)
        scenes.append(_rename_scene(generated, indexed_name(level_name, image_index)))
    return scenes


def l1_levels(
    base_seed: int = 0,
    n_images: int = IMAGES_PER_LEVEL,
) -> list[tuple[str, list[Scene]]]:
    """L1 八轴 × 三档，按档分组返回。每档 n_images 张连续 seed。"""
    levels: list[tuple[str, list[Scene]]] = []
    for axis, axis_levels in AXIS_LEVELS.items():
        for level, params in axis_levels.items():
            level_name = f"L1_{axis.value}_{level.value}"
            scenes = [
                make_scene(indexed_name(level_name, image_index), replace(params, seed=seed))
                for image_index, seed in enumerate(seeds_for_level(base_seed, n_images))
            ]
            levels.append((level_name, scenes))
    return levels


def l1_scenes(
    base_seed: int = 0,
    n_images: int = IMAGES_PER_LEVEL,
) -> list[Scene]:
    """扁平版，不分组。"""
    return [scene for _, scenes in l1_levels(base_seed, n_images) for scene in scenes]


def l2_scenes(
    base_seed: int = 0,
    n_images: int = IMAGES_PER_LEVEL,
    antialiased: bool = True,
) -> list[Scene]:
    scenes: list[Scene] = []
    for image_index, seed in enumerate(seeds_for_level(base_seed, n_images)):
        generated = l2_scene(seed=seed, antialiased=antialiased)
        scenes.append(_rename_scene(generated, indexed_name("L2", image_index)))
    return scenes


def qualitative_scenes() -> list[Scene]:
    """钉住探针 0/1 已知行为的回归场景。"""
    scenes: list[Scene] = []
    for width in range(1, 9):
        scenes.append(
            Scene(
                name=f"qual_stroke_w{width}",
                params=SceneParams(stroke_widths=(float(width),)),
                primitives=[
                    TruthSegment(
                        stroke_width=float(width),
                        start=(120.0, 512.0),
                        end=(904.0, 512.0),
                    )
                ],
            )
        )
    for angle in (90.0, 60.0, 30.0, 15.0):
        half = 312.0
        rad = math.radians(angle / 2.0)
        scenes.append(
            Scene(
                name=f"qual_x_{int(angle)}",
                params=SceneParams(min_crossing_angle_degrees=angle),
                primitives=[
                    TruthSegment(
                        stroke_width=3.0,
                        start=(512.0 - half, 512.0),
                        end=(512.0 + half, 512.0),
                    ),
                    TruthSegment(
                        stroke_width=3.0,
                        start=(
                            512.0 - half * math.cos(rad),
                            512.0 - half * math.sin(rad),
                        ),
                        end=(
                            512.0 + half * math.cos(rad),
                            512.0 + half * math.sin(rad),
                        ),
                    ),
                ],
            )
        )
    scenes.append(
        Scene(
            name="qual_t",
            params=SceneParams(),
            primitives=[
                TruthSegment(stroke_width=3.0, start=(512.0, 200.0), end=(512.0, 824.0)),
                TruthSegment(stroke_width=3.0, start=(200.0, 200.0), end=(824.0, 200.0)),
            ],
        )
    )
    scenes.append(
        Scene(
            name="qual_l",
            params=SceneParams(),
            primitives=[
                TruthSegment(stroke_width=3.0, start=(300.0, 300.0), end=(300.0, 750.0)),
                TruthSegment(stroke_width=3.0, start=(300.0, 750.0), end=(750.0, 750.0)),
            ],
        )
    )
    scenes.append(
        Scene(
            name="qual_tangent",
            params=SceneParams(),
            primitives=[
                TruthSegment(stroke_width=3.0, start=(200.0, 712.0), end=(824.0, 712.0)),
                TruthArc(
                    stroke_width=3.0,
                    center=(512.0, 512.0),
                    radius=200.0,
                    start_angle_degrees=0.0,
                    sweep_angle_degrees=360.0,
                ),
            ],
        )
    )
    scenes.append(
        Scene(
            name="qual_dashed",
            params=SceneParams(dash_pattern=(40.0, 20.0, 8.0, 20.0)),
            primitives=[
                TruthSegment(
                    stroke_width=3.0,
                    start=(100.0, 512.0),
                    end=(924.0, 512.0),
                    dash_pattern=(40.0, 20.0, 8.0, 20.0),
                    line_class=LineClass.CENTER,
                )
            ],
        )
    )
    for factor in (0.5, 1.0, 2.0, 4.0, 6.0):
        spacing = factor * 1.0
        hatch = []
        for index in range(10):
            x = 300.0 + index * max(spacing, 2.0)
            hatch.append(
                TruthSegment(
                    stroke_width=1.0,
                    start=(x, 300.0),
                    end=(x, 700.0),
                )
            )
        scenes.append(
            Scene(
                name=f"qual_hatch_{factor:.1f}x",
                params=SceneParams(parallel_spacing_factor=factor, include_hatch=True),
                primitives=hatch,
            )
        )
    scenes.append(
        Scene(
            name="qual_full_circle",
            params=SceneParams(),
            primitives=[
                TruthArc(
                    stroke_width=3.0,
                    center=(512.0, 512.0),
                    radius=200.0,
                    start_angle_degrees=0.0,
                    sweep_angle_degrees=360.0,
                )
            ],
        )
    )
    for sweep in (30.0, 60.0, 90.0, 140.0, 360.0):
        scenes.append(
            Scene(
                name=f"qual_arc_{int(sweep)}",
                params=SceneParams(arc_sweep_degrees=sweep),
                primitives=[
                    TruthArc(
                        stroke_width=3.0,
                        center=(512.0, 512.0),
                        radius=200.0,
                        start_angle_degrees=-sweep / 2.0,
                        sweep_angle_degrees=sweep,
                    )
                ],
            )
        )
    return scenes


@dataclass(frozen=True)
class LevelJob:
    """一个难度档下的一张图：场景 + 可选退化。

    L3 各档是同一套 L0 几何叠不同退化，所以作业必须同时带场景和退化谱，
    否则入口分不清「L0 第 3 张」和「L0 第 3 张 + 纸纹」。
    """

    level_name: str
    scene: Scene
    degradation: Degradation | None = None


def _jobs_from_scenes(level_name: str, scenes: list[Scene]) -> list[LevelJob]:
    assert scenes, f"{level_name} 至少要有一张图"
    return [LevelJob(level_name=level_name, scene=scene) for scene in scenes]


def l3_levels(
    base_seed: int = 0,
    n_images: int = IMAGES_PER_LEVEL,
) -> list[tuple[str, list[LevelJob]]]:
    """七类退化各自一档，每档铺在 n_images 张 L0 上。

    退化里的随机量按 `scene.params.seed` 取，所以 n_images 张拿到的是
    n_images 个不同的噪声实现，而不是同一张脏图复制多份。
    """
    base_scenes = l0_scenes(base_seed, n_images, antialiased=True)
    levels: list[tuple[str, list[LevelJob]]] = []
    for spec in L3_PRESETS:
        level_name = f"L3_{spec.name}"
        jobs = [
            LevelJob(
                level_name=level_name,
                scene=_rename_scene(scene, indexed_name(level_name, image_index)),
                degradation=spec,
            )
            for image_index, scene in enumerate(base_scenes)
        ]
        levels.append((level_name, jobs))
    return levels


def graded_levels(
    base_seed: int = 0,
    n_images: int = IMAGES_PER_LEVEL,
) -> list[tuple[str, list[LevelJob]]]:
    """全部阶梯档，按 L0 / binary_L0 / L1 八轴×三档 / L2 / L3 七类 的顺序。

    L0 必须排第一：其余档的召回对照要用 L0 这 n_images 张的均值。
    """
    levels: list[tuple[str, list[LevelJob]]] = [
        ("L0", _jobs_from_scenes("L0", l0_scenes(base_seed, n_images, antialiased=True))),
        (
            "binary_L0",
            _jobs_from_scenes("binary_L0", l0_scenes(base_seed, n_images, antialiased=False)),
        ),
    ]
    for level_name, scenes in l1_levels(base_seed, n_images):
        levels.append((level_name, _jobs_from_scenes(level_name, scenes)))
    levels.append(("L2", _jobs_from_scenes("L2", l2_scenes(base_seed, n_images))))
    levels.extend(l3_levels(base_seed, n_images))
    assert levels[0][0] == "L0", "L0 必须排第一，后面各档要用它的均值当对照"
    return levels


def qualitative_level() -> tuple[str, list[LevelJob]]:
    """定性回归整体算一档，每个场景一张固定几何的图。"""
    return (
        QUALITATIVE_LEVEL_NAME,
        _jobs_from_scenes(QUALITATIVE_LEVEL_NAME, qualitative_scenes()),
    )
