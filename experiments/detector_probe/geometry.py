"""真值几何、候选几何，以及探针所需的最小几何计算。

坐标约定与渲染一致：原点在左上角，x 向右，y 向下，单位为像素。
`left_normal(d)` 定义为 `(-dy, dx)`。在 y 向下的图像坐标里它指向前进方向的
右手侧，但名字沿用数学惯例；detect.py 的边缘配对依赖这个定义的符号，
改动前先读该模块 SAME_STROKE_OFFSET_SIGN 处的标定说明。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

# 沿线等距采样的步长。覆盖率与法向误差都建立在采样点上，1 像素在 1024
# 网格下足够细，同时比逐像素遍历便宜一个量级。
DEFAULT_SAMPLE_SPACING_PX = 1.0

# 纯数值保护用的容差，不是业务阈值。业务阈值一律由调用方显式传入。
EPSILON = 1e-9

# 判定交点落在图元端点还是内部时的容差。取 1 像素：小于抗锯齿的影响范围，
# 又足以吸收真值坐标本身的浮点误差。
CROSSING_ENDPOINT_TOLERANCE_PX = 1.0


class LineClass(str, Enum):
    """CAD-Profile SVG 的三个 class，见 docs/技术方案讨论_V2.md §4.5。"""

    OUTLINE = "outline"
    CENTER = "center"
    HIDDEN = "hidden"


class CrossingKind(str, Enum):
    """交叉点类型，与 docs/技术方案讨论_V2.md §7.1 的评测协议一致。"""

    X = "X"  # 两个图元都在内部相交，即穿越
    T = "T"  # 一个图元的端点落在另一个图元的内部
    L = "L"  # 两个端点相接，即拐角
    TANGENT = "tangent"  # 相切


def as_point_array(point: tuple[float, float] | np.ndarray) -> np.ndarray:
    """把点统一成 float64 的 (2,) 数组，顺带校验形状。"""
    array = np.asarray(point, dtype=np.float64).reshape(-1)
    assert array.shape == (2,), f"点必须是二维坐标，收到 {array.shape}"
    return array


def unit_direction(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """单位方向向量。零长度线段是调用方的错误，直接断言拦下。"""
    delta = end - start
    norm = float(np.linalg.norm(delta))
    assert norm > EPSILON, "零长度线段没有方向"
    return delta / norm


def left_normal(direction: np.ndarray) -> np.ndarray:
    """方向向量的左法向。见模块文档对坐标系的说明。"""
    return np.array([-direction[1], direction[0]], dtype=np.float64)


def cross_2d(first: np.ndarray, second: np.ndarray) -> float:
    """二维叉积的标量形式。

    不用 `np.cross`：它在 NumPy 2.0 起对二维向量已废弃（实测在
    `-W error::DeprecationWarning` 下直接报错）。
    """
    return float(first[0] * second[1] - first[1] * second[0])


def point_to_segment_distances(
    points: np.ndarray, start: np.ndarray, end: np.ndarray
) -> np.ndarray:
    """一批点到一条线段的最短距离，向量化实现。

    返回形状 (N,)。注意是到「线段」而不是到「直线」的距离，投影落在端点
    之外时按端点距离计。
    """
    points = np.atleast_2d(np.asarray(points, dtype=np.float64))
    assert points.shape[1] == 2, f"points 形状应为 (N, 2)，收到 {points.shape}"
    delta = end - start
    length_squared = float(delta @ delta)
    if length_squared < EPSILON:
        return np.linalg.norm(points - start, axis=1)
    projection = np.clip(((points - start) @ delta) / length_squared, 0.0, 1.0)
    closest = start + projection[:, None] * delta
    return np.linalg.norm(points - closest, axis=1)


def axial_overlap_length(
    reference_start: np.ndarray,
    reference_end: np.ndarray,
    other_start: np.ndarray,
    other_end: np.ndarray,
) -> float:
    """把 other 投影到 reference 的轴上，返回两者在该轴上的重叠长度。

    边缘配对要求两条边缘沿轴方向确有重叠，否则同一条直线上前后两段互不
    相干的边缘会被配成一对。
    """
    direction = unit_direction(reference_start, reference_end)
    reference_span = (0.0, float((reference_end - reference_start) @ direction))
    other_projections = sorted(
        float((point - reference_start) @ direction)
        for point in (other_start, other_end)
    )
    overlap = min(reference_span[1], other_projections[1]) - max(
        reference_span[0], other_projections[0]
    )
    return max(0.0, overlap)


@dataclass(frozen=True, kw_only=True)
class TruthPrimitive:
    """真值图元的公共部分。

    统一用仅限关键字构造：继承链上字段顺序由父类先占位，位置参数极易写错。

    stroke_width 是渲染线宽，检测器看到的是这个宽度的两条边缘，因此它同时
    是边缘配对的量程依据。
    """

    stroke_width: float
    line_class: LineClass = LineClass.OUTLINE

    def sample_points(
        self,
        spacing: float = DEFAULT_SAMPLE_SPACING_PX,
        inked_only: bool = True,
    ) -> np.ndarray:
        raise NotImplementedError

    @property
    def inked_length(self) -> float:
        raise NotImplementedError

    @property
    def full_extent_length(self) -> float:
        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class TruthSegment(TruthPrimitive):
    """一条直线图元。

    dash_pattern 是「划长, 间隔, 划长, 间隔, ...」的像素长度序列，None 表示
    实线。**一条点划线在真值里始终是一个图元**（§4.5 的核心要求），线型只
    影响渲染出的墨迹分布，不影响真值的图元个数。
    """

    start: tuple[float, float] = (0.0, 0.0)
    end: tuple[float, float] = (1.0, 0.0)
    dash_pattern: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        assert self.stroke_width > 0.0, f"线宽必须为正，收到 {self.stroke_width}"
        assert self.length > EPSILON, "真值线段长度不能为零"
        if self.dash_pattern is not None:
            assert len(self.dash_pattern) >= 2, "dash_pattern 至少需要一对「划长, 间隔」"
            assert all(value > 0.0 for value in self.dash_pattern), "dash_pattern 各项必须为正"

    @property
    def start_array(self) -> np.ndarray:
        return as_point_array(self.start)

    @property
    def end_array(self) -> np.ndarray:
        return as_point_array(self.end)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end_array - self.start_array))

    @property
    def direction(self) -> np.ndarray:
        return unit_direction(self.start_array, self.end_array)

    @property
    def midpoint(self) -> np.ndarray:
        return (self.start_array + self.end_array) / 2.0

    @property
    def full_extent_length(self) -> float:
        return self.length

    def inked_spans(self) -> list[tuple[float, float]]:
        """返回带墨迹的参数区间列表，参数是从 start 起算的弧长。

        实线返回单个整段区间；虚线按 dash_pattern 循环切分。
        """
        if self.dash_pattern is None:
            return [(0.0, self.length)]
        spans: list[tuple[float, float]] = []
        cursor = 0.0
        index = 0
        while cursor < self.length - EPSILON:
            piece = self.dash_pattern[index % len(self.dash_pattern)]
            is_ink = index % 2 == 0
            end = min(cursor + piece, self.length)
            if is_ink and end - cursor > EPSILON:
                spans.append((cursor, end))
            cursor = end
            index += 1
        return spans

    @property
    def inked_length(self) -> float:
        return sum(end - start for start, end in self.inked_spans())

    def sample_points(
        self,
        spacing: float = DEFAULT_SAMPLE_SPACING_PX,
        inked_only: bool = True,
    ) -> np.ndarray:
        """沿线等距采样。

        inked_only=True 只在有墨迹的区间上采样，用于度量「检测器有没有把它
        看到的东西找回来」；False 在整个跨度上采样，用于度量「模型还要跨过
        多少空白」。两个数都要报，理由见 metrics.py。
        """
        assert spacing > 0.0, "采样步长必须为正"
        spans = self.inked_spans() if inked_only else [(0.0, self.length)]
        direction = self.direction
        origin = self.start_array
        chunks = []
        for span_start, span_end in spans:
            count = max(2, int(math.ceil((span_end - span_start) / spacing)) + 1)
            parameters = np.linspace(span_start, span_end, count)
            chunks.append(origin + parameters[:, None] * direction)
        return np.vstack(chunks)

    def decompose_offsets(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """把一批点相对本线段分解成（沿轴坐标, 带符号法向偏移）。

        端点精度必须按这两个分量分开报：实测法向分量在边缘配对后是 0.05
        像素级，沿轴分量是 0.5~1 像素级，合成欧氏距离会让沿轴误差淹没掉
        法向精度这个真正的卖点。
        """
        points = np.atleast_2d(np.asarray(points, dtype=np.float64))
        relative = points - self.start_array
        direction = self.direction
        return relative @ direction, relative @ left_normal(direction)


@dataclass(frozen=True, kw_only=True)
class TruthArc(TruthPrimitive):
    """一段圆弧或整圆，角度按度、顺 y 向下的图像坐标系。

    整圆用 start_angle=0、sweep_angle=360 表示。圆弧是 LSD 这类直线检测器的
    明显短板，纳入探针是为了把这个短板量出来，而不是指望它好。
    """

    center: tuple[float, float] = (0.0, 0.0)
    radius: float = 1.0
    start_angle_degrees: float = 0.0
    sweep_angle_degrees: float = 360.0

    def __post_init__(self) -> None:
        assert self.stroke_width > 0.0, f"线宽必须为正，收到 {self.stroke_width}"
        assert self.radius > EPSILON, f"半径必须为正，收到 {self.radius}"
        assert 0.0 < abs(self.sweep_angle_degrees) <= 360.0, (
            f"张角必须落在 (0, 360] 内，收到 {self.sweep_angle_degrees}"
        )

    @property
    def center_array(self) -> np.ndarray:
        return as_point_array(self.center)

    @property
    def full_extent_length(self) -> float:
        return abs(math.radians(self.sweep_angle_degrees)) * self.radius

    @property
    def inked_length(self) -> float:
        return self.full_extent_length

    def sample_points(
        self,
        spacing: float = DEFAULT_SAMPLE_SPACING_PX,
        inked_only: bool = True,
    ) -> np.ndarray:
        assert spacing > 0.0, "采样步长必须为正"
        count = max(2, int(math.ceil(self.full_extent_length / spacing)) + 1)
        angles = np.radians(
            self.start_angle_degrees
            + np.linspace(0.0, self.sweep_angle_degrees, count)
        )
        offsets = np.stack([np.cos(angles), np.sin(angles)], axis=1) * self.radius
        return self.center_array + offsets


@dataclass(frozen=True)
class Candidate:
    """检测器产出的一条候选。

    同一个数据结构承载两个阶段的产物，靠 source 区分：原始边缘，以及边缘
    配对后的中心线。两者必须分开统计，因为原始边缘带 ±线宽/2 的系统性
    法向偏移，直接当图元用会重现 §2.3 批评骨架化的那类偏移。
    """

    start: tuple[float, float]
    end: tuple[float, float]
    source: str
    stroke_width_estimate: float | None = None
    member_edge_indices: tuple[int, ...] = field(default_factory=tuple)

    @property
    def start_array(self) -> np.ndarray:
        return as_point_array(self.start)

    @property
    def end_array(self) -> np.ndarray:
        return as_point_array(self.end)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end_array - self.start_array))

    @property
    def midpoint(self) -> np.ndarray:
        return (self.start_array + self.end_array) / 2.0

    @property
    def direction(self) -> np.ndarray:
        return unit_direction(self.start_array, self.end_array)

    def endpoints(self) -> np.ndarray:
        return np.stack([self.start_array, self.end_array])


@dataclass(frozen=True)
class TruthCrossing:
    """两个真值图元的交点。"""

    point: tuple[float, float]
    kind: CrossingKind
    primitive_indices: tuple[int, int]
    angle_degrees: float

    @property
    def point_array(self) -> np.ndarray:
        return as_point_array(self.point)


def segment_crossing(
    first: TruthSegment,
    second: TruthSegment,
    first_index: int,
    second_index: int,
    endpoint_tolerance: float = CROSSING_ENDPOINT_TOLERANCE_PX,
) -> TruthCrossing | None:
    """求两条真值线段的交点并判定类型，平行或不相交返回 None。

    类型判定按交点到各自端点的距离：都在内部记 X，一端在端点记 T，两端都
    在端点记 L。这与 §7.1 的评测协议一致，实现集中在这里以免多处各写一遍。
    """
    p = first.start_array
    r = first.end_array - first.start_array
    q = second.start_array
    s = second.end_array - second.start_array
    denominator = cross_2d(r, s)
    if abs(denominator) < EPSILON:
        return None  # 平行或共线，按 §7.1 归入退化情形，不计入交叉点
    first_parameter = cross_2d(q - p, s) / denominator
    second_parameter = cross_2d(q - p, r) / denominator
    if not (0.0 <= first_parameter <= 1.0 and 0.0 <= second_parameter <= 1.0):
        return None
    point = p + first_parameter * r

    first_at_endpoint = min(
        first_parameter * first.length, (1.0 - first_parameter) * first.length
    ) <= endpoint_tolerance
    second_at_endpoint = min(
        second_parameter * second.length, (1.0 - second_parameter) * second.length
    ) <= endpoint_tolerance
    if first_at_endpoint and second_at_endpoint:
        kind = CrossingKind.L
    elif first_at_endpoint or second_at_endpoint:
        kind = CrossingKind.T
    else:
        kind = CrossingKind.X

    cosine = abs(float(first.direction @ second.direction))
    angle_degrees = math.degrees(math.acos(min(1.0, cosine)))
    return TruthCrossing(
        point=(float(point[0]), float(point[1])),
        kind=kind,
        primitive_indices=(first_index, second_index),
        angle_degrees=angle_degrees,
    )


def collect_truth_crossings(
    primitives: list[TruthPrimitive],
    endpoint_tolerance: float = CROSSING_ENDPOINT_TOLERANCE_PX,
) -> list[TruthCrossing]:
    """枚举所有直线两两之间的交点。

    圆弧参与的交点暂不计算：本探针对圆弧只量覆盖率，圆弧交点的评测留给
    §7.1 的正式指标实现，那里需要的精度和分类都更细。
    """
    segments = [
        (index, primitive)
        for index, primitive in enumerate(primitives)
        if isinstance(primitive, TruthSegment)
    ]
    crossings: list[TruthCrossing] = []
    for first_position, (first_index, first) in enumerate(segments):
        for second_index, second in segments[first_position + 1 :]:
            crossing = segment_crossing(
                first, second, first_index, second_index, endpoint_tolerance
            )
            if crossing is not None:
                crossings.append(crossing)
    return crossings
