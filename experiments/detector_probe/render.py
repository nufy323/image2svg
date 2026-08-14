"""把真值几何画成灰度位图。抗锯齿与二值是两种渲染模式，必须显式选择。

真实交付图（test_png）是纯二值、无抗锯齿；探针 0/1 用 LINE_AA。两种模式
下边缘亚像素定位差一个量级，混用会把精度数字讲成另一类图的故事。
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from experiments.detector_probe.geometry import TruthArc, TruthPrimitive, TruthSegment

INK_COLOR = 0
BACKGROUND = 255
DEFAULT_CANVAS = 1024


def blank_canvas(width: int = DEFAULT_CANVAS, height: int | None = None) -> np.ndarray:
    if height is None:
        height = width
    assert width > 0 and height > 0
    return np.full((height, width), BACKGROUND, dtype=np.uint8)


def _line_type(antialiased: bool) -> int:
    return cv2.LINE_AA if antialiased else cv2.LINE_8


def draw_segment(
    image: np.ndarray,
    start: tuple[float, float],
    end: tuple[float, float],
    width: int,
    antialiased: bool = True,
) -> None:
    assert width > 0, f"线宽必须为正，收到 {width}"
    cv2.line(
        image,
        (int(round(start[0])), int(round(start[1]))),
        (int(round(end[0])), int(round(end[1]))),
        INK_COLOR,
        thickness=width,
        lineType=_line_type(antialiased),
    )


def draw_circle(
    image: np.ndarray,
    center: tuple[float, float],
    radius: float,
    width: int,
    antialiased: bool = True,
) -> None:
    assert width > 0
    assert radius > 0.0
    cv2.circle(
        image,
        (int(round(center[0])), int(round(center[1]))),
        int(round(radius)),
        INK_COLOR,
        thickness=width,
        lineType=_line_type(antialiased),
    )


def draw_arc(
    image: np.ndarray,
    center: tuple[float, float],
    radius: float,
    start_angle_degrees: float,
    sweep_angle_degrees: float,
    width: int,
    antialiased: bool = True,
) -> None:
    """用 OpenCV ellipse 画真弧，不用折线近似。

    探针 1 已证明折线顶点取整会把短弧圆心误差放大到 13~20px。合成盘点必须
    走真弧光栅化，否则量到的是渲染器病态而不是检测器。
    """
    assert width > 0
    assert radius > 0.0
    axes = (int(round(radius)), int(round(radius)))
    end_angle = start_angle_degrees + sweep_angle_degrees
    cv2.ellipse(
        image,
        (int(round(center[0])), int(round(center[1]))),
        axes,
        0.0,
        start_angle_degrees,
        end_angle,
        INK_COLOR,
        thickness=width,
        lineType=_line_type(antialiased),
    )


def draw_dashed_segment(
    image: np.ndarray,
    start: tuple[float, float],
    end: tuple[float, float],
    width: int,
    dash_pattern: tuple[float, ...],
    antialiased: bool = True,
) -> None:
    start_array = np.asarray(start, dtype=np.float64)
    end_array = np.asarray(end, dtype=np.float64)
    delta = end_array - start_array
    length = float(np.linalg.norm(delta))
    assert length > 0.0
    direction = delta / length
    cursor = 0.0
    index = 0
    while cursor < length:
        piece = dash_pattern[index % len(dash_pattern)]
        is_ink = index % 2 == 0
        piece_end = min(cursor + piece, length)
        if is_ink and piece_end > cursor:
            p0 = start_array + direction * cursor
            p1 = start_array + direction * piece_end
            draw_segment(
                image,
                (float(p0[0]), float(p0[1])),
                (float(p1[0]), float(p1[1])),
                width,
                antialiased=antialiased,
            )
        cursor = piece_end
        index += 1


def render_primitives(
    primitives: list[TruthPrimitive],
    canvas_width: int = DEFAULT_CANVAS,
    canvas_height: int | None = None,
    antialiased: bool = True,
) -> np.ndarray:
    """按真值图元列表渲染。dash_pattern 只影响墨迹，不影响图元个数。"""
    image = blank_canvas(canvas_width, canvas_height)
    for primitive in primitives:
        width = max(1, int(round(primitive.stroke_width)))
        if isinstance(primitive, TruthSegment):
            if primitive.dash_pattern is None:
                draw_segment(image, primitive.start, primitive.end, width, antialiased)
            else:
                draw_dashed_segment(
                    image,
                    primitive.start,
                    primitive.end,
                    width,
                    primitive.dash_pattern,
                    antialiased,
                )
        elif isinstance(primitive, TruthArc):
            if abs(abs(primitive.sweep_angle_degrees) - 360.0) < 1e-6:
                draw_circle(image, primitive.center, primitive.radius, width, antialiased)
            else:
                draw_arc(
                    image,
                    primitive.center,
                    primitive.radius,
                    primitive.start_angle_degrees,
                    primitive.sweep_angle_degrees,
                    width,
                    antialiased,
                )
        else:
            raise TypeError(f"未知真值类型: {type(primitive)}")
    return image
