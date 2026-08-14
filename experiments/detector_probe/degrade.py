"""§5.4 六类退化。暗墨白底：erode 加粗墨迹，dilate 吃掉墨迹。"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from experiments.detector_probe.geometry import TruthArc, TruthPrimitive, TruthSegment


@dataclass(frozen=True)
class Degradation:
    name: str
    binarize: str | None = None
    morphology: str | None = None
    morphology_ksize: int = 3
    break_strokes: bool = False
    jpeg_quality: int | None = None
    paper_texture_sigma: float | None = None
    rotate_degrees: float = 0.0


L3_PRESETS: tuple[Degradation, ...] = (
    Degradation(name="binarize_otsu", binarize="otsu"),
    Degradation(name="ink_thicken", morphology="erode", morphology_ksize=3),
    Degradation(name="ink_thin", morphology="dilate", morphology_ksize=3),
    Degradation(name="stroke_break", break_strokes=True),
    Degradation(name="jpeg_q40", jpeg_quality=40),
    Degradation(name="paper_texture", paper_texture_sigma=18.0),
    Degradation(name="rotate_3deg", rotate_degrees=3.0),
)


def _binarize(image: np.ndarray, method: str) -> np.ndarray:
    if method == "otsu":
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary
    if method == "adaptive":
        return cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 8
        )
    raise ValueError(f"未知二值化方法: {method}")


def _morphology(image: np.ndarray, operation: str, ksize: int) -> np.ndarray:
    kernel = np.ones((ksize, ksize), dtype=np.uint8)
    # 白底黑墨：erode 扩张黑色（加粗），dilate 扩张白色（变细）。
    if operation == "erode":
        return cv2.erode(image, kernel)
    if operation == "dilate":
        return cv2.dilate(image, kernel)
    raise ValueError(f"未知形态学操作: {operation}")


def _break_strokes(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    broken = image.copy()
    height, width = image.shape
    for _ in range(12):
        x = int(rng.integers(10, max(11, width - 10)))
        y = int(rng.integers(10, max(11, height - 10)))
        cv2.circle(broken, (x, y), 2, 255, thickness=-1)
    return broken


def _jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok, "JPEG 编码失败"
    decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    assert decoded is not None
    return decoded


def _paper_texture(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(1.0, sigma / 255.0, size=image.shape)
    low_freq = cv2.GaussianBlur(noise.astype(np.float32), (0, 0), 12.0)
    modulated = np.clip(image.astype(np.float32) * low_freq, 0, 255)
    return modulated.astype(np.uint8)


def _rotate_image(image: np.ndarray, degrees: float) -> np.ndarray:
    height, width = image.shape
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), degrees, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def _rotate_point(point: tuple[float, float], center: tuple[float, float], degrees: float) -> tuple[float, float]:
    radians = np.deg2rad(degrees)
    cosine, sine = float(np.cos(radians)), float(np.sin(radians))
    dx = point[0] - center[0]
    dy = point[1] - center[1]
    # OpenCV 旋转方向：正角逆时针，但图像 y 向下，矩阵与 getRotationMatrix2D 一致。
    rx = cosine * dx + sine * dy
    ry = -sine * dx + cosine * dy
    return (center[0] + rx, center[1] + ry)


def transform_primitives(
    primitives: list[TruthPrimitive],
    image_shape: tuple[int, int],
    degrees: float,
) -> list[TruthPrimitive]:
    """旋转真值，与图像同步。角度 0 时原样返回。"""
    if abs(degrees) < 1e-9:
        return primitives
    height, width = image_shape
    center = (width / 2.0, height / 2.0)
    transformed: list[TruthPrimitive] = []
    for primitive in primitives:
        if isinstance(primitive, TruthSegment):
            transformed.append(
                TruthSegment(
                    stroke_width=primitive.stroke_width,
                    line_class=primitive.line_class,
                    start=_rotate_point(primitive.start, center, degrees),
                    end=_rotate_point(primitive.end, center, degrees),
                    dash_pattern=primitive.dash_pattern,
                )
            )
        elif isinstance(primitive, TruthArc):
            transformed.append(
                TruthArc(
                    stroke_width=primitive.stroke_width,
                    line_class=primitive.line_class,
                    center=_rotate_point(primitive.center, center, degrees),
                    radius=primitive.radius,
                    start_angle_degrees=primitive.start_angle_degrees - degrees,
                    sweep_angle_degrees=primitive.sweep_angle_degrees,
                )
            )
        else:
            raise TypeError(f"未知真值类型: {type(primitive)}")
    return transformed


def apply_degradation(
    image: np.ndarray,
    spec: Degradation,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    degraded = image.copy()
    if spec.binarize is not None:
        degraded = _binarize(degraded, spec.binarize)
    if spec.morphology is not None:
        degraded = _morphology(degraded, spec.morphology, spec.morphology_ksize)
    if spec.break_strokes:
        degraded = _break_strokes(degraded, rng)
    if spec.jpeg_quality is not None:
        degraded = _jpeg(degraded, spec.jpeg_quality)
    if spec.paper_texture_sigma is not None:
        degraded = _paper_texture(degraded, spec.paper_texture_sigma, rng)
    if abs(spec.rotate_degrees) > 1e-9:
        degraded = _rotate_image(degraded, spec.rotate_degrees)
    return degraded
