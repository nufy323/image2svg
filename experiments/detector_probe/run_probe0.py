"""复现 docs/候选检测验证方案.md §2 探针 0，并导出 LSD 叠加可视化。

用法（仓库根目录）:
    python -m experiments.detector_probe.run_probe0
    python -m experiments.detector_probe.run_probe0 --out-dir /tmp/probe0
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

LINE_AA = cv2.LINE_AA
DEFAULT_CANVAS = 1024
INK_COLOR = 0
BACKGROUND = 255


@dataclass(frozen=True)
class SceneResult:
    name: str
    image: np.ndarray
    overlay: np.ndarray
    segment_count: int
    segments: np.ndarray
    notes: list[str]


def blank_canvas(size: int = DEFAULT_CANVAS) -> np.ndarray:
    return np.full((size, size), BACKGROUND, dtype=np.uint8)


def draw_segment(
    image: np.ndarray,
    start: tuple[float, float],
    end: tuple[float, float],
    width: int,
) -> None:
    cv2.line(
        image,
        (int(round(start[0])), int(round(start[1]))),
        (int(round(end[0])), int(round(end[1]))),
        INK_COLOR,
        thickness=width,
        lineType=LINE_AA,
    )


def draw_circle(
    image: np.ndarray,
    center: tuple[float, float],
    radius: float,
    width: int,
) -> None:
    cv2.circle(
        image,
        (int(round(center[0])), int(round(center[1]))),
        int(round(radius)),
        INK_COLOR,
        thickness=width,
        lineType=LINE_AA,
    )


def draw_arc(
    image: np.ndarray,
    center: tuple[float, float],
    radius: float,
    start_angle_degrees: float,
    sweep_angle_degrees: float,
    width: int,
) -> None:
    """用折线近似画圆弧（OpenCV ellipse 的角度约定与真值一致即可）。"""
    assert width > 0
    assert radius > 0.0
    point_count = max(32, int(abs(sweep_angle_degrees)))
    angles = np.radians(
        start_angle_degrees + np.linspace(0.0, sweep_angle_degrees, point_count)
    )
    points = np.stack(
        [
            center[0] + radius * np.cos(angles),
            center[1] + radius * np.sin(angles),
        ],
        axis=1,
    ).astype(np.int32)
    cv2.polylines(image, [points], isClosed=False, color=INK_COLOR, thickness=width, lineType=LINE_AA)


def draw_dashed_segment(
    image: np.ndarray,
    start: tuple[float, float],
    end: tuple[float, float],
    width: int,
    dash_pattern: tuple[float, ...],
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
            draw_segment(image, (float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])), width)
        cursor = piece_end
        index += 1


def detect_lsd(image: np.ndarray) -> np.ndarray:
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines, *_ = detector.detect(image)
    if lines is None:
        return np.zeros((0, 4), dtype=np.float32)
    return lines.reshape(-1, 4).astype(np.float32)


def overlay_segments(
    gray: np.ndarray,
    segments: np.ndarray,
    title: str,
) -> np.ndarray:
    color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    palette = [
        (0, 0, 255),
        (255, 0, 0),
        (0, 160, 0),
        (0, 140, 255),
        (200, 0, 200),
        (0, 200, 200),
        (80, 80, 255),
        (255, 120, 0),
    ]
    for index, (x1, y1, x2, y2) in enumerate(segments):
        color_bgr = palette[index % len(palette)]
        cv2.line(
            color,
            (int(round(x1)), int(round(y1))),
            (int(round(x2)), int(round(y2))),
            color_bgr,
            thickness=2,
            lineType=LINE_AA,
        )
        midpoint = (int(round((x1 + x2) / 2.0)), int(round((y1 + y2) / 2.0)))
        cv2.putText(
            color,
            str(index),
            midpoint,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color_bgr,
            1,
            LINE_AA,
        )
    cv2.putText(
        color,
        f"{title} | LSD n={len(segments)}",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (30, 30, 30),
        2,
        LINE_AA,
    )
    return color


def horizontal_edge_ys(segments: np.ndarray) -> list[float]:
    ys = []
    for x1, y1, x2, y2 in segments:
        ys.append(float((y1 + y2) / 2.0))
    return sorted(ys)


def run_scene(name: str, image: np.ndarray, notes: list[str]) -> SceneResult:
    segments = detect_lsd(image)
    overlay = overlay_segments(image, segments, name)
    return SceneResult(
        name=name,
        image=image,
        overlay=overlay,
        segment_count=len(segments),
        segments=segments,
        notes=notes,
    )


def scene_single_horizontal(width: int) -> SceneResult:
    image = blank_canvas()
    draw_segment(image, (100.0, 512.0), (924.0, 512.0), width)
    segments = detect_lsd(image)
    ys = horizontal_edge_ys(segments)
    notes = [f"段数={len(segments)}", f"边缘 y={ys}"]
    if len(ys) >= 2:
        notes.append(f"法向间距={ys[-1] - ys[0]:.2f}")
        notes.append(f"相对中心 512 的偏差={[round(y - 512.0, 2) for y in ys]}")
    return SceneResult(
        name=f"single_h_w{width}",
        image=image,
        overlay=overlay_segments(image, segments, f"single horizontal w={width}"),
        segment_count=len(segments),
        segments=segments,
        notes=notes,
    )


def scene_diagonal() -> SceneResult:
    image = blank_canvas()
    start, end = (200.0, 300.0), (824.0, 660.0)
    draw_segment(image, start, end, 3)
    return run_scene("diagonal_w3", image, ["真值 (200,300)->(824,660) w=3"])


def scene_x_cross() -> SceneResult:
    image = blank_canvas()
    draw_segment(image, (200.0, 512.0), (824.0, 512.0), 3)
    draw_segment(image, (512.0, 200.0), (512.0, 824.0), 3)
    segments = detect_lsd(image)
    lengths = sorted(float(np.hypot(x2 - x1, y2 - y1)) for x1, y1, x2, y2 in segments)
    notes = [
        f"段数={len(segments)}（真值 2 条线）",
        f"段长={ [round(length, 1) for length in lengths] }",
    ]
    return SceneResult(
        name="x_cross_90",
        image=image,
        overlay=overlay_segments(image, segments, "90deg X cross"),
        segment_count=len(segments),
        segments=segments,
        notes=notes,
    )


def scene_acute_cross() -> SceneResult:
    image = blank_canvas()
    # 约 20°：一条水平，一条倾斜
    draw_segment(image, (150.0, 512.0), (874.0, 512.0), 3)
    angle = math.radians(20.0)
    length = 360.0
    cx, cy = 512.0, 512.0
    dx, dy = length * math.cos(angle), length * math.sin(angle)
    draw_segment(image, (cx - dx, cy - dy), (cx + dx, cy + dy), 3)
    segments = detect_lsd(image)
    endpoints_x = []
    for x1, y1, x2, y2 in segments:
        endpoints_x.extend([float(x1), float(x2)])
    # 打断点大致落在靠近交点的端点簇
    near = sorted(x for x in endpoints_x if 500.0 <= x <= 560.0)
    notes = [
        f"段数={len(segments)}",
        f"交点附近端点 x={ [round(value, 1) for value in near] }",
    ]
    if near:
        notes.append(f"打断点跨度≈{near[-1] - near[0]:.1f}px")
    return SceneResult(
        name="acute_cross_20",
        image=image,
        overlay=overlay_segments(image, segments, "20deg acute cross"),
        segment_count=len(segments),
        segments=segments,
        notes=notes,
    )


def scene_t_junction() -> SceneResult:
    image = blank_canvas()
    # 竖干 + 横顶，形成 T
    draw_segment(image, (512.0, 200.0), (512.0, 824.0), 3)
    draw_segment(image, (200.0, 200.0), (824.0, 200.0), 3)
    segments = detect_lsd(image)
    lengths = sorted(float(np.hypot(x2 - x1, y2 - y1)) for x1, y1, x2, y2 in segments)
    notes = [
        f"段数={len(segments)}",
        f"段长={ [round(length, 1) for length in lengths] }",
        "最长段应对应未被遮挡的那条边缘",
    ]
    return SceneResult(
        name="t_junction",
        image=image,
        overlay=overlay_segments(image, segments, "T junction"),
        segment_count=len(segments),
        segments=segments,
        notes=notes,
    )


def scene_dashed() -> SceneResult:
    image = blank_canvas()
    draw_dashed_segment(
        image,
        (100.0, 512.0),
        (924.0, 512.0),
        3,
        dash_pattern=(40.0, 20.0, 8.0, 20.0),
    )
    return run_scene("dashed_centerline", image, ["真值 1 个图元（点划线）"])


def scene_circle() -> SceneResult:
    image = blank_canvas()
    draw_circle(image, (512.0, 512.0), 200.0, 3)
    segments = detect_lsd(image)
    circles = cv2.HoughCircles(
        image,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=80,
        param1=100,
        param2=40,
        minRadius=150,
        maxRadius=250,
    )
    notes = [f"LSD 段数={len(segments)}"]
    if circles is not None:
        circles = np.round(circles[0], 2)
        notes.append(f"HoughCircles n={len(circles)}: {circles.tolist()}")
    else:
        notes.append("HoughCircles: none")
    return SceneResult(
        name="full_circle",
        image=image,
        overlay=overlay_segments(image, segments, "full circle r=200"),
        segment_count=len(segments),
        segments=segments,
        notes=notes,
    )


def scene_arc() -> SceneResult:
    image = blank_canvas()
    draw_arc(image, (512.0, 512.0), 200.0, -70.0, 140.0, 3)
    return run_scene("arc_140", image, ["圆弧 140°, r=200, w=3"])


def scene_x_noisy() -> SceneResult:
    image = blank_canvas()
    draw_segment(image, (200.0, 512.0), (824.0, 512.0), 3)
    draw_segment(image, (512.0, 200.0), (512.0, 824.0), 3)
    blurred = cv2.GaussianBlur(image, ksize=(0, 0), sigmaX=1.2, sigmaY=1.2)
    noise = np.random.default_rng(0).normal(0.0, 12.0, blurred.shape)
    noisy = np.clip(blurred.astype(np.float64) + noise, 0, 255).astype(np.uint8)
    return run_scene("x_cross_noisy", noisy, ["高斯模糊 σ=1.2 + 高斯噪声 σ=12"])


def build_contact_sheet(overlays: list[np.ndarray], cols: int = 3) -> np.ndarray:
    assert overlays
    height, width = overlays[0].shape[:2]
    rows = math.ceil(len(overlays) / cols)
    sheet = np.full((rows * height, cols * width, 3), 240, dtype=np.uint8)
    for index, overlay in enumerate(overlays):
        row, col = divmod(index, cols)
        resized = overlay if overlay.shape[:2] == (height, width) else cv2.resize(overlay, (width, height))
        y0, x0 = row * height, col * width
        sheet[y0 : y0 + height, x0 : x0 + width] = resized
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/detector_probe/output_probe0"),
        help="可视化输出目录",
    )
    args = parser.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    scenes = [
        scene_single_horizontal(3),
        scene_single_horizontal(1),
        scene_diagonal(),
        scene_x_cross(),
        scene_acute_cross(),
        scene_t_junction(),
        scene_dashed(),
        scene_circle(),
        scene_arc(),
        scene_x_noisy(),
    ]

    print(f"OpenCV {cv2.__version__} | out={out_dir.resolve()}")
    print("-" * 72)
    overlays_for_sheet: list[np.ndarray] = []
    for scene in scenes:
        gray_path = out_dir / f"{scene.name}_input.png"
        overlay_path = out_dir / f"{scene.name}_lsd.png"
        cv2.imwrite(str(gray_path), scene.image)
        cv2.imwrite(str(overlay_path), scene.overlay)
        overlays_for_sheet.append(scene.overlay)
        print(f"[{scene.name}] segments={scene.segment_count}")
        for note in scene.notes:
            print(f"  - {note}")
        print(f"  -> {overlay_path}")

    # 缩略拼接，便于一眼对照
    thumb_size = 512
    thumbs = [cv2.resize(overlay, (thumb_size, thumb_size)) for overlay in overlays_for_sheet]
    sheet = build_contact_sheet(thumbs, cols=5)
    sheet_path = out_dir / "probe0_contact_sheet.png"
    cv2.imwrite(str(sheet_path), sheet)
    print("-" * 72)
    print(f"contact sheet -> {sheet_path}")


if __name__ == "__main__":
    main()
