"""把探针 0 / 探针 1 的检测管线接到一张真实位图上。

合成场景脚本（run_probe0 / run_probe1）自己画图；本入口只负责读图、跑同一
套管线、导出叠加可视化。没有真值对象，因此只报检测器侧的计数与分布，
不报召回率。

用法（仓库根目录）:
    python -m experiments.detector_probe.run_on_image
    python -m experiments.detector_probe.run_on_image --image experiments/page.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from experiments.detector_probe.run_probe0 import detect_lsd
from experiments.detector_probe.run_probe1 import (
    ARC_CANDIDATE_MAX_SEGMENT_LENGTH_PX,
    Centerline,
    draw_overlay,
    extract_circles,
    merge_collinear,
    merge_concentric_circles,
    pair_edges_into_centerlines,
)

LINE_AA = cv2.LINE_AA
DEFAULT_IMAGE = Path("experiments/page.png")
DEFAULT_OUT_DIR = Path("experiments/detector_probe/output_page")
DEFAULT_MAX_CIRCLES = 16
SHORT_SEGMENT_PX = 10.0
LSD_LABEL_LIMIT = 80


def load_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert image is not None, f"读图失败: {path}"
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def segment_lengths(segments: np.ndarray) -> np.ndarray:
    if len(segments) == 0:
        return np.zeros((0,), dtype=np.float64)
    return np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])


def percentile_text(values: np.ndarray) -> str:
    if len(values) == 0:
        return "空"
    percentiles = np.percentile(values, [10, 50, 90])
    return (
        f"n={len(values)} min={values.min():.1f} p10={percentiles[0]:.1f}"
        f" p50={percentiles[1]:.1f} p90={percentiles[2]:.1f} max={values.max():.1f}"
        f" mean={values.mean():.1f}"
    )


def overlay_lsd(gray: np.ndarray, segments: np.ndarray, title: str) -> np.ndarray:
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
    label_each = len(segments) <= LSD_LABEL_LIMIT
    for index, (x1, y1, x2, y2) in enumerate(segments):
        color_bgr = palette[index % len(palette)]
        cv2.line(
            color,
            (int(round(x1)), int(round(y1))),
            (int(round(x2)), int(round(y2))),
            color_bgr,
            thickness=1,
            lineType=LINE_AA,
        )
        if label_each:
            midpoint = (int(round((x1 + x2) / 2.0)), int(round((y1 + y2) / 2.0)))
            cv2.putText(
                color,
                str(index),
                midpoint,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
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


def overlay_pipeline(
    gray: np.ndarray,
    centerlines: list[Centerline],
    circles: list[tuple[np.ndarray, float]],
    unpaired_segments: np.ndarray,
    title: str,
) -> np.ndarray:
    color = draw_overlay(gray, centerlines, circles, title)
    for x1, y1, x2, y2 in unpaired_segments:
        cv2.line(
            color,
            (int(round(x1)), int(round(y1))),
            (int(round(x2)), int(round(y2))),
            (0, 140, 255),
            1,
            LINE_AA,
        )
    return color


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-circles", type=int, default=DEFAULT_MAX_CIRCLES)
    args = parser.parse_args()
    assert args.max_circles > 0, f"max-circles 必须为正，收到 {args.max_circles}"

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    gray = load_gray(args.image)
    height, width = gray.shape[:2]
    ink_ratio = float(np.mean(gray < 128))

    print(f"OpenCV {cv2.__version__} | image={args.image.resolve()} | out={out_dir.resolve()}")
    print(f"  尺寸={width}x{height}  墨迹占比(<128)={ink_ratio:.4f}")
    print("=" * 78)

    segments = detect_lsd(gray)
    lengths = segment_lengths(segments)
    short_count = int(np.sum(lengths < SHORT_SEGMENT_PX))
    arc_candidate_count = int(np.sum(lengths <= ARC_CANDIDATE_MAX_SEGMENT_LENGTH_PX))
    print("[probe0 · LSD]")
    print(f"  段数={len(segments)}")
    print(f"  段长 {percentile_text(lengths)}")
    print(f"  短段(<{SHORT_SEGMENT_PX:.0f}px)={short_count}  圆候选短弦(≤{ARC_CANDIDATE_MAX_SEGMENT_LENGTH_PX:.0f}px)={arc_candidate_count}")

    lsd_path = out_dir / f"{args.image.stem}_lsd.png"
    cv2.imwrite(str(lsd_path), overlay_lsd(gray, segments, args.image.stem))
    print(f"  -> {lsd_path}")
    print("-" * 78)

    raw_circles, circle_owned = extract_circles(segments, max_circles=args.max_circles)
    found_circles = merge_concentric_circles(raw_circles)
    line_mask = np.ones(len(segments), dtype=bool)
    if circle_owned:
        line_mask[list(circle_owned)] = False
    line_segments = segments[line_mask]
    print("[probe1 · 先提圆]")
    print(f"  LSD 总段数={len(segments)}  被圆吃掉={len(circle_owned)}  余下进直线配对={len(line_segments)}")
    print(f"  同心合并前={len(raw_circles)}  合并后={len(found_circles)}")
    for index, (center, radius) in enumerate(found_circles):
        print(f"  圆{index}: ({center[0]:.2f}, {center[1]:.2f}) r={radius:.2f}")

    centerlines, unpaired = pair_edges_into_centerlines(line_segments)
    merged, occlusion_merges, blank_rejected = merge_collinear(centerlines, gray)
    unpaired_segments = line_segments[unpaired] if unpaired else np.zeros((0, 4), dtype=np.float32)
    merged_lengths = np.array([line.length for line in merged], dtype=np.float64)
    unpaired_lengths = segment_lengths(unpaired_segments)

    print("[probe1 · 边缘配对 + 共线合并]")
    print(
        f"  配对中心线={len(centerlines)}  未配对边缘={len(unpaired)}"
        f"  合并后={len(merged)}"
    )
    print(f"  跨墨迹缺口合并={occlusion_merges}  空白缺口被拒={blank_rejected}")
    print(f"  合并后中心线长 {percentile_text(merged_lengths)}")
    print(f"  未配对边缘长 {percentile_text(unpaired_lengths)}")

    merged_path = out_dir / f"{args.image.stem}_merged.png"
    cv2.imwrite(
        str(merged_path),
        overlay_pipeline(
            gray,
            merged,
            found_circles,
            unpaired_segments,
            (
                f"{args.image.stem} lines={len(merged)} circles={len(found_circles)}"
                f" unpaired={len(unpaired)}"
            ),
        ),
    )
    print(f"  -> {merged_path}")
    print("=" * 78)
    print(
        "图例: 绿色=合并后中心线  红色=拟合圆  橙色=未配对边缘。"
        " 本图无几何真值，以上只是检测器产物计数。"
    )


if __name__ == "__main__":
    main()
