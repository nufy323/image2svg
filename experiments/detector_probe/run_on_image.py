"""把四级管线接到真实位图上，导出候选表 JSON、叠加图与重渲染一致性。

没有真值对象，因此只报检测器侧计数与代理指标，不报召回率。
test_png 下 1/2/3/15.png 与 page_001/002/003/015.png 内容相同，批量模式按 md5 去重。

用法（仓库根目录）:
    python -m experiments.detector_probe.run_on_image
    python -m experiments.detector_probe.run_on_image --image experiments/test_png/page_022.png
    python -m experiments.detector_probe.run_on_image --batch experiments/test_png
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from experiments.detector_probe.candidates import dump_candidates, records_from_pipeline
from experiments.detector_probe.config import build_config
from experiments.detector_probe.detect import PipelineResult, run_pipeline
from experiments.detector_probe.metrics import rerender_consistency

LINE_AA = cv2.LINE_AA
DEFAULT_IMAGE = Path("experiments/page.png")
DEFAULT_OUT_DIR = Path("experiments/detector_probe/output_page")
DEFAULT_MAX_CIRCLES = 16
LSD_LABEL_LIMIT = 80


def load_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert image is not None, f"读图失败: {path}"
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def unique_images(directory: Path) -> list[Path]:
    seen: dict[str, Path] = {}
    for path in sorted(directory.glob("*.png")):
        digest = file_md5(path)
        if digest not in seen:
            seen[digest] = path
    return list(seen.values())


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
            1,
            LINE_AA,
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


def overlay_pipeline(gray: np.ndarray, result: PipelineResult, title: str) -> np.ndarray:
    color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for line in result.centerlines_merged:
        cv2.line(
            color,
            (int(round(line.start[0])), int(round(line.start[1]))),
            (int(round(line.end[0])), int(round(line.end[1]))),
            (0, 170, 0),
            2,
            LINE_AA,
        )
    for circle in result.circles:
        cv2.circle(
            color,
            (int(round(circle.center[0])), int(round(circle.center[1]))),
            max(1, int(round(circle.radius))),
            (0, 0, 255),
            2,
            LINE_AA,
        )
    for x1, y1, x2, y2 in result.unpaired_edges:
        cv2.line(
            color,
            (int(round(x1)), int(round(y1))),
            (int(round(x2)), int(round(y2))),
            (0, 140, 255),
            1,
            LINE_AA,
        )
    cv2.putText(
        color,
        title,
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (30, 30, 30),
        2,
        LINE_AA,
    )
    return color


def process_image(path: Path, out_dir: Path, max_circles: int) -> dict:
    gray = load_gray(path)
    config = build_config(gray, max_circles=max_circles)
    result = run_pipeline(gray, config)
    records = records_from_pipeline(result)
    proxy = rerender_consistency(gray, result)
    stem = path.stem
    json_path = out_dir / f"{stem}_candidates.json"
    dump_candidates(
        json_path,
        records,
        config,
        extra={
            "image": str(path),
            "proxy": proxy,
            "n_edges": len(result.edges),
            "n_owned_by_circle": len(result.circle_owned_edge_indices),
            "circles_before_guards": result.circles_before_guards,
        },
    )
    lsd_path = out_dir / f"{stem}_lsd.png"
    merged_path = out_dir / f"{stem}_merged.png"
    cv2.imwrite(str(lsd_path), overlay_lsd(gray, result.edges, stem))
    cv2.imwrite(
        str(merged_path),
        overlay_pipeline(
            gray,
            result,
            (
                f"{stem} lines={len(result.centerlines_merged)} "
                f"circles={len(result.circles)} unpaired={len(result.unpaired_indices)}"
            ),
        ),
    )
    height, width = gray.shape
    print(f"[{path}] {width}x{height} stroke≈{config.estimated_stroke_width:.2f}px")
    print(
        f"  LSD={len(result.edges)} 被圆吃={len(result.circle_owned_edge_indices)}"
        f" 圆护栏前={result.circles_before_guards} 后={len(result.circles)}"
        f" 配对={len(result.centerlines_paired)} 合并后={len(result.centerlines_merged)}"
        f" 未配对={len(result.unpaired_indices)}"
    )
    print(
        f"  主候选={sum(1 for r in records if r.tier=='primary')} "
        f"残余={sum(1 for r in records if r.tier=='residue')} "
        f"IoU={proxy['ink_iou']:.3f} chamfer={proxy['chamfer_px']:.2f}px "
        f"单位尺度={config.coordinate_unit_scale:.4f}"
    )
    print(f"  -> {json_path}")
    print(f"  -> {merged_path}")
    return {
        "path": str(path),
        "n_edges": len(result.edges),
        "n_circles": len(result.circles),
        "n_circles_before_guards": result.circles_before_guards,
        "n_owned": len(result.circle_owned_edge_indices),
        "n_merged": len(result.centerlines_merged),
        "n_unpaired": len(result.unpaired_indices),
        "proxy": proxy,
        "unit_scale": config.coordinate_unit_scale,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-circles", type=int, default=DEFAULT_MAX_CIRCLES)
    parser.add_argument("--batch", type=Path, default=None, help="目录，按 md5 去重后逐张跑")
    args = parser.parse_args()
    assert args.max_circles > 0
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"OpenCV {cv2.__version__} | out={out_dir.resolve()}")
    print("=" * 78)
    if args.batch is not None:
        paths = unique_images(args.batch)
        print(f"批量 {args.batch}：去重后 {len(paths)} 张")
        summaries = [process_image(path, out_dir, args.max_circles) for path in paths]
        if summaries:
            ious = [s["proxy"]["ink_iou"] for s in summaries]
            chamfers = [s["proxy"]["chamfer_px"] for s in summaries]
            print("=" * 78)
            print(
                f"批量汇总: n={len(summaries)} IoU mean={np.mean(ious):.3f} "
                f"min={np.min(ious):.3f} chamfer mean={np.mean(chamfers):.2f}px "
                f"圆均值={np.mean([s['n_circles'] for s in summaries]):.1f}"
            )
            print(
                "真实图无真值，四类失效只能用代理口径："
                f"重渲染 IoU={np.mean(ious):.3f}（坐标/召回的合成代理），"
                f"圆护栏后均值={np.mean([s['n_circles'] for s in summaries]):.1f}（虚假候选），"
                f"主候选均值={np.mean([s['n_merged'] + s['n_circles'] for s in summaries]):.1f}（碎片化）。"
            )
            (out_dir / "batch_summary.json").write_text(
                json.dumps(
                    {
                        "n": len(summaries),
                        "iou_mean": float(np.mean(ious)),
                        "iou_min": float(np.min(ious)),
                        "chamfer_mean_px": float(np.mean(chamfers)),
                        "circles_mean": float(np.mean([s["n_circles"] for s in summaries])),
                        "scenes": summaries,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return
    process_image(args.image, out_dir, args.max_circles)
    print("=" * 78)
    print("图例: 绿色=合并后中心线  红色=拟合圆  橙色=未配对边缘。本图无几何真值。")


if __name__ == "__main__":
    main()
