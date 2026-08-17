"""阶段一盘点入口：每个难度档跑 n 张连续 seed，各落一个目录并各自出结论。

34 个阶梯档（L0 / binary_L0 / L1 八轴×三档 / L2 / L3 七类）每档默认 20 张，
27 个定性回归场景合并成一个档。每档一个子目录，内含图、`summary.md`、`summary.json`；
顶层 `inventory.json` 每档一行聚合值，供横向对比。

用法（仓库根目录）:
    python -m experiments.detector_probe.run_inventory
    python -m experiments.detector_probe.run_inventory --images-per-level 20
    python -m experiments.detector_probe.run_inventory --quick
    python -m experiments.detector_probe.run_inventory --overlay-only --images-per-level 20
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
from experiments.detector_probe.degrade import apply_degradation, transform_primitives
from experiments.detector_probe.detect import PipelineResult, run_pipeline
from experiments.detector_probe.geometry import TruthPrimitive
from experiments.detector_probe.level_report import (
    ImageRecord,
    level_inventory_row,
    write_level_report,
)
from experiments.detector_probe.metrics import MetricsReport, evaluate, recall_at_tau
from experiments.detector_probe.scenes import (
    IMAGES_PER_LEVEL,
    QUALITATIVE_LEVEL_NAME,
    LevelJob,
    graded_levels,
    qualitative_level,
)
from experiments.detector_probe.run_on_image import overlay_pipeline
from experiments.detector_probe.verdict import RecallRole, judge_level, recall_role_for

DEFAULT_OUT_DIR = Path("experiments/detector_probe/output_inventory")
QUICK_LEVELS = ("L0", "binary_L0", "L2", "L3_paper_texture")
QUICK_IMAGES_PER_LEVEL = 3
CANDIDATES_SAMPLE_FILE = "candidates_s00.json"
REPRODUCIBILITY_LEVEL = "L0"


def _stable_hash(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=float).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _metrics_hash(report: MetricsReport) -> str:
    return _stable_hash(json.loads(json.dumps(report.to_dict(), default=float)))


def run_job(
    job: LevelJob,
) -> tuple[np.ndarray, PipelineResult, MetricsReport, list[TruthPrimitive]]:
    """渲染 → 可选退化 → 四级管线 → 度量。返回的 image/result 由调用方及时丢弃。"""
    image = job.scene.render()
    primitives = job.scene.primitives
    if job.degradation is not None:
        image = apply_degradation(image, job.degradation, seed=job.scene.params.seed)
        primitives = transform_primitives(
            primitives, image.shape, job.degradation.rotate_degrees
        )
    config = build_config(image)
    result = run_pipeline(image, config)
    report = evaluate(primitives, result, config)
    return image, result, report, primitives


def _image_file_name(job: LevelJob, image_index: int) -> str:
    if job.level_name == QUALITATIVE_LEVEL_NAME:
        return f"{job.scene.name}.png"
    return f"seed_{image_index:02d}.png"


def _overlay_title(name: str, result: PipelineResult) -> str:
    return (
        f"{name} lines={len(result.centerlines_merged)} "
        f"circles={len(result.circles)} unpaired={len(result.unpaired_indices)}"
    )


def _write_merged_overlay(
    level_dir: Path,
    image_file: str,
    scene_name: str,
    image: np.ndarray,
    result: PipelineResult,
) -> Path:
    overlay_path = level_dir / f"{Path(image_file).stem}_merged.png"
    overlay = overlay_pipeline(image, result, _overlay_title(scene_name, result))
    written = cv2.imwrite(str(overlay_path), overlay)
    assert written, f"写叠加图失败: {overlay_path}"
    return overlay_path


def write_overlays(level_name: str, jobs: list[LevelJob], out_dir: Path) -> int:
    """只跑管线、只写 `{stem}_merged.png`，不改原图和 summary。"""
    assert jobs, f"{level_name} 没有作业"
    level_dir = out_dir / level_name
    assert level_dir.is_dir(), f"档目录不存在，先跑完整盘点: {level_dir}"
    written = 0
    for image_index, job in enumerate(jobs):
        image, result, _, _ = run_job(job)
        image_file = _image_file_name(job, image_index)
        overlay_path = _write_merged_overlay(
            level_dir, image_file, job.scene.name, image, result
        )
        print(
            f"  {job.scene.name:<28} lines={len(result.centerlines_merged):>3} "
            f"circ={len(result.circles):>2} unpaired={len(result.unpaired_indices):>3} "
            f"-> {overlay_path.name}",
            flush=True,
        )
        written += 1
        del image, result
    return written


def _level_meta(jobs: list[LevelJob]) -> dict:
    first, last = jobs[0], jobs[-1]
    degradation = first.degradation.name if first.degradation is not None else "无"
    if first.level_name == QUALITATIVE_LEVEL_NAME:
        seeds = "固定几何，无随机 seed"
    else:
        seeds = f"{first.scene.params.seed}–{last.scene.params.seed}"
    return {
        "seed 范围": seeds,
        "退化": degradation,
        "渲染": "抗锯齿" if first.scene.antialiased else "二值",
    }


def _progress_row(name: str, report: MetricsReport) -> str:
    return (
        f"  {name:<28} n={report.n_truth:>3} edges={report.n_edges:>4} "
        f"lines={report.n_centerlines_merged:>3} circ={report.n_circles:>2} "
        f"R@2={recall_at_tau(report, 2.0):.3f} "
        f"nrm={report.endpoints.normal_abs_mean.px:.3f}px "
        f"false={report.pairing.false_centerlines_per_truth:.2f} "
        f"frag={report.fragmentation.centerline_fragments_per_segment:.2f}"
    )


def run_level(
    level_name: str,
    jobs: list[LevelJob],
    out_dir: Path,
    l0_recall_mean: float | None,
    save_overlay: bool,
) -> tuple[dict, MetricsReport]:
    """跑完一档并落盘。返回（顶层一行, 本档第一张的度量）。

    每张图跑完立刻写盘并丢掉 image/result：680 张 1024² 灰度图全留在内存要 680 MB。
    """
    assert jobs, f"{level_name} 没有作业"
    level_dir = out_dir / level_name
    level_dir.mkdir(parents=True, exist_ok=True)
    records: list[ImageRecord] = []
    named_reports: list[tuple[str, MetricsReport]] = []
    first_report: MetricsReport | None = None

    for image_index, job in enumerate(jobs):
        image, result, report, primitives = run_job(job)
        image_file = _image_file_name(job, image_index)
        written = cv2.imwrite(str(level_dir / image_file), image)
        assert written, f"写图失败: {level_dir / image_file}"
        if image_index == 0:
            dump_candidates(
                level_dir / CANDIDATES_SAMPLE_FILE,
                records_from_pipeline(result),
                result.config,
                extra={"level": level_name, "scene": job.scene.name},
            )
            first_report = report
        if save_overlay:
            overlay_path = _write_merged_overlay(level_dir, image_file, job.scene.name, image, result)
            assert overlay_path.exists(), f"写叠加图失败: {overlay_path}"
        records.append(
            ImageRecord(
                name=job.scene.name,
                image_file=image_file,
                n_primitives=len(primitives),
                report=report,
            )
        )
        named_reports.append((job.scene.name, report))
        print(_progress_row(job.scene.name, report), flush=True)
        del image, result, primitives

    role = recall_role_for(level_name)
    verdict = judge_level(
        level_name=level_name,
        named_reports=named_reports,
        role=role,
        l0_recall_mean=l0_recall_mean,
    )
    markdown_path, _ = write_level_report(level_dir, verdict, records, _level_meta(jobs))
    print(f"  -> {markdown_path}")
    for row in verdict.table.rows:
        print(f"     {row.category}: {row.tier}")
    assert first_report is not None, f"{level_name} 未产出任何度量"
    return level_inventory_row(verdict), first_report


def _parse_level_names(raw: str | None) -> tuple[str, ...] | None:
    if raw is None:
        return None
    names = tuple(item.strip() for item in raw.split(",") if item.strip())
    assert names, "--levels 不能为空"
    return names


def _select_levels(
    images_per_level: int,
    base_seed: int,
    quick: bool,
    level_names: tuple[str, ...] | None = None,
) -> list[tuple[str, list[LevelJob]]]:
    levels = graded_levels(base_seed, images_per_level)
    qualitative_name, qualitative_jobs = qualitative_level()
    catalog = list(levels) + [(qualitative_name, qualitative_jobs)]
    if quick:
        selected = [(name, jobs) for name, jobs in catalog if name in QUICK_LEVELS]
        assert selected, f"--quick 档位列表 {QUICK_LEVELS} 与实际档名不匹配"
        return selected
    if level_names is None:
        return catalog
    wanted = list(level_names)
    if any(name.startswith("L3_") for name in wanted) and "L0" not in wanted:
        wanted = ["L0", *wanted]
    by_name = {name: jobs for name, jobs in catalog}
    missing = [name for name in wanted if name not in by_name]
    assert not missing, f"未知档名: {missing}；可选例如 L0 / qualitative / L1_dash_high"
    selected = [(name, by_name[name]) for name in wanted]
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--images-per-level",
        type=int,
        default=IMAGES_PER_LEVEL,
        help=f"每档张数，默认 {IMAGES_PER_LEVEL}",
    )
    parser.add_argument("--seed", type=int, default=0, help="每档第一张的 seed")
    parser.add_argument(
        "--quick",
        action="store_true",
        help=f"只跑 {'/'.join(QUICK_LEVELS)}，每档 {QUICK_IMAGES_PER_LEVEL} 张，供冒烟",
    )
    parser.add_argument(
        "--save-overlay",
        action="store_true",
        help="额外存合并后中心线叠加图（默认关，680 张叠加图很占地方）",
    )
    parser.add_argument(
        "--overlay-only",
        action="store_true",
        help="只给已有盘点目录补 _merged.png，不改 summary / inventory.json",
    )
    parser.add_argument(
        "--levels",
        type=str,
        default=None,
        help="逗号分隔档名，例如 L0,qualitative,L1_parallel_spacing_high",
    )
    args = parser.parse_args()
    assert args.images_per_level >= 1, f"每档至少一张图，收到 {args.images_per_level}"
    images_per_level = (
        QUICK_IMAGES_PER_LEVEL if args.quick else args.images_per_level
    )
    out_dir = args.out_dir
    levels = _select_levels(
        images_per_level,
        args.seed,
        args.quick,
        _parse_level_names(args.levels),
    )
    total_images = sum(len(jobs) for _, jobs in levels)
    print(f"OpenCV {cv2.__version__} | out={out_dir.resolve()}")
    print(f"档数 {len(levels)}，共 {total_images} 张（每档 {images_per_level}）")
    print("=" * 96)

    if args.overlay_only:
        assert out_dir.is_dir(), f"--overlay-only 要求盘点目录已存在: {out_dir}"
        written = 0
        for level_name, jobs in levels:
            print(f"[{level_name}] {len(jobs)} 张叠加", flush=True)
            written += write_overlays(level_name, jobs, out_dir)
        print("=" * 96)
        print(f"叠加图 {written} 张，summary / inventory.json 未改")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    l0_recall_mean: float | None = None
    l0_first_report: MetricsReport | None = None
    l0_first_job: LevelJob | None = None
    rows: list[dict] = []
    inventory_path = out_dir / "inventory.json"

    for level_name, jobs in levels:
        print(f"[{level_name}] {len(jobs)} 张", flush=True)
        role = recall_role_for(level_name)
        # 门 D 档要拿 L0 均值当对照，所以 L0 必须先跑完。
        assert not (
            role is RecallRole.GATE_D and l0_recall_mean is None
        ), f"{level_name} 需要 L0 均值作对照，L0 档必须排在前面"
        row, first_report = run_level(
            level_name=level_name,
            jobs=jobs,
            out_dir=out_dir,
            l0_recall_mean=l0_recall_mean,
            save_overlay=args.save_overlay,
        )
        if level_name == REPRODUCIBILITY_LEVEL:
            l0_recall_mean = row["recall_mean"]
            l0_first_report = first_report
            l0_first_job = jobs[0]
        rows.append(row)
        inventory_path.write_text(
            json.dumps(
                {
                    "opencv": cv2.__version__,
                    "seed": args.seed,
                    "images_per_level": images_per_level,
                    "l0_recall_mean": l0_recall_mean,
                    "levels": rows,
                },
                indent=2,
                sort_keys=True,
                default=float,
            ),
            encoding="utf-8",
        )

    print("=" * 96)
    print("横向对比（顶层 inventory.json）")
    print(
        f"{'档':<30} {'R@2均':>7} {'R@2低':>7} {'法向u':>7} {'虚假':>6} {'碎片':>6} {'门D'}"
    )
    for row in rows:
        print(
            f"{row['level']:<30} {row['recall_mean']:>7.3f} {row['recall_min']:>7.3f} "
            f"{row['normal_units_mean']:>7.3f} {row['false_mean']:>6.2f} "
            f"{row['fragments_mean']:>6.2f} {row['gate_d_triggered']}"
        )

    ran_l0 = any(name == REPRODUCIBILITY_LEVEL for name, _ in levels)
    if not ran_l0:
        print(f"未跑 {REPRODUCIBILITY_LEVEL}，跳过可复现性断言")
        print(f"  -> {inventory_path}")
        return
    assert l0_first_report is not None and l0_first_job is not None, (
        f"未跑到 {REPRODUCIBILITY_LEVEL} 档，无法做可复现性断言"
    )
    print("-" * 96)
    print(f"可复现性：同 seed 再跑一次 {REPRODUCIBILITY_LEVEL}/seed_00")
    _, _, again_report, _ = run_job(l0_first_job)
    same = _metrics_hash(l0_first_report) == _metrics_hash(again_report)
    print(f"  metrics sha256 一致: {same}")
    assert same, "同 seed 两次 L0 度量必须逐字节相同"
    print(f"  -> {inventory_path}")


if __name__ == "__main__":
    main()
