"""把一个难度档的 n 张图渲染成 `summary.md` + `summary.json`。

只做落盘，不掺跑图逻辑：输入是已经算完的 `MetricsReport`，输出是这一档的原始结论。
顶层报告只做横向对比，单档的细节看各自目录的 summary。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from experiments.detector_probe.metrics import MetricsReport
from experiments.detector_probe.verdict import LevelVerdict, RecallRole

NOT_APPLICABLE = "n/a"
ROLE_LABELS = {
    RecallRole.BASELINE: "基线（自己就是对照）",
    RecallRole.GATE_D: "门 D（相对 L0 判定）",
    RecallRole.REFERENCE: "参考（门 D 不适用，只用于归因）",
}


@dataclass(frozen=True)
class ImageRecord:
    """一档里的一张图：文件名 + 完整度量。"""

    name: str
    image_file: str
    n_primitives: int
    report: MetricsReport


def _fmt(value: float, digits: int = 3, sign: bool = False) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return NOT_APPLICABLE
    return f"{value:{'+' if sign else ''}.{digits}f}"


def _report_to_jsonable(report: MetricsReport) -> dict:
    return json.loads(json.dumps(report.to_dict(), default=float))


def _recall_row(report: MetricsReport, tau_px: float) -> float:
    for item in report.recall:
        if abs(item.tau_px - tau_px) < 1e-9:
            return item.recall_at_90_centerlines
    return float("nan")


def _tier_distribution(verdict: LevelVerdict) -> list[str]:
    lines = []
    for category, counts in verdict.tier_counts.items():
        parts = "、".join(
            f"{tier}×{count}"
            for tier, count in sorted(counts.items(), key=lambda kv: -kv[1])
        )
        lines.append(f"- {category}：{parts}")
    return lines


def _aggregate_table(verdict: LevelVerdict) -> list[str]:
    aggregate = verdict.aggregate
    worst = aggregate.worst_by_category
    rows = [
        ("召回 recall@90 τ=2", _fmt(aggregate.recall_mean), _fmt(aggregate.recall_min), worst.get("召回率", "")),
        ("召回 τ=1", _fmt(aggregate.recall_by_tau.get("tau1", float("nan"))), "", ""),
        ("召回 τ=4", _fmt(aggregate.recall_by_tau.get("tau4", float("nan"))), "", ""),
        ("覆盖率 τ=2", _fmt(aggregate.coverage_mean), "", ""),
        (
            "法向误差 u",
            _fmt(aggregate.normal_units_mean),
            _fmt(aggregate.normal_units_max),
            worst.get("坐标精度", ""),
        ),
        ("法向误差 px", _fmt(aggregate.normal_px_mean), "", ""),
        ("轴向误差 px", _fmt(aggregate.axial_px_mean), "", ""),
        ("圆心误差 u", _fmt(aggregate.arc_center_units_mean), "", ""),
        (
            "坐标判定取值 u（法向与圆心取大）",
            _fmt(aggregate.coordinate_error_units_mean),
            _fmt(aggregate.coordinate_error_units_max),
            worst.get("坐标精度", ""),
        ),
        (
            "虚假中心线/真值",
            _fmt(aggregate.false_mean, 2),
            _fmt(aggregate.false_max, 2),
            worst.get("虚假候选", ""),
        ),
        (
            "碎片 ×/直线",
            _fmt(aggregate.fragments_mean, 2),
            _fmt(aggregate.fragments_max, 2),
            worst.get("碎片化", ""),
        ),
        (
            "归因残差",
            _fmt(aggregate.residual_mean, 2, sign=True),
            _fmt(aggregate.residual_max, 2, sign=True),
            "",
        ),
        ("圆弧残线/圆弧", _fmt(aggregate.arc_residue_mean, 2), "", ""),
        ("边倍数", _fmt(aggregate.edge_multiplicity_mean, 2), "", ""),
        ("穿越率（合并后）", _fmt(aggregate.traversal_merged_mean), "", ""),
        ("穿越率（配对后）", _fmt(aggregate.traversal_paired_mean), "", ""),
        ("穿越率（边）", _fmt(aggregate.traversal_edges_mean), "", ""),
        ("未配对比", _fmt(aggregate.unpaired_ratio_mean), "", ""),
        ("量化碰撞率", _fmt(aggregate.collision_mean), "", ""),
        ("候选表 token", _fmt(aggregate.tokens_mean, 0), "", ""),
        (
            "圆护栏前/后",
            f"{_fmt(aggregate.circles_before_mean, 1)} / {_fmt(aggregate.circles_after_mean, 1)}",
            "",
            "",
        ),
    ]
    lines = ["| 指标 | 均值 | 最差 | 最差那张 |", "| --- | --- | --- | --- |"]
    lines.extend(f"| {name} | {mean} | {worst_value or '—'} | {who or '—'} |" for name, mean, worst_value, who in rows)
    return lines


def _verdict_table(verdict: LevelVerdict) -> list[str]:
    lines = ["| 类别 | 档位 | 实测 | 对照 | 后果 |", "| --- | --- | --- | --- | --- |"]
    for row in verdict.table.rows:
        lines.append(
            f"| {row.category} | {row.tier} | {row.measured} | {row.baseline} | {row.consequence} |"
        )
    return lines


def _per_image_table(records: list[ImageRecord]) -> list[str]:
    lines = [
        "| 图 | 真值 | 边 | 中心线 | 圆 | R@1 | R@2 | R@4 | 法向px | 虚假 | 碎片 | 残差 | 穿越率 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for record in records:
        report = record.report
        lines.append(
            f"| {record.name} | {report.n_truth} | {report.n_edges} | "
            f"{report.n_centerlines_merged} | {report.n_circles} | "
            f"{_fmt(_recall_row(report, 1.0))} | {_fmt(_recall_row(report, 2.0))} | "
            f"{_fmt(_recall_row(report, 4.0))} | "
            f"{_fmt(report.endpoints.normal_abs_mean.px)} | "
            f"{_fmt(report.pairing.false_centerlines_per_truth, 2)} | "
            f"{_fmt(report.fragmentation.centerline_fragments_per_segment, 2)} | "
            f"{_fmt(report.fragmentation.residual_mean, 2, sign=True)} | "
            f"{_fmt(report.crossing_merged.traversal_rate)} |"
        )
    return lines


def _conclusion(verdict: LevelVerdict) -> str:
    tiers = "，".join(f"{row.category}={row.tier}" for row in verdict.table.rows)
    gate = "触发门 D" if verdict.table.gate_d_triggered else "未触发门 D"
    aggregate = verdict.aggregate
    worst_recall = aggregate.worst_by_category.get("召回率", "")
    worst_fragment = aggregate.worst_by_category.get("碎片化", "")
    return (
        f"{aggregate.n_images} 张的均值判定：{tiers}；{gate}。"
        f"召回最低 {_fmt(aggregate.recall_min)}（{worst_recall or NOT_APPLICABLE}），"
        f"碎片最高 {_fmt(aggregate.fragments_max, 2)}×（{worst_fragment or NOT_APPLICABLE}）。"
    )


def render_markdown(verdict: LevelVerdict, records: list[ImageRecord], meta: dict) -> str:
    assert records, f"{verdict.level_name} 没有任何图，无法出报告"
    lines = [f"# {verdict.level_name}", ""]
    lines.append(f"- 图数：{len(records)}")
    for key, value in meta.items():
        lines.append(f"- {key}：{value}")
    lines.append(f"- 门 D 角色：{ROLE_LABELS[verdict.role]}")
    lines.extend(["", f"## {len(records)} 张聚合", ""])
    lines.extend(_aggregate_table(verdict))
    lines.extend(["", "## 四类失效判定", ""])
    lines.extend(_verdict_table(verdict))
    lines.extend(["", "逐张档位分布：", ""])
    lines.extend(_tier_distribution(verdict))
    lines.extend(["", "## 逐张明细", ""])
    lines.extend(_per_image_table(records))
    lines.extend(["", "## 小结", "", _conclusion(verdict), "", verdict.table.note, ""])
    return "\n".join(lines)


def build_json(verdict: LevelVerdict, records: list[ImageRecord], meta: dict) -> dict:
    payload = verdict.to_dict()
    payload["meta"] = meta
    payload["conclusion"] = _conclusion(verdict)
    payload["images"] = [
        {
            "name": record.name,
            "image_file": record.image_file,
            "n_primitives": record.n_primitives,
            "metrics": _report_to_jsonable(record.report),
        }
        for record in records
    ]
    return payload


def write_level_report(
    level_dir: Path,
    verdict: LevelVerdict,
    records: list[ImageRecord],
    meta: dict | None = None,
) -> tuple[Path, Path]:
    """写 summary.md 与 summary.json，返回两者路径。"""
    assert records, f"{verdict.level_name} 没有任何图，无法出报告"
    meta = dict(meta or {})
    level_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = level_dir / "summary.md"
    json_path = level_dir / "summary.json"
    markdown_path.write_text(render_markdown(verdict, records, meta), encoding="utf-8")
    json_path.write_text(
        json.dumps(build_json(verdict, records, meta), indent=2, sort_keys=True, default=float),
        encoding="utf-8",
    )
    return markdown_path, json_path


def level_inventory_row(verdict: LevelVerdict) -> dict:
    """顶层 inventory.json 里这一档的一行。"""
    aggregate = verdict.aggregate
    return {
        "level": verdict.level_name,
        "recall_role": verdict.role.value,
        "n_images": aggregate.n_images,
        "recall_mean": aggregate.recall_mean,
        "recall_min": aggregate.recall_min,
        "normal_units_mean": aggregate.normal_units_mean,
        "normal_units_max": aggregate.normal_units_max,
        "normal_px_mean": aggregate.normal_px_mean,
        "arc_center_units_mean": aggregate.arc_center_units_mean,
        "false_mean": aggregate.false_mean,
        "false_max": aggregate.false_max,
        "fragments_mean": aggregate.fragments_mean,
        "fragments_max": aggregate.fragments_max,
        "residual_mean": aggregate.residual_mean,
        "arc_residue_mean": aggregate.arc_residue_mean,
        "traversal_merged_mean": aggregate.traversal_merged_mean,
        "tokens_mean": aggregate.tokens_mean,
        "collision_mean": aggregate.collision_mean,
        "tiers": {row.category: row.tier for row in verdict.table.rows},
        "gate_d_triggered": verdict.table.gate_d_triggered,
        "conclusion": _conclusion(verdict),
    }
