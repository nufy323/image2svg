"""四类失效分档。七项度量是支撑材料，这张表才是本轮要交付的判断。

分档规则写成接受标量的纯函数，单张图（`judge`）和整档 20 张（`judge_level`）
共用同一套阈值，避免两条路各写一遍导致结论不一致。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum

from experiments.detector_probe.metrics import MetricsReport, recall_at_tau

QUANTIZATION_FLOOR_UNITS = 0.5
POINT_QUANTIZATION_FLOOR_UNITS = 0.707
MODEL_ERROR_LOWER_UNITS = 1.0
TOKEN_PER_CANDIDATE = 15
TOKEN_EXTRAPOLATE_PRIMITIVES = 300
GATE_D_RECALL = 0.90
GATE_D_DROP = 0.15
GATE_D_FALSE_RATIO = 1.0
FRAGMENT_PASS_MULTIPLE = 5.0
FRAGMENT_TOKEN_BUDGET = 45000
RECALL_TAU_PX = 2.0

CATEGORY_COORDINATE = "坐标精度"
CATEGORY_RECALL = "召回率"
CATEGORY_FALSE = "虚假候选"
CATEGORY_FRAGMENT = "碎片化"


class RecallRole(str, Enum):
    """本档在门 D 判定里的角色。

    门 D 只对「L3 相对 L0」定义。L1/L2 是归因用的单轴扫描，把它们的低召回
    当成门 D 会得出错误结论，所以单列一档 REFERENCE，只报数不判定。
    """

    BASELINE = "baseline"  # L0 / binary_L0，自己就是对照
    GATE_D = "gate_d"  # L3 各档
    REFERENCE = "reference"  # L1 / L2 / 定性回归


@dataclass(frozen=True)
class FailureVerdict:
    category: str
    measured: str
    baseline: str
    tier: str
    consequence: str


@dataclass(frozen=True)
class VerdictTable:
    rows: tuple[FailureVerdict, ...]
    gate_d_triggered: bool
    note: str

    def to_dict(self) -> dict:
        return {
            "rows": [asdict(row) for row in self.rows],
            "gate_d_triggered": self.gate_d_triggered,
            "note": self.note,
        }

    def format_table(self) -> str:
        lines = [
            f"{'类别':<12} {'档位':<10} {'实测':<28} {'对照':<28} {'后果'}",
            "-" * 110,
        ]
        for row in self.rows:
            lines.append(
                f"{row.category:<12} {row.tier:<10} {row.measured:<28} {row.baseline:<28} {row.consequence}"
            )
        lines.append("-" * 110)
        lines.append(f"门 D 触发: {self.gate_d_triggered}")
        lines.append(self.note)
        return "\n".join(lines)


VERDICT_NOTE = (
    "完美候选表下模型仍不用候选表这一死局与检测器质量无关，"
    "本轮任何数字都得不出该结论，只能由阶段二上界实验回答。"
)


# --- 四条分档规则：只吃标量，单图与整档共用 ---------------------------------


def tier_for_coordinate(error_units: float) -> tuple[str, str]:
    """error_units 取法向与圆心误差的较大者，单位是 1024 归一化坐标单位。"""
    if math.isnan(error_units):
        return "不适用", "本档没有可配对的直线或圆弧"
    if error_units <= QUANTIZATION_FLOOR_UNITS:
        return "通过", "已打平编码量化下限，本项不构成障碍"
    if error_units <= 2.0:
        return "V-a受损", "V-a 从 prompt 抄坐标会丢精度；V-b 回填仍可用"
    if error_units <= 3.0:
        return "临界", "接近抹掉 B3 坐标价值，优先走 V-b"
    return "失败", "劣于 3 单位，B3 的坐标卖点不成立"


def tier_for_recall(
    recall: float,
    l0_recall: float | None,
    role: RecallRole,
) -> tuple[str, str, bool]:
    """返回（档位, 后果, 是否触发门 D）。"""
    if role is RecallRole.REFERENCE:
        return "参考", "门 D 只对 L3 相对 L0 定义，本档只用于归因", False
    if role is RecallRole.BASELINE:
        if recall < GATE_D_RECALL:
            # §5.5：基线自己就不到 0.90，先当管线 bug / 阈值定错，不当门 D。
            return "L0未达标", "基线自身 <0.90，先查管线，不是门 D", False
        return "通过", "基线达标，可作为其余档的对照", False
    drop = None if l0_recall is None else l0_recall - recall
    below_absolute = recall < GATE_D_RECALL
    dropped = drop is not None and drop > GATE_D_DROP
    if below_absolute and dropped:
        reason = f"本档 <{GATE_D_RECALL} 且相对 L0 降 >{GATE_D_DROP:.0%}"
    elif dropped:
        reason = f"相对 L0 降 >{GATE_D_DROP:.0%}"
    elif below_absolute:
        # 基线本身就 <0.90 时这条会跟着响，此时该先查基线而不是归因给退化。
        reason = (
            f"仅绝对值 <{GATE_D_RECALL} 触发，相对 L0 未见 >{GATE_D_DROP:.0%} 落差；"
            f"若 L0 基线也 <{GATE_D_RECALL} 应先查基线"
        )
    else:
        return "通过", "召回率未触发门 D", False
    return (
        "门D",
        f"{reason}；B3 只能作诊断工具，不作为交付路径；B0/B1/B2 主线不受影响",
        True,
    )


def tier_for_false(ratio: float, guards_applied: bool) -> tuple[str, str]:
    if ratio > GATE_D_FALSE_RATIO:
        if not guards_applied:
            return "可修", "护栏未调导致虚假候选，属工程问题不是原理障碍"
        return "门D否决", "护栏已尽力仍 >1.0，候选表被噪声淹没"
    return "通过", "虚假候选未触发否决"


def tier_for_fragment(fragments_per_segment: float, tokens_300: float) -> tuple[str, str]:
    if math.isnan(fragments_per_segment):
        return "不适用", "本档没有真值直线，碎片倍数无定义"
    if fragments_per_segment <= FRAGMENT_PASS_MULTIPLE:
        return "通过", "碎片化在文档估计内，B2 上下文装得下"
    if tokens_300 <= FRAGMENT_TOKEN_BUDGET:
        return "可接受", "碎片偏高但 B2 仍装得下，损失只是图文比恶化"
    return "告警", "外推 token 过高；若归因残差>0 需回到召回/配对一起看"


def _coordinate_error_units(report: MetricsReport) -> float:
    error_units = report.endpoints.normal_abs_mean.units
    if report.arcs is not None:
        error_units = max(error_units, report.arcs.center_error.units)
    return error_units


def _tokens_300(fragments_per_segment: float) -> float:
    return fragments_per_segment * TOKEN_EXTRAPOLATE_PRIMITIVES * TOKEN_PER_CANDIDATE


# --- 单张图 -----------------------------------------------------------------


def _coord_verdict(report: MetricsReport) -> FailureVerdict:
    error_units = _coordinate_error_units(report)
    advantage = (
        MODEL_ERROR_LOWER_UNITS / error_units if error_units > 1e-9 else float("inf")
    )
    measured = (
        f"法向 {report.endpoints.normal_abs_mean.units:.3f}u "
        f"/ {report.endpoints.normal_abs_mean.px:.3f}px "
        f"优势×{advantage:.1f}"
    )
    baseline = (
        f"量化下限 {QUANTIZATION_FLOOR_UNITS}u / 点 {POINT_QUANTIZATION_FLOOR_UNITS}u；"
        f"模型下界 {MODEL_ERROR_LOWER_UNITS}u"
    )
    tier, consequence = tier_for_coordinate(error_units)
    return FailureVerdict(CATEGORY_COORDINATE, measured, baseline, tier, consequence)


def _recall_verdict(
    report: MetricsReport, l0_recall: float | None, l3_recall: float | None
) -> FailureVerdict:
    current = recall_at_tau(report, RECALL_TAU_PX)
    measured = f"recall@90 τ=2 为 {current:.3f}"
    baseline = f"门 D：L3<{GATE_D_RECALL} 或相对 L0 降>{GATE_D_DROP:.0%}"
    if l0_recall is not None and l3_recall is not None:
        measured += (
            f"；L3={l3_recall:.3f} L0={l0_recall:.3f} Δ={l0_recall - l3_recall:.3f}"
        )
    if l3_recall is None:
        role, judged = RecallRole.BASELINE, current
    else:
        role, judged = RecallRole.GATE_D, l3_recall
    tier, consequence, _ = tier_for_recall(judged, l0_recall, role)
    return FailureVerdict(CATEGORY_RECALL, measured, baseline, tier, consequence)


def _false_verdict(report: MetricsReport, guards_applied: bool) -> FailureVerdict:
    ratio = report.pairing.false_centerlines_per_truth
    measured = (
        f"虚假中心线/真值={ratio:.2f}；"
        f"圆护栏前={report.circles_before_guards} 后={report.n_circles}"
    )
    baseline = f"门 D 附加否决：虚假比>{GATE_D_FALSE_RATIO}"
    tier, consequence = tier_for_false(ratio, guards_applied)
    return FailureVerdict(CATEGORY_FALSE, measured, baseline, tier, consequence)


def _fragment_verdict(report: MetricsReport) -> FailureVerdict:
    frag = report.fragmentation.centerline_fragments_per_segment
    residual = report.fragmentation.residual_mean
    tokens_this = (report.n_centerlines_merged + report.n_circles) * TOKEN_PER_CANDIDATE
    tokens_300 = _tokens_300(frag)
    measured = (
        f"碎片 {frag:.2f}×/直线；归因残差 {residual:+.2f}；本图表 {tokens_this} tok；"
        f"外推 300 图元 {tokens_300:.0f} tok；碰撞 {report.quantization_collision_rate:.3f}"
    )
    baseline = "文档基准 2~5× → 9k~22k tok；B2 256K 装得下；残差 ≤0 表示无额外打断"
    tier, consequence = tier_for_fragment(frag, tokens_300)
    return FailureVerdict(CATEGORY_FRAGMENT, measured, baseline, tier, consequence)


def judge(
    report: MetricsReport,
    l0_recall: float | None = None,
    l3_recall: float | None = None,
    guards_applied: bool = True,
) -> VerdictTable:
    """单张图的四类失效表。整档判定走 `judge_level`。"""
    recall_row = _recall_verdict(report, l0_recall, l3_recall)
    false_row = _false_verdict(report, guards_applied)
    rows = (
        _coord_verdict(report),
        recall_row,
        false_row,
        _fragment_verdict(report),
    )
    gate_d = recall_row.tier == "门D" or false_row.tier == "门D否决"
    return VerdictTable(rows=rows, gate_d_triggered=gate_d, note=VERDICT_NOTE)


# --- 整档 n 张图 -------------------------------------------------------------


def _mean(values: list[float]) -> float:
    finite = [value for value in values if not math.isnan(value)]
    return sum(finite) / len(finite) if finite else float("nan")


def _max(values: list[float]) -> float:
    finite = [value for value in values if not math.isnan(value)]
    return max(finite) if finite else float("nan")


def _min(values: list[float]) -> float:
    finite = [value for value in values if not math.isnan(value)]
    return min(finite) if finite else float("nan")


@dataclass(frozen=True)
class LevelAggregate:
    """一个难度档 n 张图的聚合值。

    每项都同时留均值和最差值：均值代表这一档的性质，最差值防止「平均过关、
    个别图崩掉」被平均数盖掉。
    """

    n_images: int
    recall_mean: float
    recall_min: float
    recall_by_tau: dict[str, float]
    coverage_mean: float
    normal_units_mean: float
    normal_units_max: float
    normal_px_mean: float
    axial_px_mean: float
    arc_center_units_mean: float
    coordinate_error_units_mean: float
    coordinate_error_units_max: float
    false_mean: float
    false_max: float
    fragments_mean: float
    fragments_max: float
    residual_mean: float
    residual_max: float
    arc_residue_mean: float
    edge_multiplicity_mean: float
    traversal_merged_mean: float
    traversal_paired_mean: float
    traversal_edges_mean: float
    tokens_mean: float
    collision_mean: float
    unpaired_ratio_mean: float
    circles_before_mean: float
    circles_after_mean: float
    worst_by_category: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _recall_of(report: MetricsReport, tau_px: float) -> float:
    return recall_at_tau(report, tau_px)


def aggregate_reports(named_reports: list[tuple[str, MetricsReport]]) -> LevelAggregate:
    """把一档里每张图的度量压成一行。名字用来指出最差的那张。"""
    assert named_reports, "聚合至少需要一张图的度量"
    reports = [report for _, report in named_reports]
    names = [name for name, _ in named_reports]

    recalls = [_recall_of(report, RECALL_TAU_PX) for report in reports]
    coordinate_errors = [_coordinate_error_units(report) for report in reports]
    falses = [report.pairing.false_centerlines_per_truth for report in reports]
    fragments = [
        report.fragmentation.centerline_fragments_per_segment for report in reports
    ]

    def worst(values: list[float], pick_max: bool) -> str:
        pairs = [
            (value, name)
            for value, name in zip(values, names)
            if not math.isnan(value)
        ]
        if not pairs:
            return ""
        return max(pairs)[1] if pick_max else min(pairs)[1]

    return LevelAggregate(
        n_images=len(reports),
        recall_mean=_mean(recalls),
        recall_min=_min(recalls),
        recall_by_tau={
            f"tau{tau:g}": _mean([_recall_of(report, tau) for report in reports])
            for tau in (1.0, 2.0, 4.0)
        },
        coverage_mean=_mean(
            [
                item.coverage_mean_centerlines
                for report in reports
                for item in report.recall
                if abs(item.tau_px - RECALL_TAU_PX) < 1e-9
            ]
        ),
        normal_units_mean=_mean([r.endpoints.normal_abs_mean.units for r in reports]),
        normal_units_max=_max([r.endpoints.normal_abs_mean.units for r in reports]),
        normal_px_mean=_mean([r.endpoints.normal_abs_mean.px for r in reports]),
        axial_px_mean=_mean([r.endpoints.axial_abs_mean.px for r in reports]),
        arc_center_units_mean=_mean(
            [r.arcs.center_error.units for r in reports if r.arcs is not None]
        ),
        coordinate_error_units_mean=_mean(coordinate_errors),
        coordinate_error_units_max=_max(coordinate_errors),
        false_mean=_mean(falses),
        false_max=_max(falses),
        fragments_mean=_mean(fragments),
        fragments_max=_max(fragments),
        residual_mean=_mean([r.fragmentation.residual_mean for r in reports]),
        residual_max=_max([r.fragmentation.residual_mean for r in reports]),
        arc_residue_mean=_mean(
            [r.fragmentation.arc_residue_lines_per_arc for r in reports]
        ),
        edge_multiplicity_mean=_mean(
            [r.fragmentation.edge_multiplicity for r in reports]
        ),
        traversal_merged_mean=_mean([r.crossing_merged.traversal_rate for r in reports]),
        traversal_paired_mean=_mean([r.crossing_paired.traversal_rate for r in reports]),
        traversal_edges_mean=_mean([r.crossing_edges.traversal_rate for r in reports]),
        tokens_mean=_mean(
            [
                float((r.n_centerlines_merged + r.n_circles) * TOKEN_PER_CANDIDATE)
                for r in reports
            ]
        ),
        collision_mean=_mean([r.quantization_collision_rate for r in reports]),
        unpaired_ratio_mean=_mean([r.pairing.unpaired_ratio for r in reports]),
        circles_before_mean=_mean([float(r.circles_before_guards) for r in reports]),
        circles_after_mean=_mean([float(r.n_circles) for r in reports]),
        worst_by_category={
            CATEGORY_COORDINATE: worst(coordinate_errors, pick_max=True),
            CATEGORY_RECALL: worst(recalls, pick_max=False),
            CATEGORY_FALSE: worst(falses, pick_max=True),
            CATEGORY_FRAGMENT: worst(fragments, pick_max=True),
        },
    )


@dataclass(frozen=True)
class LevelVerdict:
    """一个档的结论：聚合值 + 四类失效表 + 逐张的档位分布。"""

    level_name: str
    role: RecallRole
    aggregate: LevelAggregate
    table: VerdictTable
    tier_counts: dict[str, dict[str, int]]

    def to_dict(self) -> dict:
        return {
            "level": self.level_name,
            "recall_role": self.role.value,
            "aggregate": self.aggregate.to_dict(),
            "verdict": self.table.to_dict(),
            "tier_counts": self.tier_counts,
        }


def _tier_counts(
    named_reports: list[tuple[str, MetricsReport]],
    role: RecallRole,
    l0_recall_mean: float | None,
    guards_applied: bool,
) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {
        CATEGORY_COORDINATE: {},
        CATEGORY_RECALL: {},
        CATEGORY_FALSE: {},
        CATEGORY_FRAGMENT: {},
    }
    for _, report in named_reports:
        frag = report.fragmentation.centerline_fragments_per_segment
        per_image = {
            CATEGORY_COORDINATE: tier_for_coordinate(_coordinate_error_units(report))[0],
            CATEGORY_RECALL: tier_for_recall(
                _recall_of(report, RECALL_TAU_PX), l0_recall_mean, role
            )[0],
            CATEGORY_FALSE: tier_for_false(
                report.pairing.false_centerlines_per_truth, guards_applied
            )[0],
            CATEGORY_FRAGMENT: tier_for_fragment(frag, _tokens_300(frag))[0],
        }
        for category, tier in per_image.items():
            counts[category][tier] = counts[category].get(tier, 0) + 1
    return counts


def judge_level(
    level_name: str,
    named_reports: list[tuple[str, MetricsReport]],
    role: RecallRole,
    l0_recall_mean: float | None = None,
    guards_applied: bool = True,
) -> LevelVerdict:
    """整档判定。四类档位按 n 张的均值给，另附逐张档位分布与最差那张。"""
    assert named_reports, f"{level_name} 至少需要一张图"
    if role is RecallRole.GATE_D:
        assert l0_recall_mean is not None, "门 D 档必须给 L0 对照均值"
    aggregate = aggregate_reports(named_reports)
    worst = aggregate.worst_by_category

    coordinate_tier, coordinate_consequence = tier_for_coordinate(
        aggregate.coordinate_error_units_mean
    )
    advantage = (
        MODEL_ERROR_LOWER_UNITS / aggregate.coordinate_error_units_mean
        if aggregate.coordinate_error_units_mean > 1e-9
        else float("inf")
    )
    coordinate_row = FailureVerdict(
        CATEGORY_COORDINATE,
        f"法向均值 {aggregate.normal_units_mean:.3f}u；判定取值 "
        f"{aggregate.coordinate_error_units_mean:.3f}u（优势×{advantage:.1f}）；"
        f"最差 {aggregate.coordinate_error_units_max:.3f}u @ {worst[CATEGORY_COORDINATE]}",
        f"量化下限 {QUANTIZATION_FLOOR_UNITS}u / 点 {POINT_QUANTIZATION_FLOOR_UNITS}u；"
        f"模型下界 {MODEL_ERROR_LOWER_UNITS}u",
        coordinate_tier,
        coordinate_consequence,
    )

    recall_tier, recall_consequence, gate_recall = tier_for_recall(
        aggregate.recall_mean, l0_recall_mean, role
    )
    recall_measured = (
        f"recall@90 τ=2 均值 {aggregate.recall_mean:.3f}；"
        f"最低 {aggregate.recall_min:.3f} @ {worst[CATEGORY_RECALL]}"
    )
    if l0_recall_mean is not None and role is not RecallRole.BASELINE:
        recall_measured += (
            f"；L0 均值 {l0_recall_mean:.3f} Δ={l0_recall_mean - aggregate.recall_mean:+.3f}"
        )
    recall_row = FailureVerdict(
        CATEGORY_RECALL,
        recall_measured,
        f"门 D：L3<{GATE_D_RECALL} 或相对 L0 降>{GATE_D_DROP:.0%}",
        recall_tier,
        recall_consequence,
    )

    false_tier, false_consequence = tier_for_false(aggregate.false_mean, guards_applied)
    false_row = FailureVerdict(
        CATEGORY_FALSE,
        f"虚假中心线/真值 均值 {aggregate.false_mean:.2f}；"
        f"最差 {aggregate.false_max:.2f} @ {worst[CATEGORY_FALSE]}；"
        f"圆护栏前 {aggregate.circles_before_mean:.1f} 后 {aggregate.circles_after_mean:.1f}",
        f"门 D 附加否决：虚假比>{GATE_D_FALSE_RATIO}",
        false_tier,
        false_consequence,
    )

    tokens_300 = _tokens_300(aggregate.fragments_mean)
    fragment_tier, fragment_consequence = tier_for_fragment(
        aggregate.fragments_mean, tokens_300
    )
    fragment_row = FailureVerdict(
        CATEGORY_FRAGMENT,
        f"碎片 {aggregate.fragments_mean:.2f}×/直线（最差 {aggregate.fragments_max:.2f} @ "
        f"{worst[CATEGORY_FRAGMENT]}）；归因残差均值 {aggregate.residual_mean:+.2f}"
        f"（最差 {aggregate.residual_max:+.2f}）；本档均 {aggregate.tokens_mean:.0f} tok；"
        f"外推 300 图元 {tokens_300:.0f} tok",
        "文档基准 2~5× → 9k~22k tok；B2 256K 装得下；残差 ≤0 表示无额外打断",
        fragment_tier,
        fragment_consequence,
    )

    table = VerdictTable(
        rows=(coordinate_row, recall_row, false_row, fragment_row),
        gate_d_triggered=gate_recall or false_tier == "门D否决",
        note=VERDICT_NOTE,
    )
    return LevelVerdict(
        level_name=level_name,
        role=role,
        aggregate=aggregate,
        table=table,
        tier_counts=_tier_counts(named_reports, role, l0_recall_mean, guards_applied),
    )


def recall_role_for(level_name: str) -> RecallRole:
    """按档名决定门 D 角色。门 D 只对 L3 相对 L0 定义。"""
    assert level_name, "档名不能为空"
    if level_name in ("L0", "binary_L0"):
        return RecallRole.BASELINE
    if level_name.startswith("L3_"):
        return RecallRole.GATE_D
    return RecallRole.REFERENCE
