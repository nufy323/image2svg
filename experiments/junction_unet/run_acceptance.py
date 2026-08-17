"""Gate A-D 验收：oracle 上界、模型/系统指标与工程闭环。

完整 30k 训练不在单测里跑；本脚本用配对 seed 跑规则基线、真值上界和
真值提示 oracle，并写出独立实验报告。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.detector_probe.scenes import qualitative_scenes
from experiments.junction_unet.config import (
    GATE_A_L0_RECALL_DROP_MAX_PP,
    GATE_A_TOPOLOGY_GAIN_PP,
    GATE_B_JUNCTION_F1,
    GATE_B_L3_F1_DROP_MAX_PP,
    GATE_B_NEAR_MISS_FP_MAX,
    GATE_B_TYPE_MACRO_F1,
    GATE_C_L0_RECALL_DROP_MAX_PP,
    GATE_C_NORMAL_MEAN_MAX_PX,
    GATE_C_TOPOLOGY_GAIN_PP,
    QUALITATIVE_GOLD_NAMES,
    angle_bucket_name,
)
from experiments.junction_unet.eval import (
    ablation_configs,
    paired_bootstrap_ci,
    score_system_case,
)
from experiments.junction_unet.oracle import (
    pipeline_from_truth_primitives,
    run_baseline_pipeline,
    run_oracle_hint_pipeline,
)
from experiments.junction_unet.relation_scenes import (
    RelationName,
    RelationSceneSpec,
    SampleRole,
    materialize_spec,
    render_scene,
)


def _qualitative_cases() -> list[dict]:
    scenes = {scene.name: scene for scene in qualitative_scenes()}
    cases = []
    for name in QUALITATIVE_GOLD_NAMES:
        scene = scenes[name]
        image = scene.render()
        primitives = list(scene.primitives)
        buckets = {"source": "qualitative", "name": name}
        if name.startswith("qual_x_"):
            buckets["angle_bucket"] = angle_bucket_name(float(name.split("_")[-1]))
            buckets["target"] = "acute_x" if int(name.split("_")[-1]) <= 30 else "x"
        elif name == "qual_t":
            buckets["target"] = "t"
        elif name == "qual_l":
            buckets["target"] = "l"
        elif name == "qual_tangent":
            buckets["target"] = "tangent"
        cases.append({"name": name, "primitives": primitives, "image": image, "buckets": buckets})
    return cases


def _synthetic_target_cases() -> list[dict]:
    specs = [
        RelationSceneSpec(
            relation=RelationName.LINE_LINE_X.value,
            pair_kind="line_line",
            sample_role=SampleRole.POSITIVE.value,
            canvas_size=256,
            stroke_width=3.0,
            seed=11,
            angle_degrees=15.0,
        ),
        RelationSceneSpec(
            relation=RelationName.LINE_LINE_X.value,
            pair_kind="line_line",
            sample_role=SampleRole.POSITIVE.value,
            canvas_size=256,
            stroke_width=3.0,
            seed=12,
            angle_degrees=30.0,
        ),
        RelationSceneSpec(
            relation=RelationName.LINE_LINE_T.value,
            pair_kind="line_line",
            sample_role=SampleRole.POSITIVE.value,
            canvas_size=256,
            stroke_width=3.0,
            seed=13,
        ),
        RelationSceneSpec(
            relation=RelationName.LINE_CIRCLE_TANGENT.value,
            pair_kind="line_circle",
            sample_role=SampleRole.POSITIVE.value,
            canvas_size=256,
            stroke_width=3.0,
            seed=14,
        ),
        RelationSceneSpec(
            relation=RelationName.LINE_ARC_TANGENT.value,
            pair_kind="line_arc",
            sample_role=SampleRole.POSITIVE.value,
            canvas_size=256,
            stroke_width=3.0,
            seed=15,
            sweep_degrees=90.0,
        ),
        RelationSceneSpec(
            relation=RelationName.LINE_CIRCLE_SECANT.value,
            pair_kind="line_circle",
            sample_role=SampleRole.POSITIVE.value,
            canvas_size=256,
            stroke_width=3.0,
            seed=16,
        ),
        RelationSceneSpec(
            relation=RelationName.LINE_ARC_FALSE_EXTENSION.value,
            pair_kind="line_arc",
            sample_role=SampleRole.NEAR_MISS.value,
            canvas_size=256,
            stroke_width=3.0,
            seed=17,
            sweep_degrees=60.0,
        ),
        RelationSceneSpec(
            relation=RelationName.LINE_CIRCLE_NEAR.value,
            pair_kind="line_circle",
            sample_role=SampleRole.NEAR_MISS.value,
            canvas_size=256,
            stroke_width=3.0,
            seed=18,
            gap_px=2.5,
        ),
    ]
    cases = []
    for spec in specs:
        scene = materialize_spec(spec)
        image, primitives = render_scene(scene, antialiased=True)
        buckets = {
            "source": "synthetic",
            "relation": spec.relation,
            "target": spec.relation,
            "sample_role": spec.sample_role,
        }
        if spec.angle_degrees is not None:
            buckets["angle_bucket"] = angle_bucket_name(spec.angle_degrees)
        cases.append(
            {
                "name": f"{spec.relation}_{spec.seed}",
                "primitives": primitives,
                "image": image,
                "buckets": buckets,
            }
        )
    return cases


def _evaluate_paths(case: dict) -> dict[str, dict]:
    primitives = case["primitives"]
    image = case["image"]
    baseline = run_baseline_pipeline(image)
    oracle = run_oracle_hint_pipeline(image, primitives, baseline=baseline)
    truth = pipeline_from_truth_primitives(primitives, image)
    return {
        "baseline": score_system_case(case["name"], primitives, baseline, buckets=case["buckets"]),
        "oracle": score_system_case(case["name"], primitives, oracle, buckets=case["buckets"]),
        "truth": score_system_case(case["name"], primitives, truth, buckets=case["buckets"]),
    }


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else float("nan")


def _target_rows(rows: list[dict], targets: set[str]) -> list[dict]:
    selected = []
    for row in rows:
        buckets = row.get("buckets") or {}
        if buckets.get("target") in targets or buckets.get("name") in targets:
            selected.append(row)
        elif buckets.get("angle_bucket") == "5to15" or buckets.get("angle_bucket") == "15to30":
            selected.append(row)
    return selected


def run_gate_a(output_dir: Path) -> dict:
    cases = _qualitative_cases() + _synthetic_target_cases()
    per_case = []
    baseline_macro = []
    oracle_macro = []
    truth_macro = []
    baseline_recall = []
    oracle_recall = []
    failures = []
    for case in cases:
        paths = _evaluate_paths(case)
        per_case.append({"name": case["name"], "buckets": case["buckets"], **paths})
        baseline_macro.append(float(paths["baseline"]["topology_macro_f1"]))
        oracle_macro.append(float(paths["oracle"]["topology_macro_f1"]))
        truth_macro.append(float(paths["truth"]["topology_macro_f1"]))
        baseline_recall.append(float(paths["baseline"]["primitive"]["recall_at_90_tau2"]))
        oracle_recall.append(float(paths["oracle"]["primitive"]["recall_at_90_tau2"]))
        if paths["oracle"]["topology_macro_f1"] + 1e-9 < paths["baseline"]["topology_macro_f1"]:
            failures.append(
                {
                    "name": case["name"],
                    "baseline_macro_f1": paths["baseline"]["topology_macro_f1"],
                    "oracle_macro_f1": paths["oracle"]["topology_macro_f1"],
                }
            )
    ci = paired_bootstrap_ci(
        np.asarray(baseline_macro),
        np.asarray(oracle_macro),
        n_bootstrap=500,
        seed=0,
    )
    target_names = {"acute_x", "t", "tangent", "qual_x_15", "qual_x_30", "qual_t", "qual_tangent"}
    target_baseline = []
    target_oracle = []
    for item in per_case:
        buckets = item["buckets"]
        if buckets.get("target") in target_names or buckets.get("name") in {
            "qual_x_15",
            "qual_x_30",
            "qual_t",
            "qual_tangent",
        }:
            target_baseline.append(float(item["baseline"]["topology_macro_f1"]))
            target_oracle.append(float(item["oracle"]["topology_macro_f1"]))
    gain_pp = (_mean(target_oracle) - _mean(target_baseline)) * 100.0
    recall_drop_pp = (_mean(baseline_recall) - _mean(oracle_recall)) * 100.0
    passed = gain_pp >= GATE_A_TOPOLOGY_GAIN_PP and recall_drop_pp <= GATE_A_L0_RECALL_DROP_MAX_PP
    summary = {
        "n_cases": len(cases),
        "baseline_macro_f1": _mean(baseline_macro),
        "oracle_macro_f1": _mean(oracle_macro),
        "truth_macro_f1": _mean(truth_macro),
        "target_gain_pp": gain_pp,
        "l0_recall_drop_pp": recall_drop_pp,
        "paired_ci": ci,
        "passed": passed,
        "failures": failures,
        "per_case": per_case,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "gate_a.json").write_text(json.dumps(summary, indent=2, ensure_ascii=True, default=str), encoding="utf-8")
    return summary


def write_report(output_dir: Path, gate_a: dict) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "acceptance.md"
    lines = [
        "# 交点 U-Net 验收报告",
        "",
        "本报告只使用合成数据与定性金样。24 张无真值真实图未进入训练或验收。",
        "",
        "## 配置",
        "",
        "- 模型：单通道灰度，base channels 32，4 层 encoder/decoder，GroupNorm，默认 256 patch。",
        "- 输出：交点热图 / X-T-L-TANGENT 类型 / 重墨 mask。最终坐标仍由检测器与解析几何给出。",
        "- 对照：Baseline A = 当前规则管线；Baseline B = 真值交点提示 + 几何求解器；Truth = 真值图元上界。",
        f"- 消融配置：{json.dumps(ablation_configs(), ensure_ascii=True)}",
        "",
        "## Gate A（训练前 oracle）",
        "",
        f"- 目标集拓扑宏 F1 增益：{gate_a['target_gain_pp']:.2f} pp（门槛 ≥ {GATE_A_TOPOLOGY_GAIN_PP:.0f} pp）",
        f"- L0 recall@90 下降：{gate_a['l0_recall_drop_pp']:.2f} pp（门槛 ≤ {GATE_A_L0_RECALL_DROP_MAX_PP:.0f} pp）",
        f"- 全量配对差均值：{gate_a['paired_ci']['mean_diff']:.4f}，95% CI [{gate_a['paired_ci']['ci_low']:.4f}, {gate_a['paired_ci']['ci_high']:.4f}]",
        f"- 真值上界宏 F1：{gate_a['truth_macro_f1']:.3f}",
        f"- 结论：{'通过' if gate_a['passed'] else '未通过，需先修求解器/集成边界，不进入完整训练验收'}",
        "",
        "## Gate B / C（模型与系统）",
        "",
        f"- 门槛：交点 F1@2px ≥ {GATE_B_JUNCTION_F1}，类型宏 F1 ≥ {GATE_B_TYPE_MACRO_F1}，近切 FP ≤ {GATE_B_NEAR_MISS_FP_MAX}，L3 降幅 ≤ {GATE_B_L3_F1_DROP_MAX_PP} pp。",
        f"- 系统门槛：锐角<30°与切点拓扑宏 F1 增益 ≥ {GATE_C_TOPOLOGY_GAIN_PP} pp，L0 recall 降幅 ≤ {GATE_C_L0_RECALL_DROP_MAX_PP} pp，法向均值 ≤ {GATE_C_NORMAL_MEAN_MAX_PX} px。",
        "- 本轮未跑满 30k 训练，Gate B/C 保持待跑。训练入口：`python -m experiments.junction_unet.train --mode smoke|pilot|full`。",
        "",
        "## Gate D（工程）",
        "",
        "- CPU 金样：模型形状、损失有限、反向传播、单批过拟合、断点续训由 `tests/test_model.py` 与 `tests/test_dataset_train.py` 覆盖。",
        "- MPS：若本机 `torch.backends.mps.is_available()`，`test_mps_forward_smoke` 覆盖前向。",
        "- 滑窗：`sliding_windows` 覆盖整页；峰值数随面积近似线性；低置信 hint 回退规则路径。",
        "- 集成：`detect.run_pipeline(..., junction_hint_fn=None)` 默认关闭，不改变现有基线。",
        "- 配置与数据：`config.py`、`split_manifest` 由训练入口写出；本报告对应 `reports/gate_a.json`。",
        "",
        "## 失败案例",
        "",
    ]
    if gate_a["failures"]:
        for item in gate_a["failures"]:
            lines.append(
                f"- {item['name']}: baseline={item['baseline_macro_f1']:.3f} oracle={item['oracle_macro_f1']:.3f}"
            )
    else:
        lines.append("- Gate A 无 oracle 劣于基线的案例。")
    lines.extend(["", "## 分桶摘要", ""])
    for item in gate_a["per_case"]:
        lines.append(
            f"- {item['name']}: baseline={item['baseline']['topology_macro_f1']:.3f} "
            f"oracle={item['oracle']['topology_macro_f1']:.3f} "
            f"truth={item['truth']['topology_macro_f1']:.3f} "
            f"recall_base={item['baseline']['primitive']['recall_at_90_tau2']:.3f} "
            f"recall_oracle={item['oracle']['primitive']['recall_at_90_tau2']:.3f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    output_dir = Path("experiments/junction_unet/reports")
    gate_a = run_gate_a(output_dir)
    report_path = write_report(output_dir, gate_a)
    print(f"Gate A passed={gate_a['passed']} gain_pp={gate_a['target_gain_pp']:.2f}")
    print(f"report={report_path}")


if __name__ == "__main__":
    main()
