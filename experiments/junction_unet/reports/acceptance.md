# 交点 U-Net 验收报告

本报告只使用合成数据与定性金样。24 张无真值真实图未进入训练或验收。

## 配置

- 模型：单通道灰度，base channels 32，4 层 encoder/decoder，GroupNorm，默认 256 patch。
- 输出：交点热图 / X-T-L-TANGENT 类型 / 重墨 mask。最终坐标仍由检测器与解析几何给出。
- 对照：Baseline A = 当前规则管线；Baseline B = 真值交点提示 + 几何求解器；Truth = 真值图元上界。
- 消融配置：{"full": {"include_overlap_head": true, "include_l3": true, "patch_size": 256}, "no_overlap_head": {"include_overlap_head": false, "include_l3": true, "patch_size": 256}, "no_l3": {"include_overlap_head": true, "include_l3": false, "patch_size": 256}, "patch_384": {"include_overlap_head": true, "include_l3": true, "patch_size": 384}}

## Gate A（训练前 oracle）

- 目标集拓扑宏 F1 增益：25.00 pp（门槛 ≥ 10 pp）
- L0 recall@90 下降：0.00 pp（门槛 ≤ 1 pp）
- 全量配对差均值：0.2000，95% CI [0.0317, 0.4350]
- 真值上界宏 F1：0.867
- 结论：通过

## Gate B / C（模型与系统）

- 门槛：交点 F1@2px ≥ 0.95，类型宏 F1 ≥ 0.9，近切 FP ≤ 0.02，L3 降幅 ≤ 5.0 pp。
- 系统门槛：锐角<30°与切点拓扑宏 F1 增益 ≥ 10.0 pp，L0 recall 降幅 ≤ 1.0 pp，法向均值 ≤ 0.5 px。
- 本轮未跑满 30k 训练，Gate B/C 保持待跑。训练入口：`python -m experiments.junction_unet.train --mode smoke|pilot|full`。

## Gate D（工程）

- CPU 金样：模型形状、损失有限、反向传播、单批过拟合、断点续训由 `tests/test_model.py` 与 `tests/test_dataset_train.py` 覆盖。
- MPS：若本机 `torch.backends.mps.is_available()`，`test_mps_forward_smoke` 覆盖前向。
- 滑窗：`sliding_windows` 覆盖整页；峰值数随面积近似线性；低置信 hint 回退规则路径。
- 集成：`detect.run_pipeline(..., junction_hint_fn=None)` 默认关闭，不改变现有基线。
- 配置与数据：`config.py`、`split_manifest` 由训练入口写出；本报告对应 `reports/gate_a.json`。

## 失败案例

- Gate A 无 oracle 劣于基线的案例。

## 分桶摘要

- qual_x_90: baseline=1.000 oracle=1.000 truth=1.000 recall_base=1.000 recall_oracle=1.000
- qual_x_60: baseline=1.000 oracle=1.000 truth=1.000 recall_base=1.000 recall_oracle=1.000
- qual_x_30: baseline=0.500 oracle=0.500 truth=1.000 recall_base=1.000 recall_oracle=1.000
- qual_x_15: baseline=0.333 oracle=0.333 truth=1.000 recall_base=1.000 recall_oracle=1.000
- qual_t: baseline=0.000 oracle=1.000 truth=1.000 recall_base=1.000 recall_oracle=1.000
- qual_l: baseline=0.000 oracle=1.000 truth=1.000 recall_base=1.000 recall_oracle=1.000
- qual_tangent: baseline=0.000 oracle=0.000 truth=1.000 recall_base=1.000 recall_oracle=1.000
- line_line_x_11: baseline=0.286 oracle=0.286 truth=1.000 recall_base=1.000 recall_oracle=1.000
- line_line_x_12: baseline=0.400 oracle=0.400 truth=1.000 recall_base=1.000 recall_oracle=1.000
- line_line_t_13: baseline=0.000 oracle=1.000 truth=1.000 recall_base=1.000 recall_oracle=1.000
- line_circle_tangent_14: baseline=0.000 oracle=0.000 truth=1.000 recall_base=1.000 recall_oracle=1.000
- line_arc_tangent_15: baseline=0.000 oracle=0.000 truth=1.000 recall_base=1.000 recall_oracle=1.000
- line_circle_secant_16: baseline=0.000 oracle=0.000 truth=1.000 recall_base=1.000 recall_oracle=1.000
- line_arc_false_extension_17: baseline=0.000 oracle=0.000 truth=0.000 recall_base=1.000 recall_oracle=1.000
- line_circle_near_18: baseline=0.000 oracle=0.000 truth=0.000 recall_base=1.000 recall_oracle=1.000
