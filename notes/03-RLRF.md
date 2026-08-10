# RLRF 详细解读

> **论文全称**：Rendering-Aware Reinforcement Learning for Vector Graphics Generation  
> **会议**：NeurIPS 2025  
> **作者**：Juan A. Rodriguez, Haotian Zhang 等（ServiceNow / Mila / Columbia 等）  
> **别名**：RLRF = Reinforcement Learning from Rendering Feedback  
> **本地 PDF**：[`../pdfs/RLRF.pdf`](../pdfs/RLRF.pdf)  
> **arXiv**：[https://arxiv.org/abs/2505.20793](https://arxiv.org/abs/2505.20793)

---

## 1. 一句话概括

在已有 SVG-SFT（如 StarVector / Qwen2.5-VL 微调）之上，用 **渲染反馈强化学习** 继续训练：对每个输入采样多条 SVG，渲染后与原图比，把「像素重建 + 语义相似 + 代码效率」合成奖励，经 **GRPO** 优化策略。

---

## 2. 要解决的核心问题

### 2.1 SFT 的盲区

自回归 VLM 用 token CE 学 SVG，能写语法正确的代码，但训练时 **从不看渲染图**，导致：

- 长序列幻觉、循环  
- 视觉不一致  
- OOD 泛化差  

### 2.2 为何不能直接用 DiffVG？

| DiffVG | 自回归 VLM |
|--------|------------|
| 优化连续图元参数（控制点、颜色、线宽） | 逐步采样离散 token |
| 梯度可从光栅反传到参数 | 离散采样阻断梯度 |
| 适合「已有矢量再细化」 | 适合「从零写代码」 |

RLRF 的关键洞察：**渲染不可微，但仍可作评价器** → 用 RL 替代反传。

---

## 3. 主要贡献

1. 首次把 **在线 RL + 渲染奖励** 系统用于逆渲染代码生成（Im2SVG）。  
2. 设计可自动计算、无需人类标注的矢量渲染奖励组合。  
3. 在多种规模 VLM 上证明：相对纯 SFT，保真度、泛化与代码紧凑性全面提升。

---

## 4. 方法详解

### 4.1 两阶段训练

**Stage 1：SVG-SFT**

\[
\mathcal{L}_{SFT} = \mathbb{E}\big[-\log p_\theta(x_s \mid x_c)\big]
\]

- \(x_c\)：图像（或文本）条件  
- \(x_s\)：真值 SVG token  
- 例：Qwen2.5-VL-3B/7B 在 SVG-Stack 清洗子集约 **1.7M** 对上微调  

得到 \(p_{\theta_{sft}}\)，会写 SVG，但无视觉质量意识。

**Stage 2：RLRF（GRPO）**

把 \(p_\theta(\cdot|x_c)\) 当策略；对同一条件采样 \(G\) 条 SVG rollout \(o_i\)，渲染打分，组内中心化优势：

\[
A_i = R(x_c,o_i) - \frac{1}{G}\sum_j R(x_c,o_j)
\]

用 PPO 式 clip +（可选）相对 SFT 的 KL。主实验中常 **关闭 KL**，提高探索。

典型配置：每图 64 rollouts，温度约 1.1，在约 20k 高复杂度样本上训数百步——数据量远小于 SFT，但视觉质量提升显著。

### 4.2 奖励设计（核心）

**（1）图像重建 \(R_{img}\)**

- 对输入/预测图做零均值单位方差归一化后算 L2，再 clip 到 \([-1,1]\)。  
- 变体 **L2 Canny**：先提边缘再比，更贴几何轮廓。

**（2）语义相似 \(R_{sim}\)**

- **DreamSim**（CLIP + OpenCLIP + DINOv2 融合特征）。  
- **DreamSim Canny**：在边缘图上算 DreamSim，强调形状几何、弱化颜色纹理。  
- Text2SVG：用 CLIP(text, render) 与 VLM-as-Judge。

**（3）代码效率 \(R_{len}\)**

- 惩罚相对 GT 过长的 token（超过 GT 一半长度后二次惩罚），鼓励紧凑。

最终：

\[
R_{total} = \sum_i w_i R_i
\]

权重可调，使模型在「像」与「短」之间折中。

### 4.3 关键消融结论

- **采样温度**：提高到约 1.2 有利于 rollout 多样性与最终质量；过高不稳定。  
- **Rollout 数**：越多，MSE/奖励/长度指标越好（方差更低的组相对优势）。  
- **边缘感知奖励**：对几何对齐特别有帮助。

---

## 5. 实验要点

- 主任务 Im2SVG；附录含 Text2SVG。  
- 基准含 SVG-Stack-Hard（500 张复杂样本）及 Emoji/Fonts 等。  
- 对比：VTracer/Potrace、LIVE/DiffVG、GPT-4o、Gemini、Claude、各类开源 VLM。  
- 相对 SVG-SFT：复杂图上重建更完整（阴影可用渐变表达等），OOD 更稳。  
- 对 StarVector-1B 做 RLRF 后处理同样有效 → **方法可叠加在专用 SVG 模型上**。

---

## 6. 与 RefineSVG / DiffVG 的关系

```
StarVector / SVG-SFT     ← 学会写 SVG 语法与图元
        ↓
     RLRF                ← 训练期用渲染奖励改策略（不改推理图）
        ↓
  RefineSVG（可选）       ← 推理期再看 Diff-Map 纠错
        ↓
     DiffVG（可选）       ← 对连续参数做亚像素细化
```

RLRF 优化的是 **生成策略**；RefineSVG 优化的是 **单次推理闭环**；DiffVG 优化的是 **连续几何参数**。三者互补。

---

## 7. 对机械图纸精度的启示

可直接借鉴的奖励改造：

| 原奖励 | 图纸版建议 |
|--------|------------|
| L2 / DreamSim | 骨架距离、距离变换、Hausdorff |
| DreamSim Canny | 保留；再加端点/T接/交叉点匹配误差 |
| Token 长度 | 保留；另加「非直线碎段数」惩罚 |
| — | 正交/平行角度误差、圆半径一致性奖励 |

训练流程建议：**领域 SVG-SFT（机械图合成数据）→ RLRF（几何奖励）→ 推理验收闸门**。

注意：RLRF 保证的是「渲染后统计意义上更像」，不是 CAD 公差级硬保证；硬精度仍需后处理与验收。

---

## 8. 局限

- 渲染奖励与真值图对齐，对扫描噪声/透视变形需额外预处理。  
- 高 rollout 成本大（多 GPU 天级）。  
- 奖励黑客：可能学到「看起来像但图元错误」的捷径，需结构项约束。  
- 未专门验证工程制图符号体系（尺寸、公差、剖面线）。

---

## 9. 推荐阅读顺序

1. Fig.1 总览与 OOD 例子  
2. §3.1 两阶段 + GRPO 公式  
3. §3.2 奖励（尤其 L2 Canny / DreamSim Canny）  
4. Fig.4–5 温度与 rollout 消融  
5. §4 实验与基线对比  

---

## 10. 关键信息

```
Rodriguez, Zhang, et al. Rendering-Aware Reinforcement Learning for Vector Graphics Generation.
NeurIPS 2025. arXiv:2505.20793.
```
