# RefineSVG 详细解读

> **论文全称**：RefineSVG: Visual Feedback-Driven Reinforcement Learning for Image-to-SVG Generation  
> **会议**：ACM MM 2026（预印本 arXiv:2607.27699）  
> **作者**：Shaobo Liu, Feiqiao Mao 等（深圳大学 / 北京大学）  
> **代码**：[https://github.com/liuxiaobo66/RefineSVG](https://github.com/liuxiaobo66/RefineSVG)  
> **本地 PDF**：[`../pdfs/RefineSVG.pdf`](../pdfs/RefineSVG.pdf)

---

## 1. 一句话概括

把 MLLM 从「一次性开环写 SVG」升级为 **生成 → 渲染 → Diff-Map 观察 → ReAct 纠错** 的视觉智能体，并用三阶段训练（SFT → 纠错冷启动 → GRPO）学会根据渲染残差改代码。

---

## 2. 要解决的核心问题

开环 Im2SVG（如 StarVector）在复杂图上的三大失败模式：

1. **Geometric Drift（几何漂移）**：坐标随 token 序列逐渐偏离。
2. **Error Accumulation（误差累积）**：颜色/位置错误向后传播。
3. **Visual Hallucination（视觉幻觉）**：遮挡、嵌套处产生冗余或矛盾图元。

根因：模型只看一次输入图，生成数千 SVG token 时 **从未看见自己的渲染结果**，与人类「画—看—改」闭环相反。

另两个工程难点：

- SVG 极冗长，再加视觉反馈易爆上下文。
- 开源 MLLM 预训练里几乎没有「看残差图改 SVG」的对齐数据。

---

## 3. 主要贡献

1. **闭环视觉反馈框架**：外部渲染器（CairoSVG）+ 多维 Diff-Map + ReAct 纠错。
2. **SVG 语义词表**：725 个专用 token（标签、属性、路径命令、量化坐标、调色板），序列长度压缩约 **52.8%**（均值 1977→933）。
3. **渐进式智能体训练**：Open-loop SFT → Rejection-sampling ReAct 冷启动 → 端到端 Agentic GRPO。

---

## 4. 方法详解

### 4.1 推理流程（两步）

```
Step 1  Open-loop：目标图 → MLLM → 初始 SVG
Step 2  ReAct：
        渲染 I_pred
        与 I_tgt 在 YCbCr 空间算 Diff-Map
        构造三元组 [I_tgt ⊕ I_pred ⊕ Diff-Map]
        → MLLM 按 ReAct prompt 局部修正
```

### 4.2 Diff-Map 设计

在 YCbCr 上提取三维残差：

- \(\Delta L\)：亮度差  
- \(\Delta C\)：色度距离（Cb/Cr）  
- \(\Delta G\)：亮度梯度差（结构/边缘）

经分位数归一化后加权融合（强调色度与结构，\(\alpha < \beta < \gamma\)），再非线性压缩并伪彩可视化。模型据此 **保留正确区域、修正错误几何/颜色/缺失元素**；若无明显差异可原样返回。

### 4.3 SVG 语义词表

三类扩展 token：

1. **结构原语**：`<svg`、`<path`、`fill="`、`M/L/C/Z` 等原子化，避免 BPE 把标签拆碎。  
2. **量化坐标**：画布 256×256；整数 token（0–256）+ 小数 token（.00–.99），如 `128.75` → 两 token。  
3. **调色板**：128 基色 + 128 聚类色。

Embedding 用自然语言描述的子词均值做语义先验初始化，加速收敛。

### 4.4 三阶段训练

| 阶段 | 目标 | 数据/要点 |
|------|------|-----------|
| Stage 1 Open-loop SFT | 学会从图写完整 SVG | ~1.52M–1.55M SVG-Stack 过滤对；仅 LLM 可训，视觉塔冻结 |
| Stage 2 ReAct Cold-Start | 学会读 Diff-Map 并改代码 | 用 Stage1 出草稿；CLIP 相似度带通过滤 + 结构匹配；~20K 修复对；联合监督草稿与纠错段 |
| Stage 3 Agentic RL (GRPO) | 探索可泛化的纠错策略 | ~35K 偏复杂样本；G=8 rollouts；奖励看最终纠错结果；去掉 KL 以允许偏离 SFT |

### 4.5 奖励设计

\[
R_{vis} = w_1 R_{struct} + w_2 R_{sem} + w_3 R_{eff}
\]

- **\(R_{struct}\)**：\(\exp(-\kappa \cdot \mathrm{MSE})\)，像素结构保真  
- **\(R_{sem}\)**：DINOv2 余弦相似度，低于阈值 \(\tau\) 置零  
- **\(R_{eff}\)**：相对 GT token 长度的余弦衰减，惩罚冗余堆叠  

硬失败惩罚：缺核心代码 / 渲染崩溃 → \(\lambda_1\)；模板格式错 → \(\lambda_2\)。

默认权重示例：\(w=(0.3,0.5,0.2)\)，\(\kappa=3\)，\(\tau=0.3\)。

---

## 5. 实验要点（SVG-Stack-1K）

底座：Qwen2.5-VL 3B / 7B + SVG 词表。

相对仅 SVG-SFT：

- 7B：DINO +0.148，PSNR +5.72，SSIM +0.302，MSE 大幅下降，token 从约 8.9k 压到约 **634**。  
- 在开源 Im2SVG 中多项 SOTA；相对 InternSVG-8B 显著更好；相对 GPT-5.2 在部分像素指标上更优，语义指标接近。

消融逻辑：词表压缩 → 能塞进闭环；冷启动 → 具备纠错行为；GRPO → 超越模仿分布。

---

## 6. 对图纸精度保证的意义

RefineSVG 直接回答了「端到端大模型怎么保精度」中的一半答案：

> **推理时必须看见渲染结果，并用空间残差指导改代码。**

对机械图纸可迁移的设计：

1. Diff-Map 可换成 **骨架差 / 距离变换差 / 特征点热图**，更贴线稿几何。  
2. ReAct 一轮可扩展为「直到特征点误差 < 阈值」。  
3. 坐标量化若用于 CAD，256 网格可能不够，需更高分辨率或连续坐标 + 后处理拟合。  
4. 仍缺图纸域约束（正交、平行、半径一致）；闭环之后还应接 DiffVG/最小二乘细化。

---

## 7. 局限

- 评测主战场是图标/插画类 SVG-Stack，非工程制图。  
- 单步（或有限步）纠错，极端复杂图可能仍不够。  
- 量化坐标带来离散化误差。  
- 依赖外部渲染器与较长上下文。

---

## 8. 推荐阅读顺序

1. Fig.1 三种失败模式 + Fig.2 总览  
2. §3.1 词表、§3.2 Diff-Map/ReAct  
3. §3.3–3.4 训练与奖励  
4. Table 1 主结果  

---

## 9. 关键信息

```
Liu et al. RefineSVG: Visual Feedback-Driven Reinforcement Learning for Image-to-SVG Generation.
ACM MM 2026. arXiv:2607.27699.
```
