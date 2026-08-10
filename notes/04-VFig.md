# VFig 详细解读

> **论文全称**：VFig: Vectorizing Complex Figures in SVG with Vision-Language Models  
> **预印本**：arXiv:2603.24575（2026）  
> **作者**：Qijia He, Xunmei Liu, Hammaad Memon, Ziang Li, Zixian Ma 等（University of Washington / Ai2 / UNC）  
> **项目页**：[https://vfig-proj.github.io](https://vfig-proj.github.io)  
> **代码**：[https://github.com/RAIVNLab/VFig](https://github.com/RAIVNLab/VFig)  
> **本地 PDF**：[`../pdfs/VFig.pdf`](../pdfs/VFig.pdf)

---

## 1. 一句话概括

面向 **复杂科学/技术插图**（多面板、层次分组、箭头连通、标注密集）的 Figure-to-SVG：用精心筛选的 **VFig-Data（66K）** + **由简到繁 curriculum SFT** + **结构导向的渲染反馈 RL（GRPO + VLM Judge 量规）**，在结构保真上逼近甚至对齐 GPT-5.2 级闭源模型。

---

## 2. 要解决的核心问题

先前 Im2SVG 工作多在图标、简单图上验证；真实论文图/架构图更难：

1. 并非所有光栅都适合矢量化（自然图、重纹理、复杂公式）。  
2. SVG 序列极长，长程一致性差。  
3. 组合结构（重复模块、对齐、层级）难以冷启动。  
4. 纯 token CE 无法保证细粒度几何与连通关系。

VFig 系统回答四个研究问题：当前 VLM 能做到多好？curriculum 是否必要？RL 视觉反馈是否提升结构？像素奖励 vs 结构裁判哪个更有效？

---

## 3. 主要贡献

1. **VFig-Data**：约 66K 高质量 figure–SVG 对（真实论文图 + 程序化复杂图 + 形状/箭头基础集）；另混入约 78K 学术 SVG（过滤后）。  
2. **两阶段训练**：coarse-to-fine SFT → GRPO + 渲染反馈。  
3. **VFig-Bench**：粗到细三级评测（像素 / 组件规则匹配 / VLM 整体判断）。  
4. 实证：**结构量规奖励优于纯像素目标**；VLM-Judge 约 **0.829**，开源 SOTA，与 GPT-5.2 可比。

---

## 4. 数据：VFig-Data

### 4.1 来源构成（概念上）

- **Academic / 简单图**：已有学术 SVG 数据集，过滤后作 primitive 热身。  
- **VFig-Complex-Diagrams**：爬取/生成复杂布局科学图。  
- **VFig-Shapes-and-Arrows**：基础形状与箭头模板，支撑结构化生成。

管线强调：VLM 描述 → 过滤不适合矢量化内容 → 模板/LLM 生成与随机化 → 再过滤。

### 4.2 过滤原则

1. 排除天然不宜矢量的内容（照片、方程密集等）。  
2. 保留结构语义与可编辑性。  
3. 控制序列长度，降低长程崩溃。  

训练图由真值 SVG 直接渲染，保证视觉–结构严格对齐。

---

## 5. 方法详解

### 5.1 任务形式

输入图 \(x\) + 简单 prompt（如 “Generate the SVG for this figure”）→ 输出 SVG 程序 \(y\)。

### 5.2 Stage A：Curriculum SFT

目标：最大化 \(\log p_\theta(y|x)\)。

直接训复杂图易不稳定，故：

1. **先简**：SVG-Diagrams、Molmo2-Diagram、Shapes-and-Arrows → 学会图元、文字、基础布局。  
2. **后繁**：VFig-Data-Complex-Diagrams → 组合推理与结构保真。

### 5.3 Stage B：GRPO + 视觉反馈

- 对每个输入采样多条 SVG，CairoSVG 渲染。  
- 渲染失败 / 超时 → 奖励 0。  
- 相对 SFT 参考策略加 KL，防 reward hacking。

**奖励：VLM Judge 四维量规（各 ∈[0,1]，等权平均）**

| 维度 | 含义 | 为何重要 |
|------|------|----------|
| Presence \(r_{pres}\) | 该有的形状/箭头/标签是否都在 | 防漏画 |
| Layout \(r_{layout}\) | 对齐、相对位置、空间排布 | 科学图几何正确性 |
| Connectivity \(r_{conn}\) | 箭头/线是否连对端点 | 像素指标几乎看不到的关系错误 |
| Details \(r_{det}\) | 文字、线型、颜色等细节 | 可读性 |

法官模型：训练时用 Gemini-3-Flash；评测另用 GPT-5.2 等交叉验证。

与人类 100 例标注的 Pearson 相关约 **r=0.89**（连通性 0.83、细节 0.87），说明量规可信。

**关键发现**：结构量规提升 judge 指标；纯像素损失可能抬高 SSIM，但 **损害结构正确性**。

---

## 6. 评测：VFig-Bench

三级粒度：

1. **像素级**：LPIPS、SSIM 等。  
2. **组件级**：基于规则的箭头/形状匹配。  
3. **图像级**：Gemini / GPT 等整体构图判断。

基准还包括 Molmo2-Diagram、SVG-Diagrams，报告跨集平均。

主结论摘要：

- Curriculum SFT 提升组合稳定性。  
- RL 进一步提升几何/结构保真。  
- 全四维量规整体最优；「Gemini+Pixel」仅在 SSIM 上略优。

---

## 7. 对机械图纸的特殊价值

VFig 比通用图标模型更接近「技术图」场景：

| VFig 要素 | 机械图迁移 |
|-----------|------------|
| Connectivity 奖励 | 尺寸界线、引出线端点对齐 |
| Layout 奖励 | 视图对齐、正交投影关系 |
| Presence | 遗漏轮廓/标注的惩罚 |
| Curriculum | 先线段圆箭头，再整张装配图 |
| 数据过滤 | 排除照片、扫描脏污过重样本或单独清洗 |

注意：VFig 面向的是 **示意图/论文图**，不是公差制图标准；尺寸数字 OCR、GD&T 符号需额外模块。

---

## 8. 与 StarVector / RLRF / RefineSVG 对比

| 工作 | 侧重点 |
|------|--------|
| StarVector | 大规模通用 SVG 代码先验、语义图元 |
| RLRF | 训练期渲染奖励改策略（偏像素/语义/长度） |
| RefineSVG | 推理期 Diff-Map 显式纠错 |
| **VFig** | 复杂图数据 + curriculum + **结构量规 RL** |

做机械图端到端时，VFig 的 **「结构裁判 > 纯像素」** 结论应优先采纳。

---

## 9. 局限

- 依赖强 VLM Judge，成本与偏差需监控。  
- 66K 相对 SVG-Stack 的 2M 仍小，泛化依赖合成与混训。  
- 未覆盖工程图纸专用图层/线型标准。  
- 拓扑离散编辑（增删图元类型）仍难。

---

## 10. 推荐阅读顺序

1. Abstract + Fig.1  
2. §2 VFig-Data 与过滤  
3. §3.1 Curriculum + §3.2 四维奖励  
4. §4 四个研究问题与消融表  

---

## 11. 引用信息

```
He, Liu, Memon, Li, Ma, et al. VFig: Vectorizing Complex Figures in SVG with Vision-Language Models.
arXiv:2603.24575, 2026.
```
