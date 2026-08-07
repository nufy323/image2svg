# Qwen-Image-Edit 机制梳理

> 本文依据两篇官方/同源论文整理，并辅以产品说明中的能力划分：
>
> 1. **《Qwen-Image Technical Report》**（arXiv:[2508.02324](https://arxiv.org/abs/2508.02324)）—— Edit 能力的架构与训练出处；Qwen-Image-Edit 基于该 20B 基座扩展。
> 2. **《Qwen-Image-Layered: Towards Inherent Editability via Layer Decomposition》**（arXiv:[2512.15603](https://arxiv.org/abs/2512.15603)）—— 对 Qwen-Image-Edit 一致性能力的边界评述，以及「如何真正硬保证未改区域不变」的后续方案。
>
> 产品介绍：[Qwen-Image-Edit Blog](https://qwenlm.github.io/blog/qwen-image-edit/)

---

## 1. 问题定位：Edit 要解决什么

《Qwen-Image Technical Report》将图像编辑的对齐挑战拆成两项：

| 挑战 | 含义 | 报告中的例子 |
| --- | --- | --- |
| **视觉一致性（visual consistency）** | 只改目标区域，其余视觉细节尽量保留 | 改发色但不改五官细节 |
| **语义连贯（semantic coherence）** | 做结构性改动时，全局语义/身份仍保持 | 改姿势但人物身份与场景语义仍一致 |

产品侧进一步把能力分成两类（Blog）：

| 类型 | 要求 | 例子 |
| --- | --- | --- |
| **外观编辑（appearance editing）** | 增删改局部元素时，**其余区域尽量完全不变** | 加招牌、去发丝、改某个字母颜色 |
| **语义编辑（semantic editing）** | 允许整体像素变化，但**语义一致性**要保 | IP 衍生、物体旋转/新视角、风格迁移 |

**关键澄清：**  
报告与博客描述的是「一致性增强 / 外观编辑能力」，**不是**「未编辑区域像素绝对锁死」的硬保证。Layered 论文对此有明确限定（见第 7 节）。

---

## 2. 总架构：三件套

Qwen-Image（从而也是 Edit 的底座）由三个核心模块组成（Tech Report §2.1 / Figure 6）：

```
输入文本 / 输入图像
        │
        ├──────────────────────────────┐
        ▼                              ▼
┌───────────────────┐        ┌───────────────────┐
│ Qwen2.5-VL（冻结） │        │ VAE Encoder       │
│ 条件编码 / 语义    │        │ 图像 tokenizer    │
│ last-layer hidden │        │ → latent          │
└─────────┬─────────┘        └─────────┬─────────┘
          │                            │
          │     双条件进入 MMDiT         │
          └────────────┬───────────────┘
                       ▼
              ┌─────────────────┐
              │ MMDiT（~20B）   │
              │ + MSRoPE        │
              │ （编辑时 + frame）│
              └────────┬────────┘
                       ▼
              VAE Decoder → 输出图像
```

公开规格汇总（NVIDIA NIM / 报告配置表口径）：

| 组件 | 角色 | 规模（约） |
| --- | --- | --- |
| Qwen2.5-VL | 多模态条件编码器（冻结） | ~7B |
| VAE | 图像编解码（Enc 冻结自 Wan2.1-VAE；图像 Dec 微调） | Enc ~54M / Dec ~73M |
| MMDiT | 扩散骨干 | ~20B |
| 合计 | — | ~27B 量级 |

---

## 3. 机制一：双编码（Dual Encoding / Dual Conditioning）

### 3.1 官方表述（可直接引用）

**Tech Report 摘要：**

> … we separately feed the original image into **Qwen2.5-VL** and the **VAE encoder** to obtain **semantic** and **reconstructive** representations, respectively. This **dual-encoding mechanism** enables the editing module to strike a balance between preserving semantic consistency and maintaining visual fidelity.

**Tech Report 引言：**

> … the input image is encoded into two distinct yet complementary feature representations: **semantic features** are extracted via Qwen-VL, capturing high-level scene understanding and contextual meaning, while **reconstructive features** are obtained through the **VAE encoder**, preserving low-level visual details. Both sets of features are then jointly fed into the **MMDiT** architecture as conditioning signals. This **dual-conditioning design** enables the model to simultaneously maintain semantic coherence and visual consistency.

**Qwen-Image-Edit Blog：**

> Qwen-Image-Edit simultaneously feeds the input image into **Qwen2.5-VL (for visual semantic control)** and the **VAE Encoder (for visual appearance control)**.

**Layered §2.1（对 Edit 的转述）：**

> Qwen-Image-Edit leverages two distinct yet complementary feature representations—**semantic features from Qwen-VL** and **reconstructive features from VAE**—to enhance consistency.

### 3.2 两条通路分别干什么

| 通路 | 模块 | 提取什么 | 在编辑中的作用 |
| --- | --- | --- | --- |
| **语义通路** | Qwen2.5-VL | 高层场景/对象/指令理解 | 听懂「改什么」；语义编辑时保身份与场景语义 |
| **外观/重建通路** | VAE Encoder | 低层颜色、纹理、布局、细结构 | 逼近原图像素外观；外观编辑时尽量保住未改区域观感 |

Tech Report §4.3 的经验结论：

- MLLM 的视觉语义嵌入 → **更好的指令跟随**
- 像素级 VAE 嵌入 → **更好的视觉保真与结构一致性**

### 3.3 在 MMDiT 里如何接入（编辑 TI2I）

Tech Report §4.3 / Figure 14：

1. **文本流（text stream）**  
   - 用系统提示（Figure 15）组织：先描述输入图关键特征，再说明用户指令如何改图，并要求在合适处保持与原图一致。  
   - 用户图经 Qwen2.5-VL 的 ViT 打成 visual patches，与文本 token 拼接，进入 MMDiT 的文本侧条件。

2. **图像流（image stream）**  
   - 受 FLUX.1 Kontext 等工作启发：把**输入图的 VAE latent** 送入图像流。  
   - 将该 latent 与**加噪后的目标图 latent** 在**序列维拼接**，共同参与注意力。

直观理解：

```
语义条件：Qwen2.5-VL(原图 + 指令文本)
外观条件：VAE(原图 latent)  ⊕  噪声目标 latent
                ↓
              MMDiT 去噪
                ↓
              编辑后图像
```

### 3.4 不是「硬拷贝未改像素」

双编码提供的是**强重建条件 + 语义约束**，模型在扩散过程中**整图重采样生成**。  
因此：

- 观感上可做到「别处几乎不动」（外观编辑卖点）；
- 机制上仍是生成模型，**不能从架构推出像素级绝对不变**（见第 7 节 Layered 评述）。

---

## 4. 机制二：MSRoPE（及编辑时的 frame 维）

### 4.1 MSRoPE 是什么

**Multimodal Scalable RoPE**，定义于 Tech Report §2.4 / Figure 6、8。

目的：在 MMDiT 中同时给**图像 token**与**文本 token**做位置编码，并支持分辨率缩放。

### 4.2 与其它方案的对比（报告 Figure 8）

| 方案 | 做法 | 问题 / 特点 |
| --- | --- | --- |
| 朴素拼接 | 文本 1D 位置接在展平后的图像位置编码之后 | 图文位置关系弱，不利分辨率扩展 |
| Seedream 3.0 Scaling RoPE | 图像位置移到中心区域；文本当作形状 `[1, L]` 的 2D token，再用 2D RoPE | 利于分辨率缩放，但某些行上文本与图像位置编码**同构**，难区分「这一行是字还是图」 |
| **MSRoPE（本文）** | 文本也当作 2D，两维使用**相同** position id；概念上文本沿图像网格**对角线**排布 | 图像侧保留缩放优势；文本侧功能上等价 1D RoPE；无需再挑「文本该接在第几行」 |

报告原话要点：

> text is conceptualized as being concatenated along the **diagonal** of the image. This design allows MSRoPE to leverage resolution scaling advantages on the image side while maintaining functional equivalence to **1D-RoPE** on the text side.

### 4.3 编辑任务对 MSRoPE 的扩展：frame 维

Tech Report §4.3 / Figure 14（右）：

- 单图内定位仍用 **height / width**；
- 为区分「编辑前输入图」与「编辑后目标图」，再增加 **frame（帧）维**；
- 使模型在同一套 RoPE 下知道哪些 token 属于条件原图、哪些属于正在生成的结果。

这与 Layered 后来加的 **Layer3D RoPE（图层维）** 是不同扩展轴：

| 扩展 | 模型 | 多出来的一维表示什么 |
| --- | --- | --- |
| **frame** | Qwen-Image / Edit（TI2I） | 编辑前 vs 编辑后（多图身份） |
| **layer** | Qwen-Image-Layered | 第几张 RGBA 图层 |

### 4.4 MSRoPE 不负责「坐标锁死」

MSRoPE（+ frame）解决的是：

- 图文 token 在注意力中的**空间身份**；
- 多图（原图/结果）在序列中的**区分**；
- 分辨率缩放时的位置编码稳定性。

它**不**输出矢量坐标，也**不**等价于「未改区域绝对坐标不变」。

---

## 5. 机制三：多任务训练（T2I / TI2I / I2I）

Tech Report 强调：仅靠双编码还不够，需要用多任务把表征对齐、把「保原图」学成行为。

### 5.1 任务集合

| 任务 | 输入 | 输出 | 对编辑一致性的意义 |
| --- | --- | --- | --- |
| **T2I** | 文本 | 图像 | 基础生成能力 |
| **TI2I** | 文本 + 图像 | 图像 | 正式的指令编辑 |
| **I2I 重建** | 图像（可理解为「无改指令的极限」） | 重建图像 | 把 Qwen2.5-VL 与 MMDiT 的 latent **对齐**，强化「忠实于输入外观」 |

摘要原话：

> … improved multi-task training paradigm that incorporates not only traditional **T2I** and **TI2I** tasks but also **I2I reconstruction**, effectively aligning the latent representations between Qwen2.5-VL and MMDiT.

### 5.2 TI2I 系统提示（Figure 15，意译）

系统要求模型：

1. 描述输入图关键特征（颜色、形状、大小、纹理、物体、背景）；
2. 解释用户文本指令应如何改变图像；
3. 生成满足用户要求的新图，并在合适处**保持与原始输入一致**。

这把「何处可变 / 何处宜不变」写进了条件文本，与双编码、MSRoPE-frame 一起构成完整编辑条件。

### 5.3 其它可统一为「广义编辑」的任务

报告 §4.3 还将新视角合成、深度估计等 CV 任务纳入同一多模态生成框架，视为广义的 image editing；训练上共享「图像条件 + 文本指令 → 图像」的接口。

---

## 6. 推理时数据流（编辑）

综合报告 Figure 14 与 Blog，一次典型 Edit 推理可概括为：

1. **用户输入**：原图 \(I\) + 编辑指令 \(y\)（可选框选等提示）。
2. **语义编码**：\(h_{\text{sem}} = \mathrm{Qwen2.5\text{-}VL}(I, y)\)（含系统提示模板）。
3. **外观编码**：\(z_I = E_{\text{VAE}}(I)\)。
4. **扩散初始化**：对目标 latent 采噪声 \(x_T\)（或流匹配对应初值）。
5. **条件去噪**：MMDiT 在 MSRoPE（含 frame）下，以 \(h_{\text{sem}}\) 与 \(z_I\)（及噪声目标序列）为条件，逐步得到 \(\hat{z}\)。
6. **解码**：\(\hat{I} = D_{\text{VAE}}(\hat{z})\)。

采样侧报告使用流匹配 / 相关随机采样形式（Euler–Maruyama 等，见报告 §4.2 附近公式）；对「一致性」而言，关键仍是条件构造，而非采样公式本身。

---

## 7. 能力边界：Layered 论文的硬限定

### 7.1 对 Qwen-Image-Edit 的直接评述

Layered §2.1：

> Among these, **Qwen-Image-Edit** leverages … semantic features from Qwen-VL and reconstructive features from VAE … to **enhance consistency**. **However, due to the inherent stochasticity of generative models, these approaches cannot ensure consistency in unedited regions.**

引言对全局编辑类方法的一般结论：

> Global editing methods … resample the entire image in the latent space of generative models, [and] are inherently limited by the **stochastic nature of probabilistic generation** and thus **cannot ensure consistency in unedited regions**.

### 7.2 这意味着什么

| 说法 | 是否成立 |
| --- | --- |
| Edit 使用了双编码 +（基座的）MSRoPE / frame | **成立**，有 Tech Report / Blog 证据 |
| 双编码增强了未改区域的观感一致性 | **成立**，属设计目标与经验结论 |
| 未编辑区域像素 / 「绝对坐标」被机制保证不变 | **不成立**；Layered 明确否定硬保证 |
| 语义漂移、几何错位（位置/尺度微移）仍可能发生 | **成立**；正是 Layered 的动机 |

### 7.3 Layered 的替代思路（对照，非 Edit 本体）

若要求「未改内容物理上不可能被动」：

- 把图分解为多张语义解耦的 **RGBA 层**；
- 只改目标层，其它层原样 alpha 合成；
- 使用 **RGBA-VAE**、**VLD-MMDiT**、**Layer3D RoPE**、多阶段训练，以及从 PSD 抽取多层数据。

这是**另一条产品线/论文**，用来说明 Edit 路线的上限，而不是 Edit 内部又加了一层硬锁。

---

## 8. 机制清单与职责对照

| 机制 | 出处 | 主要职责 | 不负责什么 |
| --- | --- | --- | --- |
| **双编码 VL + VAE** | Tech Report 摘要/引言/§4.3；Edit Blog；Layered §2.1 | 语义指令跟随 + 外观保真条件 | 像素级硬不变 |
| **MSRoPE** | Tech Report §2.4 | 图文联合位置编码、分辨率缩放 | 输出坐标 / 锁未改区 |
| **MSRoPE + frame** | Tech Report §4.3 / Fig.14 | 区分编辑前/后图像 token | 矢量绝对坐标 |
| **多任务 T2I+TI2I+I2I** | Tech Report 摘要/§4.3 | 对齐表征、学会「保原图」行为 | 消除生成随机性 |
| **系统提示模板** | Tech Report Fig.15 | 显式要求「合适处保持一致」 | 强制像素拷贝 |
| **Layered 分层** | Layered 全文 | 表示层物理隔离编辑 | 不属于 Image-Edit 本体 |

---

## 9. 与「坐标精准 / 图转 SVG」的关系（应用提醒）

1. **Edit 保的是位图外观一致性**，不是 SVG/CAD 里的数值坐标。  
2. **MSRoPE + 双编码**可证明为 Edit 的核心条件机制，但**不能**外推为「转矢量后坐标绝对准」。  
3. 若目标是机械图 → CAD-Profile SVG：仍需结构化矢量输出 + 几何规整 + 交点/坐标指标；Edit 最多作为**预处理/清洗**旁路，不宜当作坐标保证器。  
4. 若需要「未改区硬不变」的位图编辑，应看 **Qwen-Image-Layered**（或 mask 外贴回原图像素的工程后处理），而不是把 Edit 的双编码误读成硬锁。

---

## 10. 参考文献与链接

1. Chenfei Wu et al. **Qwen-Image Technical Report**. arXiv:2508.02324, 2025.  
   - https://arxiv.org/abs/2508.02324  
   - https://arxiv.org/pdf/2508.02324  
   - https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-Image/Qwen_Image.pdf  

2. Shengming Yin et al. **Qwen-Image-Layered: Towards Inherent Editability via Layer Decomposition**. arXiv:2512.15603 / CVPR 2026.  
   - https://arxiv.org/abs/2512.15603  
   - https://arxiv.org/html/2512.15603v1  
   - https://openaccess.thecvf.com/content/CVPR2026/papers/Yin_Qwen-Image-Layered_Towards_Inherent_Editability_via_Layer_Decomposition_CVPR_2026_paper.pdf  

3. Qwen Team. **Qwen-Image-Edit** 产品说明.  
   - https://qwenlm.github.io/blog/qwen-image-edit/  

4. 代码与权重（Edit / Image）：  
   - https://github.com/QwenLM/Qwen-Image  
   - Layered：https://github.com/QwenLM/Qwen-Image-Layered  

---

## 11. 一句话结论

**Qwen-Image-Edit 的「尽量坐标/布局不变」观感，来自：双编码（Qwen2.5-VL 语义 + VAE 外观）× MSRoPE（编辑时加 frame）× 多任务（尤其 I2I/TI2I）共同把「忠实原图」学进扩散条件；《Qwen-Image Technical Report》可证明机制存在，《Qwen-Image-Layered》可证明它仍非未编辑区域的硬保证。**
