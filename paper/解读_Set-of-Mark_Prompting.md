# 论文解读：Set-of-Mark Prompting Unleashes Extraordinary Visual Grounding in GPT-4V

> 原文：`paper/2310.pdf`  
> 作者：Jianwei Yang, Hao Zhang, Feng Li, Xueyan Zou, Chunyuan Li, Jianfeng Gao  
> 来源：arXiv:2310.11441v2 [cs.CV], 6 Nov 2023  
> 代码：https://github.com/microsoft/SoM  
> Playground：https://som-gpt4v.github.io/

---

## 1. 论文在解决什么问题

**结论：GPT-4V 虽具备强多模态感知与推理能力，但细粒度视觉定位（visual grounding）偏弱，尚待被激发。**

> 原文证据：  
> “Despite the unprecedented, strong, vision-language understanding capabilities, GPT-4V’s fine-grained visual grounding ability is relatively weak, or yet to be unleashed. For example, GPT-4V can hardly produce a sequence of accurate coordinates for a dog in the image, or a few traffic lights.”

**结论：直接让模型输出坐标会破坏语言流畅性，也浪费了视觉模型本身的空间理解能力；因此应改进入图像的视觉提示，而非只改文本提示。**

> 原文证据：  
> “However, prompting GPT-4V to produce a sequence of tokens that contains textual description and numeric coordinates not only hurts the natural fluency in LLMs but also dismisses the spatial understanding ability in vision models used by LMMs, as pointed out by [7]. Therefore, in this study we focus on improving visual inputs by proposing a new visual prompting method to unleash the visual grounding capability of LMMs.”

---

## 2. 核心方法：Set-of-Mark（SoM）提示

### 2.1 方法定义

**结论：SoM 的做法是：先把图像划分为语义区域，再在各区域上叠加可被模型“读出/说出”的标记（数字、字母、mask、框等），用标记后的图像作为输入。**

> 原文证据：  
> “As illustrated in Fig. 1 (right), we employ off-the-shelf interactive segmentation models, such as SEEM/SAM, to partition an image into regions at different levels of granularity, and overlay these regions with a set of marks e.g., alphanumerics, masks, boxes. Using the marked image as input, GPT-4V can answer the questions that require visual grounding.”

**结论：SoM 不改动 LMM 文本侧接口，只把输入图像 \(I\) 变成标记图像 \(I_m\)。**

> 原文证据：  
> “This operation augments the input image \(I\) to a marked image \(I_m\) while keeping the other inputs to LMMs unchanged... Mathematically, Eq. (1) becomes \(T^o = F(\mathrm{SoM}(I), T^i)\).”

### 2.2 视觉提示需满足的两个性质

**结论：好的视觉提示必须能把图像切成与文本输出可对齐的语义区域，且辅助信息必须可被 LMM 解释并“说出来”。**

> 原文证据：  
> “This necessitates two essential properties for the prompting strategy:  
> • The method should be able to partition an image into a set of semantically meaningful regions to align with the textual outputs, an ability known as grounding.  
> • The auxiliary information cast to the input image should be both interpretable and speakable by the LMM, so that it can be described in its textual outputs.”

### 2.3 图像划分工具箱

**结论：作者组合 MaskDINO、SEEM、SAM、Semantic-SAM，以兼顾精度、开放词汇与多粒度划分，并支持自动/交互两种模式。**

> 原文证据：  
> “• Strong performance: ... we choose one of the state-of-the-art image segmentation models MaskDINO [24].  
> • Open vocabulary: ... we opt for the advanced models like SEEM [65].  
> • Rich granularity: ... we also employ SAM [19] and Semantic-SAM [21].”

### 2.4 标记类型与位置分配

**结论：主标记优先用字母数字（紧凑且可被 OCR 识别）；框与 mask 边界作为辅助标记；标记类型应依图像内容动态选择，避免与原图冲突。**

> 原文证据：  
> “In this work, we consider alphanumeric in that it is not only compact enough to not occupy much image space but recognizable by GPT-4V (using its OCR capability). Besides, we also consider boxes and mask boundaries as auxiliary marks. In addition, we note that the mark types should be image-dependent to avoid any conflicts with the original image contents. For example, given an arithmetic image full of numbers, the numeric marks should be avoided...”

**结论：直接把标记放在区域中心会造成重叠；作者提出按面积升序分配、排除已占用区域，并用距离变换找“到边界最小距离最大”的位置。**

> 原文证据：  
> “This strategy ensures that smaller regions are considered before large regions. To further avoid the potential overlaps, for \(k\)-th mask, we exclude the region that is covered by any \(k-1\) masks... The resulting mask is then fed to a distance transform algorithm, which helps to find the location inside the mask where the minimal distance to all boundary points is maximal.”

### 2.5 文本提示方式

**结论：SoM 支持两类文本提示——普通文本提示（不显式提标记）与交错提示（把标记 ID 写进问题）；即使不提标记，GPT-4V 也能自动把答案对齐到区域。**

> 原文证据：  
> “• Plain Text Prompt. We can use plain text prompts as usual without any explicit reference to the marks/regions in the image. As shown in Fig. 1, even without any special textual prompt, GPT-4V can automatically ground itself in the regions and corresponding marks.  
> • Interleaved Text Prompt. We can use interleaved ones by injecting the marks into the text directly.”

---

## 3. 为什么能做细粒度视觉任务

**结论：每个标记唯一对应一个 mask；模型输出中的标记可回溯到 mask，从而建立 \(\langle region, mark, text\rangle\) 三元组，使 GPT-4V 能输出“带定位”的结果。**

> 原文证据：  
> “Since each mark is exclusively associated with an image region represented by a mask, we can trace back the masks for any mentioned marks in the text outputs... Finally, we can bridge the triplets \(\langle r_k, m_k, text_k\rangle\) for all regions, i.e., \(r_k \leftrightarrow m_k \leftrightarrow text_k\).”

**结论：在简单提示工程下，SoM 可覆盖开放词汇分割、指代表达分割、短语定位、视频目标分割等任务。**

> 原文证据：  
> “With simple prompt engineering, it can be readily used in, but not limited to, a wide range of vision tasks such as  
> • Open-vocabulary Image Segmentation ...  
> • Referring Segmentation ...  
> • Phrase Grounding ...  
> • Video Object Segmentation ...”

---

## 4. 主要实验结论（均附原文数字证据）

### 4.1 零样本设定与对比对象

**结论：方法本身无需训练；因配额限制在各数据集子集上评估，结果均为零样本。**

> 原文证据：  
> “We do not need to train any models for our method... In this sense, all the reported results for our method are zero-shot.”

**结论：对比对象包括：直接预测坐标的 GPT-4V 基线、各任务 SOTA 专用模型，以及开源 LMM（如 LLaVA-1.5、MiniGPT-v2）。**

> 原文证据：  
> “• GPT-4V baseline predicting coordinates. ...  
> • State-of-the-art specialist models. ...  
> • Open-sourced LMMs. We quantitatively evaluate one of the state-of-the-art open-sourced LMMs, LLaVa-1.5 [27], and qualitatively compare with MiniGPT-v2 [5]...”

### 4.2 主结果（Table 2）

**结论：GPT-4V + SoM 在多项细粒度任务上达到或超过专用模型与开源 LMM；相对直接坐标输出提升极大。**

| 任务 / 指标 | GPT-4V + SoM | 关键对照 |
|---|---|---|
| COCO OV Seg Precision | 75.7 | MaskDINO 80.7 |
| ADE20K OV Seg Precision | 63.4 | OpenSeeD 23.4 |
| RefCOCOg REC ACC@0.5 | 86.4 | 裸 GPT-4V 25.7；PolyFormer 85.8* |
| RefCOCOg RES mIoU | 75.6 | PolyFormer 67.2；SEEM 65.7* |
| Flickr30K Phrase Grounding R@1 | 89.2 | GLIPv2 87.7*；GDINO 90.5 |
| DAVIS2017 VOS J&F | 78.8 | SegGPT 75.6 |

> 原文证据：  
> “GPT-4V [36] + SoM (Ours) ... 75.7 63.4 86.4 75.6 89.2 78.8”  
> “When prompting GPT-4V to directly output the coordinates, we attain significantly poor performance (25.7)... Once augmented with SoM, GPT-4V beats both specialists such as Grounding DINO and Polyformer and recent open-source LMM...”  
> “Accordingly, GPT-4V + SoM outperforms PolyFormer by a large margin.”  
> “As shown in the last column of Table 2, GPT-4V achieves the best tracking performance (78.8 J&F) compared with other generalist vision models.”

### 4.3 消融

**结论：短语定位任务上，Number+Mask+Box（89.2）明显优于 Number+Mask（84.4）。**

> 原文证据（Table 3）：  
> “Number & Mask 84.4  
> Number & Mask & Box 89.2  
> ... the scheme of adding extra boxes can improve the performance significantly.”

**结论：用 GT mask 替换预测 mask 后，RefCOCOg mIoU 从 75.6 提到 90.1（+14.5），说明划分质量仍是上限瓶颈之一。**

> 原文证据（Table 4）：  
> “MaskDINO 75.6  
> GT mask 90.1  
> ... which shows using ground-truth masks in our SoM improves the RefCOCOg performance by 14.5 mIoU.”

---

## 5. 定性发现与讨论

**结论：部分数据集“金标准”标注本身有误或歧义，SoM 版 GPT-4V 有时给出更合理答案，可用于发现脏标注。**

> 原文证据：  
> “When evaluating SoM, we find that a few human annotations in datasets are incorrect... In contrast, GPT-4V with SoM yields correct answers. This implies that the ‘golden’ labels in vision datasets may be subject to some noises while GPT-4V could be a good judge...”

**结论：中心放置标记不一定最优；GPT-4V 的视觉注意焦点未必在几何中心。**

> 原文证据：  
> “By default, our mark allocation algorithm finds the center for each region. However, we observe that putting marks at the central locations does not necessarily bring the best performance... These results indicate that the focus of GPT-4V to understand visual contents is not necessarily at the center.”

**结论：开源 LMM（LLaVA-1.5、MiniGPT-v2）几乎无法解释并利用这些标记；作者推测规模与数据策展是 GPT-4V 涌现 grounding 的关键。**

> 原文证据：  
> “Out of curiosity, we also ran some examples on other open-sourced LMMs such as LLaVa-1.5 and MiniGPT-v2. However, both models can hardly interpret the marks and ground themselves on those marks. We hypothesize a few reasons... First, scale matters... Second, the data curation strategy is probably another secret sauce for GPT-4V.”

**结论：SoM 把视觉提示与语言提示打通，是当时“不微调最强 LMM、又能激发其 grounding”的可行路径。**

> 原文证据：  
> “At the current stage, our proposed Set-of-Mark Prompting demonstrates a simple yet only feasible way to inherit all existing capabilities of the strongest LMM while unleashing its strongly aspired grounding capability.”

---

## 6. 贡献与结论（作者自述）

**结论一：提出简单有效的 SoM 视觉提示，经验上显著激发 GPT-4V 的视觉定位能力。**

> 原文证据：  
> “• We propose a simple yet effective visual prompting technique, called Set-of-Mark (SoM) prompting for GPT-4V, and show empirically that SoM effectively unleashes the extraordinary visual grounding ability of GPT-4V.”

**结论二：构建了一套用于考察 LMM grounding 的评测基准（分割后叠标记）。**

> 原文证据：  
> “• We have developed a new suite of evaluation benchmarks to examine the grounding ability of GPT-4V and other LMMs.”

**结论三：在广泛视觉任务上定量/定性验证有效；例如零样本 RefCOCOg 指代表达分割超过全量微调 SOTA。**

> 原文证据：  
> “For example, GPT-4V with SoM outperforms the state-of-the-art fully-finetuned referring segmentation model on RefCOCOg in a zero-shot setting.”  
> “We show that simply overlaying a number of symbolic marks on a set of regions of an input image can unleash the visual grounding ability of GPT-4V.”

---

## 7. 对本项目的启发（基于原文事实的推断边界）

以下为结合原文方法性质的应用启示，**不是论文直接结论**：

1. 若下游需要“指物—操作—验证”，可先用分割模型给区域打可说标记，再让多模态模型用标记 ID 回答/规划。  
2. 标记类型应随场景切换（算术图避数字、文档截图避字母），原文已明确指出冲突问题。  
3. SoM 能力高度依赖底层 LMM 是否“认识标记”；换开源小模型时需先验证其 OCR/标记理解能力。

---

## 8. 关键局限（原文已承认）

1. **配额限制**：无法在完整验证集上评测，只能用小子集。  
   > “Given the limited quota of GPT-4V, it is not possible for now to fully evaluate the validation set in each individual vision task...”
2. **划分误差会传到最终表现**；GT mask 消融已量化这一点。  
3. **为何只在 GPT-4V 上涌现仍属黑盒**，作者明确说明猜想“未建立在事实之上”。  
   > “In the end, we note that all the above suspicions are not grounded on the facts but on some empirical studies as we conducted above.”
