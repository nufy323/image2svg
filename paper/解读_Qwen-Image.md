# 论文解读：Qwen-Image Technical Report

> 原文：`paper/Qwen_Image.pdf`  
> 作者：Qwen Team（核心贡献者含 Chenfei Wu, Jiahao Li, Junyang Lin 等）  
> 日期：August 4, 2025  
> 资源：https://qwen.ai · Hugging Face / ModelScope / GitHub（Qwen/Qwen-Image）

---

## 1. 论文定位与要解决的问题

**结论：Qwen-Image 是 Qwen 系列中的图像生成基础模型，主攻两大难点——复杂文本渲染与精确图像编辑。**

> 原文证据：  
> “We present Qwen-Image, an image generation foundation model in the Qwen series that achieves significant advances in complex text rendering and precise image editing.”

**结论：即便是 GPT Image 1、Seedream 3.0 等商业模型，在多行文本、非字母语言（如中文）、局部插字、图文融合等场景仍困难。**

> 原文证据：  
> “Our evaluation reveals that even state-of-the-art commercial models such as GPT Image 1 (OpenAI, 2025) and Seedream 3.0 (Gao et al., 2025) struggle when faced with tasks requiring multi-line text rendering, non-alphabetic languages rendering (e.g., Chinese), localized text insertions, or seamless integration of text and visual elements.”

**结论：图像编辑存在双重一致性挑战——视觉一致性（只改目标区域）与语义一致性（结构变化时保持身份/场景语义）。**

> 原文证据：  
> “Second, for image editing, achieving precise alignment between the edited output and the original image poses dual challenges: (i) visual consistency, where only targeted regions should be modified while preserving all other visual details ... and (ii) semantic coherence, where global semantics must be preserved during structural changes...”

---

## 2. 核心技术方案（作者自述）

**结论一：复杂文本渲染能力强，覆盖多行布局、段落级语义、细粒度细节，并支持英文等字母语言与中文等表意文字。**

> 原文证据：  
> “• Superior Text Rendering: Qwen-Image excels at complex text rendering, including multi-line layouts, paragraph-level semantics, and fine-grained details. It supports both alphabetic languages (e.g., English) and logographic languages (e.g., Chinese) with high fidelity.”

**结论二：通过增强多任务训练范式，编辑时同时保持语义与视觉真实感。**

> 原文证据：  
> “• Consistent Image Editing: Through our enhanced multi-task training paradigm, Qwen-Image achieves exceptional performance in preserving both semantic meaning and visual realism during editing operations.”

**结论三：多基准上 consistently 优于现有模型，成为图像生成强基础模型。**

> 原文证据：  
> “• Strong Cross-Benchmark Performance: Evaluated on multiple benchmarks, Qwen-Image consistently outperforms existing models across diverse generation and editing tasks, establishing a strong foundation model for image generation.”

---

## 3. 模型架构

### 3.1 总体结构

**结论：架构由三部分组成——Qwen2.5-VL 作条件编码器、VAE 作图像 tokenizer、MMDiT 作扩散骨干。**

> 原文证据：  
> “As shown in Figure 6, the Qwen-Image architecture is built upon three core components... First, a Multimodal Large Language Model (MLLM) serves as the condition encoder... Second, a Variational AutoEncoder (VAE) acts as the image tokenizer... Third, a Multimodal Diffusion Transformer (MMDiT) functions as the backbone diffusion model...”

**结论：采用标准双流 MMDiT；条件来自冻结的 Qwen2.5-VL 与 VAE 编码器；并提出 MSRoPE 联合编码图文位置。**

> 原文证据：  
> “It adopts a standard double-stream MMDiT architecture. The input representations are provided by a frozen Qwen2.5-VL and a VAE encoder... Additionally, we design a new positional encoding scheme, MSRoPE (Multimodal Scalable RoPE), to jointly encode positional information for both image and text modalities.”

### 3.2 为何用 Qwen2.5-VL

**结论：选择 Qwen2.5-VL 的三点理由：语言与视觉空间已对齐；语言建模能力未显著退化；原生支持多模态输入，便于扩展到编辑等任务。**

> 原文证据：  
> “(1) The language and visual spaces of Qwen2.5-VL have already been aligned, which makes it more suitable for text-to-image tasks compared to language-based models like Qwen3... (2) Qwen2.5-VL retains strong language modeling capabilities, without significant degradation compared to language models; (3) Qwen2.5-VL supports multimodal inputs, thereby enabling Qwen-Image to unlock a broader range of functionalities, e.g., image editing...”

### 3.3 VAE 设计

**结论：采用单编码器、双解码器结构（共享编码器、图像/视频分设解码器），冻结编码器、只微调图像解码器，以便未来视频扩展。**

> 原文证据：  
> “To this end, we leverage a single-encoder, dual-decoder architecture. This design utilizes a shared encoder compatible with both images and videos, alongside separate, specialized decoders for each modality... Specifically, we adopt the architecture of Wan-2.1-VAE, freeze its encoder, and exclusively fine-tune the image decoder.”

**结论：为提升小字与细节重建，在富文本图像语料上训练解码器；实践中只用重建损失与感知损失，并动态调比。**

> 原文证据：  
> “To enhance reconstruction fidelity, particularly for small texts and fine-grained details, we train the decoder on an in-house corpus of text-rich images... Based on these observations, we use only reconstruction and perceptual losses, dynamically adjusting their ratio during fine-tuning.”

### 3.4 MSRoPE（Multimodal Scalable RoPE）

**结论：MSRoPE 把文本当作二维张量且两维位置 ID 相同，等效于把文本沿图像对角线放置，从而兼顾分辨率缩放与文本侧 1D-RoPE 等价性。**

> 原文证据：  
> “In this approach, text inputs are treated as 2D tensors with identical position IDs applied across both dimensions. As depicted in Figure 8 (C), the text is conceptualized as being concatenated along the diagonal of the image. This design allows MSRoPE to leverage resolution scaling advantages on the image side while maintaining functional equivalence to 1D-RoPE on the text side...”

**结论：规模配置（Table 1）中 MMDiT 约 20B 参数，VLM 侧约 7B。**

> 原文证据（Table 1）：  
> “# Parameters ... 7B ... 20B”

---

## 4. 数据工程

### 4.1 数据构成

**结论：系统收集并标注数十亿图文对，但强调质量与分布平衡；四大域为 Nature(~55%)、Design(~27%)、People(~13%)、Synthetic(~5%)。**

> 原文证据：  
> “We systematically collected and annotated billions of image-text pairs...”  
> “Nature category constitutes the largest proportion, accounting for approximately 55% of the dataset.”  
> “The second largest category is the Design category, comprising around 27% of the dataset.”  
> “Next, the People category makes up about 13% of the dataset...”  
> “Finally, the Synthetic Data category accounts for approximately 5% of the dataset.”

**结论：Synthetic 指可控文本渲染合成数据，不包含其他 AI 模型生成图，因后者有伪影、扭曲、偏差与幻觉风险。**

> 原文证据：  
> “It is important to clarify that the synthetic data discussed here does not include images generated by other AI models, but rather data synthesized through controlled text rendering techniques... We adopt a conservative stance toward such data, as training on low-fidelity or misleading images may weaken the model’s generalization capabilities...”

### 4.2 七阶段过滤流水线

**结论：采用七阶段递进过滤（分辨率/清晰度/对齐/文本渲染增强/高分辨率精炼/类别再平衡/多尺度训练等），合成文本数据从 Stage 4 引入。**

> 原文证据：  
> “we propose a multi-stage filtering pipeline comprising seven sequential stages, as depicted in Figure 10... Notably, synthetic data are introduced from Stage 4, when the foundational model has reached a certain level of stability.”

### 4.3 文本渲染的课程学习

**结论：为解决复杂文本渲染，构建大规模收集—过滤—标注—合成—平衡流水线，并用从非文本到文本、从简单到复杂、逐步到段落级的 progressive / curriculum 策略。**

> 原文证据：  
> “To address the challenges of complex text rendering, we design a comprehensive data pipeline that includes large-scale data collection, filtering, annotation, synthesis, and balancing. Moreover, we adopt a progressive training strategy that starts with non-text-to-text rendering, evolves from simple to complex textual inputs, and gradually scales up to paragraph-level descriptions. This curriculum learning approach substantially enhances the model’s native text rendering capabilities.”

---

## 5. 编辑与多任务训练

**结论：改进多任务范式，不仅含 T2I 与 TI2I，还引入 I2I 重建，以对齐 Qwen2.5-VL 与 MMDiT 的潜空间。**

> 原文证据：  
> “To enhance image editing consistency, we introduce an improved multi-task training paradigm that incorporates not only traditional text-to-image (T2I) and text-image-to-image (TI2I) tasks but also image-to-image (I2I) reconstruction, effectively aligning the latent representations between Qwen2.5-VL and MMDiT.”

**结论：原图分别送入 Qwen2.5-VL（语义）与 VAE（重建细节），双编码使编辑在语义一致与视觉保真之间取得平衡。**

> 原文证据：  
> “Furthermore, we separately feed the original image into Qwen2.5-VL and the VAE encoder to obtain semantic and reconstructive representations, respectively. This dual-encoding mechanism enables the editing module to strike a balance between preserving semantic consistency and maintaining visual fidelity.”

**结论：经验上，MLLM 语义嵌入提升指令遵循，VAE 像素级嵌入增强视觉保真与结构一致。**

> 原文证据：  
> “Empirically, we find that providing the visual semantic embeddings from the MLLM enables better instruction following, while introducing pixel-level VAE embeddings further enhances the model’s ability to preserve visual fidelity and maintain structural consistency with the user-provided image.”

**结论：TI2I 时扩展 MSRoPE，增加 frame 维以区分编辑前后图像。**

> 原文证据：  
> “To enable the model to distinguish between multiple images, we extend MSRoPE by introducing an additional frame dimension, in addition to the height and width used to locate image patches within a single image...”

**结论：多任务范围还包括新颖视角合成、深度估计等，作者将其广义视为图像编辑任务。**

> 原文证据：  
> “we extend our base model to explore multi-modal image generation tasks that incorporate both text and image inputs, including instruction-based image editing..., novel view synthesis..., and computer vision tasks such as depth estimation... We can broadly regard these as general image editing tasks.”

---

## 6. 后训练：DPO 与 GRPO

**结论：对齐阶段使用 Flow Matching 形式的 DPO，再按 Flow-GRPO 做细粒度 GRPO；采样改为 SDE 以引入探索随机性。**

> 原文证据：  
> “After training with DPO, we perform further fine-grained training using GRPO following the Flow-GRPO (Liu et al., 2025a) framework.”  
> “However, this sampling strategy exhibits no randomness, which is not suitable for exploration. Thus, we reformulate the sampling process as an SDE process for more randomness.”

---

## 7. 主要实验结果（附原文表述）

### 7.1 人工评测 AI Arena

**结论：作为唯一开源参赛模型，Qwen-Image 在 AI Arena 排第三；落后 Imagen 4 Ultra Preview 约 30 Elo，但对 GPT Image 1 [High]、FLUX.1 Kontext [Pro] 等有超过 30 Elo 优势。**

> 原文证据：  
> “As shown in Figure 16, Qwen-Image, as the only open-source image generation model, ranks third in the AI Arena. Although Qwen-Image trails the leading Imagen 4 Ultra Preview 0606 by ∼30 Elo points, it demonstrates a significant advantage of over 30 Elo points compared to models such as GPT Image 1 [High] and FLUX.1 Kontext [Pro].”

### 7.2 通用生成

**结论：在 DPG 上取得最高 overall，尤其擅长属性等细粒度提示遵循。**

> 原文证据：  
> “In general, Qwen-Image achieves the highest overall score, indicating its superior prompt-following capability. In particular, Qwen-Image excels at interpreting prompts involving attributes and other facets, outperforming all other models in the comparison.”

### 7.3 文本渲染

**结论：英文 CVTG-2K 上与 SOTA 可比；自建 ChineseWord 三档难度均最高；LongText-Bench 上中文长文本最高、英文长文本第二。**

> 原文证据：  
> “As shown in the table, Qwen-Image achieves performance comparable to that of state-of-the-art image generation models, underscoring its powerful English text rendering capability.”  
> “Across all three tiers, Qwen-Image attains the highest rendering accuracy, underscoring its superior ability to render Chinese text.”  
> “As shown in the table, Qwen-Image attains the highest accuracy on long Chinese text and the second-highest accuracy on long English text, illustrating Qwen-Image’s superior long text rendering capability.”

**结论：定性上，复杂中文段落渲染场景中，原文称 Qwen-Image 是唯一能准确渲染长文本的模型（相对对比组）。**

> 原文证据：  
> “Qwen-Image is the only model capable of accurately rendering long text.”（Figure 21 caption）

### 7.4 编辑与理解类任务

**结论：在 GEdit、ImgEdit、GSO 等编辑/视角合成基准上报告强结果；深度估计虽未超过专用判别模型，但已非常接近。**

> 原文证据（Abstract）：  
> “We present a comprehensive evaluation of Qwen-Image across multiple public benchmarks, including GenEval, DPG, and OneIG-Bench for general image generation, as well as GEdit, ImgEdit, and GSO for image editing. Qwen-Image achieves state-of-the-art performance...”  
> 结论部分：  
> “For instance, in depth estimation, although Qwen-Image does not surpass specialized discriminative models, it achieves performance remarkably close to them.”

---

## 8. 作者总结与更广含义

**结论：综合数据流水线 + 课程学习强化复杂文本渲染；多任务与双编码强化编辑一致性；公开基准上达 SOTA。**

> 原文证据：  
> “By constructing a comprehensive data pipeline and adopting a progressive curriculum learning strategy, Qwen-Image substantially improves its capability to render intricate text within generated images. Moreover, our improved multi-task training paradigm and dual-encoding mechanism significantly enhance the consistency and quality of image editing... Extensive experiments on public benchmarks consistently demonstrate the state-of-the-art performance of Qwen-Image...”

**结论：作者把 Qwen-Image 定位为填补 Qwen 系列“生成”支柱，与擅长理解的 Qwen2.5-VL 互补，走向理解—生成一体。**

> 原文证据：  
> “As the first work in the Qwen series dedicated to visual generation, Qwen-Image fills a critical gap in the second pillar—generation capability—complementing Qwen2.5-VL, which excels in visual understanding (the first pillar).”

---

## 9. 对本仓库相关方向的启示（严格区分：以下非原文结论）

1. **强文本渲染**依赖数据策展与课程学习，而非仅靠更大 MMDiT。  
2. **编辑一致性**的关键机制是“语义特征（VLM）+ 重建特征（VAE）”双条件。  
3. Layered 后续工作（见另一篇解读）正是在 Qwen-Image 上继续解决“栅格纠缠导致编辑不一致”的表示层问题。
