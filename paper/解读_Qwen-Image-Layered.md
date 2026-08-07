# 论文解读：Qwen-Image-Layered — Towards Inherent Editability via Layer Decomposition

> 原文：`paper/Yin_Qwen-Image-Layered_Towards_Inherent_Editability_via_Layer_Decomposition_CVPR_2026_paper.pdf`  
> 会议：CVPR 2026（Open Access 版本）  
> 作者：Shengming Yin, Zekai Zhang, Zecheng Tang 等；通讯作者 Chenfei Wu  
> 代码与模型：https://github.com/QwenLM/Qwen-Image-Layered

---

## 1. 问题动机

**结论：现有视觉生成模型在编辑时难以保持未编辑区域一致，常表现为语义漂移与几何错位。**

> 原文证据：  
> “However, in the context of image editing, achieving precise modifications while preserving the structure and semantics of unedited regions remains a significant challenge. This issue typically appears as semantic drift (e.g. unintended changes to a person’s identity) and geometric misalignment (e.g. shifts in object position or scale).”

**结论：全局重采样受生成随机性限制，无法保证未编辑区一致；mask 引导局部编辑在遮挡与软边界场景下，真实编辑区域本身模糊，因而仍无法从根本上解决一致性。**

> 原文证据：  
> “Global editing methods... are inherently limited by the stochastic nature of probabilistic generation and thus cannot ensure consistency in unedited regions. Meanwhile, mask-guided local editing methods... In complex scenes, especially those involving occlusion or soft boundaries, the actual editing region is often ambiguous, thus failing to fundamentally solve the consistency problem.”

**结论：作者认为核心瓶颈不在模型或数据工程，而在栅格图像表示本身——所有内容融合在单一画布上，语义与几何紧耦合，任何编辑都会在纠缠像素空间中传播。**

> 原文证据：  
> “Rather than tackling this issue purely through model design or data engineering, we argue that the core challenge lies in the representation of images themselves. Traditional raster images are flat and entangled: all visual content is fused into a single canvas, with semantics and geometry tightly coupled. Consequently, any edit inevitably propagates through this entangled pixel space, leading to the aforementioned inconsistencies.”

---

## 2. 核心主张：分层表示带来“固有可编辑性”

**结论：把图像表示为语义解耦的 RGBA 图层栈，编辑只作用于目标层，物理隔离其他内容，从而消除语义漂移与几何错位；并天然支持缩放、平移、重上色等基础操作。**

> 原文证据：  
> “Specifically, we propose representing an image as a stack of semantically decomposed RGBA layers... This layered structure enables inherent editability with built-in consistency: edits are applied exclusively to the target layer, physically isolating them from the rest of the content, and thereby eliminating semantic drift and geometric misalignment. Moreover, such a layer-wise representation naturally supports high-fidelity elementary operations—such as resizing, repositioning, and recoloring...”

**结论：Qwen-Image-Layered 是端到端扩散模型，把单张 RGB 分解为多层语义解耦 RGBA，使每层可独立操作且不改动其他内容。**

> 原文证据：  
> “Based on this insight, we introduce Qwen-Image-Layered, an end-to-end diffusion model that directly decomposes a single RGB image into multiple semantically disentangled RGBA layers. Once decomposed, each layer can be independently manipulated while leaving all other content exactly unchanged—enabling truly consistent image editing.”  
> Figure 1 caption：  
> “Qwen-Image-Layered is capable of decomposing an input image into multiple semantically disentangled RGBA layers, thereby enabling inherent editability, where each layer can be independently manipulated without affecting other content.”

---

## 3. 形式化定义

**结论：输入 \(I\in\mathbb{R}^{H\times W\times 3}\)，输出 \(N\) 层 \(L\in\mathbb{R}^{N\times H\times W\times 4}\)，每层含 RGB 与 alpha；通过顺序 alpha blending 可重建原图，且 \(I=C_N\)。**

> 原文证据：  
> “We propose an end-to-end layering approach that directly decomposes an input RGB image \(I \in \mathbb{R}^{H\times W\times 3}\) into \(N\) RGBA layers \(L \in \mathbb{R}^{N\times H\times W\times 4}\), where each layer \(L_i\) comprises a color component \(RGB_i\) and an alpha matte \(\alpha_i\)... The original image can be reconstructed by sequential alpha blending as follows:  
> \(C_0 = 0\)  
> \(C_i = \alpha_i \cdot RGB_i + (1-\alpha_i)\cdot C_{i-1}\)  
> ... and the final composite satisfies \(I = C_N\).”

---

## 4. 三大关键技术组件

### 4.1 RGBA-VAE

**结论：提出统一编码 RGB 与 RGBA 的四通道 VAE，缩小输入 RGB 与输出 RGBA 潜空间分布差距；相对此前分离 VAE 的做法更一致。**

> 原文证据：  
> “In contrast to previous decomposer [45] that employs separate VAEs, we propose an RGBA-VAE that encodes both RGB and RGBA images. This approach narrows the latent distribution gap between the input RGB image and the output RGBA layers.”  
> “To address these limitations, we propose RGBA VAE, a four-channel VAE designed to process both RGB and RGBA images.”

**结论：在 Qwen-Image VAE 上把编码器首卷积与解码器末卷积从 3 通道扩到 4 通道；RGB 训练时 alpha=1；初始化时复制预训练前三通道，新增通道设 \(W_E[:,3]=0\)、\(W_D[3]=0\)、\(b_D[3]=1\)。**

> 原文证据：  
> “Inspired by AlphaVAE [40], we extend the first convolution layer of the Qwen-Image VAE encoder \(E\) and the last convolution layer of the decoder \(D\) from three to four channels... For RGB images, the alpha channel is set to 1... We copy the parameters from the pretrained RGB VAE into the first three channels and set the newly initialized parameters as \(W^0_E[:,3,:,:,:]=0\), \(W^l_D[3,:,:,:,:]=0\), \(b^l_D[3]=1\).”

**结论：各 RGBA 层独立编码到共享潜空间；层维不做压缩（无跨层冗余）。**

> 原文证据：  
> “After training, both the input RGB image and the output RGBA layers are encoded into a shared latent space, where each RGBA layer is encoded independently. Notably, these layers exhibit no cross-layer redundancy; consequently, no compression is applied along the layer dimension.”

**结论：在 AIM-500 上 RGBA-VAE 的 PSNR/SSIM/rFID/LPIPS 全面优于 LayerDiffuse 与 AlphaVAE。**

> 原文证据（Table 3）：  
> “RGBA-VAE ... Qwen-Image ... 38.8252 0.9802 5.3132 0.0123”  
> “As shown in Tab. 3, RGBA VAE achieves the highest scores across all four metrics, demonstrating its outstanding reconstruction capability.”

### 4.2 VLD-MMDiT（Variable Layers Decomposition MMDiT）

**结论：相对前景/背景递归分解，VLD-MMDiT 一次支持可变层数分解，并兼容多任务训练。**

> 原文证据：  
> “Unlike prior methods that decompose images into foreground and background [18, 45], we propose a VLD-MMDiT (Variable Layers Decomposition MMDiT), which supports decomposition into a variable number of layers and is compatible with multi-task training.”

**结论：训练目标为 Flow Matching；文本条件由 MLLM（实践中可用 Qwen2.5-VL 自动 caption）提供；注意力中拼接文本、条件图、噪声层序列，直接建模层内/层间交互。**

> 原文证据：  
> “Following Qwen-Image, we adopt the Flow Matching training objective.”  
> “Following Qwen-Image, the text prompt is encoded into text condition \(h\) with MLLM. In practice, we can use Qwen2.5-VL [3] to automatically generate the caption for the input image.”  
> “During attention computation, we concatenate these three sequences, thereby directly modeling both intra-layer and inter-layer interactions.”

**结论：提出 Layer3D RoPE：在 height/width 外增加 layer 维；目标层索引从 0 起，条件图索引为 -1，以区分其他任务（如 text-to-multilayer）。**

> 原文证据：  
> “we propose a Layer3D RoPE within each VLD-MMDiT block to enable the decomposition of a variable number of layers... For the intermediate state \(x_t\), the layer index starts from 0, and increases accordingly. For conditional image input \(z_I\), we assign a layer index of -1, ensuring a clear distinction from any positive layer indices used in other tasks, e.g. text-to-multilayer image generation.”

### 4.3 多阶段训练

**结论：直接把预训练生成模型微调成分解器很难，因此设计由简到难的三阶段多任务训练。**

> 原文证据：  
> “Directly finetuning a pretrained image generation model to perform image decomposition poses significant challenges, as it not only requires adapting to a new VAE but also involves learning new tasks. To address this issue, we propose a multi-stage, multi-task training scheme that progressively evolves from simpler tasks to more complex ones.”

| 阶段 | 目标 | 产物名 |
|---|---|---|
| Stage 1 | Text-to-RGB → Text-to-RGBA | 适应 RGBA 潜空间 |
| Stage 2 | Text-to-RGBA → Text-to-Multi-RGBA | Qwen-Image-Layered-T2L |
| Stage 3 | 引入图像条件 → Image-to-Multi-RGBA | Qwen-Image-Layered-I2L |

> 原文证据：  
> “Stage 1: From Text-to-RGB to Text-to-RGBA...”  
> “Stage 2: From Text-to-RGBA to Text-to-Multi-RGBA... We refer to this model as Qwen-Image-Layered-T2L.”  
> “Stage 3: From Text-to-Multi-RGBA to Image-to-Multi-RGBA... We refer to this model as Qwen-Image-Layered-I2L.”

**结论：训练步数分别为 500K / 400K / 400K；最大层数设为 20；学习率 \(1\times10^{-5}\)。**

> 原文证据：  
> “The model was trained using the Adam optimizer [1] with a learning rate of \(1 \times 10^{-5}\)... with the maximum number of layers set to 20. The training process was conducted in three stages, comprising 500K, 400K, and 400K optimization steps, respectively.”

---

## 5. 数据：从真实 PSD 构建多层语料

**结论：高质量多层数据稀缺；既有工作多依赖合成数据或 Crello 等简单平面设计，缺乏复杂布局与半透明层，故作者从真实 PSD 抽取并标注。**

> 原文证据：  
> “Due to the scarcity of high-quality multilayer images, previous studies... have largely relied on either synthetic data [38] or simple graphic design datasets (e.g., Crello [44]), which typically lack complex layouts or semi-transparent layers. To bridge this gap, we developed a data pipeline to filter and annotate multilayer images derived from real world PSD (Photoshop Document) files.”

**结论：流水线包括：psd-tools 抽层 → 过滤异常（如模糊人脸）→ 删除对合成无贡献层 → 合并空间不重叠层以降复杂度 → 用 Qwen2.5-VL 为合成图写 caption。**

> 原文证据：  
> “We began by collecting a large corpus of PSD files and extracting all layers using psd-tools... To ensure data quality, we filtered out layers containing anomalous elements, such as blurred faces. To improve decomposition performance, we removed non-contributing layers that do not influence the final composite image. Furthermore... we merged spatially non-overlapping layers to reduce the total layer count... Finally, we employed Qwen2.5-VL [3] to generate text descriptions for the composite images...”

---

## 6. 与相关方法的对比观点（原文立场）

**结论：基于分割/抠图再 inpainting 的递归分解易误差累积，且难处理复杂布局与半透明多层，难以产出适合编辑的完整高保真 RGBA 层。**

> 原文证据：  
> “These methods generally require segmentation to provide initial mask. However, segmentation often struggles with complex spatial layouts and the presence of multiple semi-transparent layers, resulting in low-quality layers. Moreover, multilayer decomposition typically requires recursive inference, leading to error propagation. Consequently, existing methods fail to produce complete, high-fidelity RGBA layers suitable for editing.”

**结论：Qwen-Image-Layered 用端到端框架直接输出多层高质量 RGBA，从而提升分解质量并支持保一致性编辑。**

> 原文证据：  
> “In contrast to the aforementioned approaches, Qwen-Image-Layered employs an end-to-end framework to decompose input images directly into multiple high-quality RGBA layers, thereby enhancing decomposition quality and enabling consistency-preserving image editing.”

---

## 7. 实验结果（附原文数字）

### 7.1 Crello 上的 Image-to-Multi-RGBA

**结论：按 LayerD 协议、允许相邻层合并以处理分解歧义；在 Crello 上微调后，RGB L1 与 Alpha soft IoU 均为最优，尤其 alpha 保真显著更高。**

> 原文证据：  
> “As shown in Tab. 1, our method achieves the highest decomposition accuracy, notably achieving a significantly higher Alpha soft IoU score, underscoring its superior ability in generating high-fidelity alpha channels.”

关键数字（允许 merge=0 时）：

| 方法 | RGB L1↓ | Alpha soft IoU↑ |
|---|---|---|
| VLM Base + Hi-SAM | 0.1197 | 0.5596 |
| LayerD | 0.0709 | 0.7520 |
| **Qwen-Image-Layered-I2L** | **0.0594** | **0.8705** |

> 原文证据：直接摘自 Table 1 数值行。

### 7.2 消融（Table 2）

**结论：Layer3D RoPE、RGBA-VAE、Multi-stage Training 三者均必要；去掉全部时 RGB L1 升至 0.2809、Alpha soft IoU 降至 0.3725；逐步加入后指标单调改善至完整模型。**

> 原文证据：  
> “As shown in the third and fourth rows, multi-stage training effectively improves decomposition quality. Comparing the second and third rows, the superior performance in the third row indicates that RGBA VAE effectively eliminates the distribution gap... Furthermore, the comparison between the first and second rows illustrates the necessity of Layer3D Rope: without it, the model can not distinguish between different layers, thus failing to decompose images into multiple meaningful layers.”

### 7.3 定性：分解与编辑

**结论：相对 LayerD，端到端分解避免了 inpainting 伪影与不准分割，层更语义合理、更适合编辑。**

> 原文证据：  
> “Notably, LayerD produces low-quality decomposition layers due to inaccurate segmentation (layers 2 and 3) and inpainting artifacts (layer 1), rendering its results unsuitable for editing. In contrast, our model performs image decomposition in an end-to-end manner without relying on external modules, yielding more coherent and semantically plausible decompositions...”

**结论：相对 Qwen-Image-Edit-2509，分层表示天然支持缩放/平移等布局操作；后者难以遵循布局指令且会出现像素级漂移，而分层编辑可保证其他层完全不动。**

> 原文证据：  
> “As illustrated, Qwen-Image-Edit-2509 struggles to follow instructions involving layout modifications, resizing, or repositioning. In contrast, Qwen-Image-Layered inherently supports these elementary operations with high fidelity. Moreover, Qwen-Image-Edit-2509 introduces noticeable pixel-level shifts... By contrast, layered representation enables precise editing of individual layers while leaving others exactly untouched, thereby achieving consistency-preserving editing.”

### 7.4 多层合成

**结论：可直接 Text-to-Multi-RGBA（T2L），或先 T2I 再 I2L；后者进一步利用生成模型知识，提升语义对齐与视觉美感。**

> 原文证据：  
> “In contrast, Qwen-Image-Layered-T2L produces semantically coherent multilayer compositions. Moreover, the pipeline combining Qwen-Image-T2I and Qwen-Image-Layered-I2L further leverages the knowledge embedded in the text-to-image generator, enhancing both semantic alignment and visual aesthetics.”

---

## 8. 作者总结贡献

**结论：提出端到端分层分解模型，实现固有可编辑性；设计 RGBA-VAE、VLD-MMDiT、多阶段训练；构建 PSD 多层数据流水线；实验证明分解质量显著优于现有方法，并建立保一致性编辑新范式。**

> 原文证据：  
> “• We propose Qwen-Image-Layered, an end-to-end diffusion model that decomposes an image into multiple high-quality, semantically disentangled RGBA layers, thereby enabling inherently consistent image editing.  
> • We design the image decomposer from three aspects: 1) an RGBA-VAE ... 2) a VLD-MMDiT ... 3) a Multi-stage Training strategy...  
> • We develop a data processing pipeline to extract and annotate multilayer images from Photoshop documents...  
> • Extensive experiments demonstrate that Qwen-Image-Layered not only outperforms existing methods in decomposition quality but also unlocks new possibilities for consistent, layer-based image editing and synthesis.”

> Conclusion：  
> “By representing images as a stack of layers, our approach enables inherent editability: each layer can be independently manipulated while leaving all other content exactly unchanged, thereby fundamentally ensuring consistency across edits. Extensive experiments demonstrate that our method significantly outperforms existing approaches in decomposition quality and establishes a new paradigm for consistency-preserving image editing.”

---

## 9. 与前两篇论文的关系（基于原文事实）

1. **建立在 Qwen-Image 之上**  
   > “Building upon Qwen-Image [42], we develop Qwen-Image-Layered from the following three aspects...”

2. **针对 Qwen-Image / Qwen-Image-Edit 仍未从表示层解决的一致性问题**  
   Related Work 明确指出 Qwen-Image-Edit 虽用语义特征+VAE 重建特征增强一致性，但“due to the inherent stochasticity of generative models, these approaches cannot ensure consistency in unedited regions.”

3. **与 SoM（2310）问题域不同**：SoM 解决的是 LMM “说得出区域 ID”的 grounding；本文解决的是生成/编辑系统中“未编辑像素为何总被改动”的表示纠缠问题。二者可互补——先分层，再对层做可指代编辑——但这是应用组合，非本文实验结论。
