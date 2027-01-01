# Muse Glimmer 1.5 完整流程：下载 → 转换/量化 lmf → 运行（文本 + 多模态）

本文给出 Muse Glimmer 1.5 从零开始的完整流程：下载官方权重，转换为 lmf
（可选一步量化），用 `lhm-cli` / `lhm-server` 本地推理。文本栈与视觉塔
（图片 / 视频）均已实现；多模态用法见第 7 节。

```
ModelScope/HF 下载      lhm-safetensors2lmf        lhm-quantize
Muse Glimmer 1.5 权重 ─►  f16 lmf（内嵌 tokenizer） ─►  Q4_K_M lmf  ──►  lhm-cli / lhm-server
      └────────────── lhm-safetensors-quantize（一步直达量化 lmf，免中间 f16） ──────────────┘
```

构建步骤与产物列表见 `docs/walkthrough/qwen35_4b_walkthrough.md` 第 0 节，
此处不再重复。

---

## 1. 模型概况（arch `muse_glimmer`）

| 项目 | 值 |
|---|---|
| 架构名（arch） | `muse_glimmer`（注册别名 `muse-glimmer` / `muse_glimmer_text` / `muse-glimmer-1.5` / `muse_glimmer_1_5`） |
| HF 类 / model_type | `MuseGlimmerForConditionalGeneration`（`text_config.model_type = muse_glimmer_text`） |
| 实现文件 | `src/models/muse-glimmer/muse_glimmer15.{h,cpp}` |
| 注意力结构 | 混合层 `layer_types`（`[Local, Local, Local, Global]` 循环，缺省 `li % 4 == 3` 为 full）：sliding 层 RoPE + `sliding_window` 局部窗口；full 层 **NoPE**（恒等表）+ 全局因果注意力 |
| QK 归一化 | plain-w RMSNorm：`q_norm` 为常数 `qk_scale_factor`、`k_norm` 全 1（**转换器自动合成权重**，与 llama.cpp 转换一致；lmf 缺失时模型侧按 `qk_scale_factor` 现场生成） |
| attention 输出门 | `self_attn.gate_proj @ h` 过 sigmoid 后乘 attention 输出（gated attention） |
| MLP | SwiGLU（`silu(gate_proj h) * (up_proj h)` → `down_proj`） |
| Norm 约定 | 4 个层内 norm（input / post_attention / pre_feedforward / post_feedforward）按 `(1+w)` 语义使用；embedding 后为无权重 RMSNorm；final norm 为 plain w；post norm 使用 `post_norm_eps` |
| LM head | 独立 `lm_head.weight`（`tie_word_embeddings=false`）；`logits = lm_head h × output_multiplier → softcap(final_logit_softcapping)` |
| KV cache | 每层独立（无跨层共享），按位置覆写、无递推状态 → 投机解码快照/回退天然安全 |
| 输出协议 | ATEM（`<|start|>` / `<|message|>` / `<|eot|>` 等），`to=self` 为私有推理、默认隐藏；`-think` 开启时显示 |
| 后端 | **无设备执行器**：支持 `cpu` / `metal`；`-device cuda` 显式失败，`auto` 自动跳过 CUDA |
| 已支持部分 | 文本栈 + 视觉塔（图片 / 视频；无音频塔）+ DFlash2 drafter（`DFlash2DraftModel`，转换器 `-assistant` 并入后支持 `-spec_type dflash2` 投机解码） |

架构要点与权重名约定详见 `src/models/muse-glimmer/muse_glimmer15.h` 头注释。

---

## 2. 下载 Muse Glimmer 1.5

方式 A：ModelScope（国内推荐）：

```bash
pip install modelscope
modelscope download --model meta-models/Muse-Glimmer-1.5-30B --local-dir models/Muse-Glimmer-1.5-30B
```

方式 B：HuggingFace：

```bash
huggingface-cli download meta-models/Muse-Glimmer-1.5-30B
```

> `<官方发布仓库>` 以模型官方发布页为准。

下载完成后模型目录中应包含：

```
Muse-Glimmer-1.5/
├── config.json                         # 模型结构配置（必需，含 text_config / layer_types 等）
├── model-0000X-of-0000Y.safetensors    # 权重分片（支持多分片）
├── model.safetensors.index.json
├── tokenizer.json                      # 分词器（会被内嵌进 lmf）
└── tokenizer_config.json
```

下文以 `MODEL_DIR` 指代该目录，例如：

```bash
MODEL_DIR=models/Muse-Glimmer-1.5
```

> DFlash2 drafter（`DFlash2DraftModel`，独立发布目录，如
> `meta-models--Muse-Glimmer-1.5-30B-assistant`）随主模型一起转换：
> `-assistant <drafter_dir>`（见下节 3.1）；仅当把 drafter 目录当作主模型
> 单独转换时才会显式拒绝。

---

## 3. 转换为 lmf 格式（f16 中间产物）

```bash
./build/bin/lhm-safetensors2lmf $MODEL_DIR models/muse-glimmer-1.5-f16.lmf -dtype f16
```

说明：

- 转换器按 `architectures` 识别 `MuseGlimmer*` → 写 `arch = "muse_glimmer"`；
- BF16 权重会被自动展开为 f32 再压缩为 f16，无需手工处理；
- 转换器会为每层合成 `q_norm`（常数 `qk_scale_factor`）与 `k_norm`（全 1）；
- `text_config` 展平为 `model.*` 超参（含 `layer_types`）；
- 多分片 safetensors 自动合并，`tokenizer.json` / `tokenizer_config.json` 自动内嵌。

验证转换结果：

```bash
./build/bin/lhm-lmf-inspect models/muse-glimmer-1.5-f16.lmf
```

### 3.1 DFlash2 drafter：`-assistant` 并入主 lmf（投机解码）

Muse Glimmer 1.5 的 DFlash2 drafter（`DFlash2DraftModel`，qwen3 底座 +
动态分组因果卷积 + 双码本 selector）单独发布。把 drafter 目录
（`config.json` + safetensors，`architectures` 含 `DFlash2DraftModel`）
随主模型一起转换：

```bash
./build/bin/lhm-safetensors2lmf $MODEL_DIR models/muse-glimmer-1.5-f16.lmf \
    -dtype f16 -assistant $DRAFTER_DIR
```

- drafter 权重以 `assistant.*` 前缀写入同一 lmf，超参展平为
  `assistant.*` KV（hidden_size / num_hidden_layers / block_size /
  mask_token_id / selector_top_k / selector_rank / conv_kernel_size /
  conv_group_size / sliding_window / target_layers 等，块扩散超参来自
  drafter config.json 的 `dflash_config` 子对象）；
- 语义（对齐 z-lab/dflash）：特征 = 目标层 `target_layers[i]` 的输出
  （数量必须等于 drafter 层数，转换器显式校验）；目标层特征经 `fc`
  concat 融合 + `hidden_norm` 后作为每层草稿 attention 的上下文 K/V
  来源；drafter 无自有 embed/lm_head——块输入用目标模型 embed_tokens
  （×input_embedding_scale），logits 用目标模型 lm_head（×
  output_multiplier → softcap）；
- 不带 drafter 的 lmf 仍可正常加载与生成，但 `-spec_type dflash2`
  （显式）会在加载期报 `no DFlash2 draft backend`，不静默降级；
- `-spec_type auto` 在带 drafter 的 lmf 上自动优先选择 dflash2。

运行（drafter 就绪后）：

```bash
./build/bin/lhm-cli -m models/muse-glimmer-1.5-q4_k_m.lmf \
    -spec true -spec_type dflash2
```

**drafter 投影的设备执行**：`-device metal`（默认可用时）下 drafter 的
所有权重投影（fc / qkv / o / gate-up-down / 双码本 selector / lm_head）
经 L2 中性路由走 Metal 内核，中间缓冲用页对齐注册共享内存（`FBuf`）；
连续投影按层合并进一批 command buffer 提交，避免逐行 commit+wait。
`lm_head` 使用逐行 fp32 累加的 gemv（与 verify 目标 logits 数值一致），
不可用近似的 half-MMA 批量 gemm——后者会改变 draft 的 top-1，使所有
草稿在贪心 verify 处被拒（接受率 0% vs 精确路径的 20%+）。`-device cpu`
下走宿主 CPU 回退，数值一致。

### 3.2 一步到位：直接从 safetensors 量化（免中间 f16）

```bash
./build/bin/lhm-safetensors-quantize $MODEL_DIR models/muse-glimmer-1.5-q4_k_m.lmf \
    -q q4_k_m -min_elems 4096 \
    -keep vision_tower,vision_adapter,vision_projection
```

产物与「先 `lhm-safetensors2lmf` 再 `lhm-quantize`」语义等价，完成后直接跳到第 5 节运行；
`-max_mem_mb` / `-keep` / `-dtype` 等参数见
[docs/walkthrough/qwen35_4b_walkthrough.md §2.1](qwen35_4b_walkthrough.md)。

> **视觉塔不要量化（`-keep vision_tower,vision_adapter,vision_projection`）**：
> 视觉塔为 50 层深层残差栈，q4_k 量化噪声会逐层放大。实测视觉塔整体
> q4_k 化后视觉 embedding 与 HF bf16 参考的余弦相似度仅 ~0.968
> （相对误差 ~0.25）；保持 bf16 后余弦 0.999999、相对误差 ~2e-5。
> 该 `-keep` 产物约 19.85 GiB（纯 q4_k_m 约 17.3 GiB）。

带 DFlash2 drafter 时，一步直达并给 drafter 单独用 `q8_0`（推荐，兼顾体积与接受率）：

```bash
./build/bin/lhm-safetensors-quantize $MODEL_DIR models/muse-glimmer-1.5-q4_k_m-q8draft.lmf \
    -q q4_k_m -assistant_q q8_0 -min_elems 4096 \
    -assistant $DRAFTER_DIR \
    -keep vision_tower,vision_adapter,vision_projection
```

> 为什么 drafter 单独用 `q8_0`：DFlash2 drafter 的草稿分布对权重量化噪声很敏感。
> 实测 drafter 全部压到 Q4_K 时首位置接受率仅约 35%（接近白跑）；主模型
> `q4_k_m` + drafter `q8_0` 时首位置接受率约 74%，端到端 decode 才能稳定
> 超过非投机基线。`-assistant_q` 省略时默认与 `-q` 相同。

---

## 4. 量化为 Q4_K_M（经 f16 中间产物）

```bash
./build/bin/lhm-quantize models/muse-glimmer-1.5-f16.lmf \
                          models/muse-glimmer-1.5-q4_k_m.lmf \
                          -q q4_k_m

# 若 f16 中间文件带 -assistant 并入的 drafter，建议给 drafter 单独指定 q8_0：
#（不指定 -assistant_q 时，drafter 会被一并量化成 -q 的策略，接受率会明显下降）
./build/bin/lhm-quantize models/muse-glimmer-1.5-f16.lmf \
                          models/muse-glimmer-1.5-q4_k_m-q8draft.lmf \
                          -q q4_k_m -assistant_q q8_0 \
                          -keep vision_tower,vision_adapter,vision_projection
```

`-q` 支持的量化与混合策略说明见 `docs/walkthrough/qwen35_4b_walkthrough.md` 第 3 节。
`-min_elems`（默认 4096）以下的小张量（4 个层内 norm / QK norm / gate 等）跳过
量化，保持原 dtype。

检查最终产物：

```bash
./build/bin/lhm-lmf-inspect models/muse-glimmer-1.5-q4_k_m.lmf
```

---

## 5. 运行

```bash
# cli 交互式聊天
./build/bin/lhm-cli -m models/muse-glimmer-1.5-q4_k_m.lmf

# 开启 think（显示 to=self 私有推理段）
./build/bin/lhm-cli -m models/muse-glimmer-1.5-q4_k_m.lmf -think

# server（OpenAI 兼容 HTTP）
./build/bin/lhm-server -m models/muse-glimmer-1.5-q4_k_m.lmf -port 8080
```

参数与 Qwen3.5 一致（`-device` / `-ctx` / `-temp` / `-top_k` / `-top_p` /
`-seed` / `-max_new_tokens` 等），接口示例见
`docs/walkthrough/qwen35_4b_walkthrough.md` 第 4-5 节。

> 后端：Muse Glimmer 1.5 只有 host 执行路径（`cpu` / `metal`），
> 不要指定 `-device cuda`（会显式报错）；`-device auto` 会自动跳过 CUDA。

### chat 模板（ATEM 协议简化版）

`build_chat_prompt` 自动套用官方 `chat_template.jinja` 的简化版（无 tools /
response_format）：`<|begin_of_text|>` + system 段（模型身份 / Knowledge cutoff /
当前日期 / `Reasoning strength: 512` / recipient 说明）+ user 段 +
`<|start|>assistant` 生成提示。生成输出经 `AtemFilter` 剥离协议标记，
按 recipient 过滤：`to=self` 为私有推理（`-think` 时显示），
`to=user` / `commentary` 为可见回复。

### 采样参数

- 起步用默认值（`temp 0.7` / `top_k 20` / `top_p 0.8`，与 lhm 全局默认一致）；
- greedy（`-temp 0`）用于确定性输出与投机解码；
- **该模型尚未在 `docs/models.md` 登记经过实测验证的推荐采样参数**，实测若出现
  格式标签复读或退化，按 `docs/models.md` 的通用建议收窄分布（降 temp / top_p）。

---

## 6. 合成权重验证（无需下载真实权重）

`tests/tiny_e2e/tiny_muse_glimmer.lmf`（由 `tests/make_tiny_muse_glimmer.py`
生成，结构忠实、随机权重）覆盖文本栈全部数值分支：sliding / full 混合
`layer_types`、full 层 NoPE、QK plain-w norm（`qk_scale_factor` 常数）、
gated attention、`(1+w)` 层内 norm + `post_norm_eps`、embedding 无权重
RMSNorm、独立 lm_head、`output_multiplier` + `final_logit_softcapping`、
SwiGLU。

```sh
ctest --test-dir build -R muse_glimmer
```

另外 `ci/check_graph.py` 冻结了该 fixture 的计算图 golden
（`ci/golden/graph_muse_glimmer_f32.txt`）。

多模态另有 `tests/tiny_e2e/tiny_muse_glimmer_mm.lmf`（`make_tiny_muse_glimmer.py`
生成，带微型视觉塔），单测 `MuseGlimmerMm.*` 覆盖能力声明、prompt 展开、
视觉编码输出形状、embedding 注入 prefill 与缺省关闭行为。

---

## 7. 多模态（图片 / 视频）

视觉塔实现位于 `src/models/muse-glimmer/muse_glimmer_mm.{h,cpp}`，结构与
HF `MuseGlimmerVisionModel` 对齐：

- `patch_embedder`：Linear(`patch_temporal*3*patch² -> 1536`) + 学习式
  `position_embedding_table`（bilinear align_corners=False、padding zeros）；
- `ln_pre` → 50 层窗口/全注意力混合 encoder（窗口按 `pos_emb_height` 个
  patch 像素滑动；axial 2D RoPE；LayerNorm eps 1e-5；gelu erf）→ `ln_post`；
- `pixel_shuffle`（merge 2×2，通道外层布局）→ `vision_adapter`（fc1/fc2
  + gelu）→ `vision_projection` → 无权重 RMSNorm；
- 预处理：Lanczos 抗锯齿缩放 + `smart_resize`（factor = patch×merge，
  图像 `max_image_tokens=4096`、视频每帧 `max_video_frame_tokens=256`、
  fps=2 `num_frames` 上限；本地视频帧数默认再夹到 32 帧，lmf KV
  `vision.video_max_frames` 可覆盖）。

Prompt 协议：图片 = `<|image_start|>` + `<|patch|>×N` + `<|image_end|>`；
视频 = `<|vid_start|>` + 每组 `Time: {ts:.1f}s` + `<|video|>×tokens_per_group`
+ `<|vid_frame_separator|>`（末组 `<|vid_end|>`）。音频无塔，显式不支持。

运行（CLI / server 均需 `-multimodal`）：

```bash
printf '/image images/2026-12-30_20.39.01.png\ndescribe this image in one sentence.\n' | \
  ./build/bin/lhm-cli -m models/muse-glimmer-1.5-q4_k_m.lmf \
      -multimodal=true -device metal -think -max_new_tokens 80
```

视觉塔在 CPU 上计算：实测图片 952×672 → 816 token 约 97 秒；视频
`videos/270941_medium.mp4`（分片 MP4，解码抽帧后 12 帧 / 6 个 temporal
组 / 1512 token）约 136 秒，decode ~16 tok/s。视频按采样帧数线性增长
（本地默认 32 帧上限即出于此保护）。
