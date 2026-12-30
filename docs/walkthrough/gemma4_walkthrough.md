# Gemma4（gemma-4-E2B-it）完整流程：下载 → 转换 lmf（Q4_K_M 量化）→ 运行

本文给出从零开始的完整流程：下载 Gemma4-E2B-it 官方权重，转换为 lmf 格式并做
Q4_K_M 混合量化，最后用 `lhm-cli` / `lhm-server` 本地推理。

```
ModelScope/HF 下载      lhm-safetensors2lmf        lhm-quantize
Gemma4-E2B-it 权重 ───►  f16 lmf（内嵌 tokenizer） ───►  Q4_K_M lmf  ───►  lhm-cli / lhm-server
      └────────────── lhm-safetensors-quantize（一步直达量化 lmf，免中间 f16） ──────────────┘
```

构建步骤与产物列表见 `docs/walkthrough/qwen35_4b_walkthrough.md` 第 0 节，
此处不再重复。

---

## 1. 模型概况（arch `gemma4`）

| 项目 | 值 |
|---|---|
| 架构名（arch） | `gemma4` |
| 实现文件 | `src/models/gemma/gemma4.{h,cpp}` |
| 注意力结构 | 混合注意力层（`layer_types`）：sliding_attention（window 512 + `rope_local_theta`）+ full_attention（全局因果 + `rope_theta` + partial RoPE） |
| KV cache | 跨层共享（YOCO）：最后 `num_kv_shared_layers` 层只有 q_proj，读同类型最近非共享层的 KV cache |
| LM head | tied embedding（`embed_tokens^T x`）+ `final_logit_softcapping`（tanh 截断） |
| tokenizer | SentencePiece-▁ 风格（normalizer 把空格替换为 ▁，byte fallback 用 `<0xXX>` 词元），自动探测 |
| 已验证量化 | f16 / q8_0 / q4_0 / q4_k_m（全部实测正常，见下文排障记录） |

架构要点（详见 `gemma4.cpp` 头注释）：

- embedding 乘 `sqrt(hidden_size)`（normalizer）；
- plain RMSNorm（`out = x*rsqrt(mean(x²)+eps)*w`，不再用 Gemma1-3 的 (1+w) 约定）；
- attention scale = 1.0（Q/K per-head 带权 RMSNorm 隐式处理缩放，V 过无权 RMSNorm）；
- GeGLU（`gelu_pytorch_tanh`）MLP，pre/post feedforward norm 包住 MLP；
- PLE（per-layer embedding）：每层输入向量由 `per_layer_model_projection` 归一化后
  与 `embed_tokens_per_layer[token]` 相加、经 per-layer gate 调制后投回 hidden；
- 每层输出乘 `layer_scalar`。

---

## 2. 下载 Gemma4-E2B-it

方式 A：ModelScope（国内推荐）：

```bash
pip install modelscope
modelscope download --model google/gemma-4-E2B-it
```

方式 B：HuggingFace（需先接受 Gemma 使用许可）：

```bash
huggingface-cli download google/gemma-4-E2B-it
```

下载完成后模型目录中应包含：

```
gemma-4-E2B-it/
├── config.json                 # 模型结构配置（必需，含 layer_types 等）
├── model-0000X-of-0000Y.safetensors   # 权重分片（支持多分片）
├── model.safetensors.index.json
├── tokenizer.json              # 分词器（会被内嵌进 lmf）
└── tokenizer_config.json
```

下文以 `MODEL_DIR` 指代该目录。

---

## 3. 转换为 lmf 格式（f16 中间产物）

```bash
./build/bin/lhm-safetensors2lmf $MODEL_DIR models/gemma4-e2b-it-f16.lmf -dtype f16
```

说明：

- BF16 权重（Gemma4 官方即 BF16）会被自动展开为 f32 再压缩为 f16，无需手工处理；
- 转换器会自动内嵌 `tokenizer.json` 与 `tokenizer_config.json`
  （Gemma4 的 SentencePiece-▁ 风格由 Tokenizer 自动探测，无需额外参数）；
- 多分片 safetensors 自动合并。

验证转换结果：

```bash
./build/bin/lhm-lmf-inspect models/gemma4-e2b-it-f16.lmf
```

### 3.1 一步到位：直接从 safetensors 量化（免中间 f16）

```bash
./build/bin/lhm-safetensors-quantize $MODEL_DIR models/gemma4-e2b-it-q4_k_m.lmf \
    -q q4_k_m -min_elems 4096
```

产物与「先 `lhm-safetensors2lmf` 再 `lhm-quantize`」等价，可直接跳到第 5 节运行；
`-max_mem_mb` / `-keep` / `-dtype` 等参数见
[docs/walkthrough/qwen35_4b_walkthrough.md §2.1](qwen35_4b_walkthrough.md)。

---

## 4. 量化为 Q4_K_M（经 f16 中间产物）

```bash
./build/bin/lhm-quantize models/gemma4-e2b-it-f16.lmf \
                          models/gemma4-e2b-it-q4_k_m.lmf \
                          -q q4_k_m
```

`-q` 支持的量化与混合策略说明见 `docs/walkthrough/qwen35_4b_walkthrough.md` 第 3 节。
`-min_elems`（默认 4096）以下的小张量（norm / gate / PLE embedding 等）跳过
量化，保持原 dtype——对 Gemma4 这类带大量逐层小向量的模型尤其重要。

检查最终产物：

```bash
./build/bin/lhm-lmf-inspect models/gemma4-e2b-it-q4_k_m.lmf
```

---

## 5. 运行

```bash
# cli 交互式聊天
./build/bin/lhm-cli -m models/gemma4-e2b-it-q4_k_m.lmf

# server（OpenAI 兼容 HTTP）
./build/bin/lhm-server -m models/gemma4-e2b-it-q4_k_m.lmf -port 8080
```

参数与 Qwen3.5 完全一致（`-device` / `-ctx` / `-temp` / `-top_k` / `-top_p` /
`-seed` / `-max_new_tokens` 等），接口示例见 `docs/walkthrough/qwen35_4b_walkthrough.md`
第 4-5 节。

chat 模板（canonical chat template 简化版，无工具/思考）：

```
<bos><|turn>user\n{text}<turn|>\n<|turn>model\n
```

对话时直接输入文本即可，模板由 `build_chat_prompt` 自动套用。

### 采样参数

Gemma4 官方推荐：`temp 1.0` / `top_p 0.95` / `top_k 64`
档位为参考起点；实测若出现格式标签复读，按 `docs/models.md` 的通用建议收窄
分布（降 temp / top_p）。greedy（`-temp 0`）用于确定性输出与投机解码。
