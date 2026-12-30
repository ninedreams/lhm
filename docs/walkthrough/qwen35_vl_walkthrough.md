# Qwen3.5-VL 完整流程

Qwen3.5-4B 本身就是多模态模型：safetensors 权重内嵌 `vision_config`
（约 0.4B 视觉参数，`model.visual.*`），无需额外下载视觉权重。视觉塔
按真实权重结构实现并经真实权重端到端验证（结构见下 §0）。结构要点见
[docs/multimodal.md §5](../multimodal.md)。

## 0. 视觉塔结构（src/models/qwen/qwen35_vl.cpp）

| 项 | 值 / 结构 |
| --- | --- |
| 视觉 hidden / depth / heads | 1024 / 24 / 16 |
| patch / temporal / merge | 16 / 2 / 2（f = patch×merge = 32 对齐） |
| out_hidden | 2560（= 文本 hidden，merger 直出注入维度） |
| 位置编码 | **`visual.pos_embed` [2304, 1024] 加性表**（row-major patch 索引；无 M-RoPE / rope） |
| block | norm1(LayerNorm) → attn.qkv(+bias) → 16 head 全注意力 → attn.proj(+bias) → 残差；norm2 → mlp.linear_fc1(+bias) → `gelu_pytorch_tanh` → mlp.linear_fc2(+bias) → 残差 |
| merger | norm(LayerNorm) → 2×2 空间拼接(4×1024) → linear_fc1[4096,4096](+bias) → gelu_tanh → linear_fc2[2560,4096](+bias) |
| patch_embed | Conv3d(3→1024, k=(2,16,16), s=(2,16,16)) + bias（5-D 权重，find_wmat 展平为 (1024,1536)） |
| 占位模板 | `<\|vision_start\|>` + `<\|image_pad\|>`/`<\|video_pad\|>` × N + `<\|vision_end\|>`（id 248053/248056/248057/248054） |
| 像素预算 | preprocessor size shortest/longest_edge = 65536 / 16777216，再 clamp 到 `max_pos × patch²` = 589824（pos_embed 表上限） |
| audio | **无音频塔**：`media_token_count(Audio) = -1` 显式拒绝 |

arch 分发：lhm-safetensors2lmf 对含 `vision_config` 的 Qwen3.5 写
`arch = "qwen35_vl"`（否则 `"qwen3.5"` 走纯文本栈）。

## 1. 下载

```sh
# ModelScope（国内）
modelscope download --model Qwen/Qwen3.5-4B --local_dir models/Qwen3.5-4B
# 或 HuggingFace
huggingface-cli download Qwen/Qwen3.5-4B --local-dir models/Qwen3.5-4B
```

预期文件：`config.json`（含 `vision_config`）、`model-*.safetensors`、
`tokenizer.json`、`preprocessor_config.json`。

## 2. 转换

```sh
./build/bin/lhm-safetensors2lmf \
  models/Qwen3.5-4B \
  models/qwen35_vl_f16.lmf -dtype f16
```

转换器已支持：`vision_config` 展平为 lmf KV `vision.*`；文本子模型
`text_config` 展平为 `model.*`；`model.visual.*` 重命名为 `visual.*`
（HF 原名保留）；`tokenizer.json` / `preprocessor_config.json` /
`chat_template.jinja` 内嵌为 asset。

## 3. 量化（可选）

```sh
./build/bin/lhm-quantize models/qwen35_vl_f16.lmf models/qwen35_vl_q4_k_m.lmf -q q4_k_m
```

一步到位（免中间 f16，直接从 safetensors 量化；视觉塔权重不参与量化）：

```sh
./build/bin/lhm-safetensors-quantize models/Qwen3.5-4B models/qwen35_vl_q4_k_m.lmf \
    -q q4_k_m -min_elems 4096
```

参数说明见 [docs/walkthrough/qwen35_4b_walkthrough.md §2.1](qwen35_4b_walkthrough.md)。

## 4. 运行

```sh
# CLI：图片入队后提问
./build/bin/lhm-cli -m models/qwen35_vl_q4_k_m.lmf
> /image tests/data/media/grad.png
> 描述这张图片

# server + web 面板（📎 上传）
./build/bin/lhm-server -m models/qwen35_vl_q4_k_m.lmf -host 127.0.0.1 -port 8080
# 浏览器打开 http://127.0.0.1:8080/

# API（OpenAI 兼容 content 数组）
curl -s http://127.0.0.1:8080/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "描述这张图"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
  ]}], "max_tokens": 256}'
```

## 5. 合成权重验证（无需下载真实权重）

合成 tiny lmf（文本栈同 test_qwen35 + 1 层视觉塔，确定性伪随机权重）
端到端，覆盖：

1. arch 注册与 `supports_multimodal()`
2. `media_token_count`（8×8 图片 → 4 token；audio → -1 显式不支持）
3. `encode_media` 形状（4 token × hidden）与有限性
4. `set_input_embeddings` 注入 prefill → forward 出有限 logits
5. 缺视觉权重显式失败（不静默半加载）

```sh
ctest --test-dir build -R qwen35_vl
```

## 6. 真实权重验证要点（Qwen3.5-4B 已跑通，接其它 VL 权重时复验）

1. `lhm-lmf-inspect models/qwen35_vl_f16.lmf`：对照权重名 / KV / asset
   （结构对照见 multimodal.md §5）。
2. 首次跑 CLI 文本问答（纯文本路径必须与文本模型完全一致——
   视觉塔只经注入路径进 prefill）。
3. `/image` 一轮：看视觉塔日志（hidden/depth/heads/patch/
   temporal/merge）与 token 数是否符合 `media_token_count`。
4. 与 HF 对拍：同图同 prompt，视觉塔输出 embedding 逐元素对拍
   （1e-3 相对误差），首 token logits 对拍。
5. 量化产物（q4_k_m）重复 3-4（媒体 embedding 不量化——视觉塔
   权重目前仅支持 f32/f16，量化视觉权重是后续工作）。
