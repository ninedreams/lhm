# lhm 多模态推理（图片 / 音频 / 视频）

> 状态：**管线与视觉塔均已落地，并经 Qwen3.5-4B、Gemma4、Muse Glimmer 1.5
> 真实权重验证**
> （权重结构、视觉塔数值语义、注入文本栈的 prefill 链路，见
> `docs/walkthrough/qwen35_vl_walkthrough.md`）。§5 保留视觉塔舍入与
> 结构要点对照表，供后续接入其它 VL 权重时参考。

## 1. 设计分层

> 术语：本节用 **M1/M2/M3** 指多模态管线内部的三段，**与项目主分层
> L0(duma)/L1(图 IR)/L2(runtime+kernels)/L3(models) 无关**——媒体解码
> 虽同属 L1 目录（`media/`），但它是独立的媒体子系统。

```
┌─────────────────────────────────────────────────────────┐
│ M1 媒体解码（media/；除 MP4 视频的 H.264 解码外全自研）  │
│   PNG(inflate) JPEG(baseline) BMP PPM GIF(LZW)          │
│   WAV(重采样) MP3 AVI/MJPEG                            │
│   MP4/MOV(自研 ISO BMFF 解复用 + H.264 解码走            │
│     thirdparty/openh264，仅 avc1/avc3 视频轨)           │
│   帧目录  base64  文本文件                               │
├─────────────────────────────────────────────────────────┤
│ M2 通用多模态管线（与模型无关）                          │
│   media::ContentPart ──► Engine::chat(parts)            │
│     1) 占位符展开：placeholder × media_token_count      │
│     2) 分段定位：token 流中找连续占位 span               │
│     3) encode_media → PrecomputedEmb（token_start,      │
│        n×hidden 行主序 embedding）                       │
│     4) generate 注入：prefill 前下发、后清空，           │
│        decode / 投机路径与现状逐位一致                   │
├─────────────────────────────────────────────────────────┤
│ M3 模型媒体塔（arch 特有，已真实权重验证）               │
│   Qwen35VL（arch "qwen35_vl"）视觉塔：                  │
│     Conv3d patchify + 加性 pos_embed → ViT blocks       │
│     （轴向 2D RoPE + 全注意力）→ merger（norm → 2x2     │
│     拼接 → MLP）                                        │
│   Gemma4 视觉塔 + 音频塔（ClippableLinear / 2D pos 表 / │
│     3x3 pool / mel 特征 + 分块局部注意力）              │
│   Muse Glimmer 1.5 视觉塔（patch embed + 加性 pos 表     │
│     bilinear / 50 层 window+full 混合注意力 / axial 2D   │
│     RoPE / pixel_shuffle + adapter + projection）        │
└─────────────────────────────────────────────────────────┘
```

**模型基础层（`ModelBase`）的多模态公共抽象**：多模态中与具体塔结构无关
的部分统一落在模型基础类，模型层只写自身特有逻辑：

- **能力声明表**：模型在 init/load 时调用 `declare_media(kind, supported,
  placeholder, span_prefix, span_suffix)` 登记每类媒体；基类据此实现
  `supports_multimodal` / `supports_media` / `media_placeholder` /
  `media_span_prefix` / `media_span_suffix`（`media_enabled_` 为假时整体关闭）。
- **编码约定**：`ModelBase::encode_media` 统一做逐段循环与
  `media_token_count × hidden` 形状校验及错误日志；模型只覆盖
  `encode_media_part(part, out)` 实现自己的媒体塔编码。
- **prefill 注入状态机**：`set_input_embeddings` / `clear_input_embeddings` /
  `emb_row_for` / `reset_emb_cursor` / `input_embeddings_consumed` 与
  `pending_emb_` / `emb_cursor_` 状态统一在基类维护，各模型 forward 只在
  开头复位、末尾校验 span 全部命中。

- **入口**：CLI（`/image` 等）、server（OpenAI content 数组）、web
  （📎 上传）。
- **能力检测**：`Model::supports_multimodal()` + `media_token_count
  < 0` 显式报错（arch 不支持该媒体种类时不静默）。
- **限制**：单请求媒体段数上限（图片+音频+视频合计）为多模态模型的
  基础配置变量：模型侧用 `Model::max_media_parts()` 声明（`ModelBase`
  经 `declare_max_media_parts()` 配置，如 Qwen-VL 约定 4；<=0 表示模型
  未声明），服务端 flag `-max_media_parts`（默认 4）。生效上限取
  `min(flag, 模型侧)`：模型侧更小以模型侧为准，否则以 flag 为准。视频
  帧数上限 128（可调）。

## 2. CLI

```
> /image photo.png        # 图片入队（下次提问一并发送）
> /audio voice.wav        # 音频入队（wav / mp3）
> /video clip.mp4         # 视频（GIF / AVI-MJPEG / MP4-MOV(H.264) / 帧目录）
> /file note.md           # 文本文件入队
> 这张图里有什么？        # 队列 + 文本一起发
> /reset                  # 清空对话与队列
```

模型不支持多模态时 `/image` 等命令直接屏幕报错。

## 3. HTTP API（OpenAI 兼容扩展）

`POST /v1/chat/completions` 的 `content` 支持 string（现状）或数组：

```json
{
  "messages": [{
    "role": "user",
    "content": [
      {"type": "text", "text": "描述这张图"},
      {"type": "image_url",
       "image_url": {"url": "data:image/png;base64,..."}}
    ]
  }],
  "max_tokens": 512
}
```

- 类型：`text` / `image_url` / `input_audio`（WAV）/ `video_url`。
- `url`/`data` 支持 `data:<mime>;base64,<payload>` 或本地文件路径
  （server 本机）。
- 流式（`"stream": true`）同样支持。
- `/health` 新增 `"multimodal": true|false`。

## 4. Web 面板

`web/index.html`：输入框旁 📎 按钮选择文件（image/*, audio/*,
video/*，≤4），预览条显示缩略图/大小/移除，发送时组装 content
数组。历史记录只存文本，附件不重复上传。

## 5. 视觉塔结构要点（已按 Qwen3.5-4B 真实权重验证）

结构与数值语义已对齐 Qwen3.5-4B 实测权重（`vision_config` 展平为 lmf KV
`vision.*`，`model.visual.*` 经 converter 重命名为 `visual.*`），端到端
跑通见 `docs/walkthrough/qwen35_vl_walkthrough.md`。当前结构：

- **权重命名**：`visual.patch_embed.proj.{weight,bias}`、
  `visual.pos_embed.weight`、`visual.blocks.N.{norm1,norm2}.{weight,bias}`、
  `visual.blocks.N.attn.qkv.{weight,bias}`、`visual.blocks.N.attn.proj.{weight,bias}`、
  `visual.blocks.N.mlp.linear_fc{1,2}.{weight,bias}`、
  `visual.merger.{norm,linear_fc1,linear_fc2}.{weight,bias}`（均有 bias）。
- **位置编码**：`visual.pos_embed` 为 `[num_position_embeddings, hidden]`
  加性表（方形网格，按 bilinear + align_corners 插值到实际 patch 网格），
  **无 M-RoPE**；视觉塔注意力另有轴向 2D RoPE（每 head 全维旋转，频率组
  长 `hd/4`，按 `[row*inv, col*inv]` 拼接）。
- **注意力**：`num_heads` 全注意力（无 window attention），按时间槽切分
  （视频多帧不跨帧互相注意）。
- **MLP 激活**：block 内 `mlp.linear_fc*` 用 `gelu_pytorch_tanh`；merger 内
  用精确 `gelu(erf)`。
- **预处理**：`preprocessor_config.json` 的 `image_mean/image_std` +
  `smart_resize`（factor = patch×merge，像素预算夹紧到
  `max_pos × patch²`）。
- **patch 序**：(t, h, w) 行主序；merger 2×2 (dy, dx) 行主序；conv3d 输入
  布局 (C, T, H, W) 展平。

接入其它 VL 权重时的复验方法：`lhm-lmf-inspect` 对照权重名 / KV / asset，
HF `transformers` 端跑同图同 prompt 对拍视觉塔输出 embedding（1e-3 相对
误差）与首 token logits。

## 6. 媒体解码库细节（M1）

| 格式 | 支持 | 限制 |
|---|---|---|
| PNG | 8-bit 灰度/RGB/调色板/带 alpha（alpha 丢弃） | 不支持 16-bit、interlace |
| JPEG | baseline 灰度/RGB、4:2:0 / 4:4:4、restart marker | 不支持 progressive、无 DHT 的 MJPEG 裸流 |
| BMP | 24/32-bit 非压缩 | 不支持 RLE |
| PPM | P5/P6 | |
| WAV | PCM 8/16/24/32-bit、float、任意声道→mono、重采样 | |
| GIF | 单帧/多帧（多帧按视频处理）、LZW、89a | 透明/优化 disposal 不处理 |
| AVI/MJPEG | `00dc` 帧序列（每帧完整 JPEG） | 仅 MJPEG |
| MP4/MOV | ISO BMFF：常规 stbl 或分片 MP4（moof/traf/tfhd+trun，含 `default-base-is-moof`）；avc1/avc3 视频轨，H.264 解码走 `thirdparty/openh264` | 不支持 HEVC 等非 H.264 编码；无音轨 |
| 帧目录 | 目录内 PPM/PNG/JPEG/BMP 按文件名排序 | |

预处理器：`smart_resize`（Qwen-VL 语义：factor 对齐 + 像素预算
夹紧）、`resize_bilinear`（RGB）、`normalize_chw`（mean/std 归一化
到 CHW 行主序 float）。

视频预处理（`qwen35_vl` 的 `plan_video`，对齐 HF `Qwen3VLVideoProcessor`）：
- **抽帧**：按视频 fps 以 `fps=2` 均匀抽帧，夹在
  `[min_frames=4, max_frames=768]`（`video_preprocessor_config.json`
  可覆盖），本地再夹到 32 帧（默认，lmf KV `vision.video_max_frames`
  可覆盖）；
- **缩放**：像素预算按「全部帧合计」（`t_bar*h_bar*w_bar`）计算；
  本地总 token 上限 1024（默认，lmf KV `vision.video_max_tokens` 可覆盖；
  视觉塔为 f32 CPU 批量计算，保护耗时：1080p/10 帧片段 →
  608×320×10 帧 ≈ 950 token，约 2 分钟）；
- **解码**：MP4 帧数超过 `max_frames`（CLI/server 默认 128）时按全片
  均匀抽帧并把 fps 折算为有效显示帧率，长视频同样覆盖整段时长。

## 7. 测试

- `ctest`：`media`（38 用例：各格式解码 vs Python 生成 fixture
  （含 MP4/H.264 与分片 MP4 fMP4）、畸形输入回归、inflate、base64、
  Lanczos/bilinear 缩放与预处理）、
  `qwen35_vl`（4 用例：能力接口、token 数、encode_media + 注入
  prefill、缺权重显式失败）。
- 端到端（真实权重）：见 `docs/walkthrough/qwen35_vl_walkthrough.md`。
  图片也已用 Muse Glimmer 1.5（`muse_glimmer`，q4_k_m 文本 + bf16 视觉塔）
  真实权重端到端验证，见 `docs/walkthrough/muse_glimmer15_walkthrough.md` 第 7 节。
