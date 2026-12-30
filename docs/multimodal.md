# lhm 多模态推理（图片 / 音频 / 视频）

> 状态：**管线已落地，媒体塔（M3）为 BLIND-PORT（盲写）**——本机无
> Qwen3.5-VL 权重，结构与数值语义按 Qwen2.5-VL / Qwen3-VL（HF
> transformers）盲写重建，**未经真实权重数值对齐**。拿到权重后必须按
> §5 清单逐段核对。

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
│ M3 模型媒体塔（arch 特有，BLIND-PORT）                   │
│   Qwen35VL（arch "qwen35_vl"）视觉塔：                  │
│     Conv3d patchify → ViT blocks（M-RoPE 三段）          │
│     → merger（ln_q → 2x2 拼接 → MLP）                   │
└─────────────────────────────────────────────────────────┘
```

- **入口**：CLI（`/image` 等）、server（OpenAI content 数组）、web
  （📎 上传）。
- **能力检测**：`Model::supports_multimodal()` + `media_token_count
  < 0` 显式报错（arch 不支持该媒体种类时不静默）。
- **限制**：单请求图片+视频 ≤ 4（Qwen-VL 上限约定）；视频帧数
  上限 128（可调）。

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

## 5. BLIND-PORT 核对清单（拿到 Qwen3.5-VL 权重后）

全部盲写点位集中在 `src/models/qwen/qwen35_vl.{h,cpp}`，以
`// BLIND-PORT:` 注释标注。核对顺序：

| # | 盲写假设 | 核对方法 | 置信度 |
|---|---|---|---|
| 1 | 权重命名 `visual.patch_embed.proj.*`、`visual.blocks.N.{norm1,attn.qkv,attn.proj,norm2,mlp.fc1,mlp.fc2}.*`、`visual.merger.{ln_q,mlp.0,mlp.2}.*` | `lhm-lmf-inspect` 对照真实权重名 | 中 |
| 2 | lmf KV `vision.*` 键名（hidden_size/depth/num_heads/intermediate_size/patch_size/temporal_patch_size/merge_size） | 转换后检查 KV dump | 中 |
| 3 | M-RoPE 三段均分 rotary 维 | 对照 HF `mrope_section`（Qwen2.5-VL 是 16/24/24 不均匀） | 低 |
| 4 | 全注意力（无 window attention） | 对照 HF `window_size` 配置，若非 None 需按窗口实现 | 低 |
| 5 | MLP 激活 QuickGELU（fc1/fc2 无 gate） | 对照 HF `hidden_act` | 中 |
| 6 | qkv 无 bias、proj 无 bias | `lhm-lmf-inspect` 查有无 bias 张量 | 中 |
| 7 | 预处理 CLIP mean/std + smart_resize（factor=patch×merge，像素预算 4×28×28 ~ 16384×28×28） | 对照 `preprocessor_config.json` asset | 高 |
| 8 | patch 序 (t, h, w) 行主序、merger 2x2 (dy,dx) 行主序 | 与 HF 输出逐 token 对拍 | 中 |
| 9 | conv3d 输入布局 (C, T, H, W) 展平 | 同上 | 中 |
| 10 | `visual.*`（converter 已把 `model.visual.*` 重命名）转换链 | 转换真实权重跑通 | 高 |

数值对拍方法：HF `transformers` 端跑同图同 prompt，对拍视觉塔
输出 embedding（允许 1e-3 相对误差）与首 token logits。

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
| MP4/MOV | ISO BMFF（moov 内完整 stbl）+ avc1/avc3 视频轨，H.264 解码走 `thirdparty/openh264` | 不支持分片 MP4（moof）、HEVC 等非 H.264 编码；无音轨 |
| 帧目录 | 目录内 PPM/PNG/JPEG/BMP 按文件名排序 | |

预处理器：`smart_resize`（Qwen-VL 语义：factor 对齐 + 像素预算
夹紧）、`resize_bilinear`（RGB）、`normalize_chw`（mean/std 归一化
到 CHW 行主序 float）。

视频预处理（`qwen35_vl` 的 `plan_video`，对齐 HF `Qwen3VLVideoProcessor`）：
- **抽帧**：按视频 fps 以 `fps=2` 均匀抽帧，夹在
  `[min_frames=4, max_frames=768]`（`video_preprocessor_config.json`
  可覆盖），本地再夹到 32 帧；
- **缩放**：像素预算按「全部帧合计」（`t_bar*h_bar*w_bar`）计算；
  本地总 token 上限 1024（视觉塔为 f32 CPU 批量计算，保护耗时：
  1080p/10 帧片段 → 608×320×10 帧 ≈ 950 token，约 2 分钟）；
- **解码**：MP4 帧数超过 `max_frames`（CLI/server 默认 128）时按全片
  均匀抽帧并把 fps 折算为有效显示帧率，长视频同样覆盖整段时长。

## 7. 测试

- `ctest`：`media`（35 用例：各格式解码 vs Python 生成 fixture
  （含 MP4/H.264）、畸形输入回归、inflate、base64、预处理）、
  `qwen35_vl`（4 用例：能力接口、token 数、encode_media + 注入
  prefill、缺权重显式失败）。
- 端到端（真实权重）：见 `docs/walkthrough/qwen35_vl_walkthrough.md`。
