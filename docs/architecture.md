# lhm 架构与扩展指南

lhm 是一个本地大模型推理框架，目标是结构更清晰、更易扩展。

## 总体结构

```
common/    跨模块共用（仅头文件）：日志、f16 转换、sysinfo 等
duma/      L0 张量计算后端库：Tensor / Backend 抽象 / 算子 / KernelTable /
           MemoryPlane / StateManager / 唯一 CPU 参考算子 / CUDA Graph
  include/duma/  backend.h graph.h ops.h tensor.h kernel_table.h
                 memory_plane.h state_manager.h reference_ops.h
                 cuda_gemv.h metal_gemv.h
  src/cpu/       OpCode 粒度的 CPU 参考内核（数学委托 duma::ref）
  src/state_manager.cpp  设备持久状态 / 上传回拷 / capture 生命周期
  src/metal/     Metal 后端 + gemv 内核
  src/cuda/      CUDA 后端 + 设备内核（gemv / forward / attention）
graph/     L1 通用可校验图 IR（lhm_graph OBJECT 库，-I 根后按 graph/graph_ir.h 引用）：
           graph_ir.h/.cpp 与 L1→L0 可选 lowering：lowering.h/.cpp
quant/     量化标准与反量化内核（Q4_K / Q6_K / Q8_0 集中实现，lhm_quant OBJECT 库）：
           quant.h/.cpp
src/       头文件与实现同目录存放（-I src 后按 lmf/lmf.h 形式引用）
  lmf/         lmf 容器读写（mmap）：lmf.h + lmf.cpp
  tokenizer/   BPE 分词器（tokenizer.json，双风格自动探测）：tokenizer.h + tokenizer.cpp
  sampling/    采样器：greedy / temperature / top-k / top-p：sampler.h + sampler.cpp
  kernels/     L0/L2 注册式 kernel、执行现场与能力入口（kernel_*.h /
               kernels_*.cpp），执行器 graph_exec.h/.cpp（host）与
               graph_exec_cuda.h/.cpp（设备图）
  models/      模型注册器 + 模型基类 + 模型特有实现：model.h / model_registry.h /
               model_base.h + 各架构实现，通用算子拼装 ops/ops.h/.cpp
  runtime/     Engine：模型 + tokenizer + 采样 + 解码循环：engine.h + engine.cpp
  speculative/ L2 投机解码：Target/Drafter 抽象 + SpeculativeDecoder 循环
               + n-gram / MTP / DFlash / DFlash2 草稿器（与模型实现分离）
  client/      lhm-cli 交互式命令行
  server/      lhm-server：HTTP/JSON + SSE，OpenAI 兼容 /v1/chat/completions
media/     多模态 M1 媒体解码与预处理（自研 png/jpeg/gif/wav/mp3，零外部依赖，
           独立子系统，不进主分层 IR/kernel 派发；见「多模态子系统」）
web/       浏览器前端（静态页面，调用 server API）
tools/     lhm-safetensors2lmf（模型转换）、lhm-safetensors-quantize（直接量化）、lhm-lmf-inspect（容器查看）、lhm-quantize（量化）
unittests/ ctest 套件；tests/ 端到端脚本（run_tests.sh）
```

## 目标分层与依赖方向

![lhm 目标分层与依赖方向](assets/lhm_target_layers.svg)

**依赖单向向下**：上层只使用下层暴露的接口，下层不得反向引用上层。具体来说，
`duma/` 不 include `src/models/`，图 IR 不引用设备 API，模型层不出现
`case OpType::` 分派或后端名字符串。图中蓝色三层是**通用能力**，与具体模型
架构无关；珊瑚色 L3 只实现模型特有部分。

| 层 | 定位 | 职责 | 落地目录 |
|---|---|---|---|
| L3 | 模型层（特有） | `parse_config` · 权重命名 · emit 层布局 IR · chat 模板 · 状态声明 | `src/models/<arch>/` |
| L2 | 执行 / 运行时层（通用） | 由 IR + 能力表生成执行计划 · 投机解码 · 采样 · 内存预算 | `src/runtime/`、`src/speculative/`、`src/kernels/` |
| L1 | 计算图 IR 层（通用） | 校验 · 拓扑 · liveness · lowering · decode/prefill 双图 · 零设备指针 | `graph/` |
| L0 | 算子 / 后端层（通用） | `KernelTable: OpType × backend + capability` · `MemoryPlane` · capture | `duma/` |

三个约束决定这套边界：算子粒度由 `KernelTable` 统一收敛，新增后端只注册
N 个 kernel + 1 份 `BackendCapability` 描述；后端能力由 `KernelTable::probe()`
在 init 期一次探测、`register_weights()` 在 load 期确认，运行期只查询能力位；
图必须是可校验、可推算生命周期的 IR，模型层只 `emit`，不参与执行路径选择。

L3 的只读观测口是 `Model::dump_compute_graph()`：它返回 decode 图的文本
快照（dump v2：定长列 + `|st=` 图外状态 + `|a=` 全量 attrs 投影），
`lhm-graph-dump` 与 `ci/check_graph.py` 据此对每个模型族（Qwen3.5 家族
含 Qwen3.8 / Gemma4 / Qwen4）冻结图结构，工具不再写死单一模型族的
成员指针。

## 数据流

1. `tools/safetensors2lmf`（可执行文件 `lhm-safetensors2lmf`）把 HuggingFace safetensors + config.json 转成 lmf。
2. `Engine::load` mmap 读取 lmf，解析超参，经 `ModelRegistry` 按架构名创建模型。
   tokenizer 只从 lmf 内嵌 asset（`tokenizer.json`）加载（`load_from_memory`），
   不存在外部分词器路径；缺失即加载失败。分词器兼容两种风格并自动探测：
   byte-level BBPE（Qwen 家族，GPT-2 byte<->unicode 映射 + `Ġ` 空格）与
   SentencePiece-▁ 风格（Gemma4 家族，normalizer 把空格替换为 ▁，
   byte fallback 用 `<0xXX>` 词元）。
3. `load_weights` 完成权重查找（零拷贝 WMat）与持久状态分配，随后
   `build_compute_graph()` 构建 **decode 单 token 计算图**；CUDA 后端另建
   设备镜像、上传设备端权重/持久状态，并在加载期录制整图 CUDA Graph。
4. 推理时 `Model::forward` 按图逐 token 递推：多 token prefill 的前缀
   token 走 prefill/verify 批量图（`verify_graph_`，与 decode 图共用层
   堆栈 emit 但无逐 token LMHead），只有最后一个 token 过 decode 图算
   logits；投机 verify 的尾部多列 logits 由 `OpType::Gemm` 批量尾图
   （`gemm_graph_`）一次算出。图由对应执行器执行：host 执行器（CPU
   内核）或 CUDA 设备执行器（两者实现都在 L2 `src/kernels/`：
   `graph_exec.cpp` / `graph_exec_cuda.cpp`；模型层只注入
   `duma::StateManager`、设备视图与失败标记）。
5. `Sampler` 采样下一个 token，循环直到 EOT/im_end 或 max_tokens。
6. client（stdio）或 server（SSE 流式）输出增量文本。

多模态输入（图片/音频/视频/文本附件）是这条数据流的旁路扩展，详见下节；
它不改变上面的图执行路径，只在 prefill 前注入一段 embedding。

## 多模态子系统（M1 / M2 / M3）

> **术语边界**：本节的 **M1/M2/M3** 指多模态管线内部的三段，与主分层的
> **L0(duma) / L1(图 IR) / L2(runtime+kernels) / L3(models)** 无关。媒体解码
> 虽落在 `media/`（独立子系统，不进主分层的 IR/kernel 派发），但它属于 M1；
> 主分层 L3 里只有 M3 媒体塔这一小段是架构特有的，M1/M2 都是模型无关的通用代码。

![lhm 多模态管线 M1-M3](assets/lhm_multimodal_layers.svg)

**三段职责一句话**：M1 把字节解成 `ContentPart`；M2 把 `ContentPart`
变成 prompt 里的占位符 span 和 prefill 注入的 embedding；M3 由模型把媒体
编码成 embedding。M2 与模型无关，M3 是唯一需要新模型接入时实现的部分。

### M1 · 媒体解码（`media/`，自研、零外部依赖）

- **数据结构**（`media/media.h`）：`ContentPart{Kind, text, image, audio,
  video}` 是一次输入的一段；`Image{w,h,rgb}` 交织 RGB（alpha 丢弃）、
  `Audio{sample_rate, pcm_mono}` 单声道 `[-1,1]`、`Video{frames,fps}`。
  CLI / server 负责把路径或 base64 变成字节并解码；**Engine 与模型层只消费
  解码结果**，不碰文件 IO 或编码格式。
- **解码 API**：`decode_image / decode_audio / decode_video`（魔数探测、
  字节→结构，失败写 `*err`）；文件入口 `load_image_file / load_audio_file /
  load_video / load_text_file`；`base64_decode / base64_encode` 供 server 的
  data URL 使用。各格式实现分布在 `image_png.cpp / image_jpeg.cpp /
  image_misc.cpp / audio.cpp / audio_mp3.cpp / video.cpp / video_mp4.cpp /
  inflate.cpp`。
- **格式矩阵与限制**：PNG（8-bit 灰度/RGB/调色板/alpha 丢弃，不支持
  16-bit/interlace）、JPEG（baseline SOF0 / progressive SOF2，灰度/RGB、
  4:2:0/4:4:4、restart marker）、BMP（24/32-bit 非压缩）、PPM（P5/P6）、WAV
  （PCM 8/16/24/32-bit、float、任意声道→mono、重采样）、MP3（MPEG-1/2/2.5
  Layer III，自研）、GIF（多帧按视频处理、LZW、89a）、AVI/MJPEG（`00dc`
  帧序列）、MP4/MOV（ISO BMFF 自研解复用 + H.264 解码走
  `thirdparty/openh264`，仅 avc1/avc3 视频轨，不支持分片 MP4 / HEVC）、
  帧目录（按文件名排序）。
- **预处理**（同在 M1，`media/media.h`）：`smart_resize`（Qwen-VL 语义：
  factor 对齐 + 像素预算夹紧）、`resize_bilinear`（RGB）、`normalize_chw`
  （mean/std 归一化到 CHW 行主序 float）。
- **鲁棒性即契约**：所有解码器对畸形输入必须显式返回 false（截断 LZW、
  过短 SOF/SOS、调色板越界、超大尺寸、inflate 炸弹等），各有 ctest 用例；
  解码失败绝不能静默产出半张图喂给模型。

### M2 · 通用多模态管线（与模型无关，`Engine::chat(parts)`）

M2 只依赖 `Model` 的 8 个虚函数（`src/models/model.h`，均有"不支持即默认
失败"的实现），不含任何 arch 特判，因此新增多模态模型时 M2 一行不改：

| 虚函数 | 作用 | 默认 / 失败语义 |
|---|---|---|
| `supports_multimodal()` | 声明是否有任何媒体编码路径，`/health.multimodal` 透传 | 默认 `false`；CLI 据此隐藏 `/image` 等命令 |
| `media_token_count(part)` | 媒体段占几个 token（图片按 patch 网格、视频乘帧数） | 返回 `<0` = 不支持该媒体，Engine 显式报 `arch 'xxx' does not support yy input` |
| `media_placeholder(kind)` | 占位符模板，重复 N 次拼进 user 文本 | 空串 = 不支持；**必须是 tokenizer.json 里存在的 special token** |
| `media_span_prefix(kind)` / `media_span_suffix(kind)` | span 包夹 token（如 Qwen-VL 的 `<|vision_start|>` / `<|vision_end|>`） | 空串 = 无包夹；包夹 token 走正常查表，只有 pad 段被注入 |
| `encode_media(parts, out)` | 在 M3 里跑媒体编码器，产出每段 `n×hidden` 向量 | 模型层不重复实现：`ModelBase` 统一做逐段循环 + 形状校验，模型只覆盖 `encode_media_part(part, out)` |
| `set_input_embeddings(embs)` / `clear_input_embeddings()` | 下发 / 清空 prefill 注入段 | `ModelBase` 统一维护注入状态机（`pending_emb_` / `emb_cursor_` / `emb_row_for`）；约定 set 后只跑一次 prefill，Engine 立即 clear |

上述接口的**通用骨架实现都在 `ModelBase`（`src/models/model_base.{h,cpp}`）**，
属于模型基础能力而非各模型重复代码：能力声明表（`declare_media` 登记每类
媒体的支持位、占位符与 span 包夹 token，驱动 `supports_multimodal` /
`supports_media` / `media_placeholder` / `media_span_*`）、`encode_media`
的逐段循环与形状校验（模型只实现 `encode_media_part`）、以及 prefill 注入
状态机（`set_input_embeddings` / `clear_input_embeddings` / `emb_row_for` /
`reset_emb_cursor` / `input_embeddings_consumed`）。模型（如 `qwen35_vl`、
Gemma4）只在 L3 声明自己的媒体能力并实现编码钩子。

`Engine::chat(parts)` 的流水线（`src/runtime/engine.cpp`，对应图中 M2 四步）：

1. **能力检测 + prompt 展开**（`build_parts_prompt`）：逐段处理，文本段原样
   拼接；媒体段先查 `media_token_count`，再把 `prefix + placeholder×n +
   suffix` 拼进 user 文本，记一个 `MediaSpan{n_tok, placeholder, part_index}`。
   不支持的媒体在这里显式失败，**不会静默忽略**。
2. **token span 定位**：套完 chat 模板后整串 encode，用 tokenizer 把
   placeholder 编成**单个 token id**（必须 `encode(ph).size()==1`，否则报
   "placeholder is not a single token"），按顺序在前次 cursor 之后找连续
   n 个该 id，得到 `PrecomputedEmb{token_start, n×hidden 行主序 embeddings}`。
   找不到连续 span 即报错，不猜测位置。
3. **编码**：把媒体段收集起来调 `Model::encode_media(parts, vecs)`；随后校验
   每段 `vecs[m].size() == n_tok × hidden`，尺寸不符即加载/请求失败。
4. **注入与清理**：`set_input_embeddings(spans)` 下发，`generate` 在 prefill
   阶段按下标替换 embedding 后**立即清空**；decode 与投机 verify 路径不注入，
   与纯文本逐位一致。`reset()` 与 chat 入口保证每轮从干净状态开始。

**开关 `-multimodal`（cli/server 同名 flag，默认 `false`）**：透传为
`Engine::Params.multimodal → ModelConfig.multimodal`。`false` 时 M3 整塔不
初始化、不加载 `visual.*` 张量（留在 lmf 里 mmap 不常驻，省内存），
`supports_multimodal` 返回 false，媒体请求显式报错；`true` 才开放媒体入口。
`/health` 的 `multimodal` 字段是 web 面板与调用方的能力探测口。

### M3 · 模型媒体塔（arch 特有，当前 `qwen35_vl`）

- **结构**：`src/models/qwen/qwen35_vl.{h,cpp}`，视觉配置由 lmf 的
  `vision.*` KV 解析（`parse_config` 覆盖），权重名 `visual.*`（converter
  已把 HF 的 `model.visual.*` 重命名）。流水：
  `Conv3d patchify → pos_embed → ViT blocks（norm1 → qkv → attn → proj →
  norm2 → MLP） → merger（norm → 2×2 拼接 → MLP）`，输出维度必须等于文本
  `hidden_size`（不等即 init 失败）。`encode_media` 走 MM 分支产出
  `n×hidden` embedding；`audio` 返回 -1 显式拒绝（当前 VL 只覆盖视觉塔）。
- **状态**：**已按 Qwen3.5-4B 真实权重端到端验证**——视觉配置由 lmf 的
  `vision.*` KV 解析、权重名 `visual.*` 对照实测 safetensors，数值语义与
  prefill 注入链路均已跑通（见
  `docs/walkthrough/qwen35_vl_walkthrough.md`）。视觉塔结构要点（加性
  pos_embed + 轴向 2D RoPE、全注意力、`gelu_pytorch_tanh`/merger erf gelu、
  CLIP mean/std 预处理等）见 `docs/multimodal.md` §5。
- **CPU 数学同源**：视觉塔是唯一保留手写逐层 forward 的部分，其标量/逐行
  数学同样只能调用 `duma::reference_ops.h`（见「约束与约定」）。

### 三处入口与数据流归属

| 入口 | 媒体来源 | 解码发生在 | 传给 Engine 的形态 |
|---|---|---|---|
| CLI（`src/client/main.cpp`） | `/image /audio /video /file <路径>` 入队，下次文本提问一并发 | CLI 进程，`load_media` | `vector<ContentPart>` → `chat(parts)` |
| Server（`src/server/main.cpp`） | OpenAI `content` 数组：`text / image_url / input_audio / video_url`，data URL 或 `-media_root` 下的本地路径 | server 进程，`parse_content` | 同上；SSE 流式也走 `chat(parts)` |
| Web（`web/index.html`） | 📎 附件（≤4），组装 content 数组 | 经 server | 同上；历史只存文本，附件不重传 |

限制：单请求媒体段数上限（图片+音频+视频合计）取服务端 flag
`-max_media_parts`（默认 4）与模型侧 `Model::max_media_parts()`（模型
基础配置变量，Qwen-VL 约定 4，<=0=未声明）的较小值；视频帧数 ≤ 128
（可调）。
`-media_root` 是 server 本地媒体路径的白名单根目录；请求里的本地路径必须是
**相对该 root 的文件名**（或绝对路径且 realpath 落在 root 内），否则 400——
server 会把相对路径拼上 root 前缀，传完整相对路径会重复拼接导致找不到文件。

### 测试与验证边界

- `ctest`：`media`（各格式解码 vs Python fixture、inflate、base64、预处理、
  畸形输入鲁棒性）与 `qwen35_vl`（能力接口、token 数、encode_media+注入
  prefill、缺视觉权重显式失败、`-multimodal=false` 文本栈正常）两套套件。
- 端到端可用合成 tiny VL fixture（文本栈 + 1 层视觉塔 + 内嵌带
  `<|image_pad|>` 等 special token 的 tokenizer）覆盖 CLI/server 全链路，
  构造脚本见 `build/mm_e2e/`（验证用，非入库产物）。
- **数值语义**：真实 Qwen3.5-4B 权重下视觉塔 + 注入链路已端到端验证；
  合成 tiny fixture 的用例只证明形状/有限性/注入链路正确，语义正确性以
  真实权重走读为准（`docs/walkthrough/qwen35_vl_walkthrough.md`）。

更完整的格式矩阵、视觉塔结构要点与端到端走读见
[docs/multimodal.md](multimodal.md) 与
[docs/walkthrough/qwen35_vl_walkthrough.md](walkthrough/qwen35_vl_walkthrough.md)。

## 计算图执行模型

**所有后端共用一张 decode 计算图**（`ComputeGraph`），差异只在执行器。
图是可校验的 L1 IR（`graph/`，`lhm_graph` OBJECT 库），设备专用
信息完全不在 IR 里：`GraphNode` 只有 `TensorDesc`、`StateRef` 与 per-op
类型化 attrs，物理内存与设备指针分别由 L0 `duma::MemoryPlane` 和
`kernels::DeviceView` 承担。

```
build_compute_graph()                       // L3 只 emit 层布局 IR
   └── GraphBuilder::finalize()             // L1 校验 + 拓扑 + liveness 规划
         └── 节点: OpType{RMSNorm, ResidualAdd, Gemv, Gemv2, Gemm,
                          AttentionDecode, DeltaNetStep, SwiGLU, LMHead,
                          GeGLU, Scale, Extension}
             attrs: NormAttrs | ElemAttrs | MatAttrs | AttnAttrs | DeltaAttrs
                    | GluAttrs | ScaleAttrs | ExtensionAttrs
             state: StateRef{None | KVCache | DeltaState | PleState}
```

- **两级词汇表，单架构算子不进 L1**：`OpType` 只保留跨架构复用的
  fused 算子（12 个）；单个架构特有的 fused 算子（Gemma4 PLE、
  Qwen4 HC/QSA、MoE 变体）一律走 `OpType::Extension`：节点只存一个
  `const ExtensionOp*` 描述符 + 不透明参数句柄，`lower / check_shapes /
  kernel / device_kernel / dump_attrs / clone_params` 全部由 L3 提供，
  新模型因此不需要改 L1/L2 的词汇表（判据：跨 ≥2 个架构复用 → L1；
  单架构语义 → Extension）。`finalize()` 会强制扩展算子带
  `clone_params`（参数必须深拷贝进节点，图活过构造作用域）且参数非空。

- **类型化 attrs**：原 35 字段大联合 `OpParams` 拆成 8 个 attrs 结构
  （`NormAttrs / ElemAttrs / MatAttrs / AttnAttrs / DeltaAttrs / GluAttrs /
  ScaleAttrs / ExtensionAttrs`，`std::variant`），`finalize()` 校验 op ↔ attrs
  类型、形状与槽位容量。
- **`TensorDesc` / `MemoryPlane`**：槽位描述（shape/dtype/stride/slot）在
  L1，页对齐分配、Metal 共享内存注册与 CUDA 设备镜像在 L0 `MemoryPlane`
  （保留 16KB 页对齐语义）；`finalize` 的 liveness 规划可压缩物理槽位。
- **`StateRef` / `DeviceView`**：图外持久状态只声明 id/kind/规模；设备指针
  （norm / conv_w / a_log / dt_bias / gnorm / q_norm / k_norm / KV /
  DeltaNet state）由 `kernels::DeviceView` 随 `kernels::Plan` 在 load 期
  冻结，图 IR 只留一个诊断用 `devmask`，capture 内不查表、不重绑。
- **L0 `duma::StateManager`**：设备侧持久状态统一按**命名 region** 声明
  （`StateRegion{name, elems, int32, host_init, zero_init, role}`），
  一次 `alloc_dev` 分一整块 slab、按 256B 对齐切片，之后只通过
  `f32(name) / i32(name)` 命名视图访问；`StateRole` 只表达语义
  （`Data / StepParam / RopeCos / RopeSin / Position`），L0 不认识任何
  架构概念（KV / 递推状态 / PLE 都是 L3 起的名字）。分配/清零/每 token
  参数上传/输入 H2D/logits D2H/录制试运行副作用丢弃统一为语义化操作
  （`init / begin_step / prepare_trial / capture / launch /
  discard_trial / clear_state`）；`discard_trial` 与 `clear_state` 返回
  `bool`，名字或切片与 StateSpec 不一致时由 L3/L2 记 ERROR，不允许静默
  漏清（漏清 = 试运行残值或 reset 后继承上一请求状态）。每个 region 必须
  给 `host_init` 或 `zero_init`，两者都空直接判 init 失败（否则设备内容是
  未定义值）。`src/models/` 不再出现任何裸设备 API。
- **两级词汇表 / `lower()`**：`OpType` 是图节点 IR 的 fused 粒度
  （保证 CUDA 整图录制 / Metal 融合 gemv 不被拆碎），`duma::OpCode` 是
  L0 kernel 粒度；`graph/lowering.h` 提供可选
  `lower(OpType) → vector<OpCode>` 粗粒度分解，供新后端与能力推导使用。
  CPU/Metal 仍走 `kernels::Plan` 的 fused kernel，不走 lowering；
  `GraphBuilder::finalize()` 用它校验图词汇表都有 L0 投影（无投影即失败）。
- **执行器接口**（`Executor`，不含后端名）：`execute_node / execute_all`，
  设备执行器额外实现 `prepare`（输入 H2D）、`finish`（logits D2H）、
  `capture` / `launch`（整图录制/一次性提交）；`ComputeGraph` 对外同样是
  `capture(exec)` / `launch(exec)`。
- **finalize 校验**（load 期一次性）：slot 越界、attrs/op 不符、形状与容量
  不符、重复写、非法 in-place 别名、读前未定义/前向引用（乱序）、
  `StateRef` kind/id 唯一且按拓扑序递增，再做 Kahn 拓扑排序与 liveness
  区间着色。任一失败即加载失败并报出节点号，绝不静默兜底。
  生产图用 `finalize(false)` 保持槽位布局稳定（golden 与 CUDA 设备
  指针逐位不变）；`finalize(true)` 会应用 liveness 压缩，由 `test_graph_ir`
  覆盖。
- **持久状态驻显存**：CUDA 图执行时 KV cache 与 DeltaNet 递推状态只在显存中
  更新，主机副本不参与计算（`state_dev_` 约定）。因此**禁止**在图执行期间插入
  任何主机计算路径，避免状态分裂；`reset_state()` 会同步清零设备状态。
- **CUDA Graph 录制**：加载期（状态全零）对 decode 整图做 capture，运行时一次
  graph launch 替代数百次 kernel launch；可变参数（token 位置）经设备端
  `pos_dev` 传入。录制会真实执行一次 kernel，故录完立即清零持久状态与
  KV 第 0 行，丢弃试运行副作用。未录成时自动退化为逐节点设备执行（语义一致）。
- **投机解码 verify**（`forward_all`）：前缀逐 token 走 prefill/verify
  批量图递推，每个 token 推进后快照 DeltaNet state/conv_hist，验证失败
  由 `restore_state(n)` 回退；尾部 n_last 个 token 的 fnorm 行攒成
  (n_last, hidden) 后由 Gemm 批量尾图一次投影成 (n_last, vocab) logits
  （`OpType::Gemm` 的落地路径，数值与 decode 图 LMHead 的 gemv 逐位
  一致，量化权重下 greedy argmax 验证不漂移）。支持判定由
  `supports_speculative()` 按「图算子 × 后端」kernel 能力推导。
  CUDA 下持久状态在显存、主机侧快照不可用，故投机解码关闭。
- **唯一执行路径（全仓成立）**：所有模型（Qwen3.5 / Qwen3.5-VL 文本栈 /
  Gemma4 / Qwen4）的层内数值流水都只由图节点表达——不再保留手写逐层
  forward 后备（无 `forward_cuda` / 逐层 CUDA Graph / CPU 手写 `step`），
  图构建或 kernel 计划冻结失败即**加载失败**，绝不静默切换实现。

  模型层现在只剩三件图外工作，且都不是"另一条前向"：

  1. **图外持久状态**：KV cache / deltanet state+conv 历史 / PLE 卷积
     历史（`StateRef` 声明，`save_state`/`restore_state` 快照回退）；
  2. **每 token 外部输入**：embedding 行、Gemma4 的 PLE embedding 行、
     Qwen4 的 n-gram 哈希 gather、Qwen4 的 hc 流广播——纯查表/拷贝，
     不含逐层数学；
  3. **logits 回拷与批量尾图**：`forward_all` 用 Gemm 尾图一次投影。

  四个模型（Qwen3.5 / Qwen3.5-VL / Gemma4 / Qwen4）共用同一套 host 执行器
  （`kernels::HostGraphExecutor`）与同一张
  kernel 表（`duma::KernelTable`）：模型只实现 `kernels::Host` 的 5 个
  数值能力（`host_gemv` / `host_gemv_perm` / `host_wmat_rows` /
  `host_gemv2` / `host_gemm`）加压入池句柄 `host_pool`，全部一行转发到
  `ModelBase`，不存在模型私有的 dispatch 分支。

## 投机解码（L2 `src/speculative/`）

投机解码与具体模型实现**完全分离**：起草算法、验证/接受/回退、bonus 与
冷却全部在 `src/speculative/`（L2）；L3 模型只提供目标模型前向原语与可选
计算钩子，Engine 只负责开关与参数透传。改造前内嵌在 `Engine::generate`
里的 n-gram prompt-lookup 已整体抽离为 `NgramDrafter`，Engine 不再包含任何
投机算法代码。

```
Engine::generate (runtime, L2)
  ├── prefill: Model::forward(prompt, pos)
  └── spec_on（-spec true 强制开启 + 模型 supports_speculative + drafter 就绪）
        └── spec::SpeculativeDecoder::generate(target, *drafter, args)
              ├── drafter.begin/observe（DFlash 注入目标特征）
              ├── drafter.draft(ctx, room)              # 起草候选
              ├── target.forward_all(cands, pos, k)     # 批量验证（模型内快照）
              ├── verify（greedy argmax 前缀匹配）→ acc / bonus
              ├── target.restore_state(emitted)         # 状态回退
              ├── drafter.observe(accepted)/accept       # 草稿器状态对齐
              └── bonus/correction → target.forward → 下一轮
```

### 接口与职责

| 文件 | 职责 |
|---|---|
| `types.h` | `Method{Ngram,Mtp,DFlash,DFlash2}`、`Config`、`Context` |
| `target.h` | `Target`：目标模型的唯一抽象（`forward` / `forward_all` / `save_state` / `restore_state` / 可选特征出口） |
| `model_hooks.h` | `ModelHooks`（L3 钩子基类）+ `MtpHead` / `DFlashBackend` / `DFlash2Backend` / `SelectorLattice` |
| `drafter.h` | `Drafter` 生命周期接口（`init/begin/observe/draft/accept/reset`）与工厂 |
| `decoder.h/.cpp` | `SpeculativeDecoder`：与算法无关的 draft→verify→accept/bonus 循环、统计、零接受冷却 |
| `ngram_drafter.h/.cpp` | n-gram prompt-lookup（原 `Engine::lookup_draft` 逐位迁移） |
| `mtp_drafter.h/.cpp` | MTP 链式起草（多级头逐级 / 单头复用） |
| `dflash_drafter.h/.cpp` | DFlash 分块扩散起草（目标特征注入 + 噪声块 + 行 1..n-1 读取） |
| `dflash2_drafter.h/.cpp` | DFlash2 = DFlash 块 + selector lattice 游走（含置信度截断 / 贪心回退） |

- **模型侧只暴露计算原语**：`Model::spec_hooks()` 返回 `spec::ModelHooks*`
  （默认 `nullptr`）。钩子包括 `mtp_n_heads()/mtp_head(i)`、
  `dflash_backend()/dflash2_backend()`、`last_hidden()`（MTP 输入）与
  `last_layer_inputs()`（DFlash 目标特征）。模型不实现任何 draft/verify
  调度，**不实现钩子时 n-gram 仍可用**；显式 `-spec_type mtp|dflash|dflash2`
  且钩子不可用时 Engine 加载失败（不静默降级），`auto` 按钩子优先选择
  `dflash2 > dflash > mtp > ngram`，初始化失败回退 ngram。
- **Target 适配器**：`Engine` 内的 `ModelTarget` 把 `Model` 接到
  `spec::Target`；`SpeculativeDecoder` 与四种 Drafter 只依赖 `Target` /
  `ModelHooks`，不 include `models/` 或 `runtime/`（`ci/check_layers.py`
  新增 `spec_no_upward_includes` hard 规则守住依赖方向）。
- **强制开启与 greedy 无损契约**：`-spec` 默认 `false`；设为 `true` 时
  **强制**走投机解码并以 greedy 验证（采样参数 `temp/top_k/top_p/seed/
  repeat_penalty` 一律失效、不施加重复惩罚）。模型不满足
  `supports_speculative()`（如无 `forward_all`/状态快照、CUDA 状态驻显存）
  时加载显式失败（不静默降级）。`forward_all` 失败必须
  `restore_state(0)` 后继续；接受候选遇停止符/`max_new`/`max_ctx` 立刻
  收敛，不吞停止符、不越过上限。统计与 trace 日志保持既有口径
  （`spec: active=true` / `spec: draft k=` / `spec: verify k= accepted=`），
  `GenStats.spec_active/spec_turns/spec_accepted` 透传 `/health`。
- **参数**：`Params::speculative`（`-spec`，默认 `false`）、
  `Params::spec_type`（`-spec_type`，默认 `auto`）与 `-spec_draft_len`。

### 四种草稿算法

| 算法 | 适用模型 | L2 侧行为 | 模型钩子 |
|---|---|---|---|
| `ngram` | 所有支持 `forward_all` 的模型 | 深 n-gram prompt-lookup：从 `ngram_max` 到 `ngram_min` 匹配当前尾部 gram 的更早出现并取其历史续写；未命中零开销 | 无 |
| `mtp` | 带 MTP 头的模型（DeepSeek-V3 风格） | 从目标 `last_hidden` 与最后 token 出发逐级调用 `MtpHead::step(pos, h, token)`，argmax 得候选并传递 `next_hidden`；多头逐级、单头复用 | `MtpHead` + `last_hidden` |
| `dflash` | 带 DFlash 草稿模型的模型（Muse Glimmer 等） | `observe` 把目标选定层特征注入草稿 KV；`draft` 构造 `[last, MASK×(n-1)]` 噪声块做非因果块前向，读第 1..n-1 行 argmax（可按 `dflash_min_prob` 截断） | `DFlashBackend` + `last_layer_inputs` |
| `dflash2` | DFlash2 草稿模型 | 同一个噪声块改由 `run_block` 输出 selector lattice（每位置 top-k 候选 + 转移打分）；L2 从锚点开始按转移 argmax 逐位置游走，支持置信度截断；lattice 非法时回退块 logits 贪心 | `DFlash2Backend` + `last_layer_inputs` |

DFlash/DFlash2 的块覆盖绝对位置 `[pos-1, pos-1+n)`（第 0 行为已提交锚点，
第 r 行预测 `pos-1+r`），因此候选从 `pos` 开始，与 `forward_all` 的验证
起点对齐。草稿模型自身的层结构（含 DFlash2 的 grouped conv、selector
头）由 `DFlashBackend` 实现承担，L2 不感知权重格式。

### 测试

`unittests/test_speculative.cpp` 用确定性 `MockTarget`（周期 token 序列 +
与真实模型一致的 `forward_all`/`restore_state` 快照语义）覆盖：

- n-gram 查找（最长后缀、截断、无命中、上下文下限）；
- `SpeculativeDecoder` 无损性（对比逐 token greedy，含停止符 / `max_new` /
  `max_ctx`）、`forward_all` 失败回退、零接受冷却；
- MTP 多头逐级 / 单头复用、缺少钩子显式失败；
- DFlash 目标特征按位置注入（重复/缺失/断档）、噪声块构造与候选截取、
  置信度截断；
- DFlash2 lattice 游走（转移优先、`top_k`/`max_draft`、置信度截断）、
  非法 lattice 回退 DFlash 贪心；
- 工厂/名称解析。

端到端 `bash tests/run_tests.sh` 继续用 tiny 模型检查 `--spec true/false`
逐位一致与 trace 中 `spec: active/draft/verify` 真实发生。

## 新增后端（以 CUDA 为例）

后端选择是**编译期开关 + 启动期一次性选定**，运行时不按算子能力动态派发。

1. **编译期**：`duma/CMakeLists.txt` 的 `LHM_BUILD_CUDA`（AUTO 检测 nvcc）
   与 `LHM_BUILD_METAL` 决定编译哪些设备源码；目标平台缺失时
   `duma/src/*_gemv_stub.cpp` 提供返回失败的桩实现，保证模型层仍可链接。
2. **注册与能力探测**：后端在静态初始化时向 `BackendRegistry` 注册工厂
   （`create()` 内检查设备是否可用）。`Engine::load` 的 `-device auto`
   用 `available_backends()` 按 cuda > metal > cpu 选名字，再构造
   `duma::Context(name)`；各模型 `init` 用 `KernelTable::probe(name)` 探测
   一次能力（`BackendCapability`），显式指定不可用后端时加载失败并报错，
   不终止进程。
   **后端契约**：设备驻留后端（`device_resident`，即 CUDA）只有实现了设备
   执行器的架构能用（`Model::has_device_executor()`，当前 Qwen3.5 系列与
   Gemma4）。
   其余架构在 `-device auto` 下会被跳过并打日志说明，显式 `-device cuda`
   直接加载失败——不存在「要了 GPU、实际悄悄跑 CPU」的静默降级；模型
   `init` 里还会再断言一次同样的契约。
   **注册器只做能力探测**：`Backend::dispatch` / `OpCode` / `duma::Graph`
   这套通用张量抽象服务于 duma 自身的单测、benchmark 与 smoke，不参与
   模型推理的算子派发——实现 `duma::Backend` 并不等于接入新后端。
3. **真正需要补齐的派发点**（已收敛为「注册 N 个 kernel +
   1 个 backend 描述」；`ModelBase` 的 `metal_gemv_/cuda_gemv_` 布尔开关
   已删除）：
   - `duma/include/duma/kernel_table.h` 的 `KernelTable`：一张
     `OpType × BackendKind → {KernelFn, Capability}` 表是唯一派发源。
     在 `src/kernels/kernels_<backend>.cpp` 静态注册需要的 OpType 实现
     （host 全 12 个，CUDA 12 个——`Extension` 在后端表里只有一条
     通用 trampoline，转发到 L3 描述符的 `kernel / device_kernel`），
     并**显式声明
     `KernelCapability::snapshot_safe`**——默认 false（fail-closed），
     漏声明的算子会让 `supports_speculative()` 自动为假；
     （`kernels::Call` 携带图/节点/上下文/后端/设备视图/失败标记），无需修改模型层；
   - `BackendCapability`：在 `KernelTable::probe()` 里声明新后端的
     `available / weights_ready / gemv_dtypes` 与两个**路径形态位**
     `device_resident / graph_capture`（前者=权重与状态驻设备内存，后者=
     支持整图录制；二者与设备是否在位无关，由路径设计决定），并在
     `register_weights()` 里补一次权重注册/上传；`src/kernels/fused_backend.cpp`
     的 `gemv_dispatch`（L3 的 MoE 专家投影也复用同一入口）与
     `src/kernels/kernels_host.cpp` 的 `gemv2_dispatch / gemm_dispatch`
     按能力做设备路由，失败显式落回 CPU；`ModelBase::wgemv*` 只保留 CPU
     参考 kernel；模型层需要的设备加速（Metal 的 MoE 融合回调、CUDA 的
     PLE 预计算）也只从 `kernels/fused_backend.h` 的中性接口获取，
     `ci/check_layers.py` 的 `model_no_backend_include` 保证
     `src/models/**` 不出现 `duma/cuda_* / duma/metal_*`；
   - `duma::MemoryPlane` 的设备镜像 / 共享内存注册，以及
     `kernels::DeviceView` 中对应的设备指针绑定（随 Plan 冻结）；
   - `duma/src/<backend>/` 下的 kernel 与桩文件里的同名签名。
4. **已实现的后端**：
   - CPU：`lhm::ops` + `ModelBase::wgemv` 的标量/AVX2 内核，行为基准；
     `duma/src/cpu/` 的 `OpCode` 参考内核（duma 单测与 benchmark）与
     `lhm::ops` 共用唯一一份 L0 数学 `duma::ref`（`duma/reference_ops.h`），
     作为跨后端数值 golden；重复的 CPU 数学实现已合并；
   - Metal：只加速量化 gemv（`gemv_q4k / gemv_q6k / gemv2_q4k`），其余算子
     在统一内存的共享缓冲上由 CPU 执行，无 H2D/D2H；duma 的
     `MetalBackend::dispatch` 未实现的 `OpCode` 回落 `cpu::ops_cpu`；
   - CUDA：`duma/src/cuda/`，`cuda_gemv` 量化 gemv、`cuda_forward`
     归一化/SwiGLU/残差/DeltaNet、`cuda_attention` 单 token attention
     （KV 写入与打分拆成两个 kernel，避免跨 block 竞态）；整图在加载期
     录制为 CUDA Graph，持久状态全驻显存。
5. **KernelTable 与执行计划**：`duma::KernelTable` 用整数 op id
   与 `BackendKind` 索引，不反向依赖图 IR；`src/kernels/kernel_call.h` 把
   `OpType` 映射成 op id，并提供 `kernels::Plan`。两个 Executor 在 `load_weights`
   末尾调用 `freeze_executor_plans()` 一次性解析整图为函数指针数组，运行期只按
   节点下标取值，`capture()` 的 capture 内不做任何表查询。缺 kernel 时
   加载期直接失败，不静默兜底。两层能力位分工明确：`BackendCapability`
   描述「后端路径」（`available / weights_ready / gemv_dtypes` + 路径形态
   `device_resident / graph_capture`），`KernelCapability.snapshot_safe`
   描述「单个算子能否参与状态快照」。`Executor::device_backed()` /
   `supports_graph()` 是执行器自我描述（L1 接口默认 false，由 L2 设备
   执行器改真），模型层不据它做路径选择，而是先查能力位再决定装哪个
   执行器；`supports_speculative()` 按「图算子 × 后端」的
   `snapshot_safe` 推导（KernelTable 是唯一派发源，默认 false → 漏声明自动关闭）。
6. CUDA 实现要点：权重整体上传显存（主机 mmap 指针按区间换算为显存偏移，
   不做逐张量登记）；设备 kernel 失败**显式报错**，不回退主机计算；warp 内
   归约的 `__shfl_down_sync` 步长必须从 16 起（不得从 `kThreads/2` 起，
   shfl 不跨 warp，越界会重复累加）。

## 新增模型（以 Qwen3.5 为例）

1. 在 `src/models/<family>/` 实现继承 `lhm::ModelBase` 的类（`ModelBase` 提供
   WMat 零拷贝权重、`dequant_row`/`wgemv`/`wgemv_multi`/`wgemm`、
   `parallel_for` 张量并行、CPU 预算等通用能力）。
   必须实现：`init`（读超参、分配持久状态）、`load_weights`、
   `forward`（返回最后一个位置的 logits）。
2. 覆盖 `parse_config`（可选）：默认实现（`model.cpp`）解析各架构通用键
   （hidden/layers/heads/vocab/rope/rms_eps/arch 等）；架构特有键与推导
   （如 Qwen3.5 的 hybrid linear-attention 超参）由各模型自己覆盖解析。
   Engine 先按 lmf 的 `arch` 键建模型实例，再调 `model->parse_config()`。
3. **emit 层布局 IR**（必做）：`load_weights` 末尾调用 `build_compute_graph()`，
   经 `GraphBuilder` 为 decode 单 token 追加节点（RMSNorm / Gemv / Gemv2 /
   AttentionDecode / DeltaNetStep / SwiGLU / ResidualAdd / LMHead），每个节点
   带 typed attrs 与 `StateRef`；最后 `finalize()` 统一校验。持久状态（KV
   cache、递推状态）仍由层对象持有，IR 里只声明 id/kind/规模。**本架构特有
   的 fused 算子**（不是跨架构复用的通用原语）走 `add_extension(...)`，
   不要往 `OpType` 里加枚举。
4. **注册模型特有算子**（模型特有算子才需要）：在
   `src/models/ops/ext_ops.cpp` 定义 `ExtensionOp` 描述符（`name / lower /
   check_shapes / min_inputs / min_outputs / inplace / state_kind / kernel /
   device_kernel / clone_params / dump_attrs`）并用
   `builder.add_extension(desc, ins, outs, &params, state_ref)` 落节点；
   `lower` 必须给出 L0 `OpCode` 投影，`dump_attrs` 必须稳定（golden 依赖），
   `clone_params` 用 `clone_as<T>` 深拷贝。需要设备加速时只 include
   `kernels/fused_backend.h`，不在模型层出现后端符号。
5. **设备状态**（可选，按需）：`init_device_state()` 把逐层 host 源数据填成
   `duma::StateSpec`（命名 region 列表）交给 L0 `StateManager::init()` 一次性
   分配/上传/清零；每个 region 必须给 `host_init` 或 `zero_init`，
   语义角色（rope 表 / pos / 每 token 上传）用 `StateRole` 标注。
   再从管理器的命名视图把设备指针填进 `kernels::DeviceView`，随
   `kernels::Plan` 在 load 期冻结并 `capture_decode_graph()` 录制整图。
   region 名字要在三处保持一致——`init_device_state` 的声明、
   `capture_decode_graph` 的 `StateZeroSpan` 切片、`reset_state` 的清零名单；
   不一致时 `discard_trial / clear_state` 会返回 false 并记 ERROR。
   新模型不需要自己写显存分配、上传或 capture 生命周期。
6. `forward` 只做「按图逐 token 递推」：CUDA 走 `graph_forward_cuda`，其余走
   `graph_forward`；不留手写逐层后备。需要投机解码时 `forward_all` 逐 token
   复用同一张图并快照递推状态（`save_state` / `restore_state`）。
7. 在 `model_registry.cpp` 注册架构名：
   ```cpp
   ModelRegistry::instance().add("<arch>", [] {
       return std::unique_ptr<Model>(new MyModel());
   });
   ```
8. 转换工具把 HF 权重名写入 lmf（模型内按名取权重），`lhm-lmf-inspect` 排障。

## 约束与约定

- C++17；构建产物只生成于项目目录内（`build/`）。
- 所有文件生成/删除仅限本项目目录。
- duma 的 `Tensor` 通过 `make_shared` 创建（`enable_shared_from_this`），
  `const Tensor&` 传参下 Context 内部用 `mut()` 辅助获取可变指针。
- **已图化的模型只有计算图一条执行路径**：Qwen3.5 系列不保留手写逐层
  forward / 逐层 CUDA Graph / CPU 手写 attention、deltanet 步骤；新增优化
  一律落在图节点与执行器上（host kernel 或 device kernel），不做旁路实现。
  Gemma4 / Qwen4 也已全部图化（各自 `build_compute_graph` + `graph_forward`，
  无手写 `step`），它们同样只能用 `lhm::ops` / `duma::ref` 里的算子拼装，
  不允许再出现第三份逐层数学。
- **持久状态单设备**：KV cache 与递推状态要么全在主机（host 执行器），
  要么全在显存（CUDA 执行器，由 L0 `StateManager` 独占管理），禁止混用；
  CUDA 图执行期间不得插入主机计算。
- **CPU 数学同源**：标量 / 逐行数学（`rmsnorm_*`、`silu`、`softmax_row`、
  `rope_*`、`swiglu_chunk`、`l2norm_row`）只能写在
  `duma/include/duma/reference_ops.h`。委托方包括：融合 host kernel
  （`src/models/ops/ops.cpp`）、OpCode 参考 kernel（`duma/src/cpu/`）、手写
  forward 的模型（仅 Qwen3.5-VL 视觉塔，见 docs/multimodal.md）与采样器
  （`src/sampling/sampler.cpp`）。各层只保留形状校验、广播、并行分片与融合
  策略；**任何"顺手抄一份 max/exp/求和"都算违规**——同一数学分叉出两份，
  golden 只能证明其中一份。设备 kernel（Metal / CUDA）是各后端的独立实现，
  用跨后端 golden（`test_backend_golden`）对齐到这份参考。
- **不支持的能力必须显式失败**：图未构建、设备 kernel 失败、设备状态初始化
  失败都直接报错或整体降级到 host 执行器，不做"部分状态在 CPU"的静默兜底。
- 日志统一用 `LHM_*`（spdlog）；用户可见交互输出（REPL 提示符、cli 模型信息）
  例外。
