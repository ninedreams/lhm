# lmf 二进制格式规范与设计文档

lmf（lhm model format）是为**本地推理**专门设计的模型容器：目标是让单个
`.lmf` 文件在本地（无网络、无 HF hub、无散落配置）独立完成
「加载模型 → 分词 → 推理」全流程。所有多字节整数小端序。

格式版本号紧跟 magic（u32），当前为 **1**（唯一格式，无历史版本）。
三个核心设计：

1. **内嵌 tokenizer**：tokenizer.json / tokenizer_config.json 作为资产
   （asset）打进模型文件，本地部署不再需要配套分词器文件，模型即自洽；
2. **多模态权重同文件保存**：文本（`model.*`）与视觉（`visual.*`）等
   组件的权重、超参保存在同一个 lmf 中，由 `components` 元数据声明；
3. **量化友好**：张量条目显式记录字节数 `size`，数据 32 字节
   对齐，绝对偏移零拷贝 mmap，块量化 dtype 为一等公民。

## 1. 文件布局

```
[magic "LMFU" 4B][version u32 = 1][n_tensors u64][n_kv u64][n_assets u64]   头部 32B
[KV 元数据表]                n_kv 个条目
[资产表]                     n_assets × (key_len u32 | key | len u64 | offset u64)
[资产数据区]                 各资产 blob 连续存放，首 blob 32B 对齐
[张量条目 0][pad 32B 对齐][张量 0 数据]
[张量条目 1][pad 32B 对齐][张量 1 数据]
...
```

- 头部 32 字节固定；`n_tensors` / `n_kv` / `n_assets` 由写入端回填。
- KV 表与资产表必须先于任何张量条目写入（`add_kv` / `add_asset` 全部
  在 `add_tensor` 之前——流式单遍写入约束）。

## 2. 元数据部分

### 2.1 KV 条目

```
key_len u32 | key (UTF-8) | type u32 | value
```

| type | 名称 | value 编码 |
|------|------|-----------|
| 0 | STRING | len u64 + bytes |
| 1 | INT | i64 |
| 2 | FLOAT | f64 |
| 3 | BOOL | i64（0/1） |
| 4 | ARRAY_STRING | n u64 + n × (len u64 + bytes) |
| 5 | ARRAY_INT | n u64 + n × i64 |
| 6 | ARRAY_FLOAT | n u64 + n × f64 |

约定键（lhm-safetensors2lmf 写入）：

| 键 | 含义 |
|----|------|
| `arch` | 架构名，如 `qwen3.5`（模型注册表键） |
| `source` | 生成工具，如 `lhm-safetensors2lmf` |
| `model.<config.json 键>` | 文本（语言模型）超参，多模态的 `text_config` 展平到此前缀 |
| `vision.<键>` | 多模态视觉编码器超参（`vision_config` 展平） |
| `components` | ARRAY_STRING，声明文件内组件，如 `["text", "vision"]` |
| `multimodal` | BOOL，是否为多模态模型 |
| `quant` | 量化类型/策略标记（lhm-quantize 工具写入，如 `q4_k_m`） |

### 2.2 资产表与资产数据区

```
表条目：key_len u32 | key (UTF-8) | len u64 | offset u64（绝对偏移）
数据区：[blob 0 @ 32B 对齐][blob 1]...
```

标准资产键：

| 键 | 内容 |
|----|------|
| `tokenizer.json` | HuggingFace 分词器完整 JSON |
| `tokenizer_config.json` | 分词器配置（chat template 等） |

读取端通过 `asset_data()` 拿 mmap 内零拷贝指针，`read_asset()` 拷出；
资产**不随 KV 表急切加载**——lmf_inspect / lhm-quantize 等只读元数据的工具
不会为 7MB 的 tokenizer 付出解析/内存代价，推理引擎按需读取。

**为什么这样设计**：tokenizer.json 本质是 UTF-8 JSON 文本，直接塞进
KV 表（STRING 类型）也能工作，但 KV 表在 `open()` 时被完整解析进内存，
且所有 KV 值都会驻留；单独的资产区让"热元数据"（超参，几十项）与
"冷大对象"（分词器，MB 级）分离，open 保持 O(元数据) 而非 O(文件)。
对本地场景，这同时实现单文件自包含：拷走一个 .lmf 即可推理。

## 3. 数据部分：张量条目

```
name_len u32 | name | ndims u32 | dims[ndims] i64 | dtype u32 | size u64 | offset u64
```

- `offset` 是张量数据的**绝对文件偏移**（相对文件开头），读取端 mmap 后
  直接跳转，零拷贝。
- `size` 是张量数据的**显式字节数**（随条目落盘）：工具不需要了解
  任何 dtype 的块布局即可拷贝/跳过张量（对新增量化 dtype 前向兼容）。
- 数据起点按 32 字节对齐；条目与数据之间用零填充补齐。
- `dtype`：0=F32，1=F16，2=I32，3=I64，4=U8，5=BF16；8=Q8_0，9=Q4_0，
  10..15=K-quant（见下），16=FP8（块缩放 E4M3FN，34 字节/32 元素）。
- 源权重 dtype（lhm-safetensors2lmf 输入）：F32 / F16 / BF16 / FP8
  （`F8_E4M3`、`F8_E5M2`）。`-dtype` 默认 `auto`：源是什么类型就落盘
  什么类型（F32→f32、F16→f16、BF16→bf16、FP8→fp8，整数类原样透传）；
  也可显式指定 `f32` / `f16` / `bf16` / `fp8` 统一输出（fp8 会先解到
  f32 再按块量化重编码；2D 以上张量行宽非 32 整数倍时跳过量化并告警）。
- 多分片转换按文件**逐个打开、逐张量流式**读写：内存峰值仅取决于
  单个最大张量，与分片数量无关。

**多模态张量命名空间**（与 `components` 对应）：

| 前缀 | 组件 | 转换规则（lhm-safetensors2lmf） |
|------|------|------------------------------|
| `model.*` | 文本/语言模型 | `model.language_model.*` 剥外层前缀 |
| `visual.*` | 视觉编码器 | `model.visual.*` → `visual.*` |
| `lm_head.*` 等 | 输出头等顶层模块 | 原样 |

多模态模型（如 Qwen3.5 VL）的视觉权重**全部保留在同一个 lmf 文件中**：
文本推理引擎只读取 `model.*` 而忽略其余命名空间，代价为零；未来多模态
运行时从同一文件加载 `visual.*`，无需二次转换或额外文件。量化工具对
`visual.*` 同样适用（视觉编码器多为 f16 友好结构，可按需跳过或量化）。

## 块量化 dtype（集中量化标准）

块量化标准定义在 `src/quant/quant.{h,cpp}`（全项目唯一实现，工具写、模型读同源）。

**基础块量化**（block=32，ggml 兼容）：

| dtype | 块布局 | 字节/块 |
|-------|--------|---------|
| Q8_0 (8) | `fp16 scale d (amax/127) + int8[32]` | 34 |
| Q4_0 (9) | `fp16 scale d (amax/-8) + u8 nibble[16]`（低 4 位=偶下标） | 18 |

**K-quant**（super-block=256 = 16 sub-block x 16 元素，自研编码，
完整数学定义见 `src/quant/quant.h` 头注释）：

| dtype | 块布局 | 字节/块 | 误差界 |
|-------|--------|---------|--------|
| Q2_K (10) | `fp16 d + 16x4-bit scales + 2-bit LSB 位流` | 74 | maxamax/3 |
| Q3_K (11) | 同上，3-bit 位流 | 106 | maxamax/7 |
| Q4_K (12) | 同上，4-bit 位流 | 138 | maxamax/15 |
| Q5_K (13) | 同上，5-bit 位流 | 170 | maxamax/31 |
| Q6_K (14) | 同上，6-bit 位流 | 202 | maxamax/63 |
| Q8_K (15) | `fp16 d + int8[256]` | 258 | maxamax/127 |

**混合策略**（lhm-quantize 工具按张量名逐张量选择）：
- `qX_k_s`：`v_proj`/`down_proj`（敏感层）提 1 档，其余基准类型 X
- `qX_k_m`：敏感层提 2 档；档位序 Q2_K < ... < Q6_K < Q8_K
- 纯类型：`q4_k`、`q8_0` 等不加区分地量化所有大张量

- 尾块不足整块时补零填充，字节数仍按完整块计（`lmf_tensor_nbytes`）。
- 量化工具：`tools/quantize`（可执行文件 `lhm-quantize`，`lhm-quantize <in.lmf> <out.lmf> -q <类型|策略> [-min_elems 4096]`），
  小张量（< `-min_elems`）保持 f32/f16 不量化。

## 读写实现

- 写：`lhm::LmfWriter`（`src/lmf/lmf.h` + `src/lmf/lmf.cpp`），流式写入、
  头部计数回填；`add_asset()` 内嵌资产（须在 `add_tensor()` 之前）。
- 读：`lhm::LmfReader`，mmap 只读；`tensor_data(name)` / `asset_data(key)`
  返回 mmap 内指针（零拷贝），`read_asset(key)` 拷出资产。
- 校验/排障：`lhm-lmf-inspect`（打印 KV、资产表、张量表）。
- 转换：`tools/safetensors2lmf`（可执行文件 `lhm-safetensors2lmf`；HF 目录 → lmf，自动内嵌 tokenizer、
  展平多模态超参、保留 vision 权重）。
- 量化：`tools/quantize`（可执行文件 `lhm-quantize`；透传资产与 KV，逐张量改写 dtype）。
- 版本：格式唯一（version=1）；`version` 不符时读取端直接拒绝。

## 设计分析：元数据与数据部分为什么这样划分

lmf 的物理顺序是 **头部 → 元数据（KV）→ 资产表/资产数据 → 张量条目
与数据交错**，本质是一条"由冷到热"的梯度：

1. **头部定长 32B**：magic + version + 三个计数。读取端一次 `read`
   即可完成格式判定与后续各区段的规模预算（reserve / 校验），
   无需先扫全文件。
2. **KV 元数据表紧跟头部**：模型超参只有几十项、几 KB，始终驻留在
   文件最前面，mmap 后极大概率落在同一两个 page 内，`open()`
   一次顺序解析完成。KV 与资产分离使这一区段保持"小而热"。
3. **资产区在 KV 之后、张量之前**：tokenizer 等大对象不参与 KV 的
   急切解析，只在有人调用 `asset_data/read_asset` 时才被触碰
   （mmap 按需缺页）。放在张量区之前是因为写入端流式约束——
   所有元数据必须先于第一个张量条目落盘，读取端才能顺序解析。
4. **张量条目与数据交错（而非集中表+集中数据区）**：
   - 写入端只需一遍流式扫描（`add_tensor` 追加写），转换 4B 级模型
     时无需在内存里缓存张量表或二次 seek；
   - 每个条目自带绝对 `offset` + 显式 `size`，读取端 mmap 后
     `data_base + offset` 直接得到零拷贝指针，条目解析与数据访问
     解耦；
   - 32 字节对齐满足 SIMD 反量化内核的访存对齐要求，也便于
     未来 mmap 粒度/大页优化。
5. **量化友好的三个具体设计**：
   - **显式 `size` 字段**：若字节数需由读取端按 dtype 布局推导，
     dtype 一旦演进（新增 K-quant、未来 MoE/专家布局），旧工具
     全部失效。lmf 把字节数随条目落盘，lhm-quantize/lmf_inspect 等
     工具可对**未知 dtype** 的张量原样拷贝/跳过——量化链路对
     新 dtype 前向兼容；
   - **逐张量独立 dtype**：混合量化策略（`qX_k_s`/`qX_k_m`、
     敏感层保精度）天然落地，同一文件内 f16/q4_k/q6_k 共存，
     量化与反量化以张量为单位，无全局状态；
   - **绝对偏移 + 尾块补零**：量化写盘直接 `data_base + offset`
     追加，反量化内核对块尾 padding 的约定固定
     （`lmf_tensor_nbytes`），工具与模型同源。
6. **本地优先（local-first）**：单文件自包含（权重+超参+分词器）、
   零拷贝 mmap、无外部依赖与网络请求，是 lmf 区别于 safetensors
   （权重容器，配置/分词器散落）与 gguf（元数据强大但无内嵌
   tokenizer 资产的懒加载设计）的定位差异。
