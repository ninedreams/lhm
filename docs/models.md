# lhm 支持的模型与推荐参数

本文档记录 lhm 支持的模型架构，以及每个模型**经过实测验证的合适采样参数**。
命令行/服务端参数默认值以本文档为准（`lhm-cli` 与 `lhm-server` 统一），
修改默认值前必须先在真实模型上按本文档流程实测。

---

## 1. Qwen3.5（qwen3.5）

### 1.1 模型概况

| 项目 | 值 |
|---|---|
| 架构名（arch） | `qwen3.5` |
| 注意力结构 | 混合架构：full-attention 层 + Gated DeltaNet 线性注意力层（`lin_attn_interval=4`） |
| think 模式 | 支持（`-think` 开启；默认关闭） |
| 常用权重 | Qwen3.5-4B（f16 / q8_0 / q4_k_m 量化版） |
| tokenizer | Qwen2Tokenizer，内嵌于 lmf（248320 vocab） |

chat 模板要点（与官方 `chat_template` 一致，lmf 内嵌 asset 为准）：

- think 关闭（默认）：assistant 段预填空 think 段（`<think>` + "\n\n" + `</think>` + "\n\n"），模型视思考已结束直接输出正文；
- think 开启：预填 think 开标签，模型先输出思考段再输出正文；
- 模型可能在正文外包一层 `<output>...</output>` 标签（训练格式的一部分），
  正常采样参数下极少出现。

### 1.2 推荐采样参数（实测验证）

Qwen3.5 官方对不同模式的推荐值，也是 **lhm 的默认值**：

| 模式 | temperature | top_p | top_k | 说明 |
|---|---|---|---|---|
| 非思考（默认） | **0.7** | **0.8** | **20** | lhm-cli / lhm-server 默认值 |
| 思考模式（`-think`） | 0.6 | 0.95 | 20 | 官方推荐，lhm 暂未单列默认 |
| greedy（`-temp 0`） | 0 | - | - | 确定性输出，投机解码生效路径 |

> **为什么默认 top_p=0.8 / top_k=20（而不是更宽的 0.95/40）：**
> 实测，Qwen3.5-4B q4_k_m 在 `temp 0.7 + top_p 0.95 +
> top_k 40` 下会低概率命中采样退化模式——模型输出空的
> `<output>\n</output>`（7 个 decode token 全为格式标签，无正文），
> 且单进程多轮对话中一旦命中会连续命中。将分布尾部收窄到官方
> 推荐的 top_p=0.8 / top_k=20 后，多轮 + 多种子（42/43/44/45）压测
> 全部正常。**根因是采样参数与模型不匹配，不是引擎缺陷**（temp=0
> greedy 在两种参数下均正常，chat 模板与官方逐字对照一致）。

其他参数默认值：`-max_new_tokens 2048`（cli 与 server 请求缺省）/`max_tokens 2048`（web 默认）、
`-ctx 0`（默认未指定：`-fit_ctx` 默认开启，按内存预算自适应 ctx 长度；显式设 >0 则为固定上限）、
`-seed 42`（0 = 不定）、
投机解码 `-spec` 默认关；设为 `true` 时强制开启（greedy 验证，采样参数
`temp/top_k/top_p/seed/repeat_penalty` 失效；模型不支持投机或 CUDA 后端
持久状态驻显存、主机侧快照不可用时加载显式失败）。

### 1.3 启动示例

```sh
# cli 对话（默认参数即推荐参数）
./build/bin/lhm-cli -m models/qwen3.5-4b-q4_k_m.lmf

# 指定非默认采样（例如思考模式）
./build/bin/lhm-cli -m models/qwen3.5-4b-q4_k_m.lmf \
    -think -temp 0.6 -top_p 0.95 -top_k 20

# server（局域网访问）
./build/bin/lhm-server -m models/qwen3.5-4b-q4_k_m.lmf \
    -device cpu -reserve_cpus 1 --host 0.0.0.0
```

### 1.4 已知注意事项

- **温度过高（≥0.8）会放大退化概率**：即使 top_p/top_k 正确，
  `temp 0.8` 下模型仍可能重开 think 段或输出格式标签，保持 0.7。
- **`-reserve_cpus`**：cpu 后端建议预留 1~4 核给系统，避免解码线程
  与系统调度争抢。
- **多轮对话**：server 每请求自动重置引擎状态（含 DeltaNet 递推状态），
  cli 每轮独立单轮对话；二者均无跨轮状态污染。

### 1.5 采样参数推荐

| 场景 | temperature | top_p | top_k | 说明 |
| --- | --- | --- | --- | --- |
| 代码、数学、抽取、事实问答 | 0.1～0.3 | 0.9～0.95 | 不设置 / 40 | 优先准确，少发散 |
| 摘要、客服、严谨问答 | 0.4～0.6 | 0.9 | 不设置 | 稳定自然 |
| 普通对话、助手 | 0.6～0.8 | 0.9～0.95 | 不设置 / 40 | 最常用平衡 |
| 创意文案、故事、头脑风暴 | 0.8～1.2 | 0.95～0.99 | 60～100 | 更多多样性；>1.2 容易胡言 |
| 确定性输出、分类 | 0（greedy） | 1.0 | 关闭 | 固定优先 |

---

## 2. Gemma4（gemma4）

### 2.1 模型概况

| 项目 | 值 |
| --- | --- |
| 架构名（arch） | `gemma4` |
| 实现文件 | `src/models/gemma/gemma4.{h,cpp}` |
| 注意力结构 | 混合注意力层（`layer_types`）：sliding_attention（window 512 + `rope_local_theta`）+ full_attention（全局因果 + `rope_theta` + partial RoPE） |
| KV cache | 跨层共享（YOCO）：最后 `num_kv_shared_layers` 层只有 q_proj，读同类型最近非共享层的 KV cache |
| LM head | tied embedding（`embed_tokens^T x`）+ `final_logit_softcapping`（tanh 截断） |
| think 模式 | 不支持（无 `-think`） |
| 常用权重 | google/gemma-4-E2B-it（f16 / q8_0 / q4_0 / q4_k_m 量化版） |
| tokenizer | SentencePiece-▁ 风格（normalizer 把空格替换为 ▁，byte fallback 用 `<0xXX>` 词元），由 Tokenizer 自动探测 |

chat 模板要点（canonical chat template 简化版，无工具/思考）：

- `<bos><|turn>user\n{text}<turn|>\n<|turn>model\n`（`build_chat_prompt`
  自动套用，对话直接输入文本即可）；
- PLE（per-layer embedding）每层输入向量由 `per_layer_model_projection`
  归一化后与 `embed_tokens_per_layer[token]` 相加、经 per-layer gate 调制后
  投回 hidden。

### 2.2 推荐采样参数（实测验证）

Gemma4 官方推荐值，也是 **lhm 的默认值**：

| 模式 | temperature | top_p | top_k | 说明 |
| --- | --- | --- | --- | --- |
| 非思考（默认） | **0.7** | **0.8** | **20** | lhm-cli / lhm-server 默认值 |
| greedy（`-temp 0`） | 0 | - | - | 确定性输出，投机解码生效路径 |

### 2.3 启动示例

```sh
# cli 对话（默认参数即推荐参数）
./build/bin/lhm-cli -m models/gemma4-e2b-it-q4_k_m.lmf

# greedy / 确定性输出
./build/bin/lhm-cli -m models/gemma4-e2b-it-q4_k_m.lmf -temp 0

# server（局域网访问）
./build/bin/lhm-server -m models/gemma4-e2b-it-q4_k_m.lmf \
    -device cpu -reserve_cpus 1 --host 0.0.0.0
```

### 2.4 已知注意事项

- **`-min_elems` 保护 PLE 小张量**：量化时小于该阈值（默认 4096）的
  小张量（norm / gate / PLE embedding 等）跳过量化、保持原 dtype，对
  Gemma4 这类带大量逐层小向量的模型尤其重要；
- **plain RMSNorm**：Gemma4 的 norm 是 `x*rsqrt(mean(x²)+eps)*w`，
  与 Qwen3.5 的 Gemma 式 (1+w) 约定不同，移植/排障时勿混淆；
- **attention scale = 1.0**：Q/K per-head RMSNorm 已隐式处理缩放，
  排障时不要额外除 `sqrt(hd)`；
- **多轮对话**：server 每请求自动重置引擎状态，cli 每轮独立单轮对话，
  二者均无跨轮状态污染；
- **后端支持：cpu / metal**。Gemma4 目前只有 host 内核，没有设备执行器：
  `-device auto` 在有 CUDA 的机器上会跳过 cuda（日志说明原因），显式
  `-device cuda` 直接加载失败——不存在"要了 GPU 实际跑 CPU"的静默降级。

---

## 3. Qwen4（qwen4）

### 3.1 模型概况

| 项目 | 值 |
| --- | --- |
| 架构名（arch） | `qwen4`（llama.cpp `qwen4exp`，Qwen3.8-Flash-Next） |
| 实现文件 | `src/models/qwen/qwen4.{h,cpp}` |
| 残差结构 | 超连接（hyper-connections）：`hc_mult` 条并行残差流取代所有层 norm 与 final norm；块输出经 `2*sigmoid(inject)` 权重 scatter 回各流 |
| 注意力结构 | full-attention 层（q 每 head `[q\|gate]` 交织 + per-head q/k RMSNorm + partial RoPE + sigmoid 输出门）与 linear-attention 层（Gated DeltaNet，**z 门为 sigmoid**）交替 |
| 稀疏注意力 | QSA：`index_qk_proj` lightning indexer → 块池化 top-k（`top_k/ratio`）选 cell + 尾块全保 → 只对选中 cell 打分；无 indexer 权重时退化为稠密因果注意力 |
| FFN | MoE（softmax router → top-k 重归一 → 专家 SwiGLU 加权和 + shared expert 的 `sigmoid(gate·x)` 标量门）或 dense SwiGLU |
| PLE | 单层 n-gram 哈希嵌入替换该层残差流：key/value 投影 → 逐流 grouped RMSNorm + signed-sqrt sigmoid 门 → `norm_conv` → 膨胀可分离因果卷积（`dil=ngram`）+ silu |
| 执行路径 | 计算图（与 Qwen3.5 / Gemma4 同一套 `HostGraphExecutor` 与 kernel 表） |
| 后端支持 | cpu / metal（无设备执行器：`-device cuda` 显式失败，`auto` 跳过 cuda） |
| 自动化覆盖 | `unittests/test_qwen4.cpp`（7 例：配置/图生成/交织 qkvz 投影/logits/prefill≡逐 token/确定性）+ `ci/golden/graph_qwen4_f32.txt` |
| 验证状态 | **代码已落地，未做权重实测**（本机无 Qwen4 权重）；语义按 llama.cpp 参考实现重建，待权重到位后按 `docs/qwen4_verify_checklist.md` 逐条核对 |

### 3.2 推荐采样参数

沿用 Qwen3.5 的默认档（同一套 tokenizer 家族与推理栈），权重到位后需
按官方 model card 实测校准：

| 模式 | temperature | top_p | top_k |
| --- | --- | --- | --- |
| 非思考（默认） | 0.7 | 0.8 | 20 |
| greedy（`-temp 0`） | 0 | - | - |

### 3.3 已知注意事项

- **不要套用 Gemma 式 norm**：超连接 grouped norm（`hc_norm`）、q/k
  norm、PLE/indexer norm 是 (1+w) 语义（`rmsnorm_eps` 内置 +1），只有
  Qwen4 的 gnorm 在各使用处显式处理；
- **z 门是 sigmoid**：这是与 Qwen3.5 GDN 的唯一数值差异，改代码时勿按
  Qwen3.5 的 silu 处理；
- **beta/alpha 行序**：单次投影输出为 `[beta(nv) | alpha(nv)]`，所以
  `DeltaAttrs` 里 `b_off = 0`、`a_off = nv`；
- **交织 qkvz**：权重按 `qkvz` 原始行序存放，`perm` 做逐通道行号间接
  寻址（图里体现为 `MatAttrs::row_perm`），qkv 段与 z 段各一次投影。

---

## 4. Qwen3.8（qwen3.8 / qwen38_vl）

### 4.1 模型概况

| 项目 | 值 |
| --- | --- |
| 架构名（arch） | `qwen3.8`（纯文本）/ `qwen38_vl`（带视觉塔，Qwen3.8-27B 转换产物）；别名 `qwen3_8` / `qwen38` / `qwen3.8-vl` / `qwen3_8_vl` |
| 实现文件 | 与 Qwen3.5 共用 `src/models/qwen/qwen35.{h,cpp}`、`qwen35_vl.{h,cpp}`（HF 架构名同为 `Qwen3_5ForConditionalGeneration` / `model_type=qwen3_5`） |
| 注意力结构 | 混合架构：64 层 dense，每 4 层一个 gated full-attention（24 Q / 4 KV，head_dim 256，partial RoPE 0.25，per-head q/k RMSNorm + `[q\|gate]` sigmoid 输出门），其余为 Gated DeltaNet（16 K / 48 V heads，key/value dim 128，conv kernel 4） |
| MLP | dense SwiGLU（intermediate 17408，`tie_word_embeddings=false`） |
| 视觉塔 | 27 层 ViT（hidden 1152 / 16 heads / intermediate 4304 / patch 16 / temporal 2 / spatial_merge 2 / out_hidden 5120） |
| think 模式 | 支持（`-think` 开启；默认关闭） |
| tokenizer | Qwen2Tokenizer，内嵌于 lmf（248320 vocab）；`chat_template.jinja` 作为 lmf asset 内嵌 |

与 Qwen3.5-4B 的配置差异：

- `model.output_gate_type`：Qwen3.8-27B 显式写 `"swish"`（等价 Qwen3.5 的
  silu 缺省）；`"sigmoid"` 为 Qwen4 语义。图 IR 中体现为
  `DeltaNetStep` 的 `a=zs=0/1`；
- `model.partial_rotary_factor` 0.25（head_dim 256 只旋转 64 维）；
- 内嵌 `chat_template.jinja` 含 `reasoning_effort` 变量：thinking 开启时
  在 user 段前追加 `Reasoning effort is set to xhigh...` 系统段（缺省
  xhigh，与官方模板 `reasoning_effort|default('xhigh')` 一致）；thinking
  关闭时不追加。旧 lmf 无该 asset 或模板不含该变量时提示词保持 Qwen3.5
  原样。

### 4.2 推荐采样参数

官方 model card / `generation_config.json`（temperature 1.0 / top_k 20 /
top_p 0.95，`eos_token_id=[248046, 248044]`）：

| 模式 | temperature | top_p | top_k | 说明 |
| --- | --- | --- | --- | --- |
| 非思考（Instruct，默认） | **0.7** | **0.80** | **20** | lhm-cli / lhm-server 默认值 |
| 思考模式（`-think`） | 1.0 | 0.95 | 20 | 官方推荐 |
| greedy（`-temp 0`） | 0 | - | - | 确定性输出 |

### 4.3 转换

`safetensors` 目录直接量化（`detect_arch` 依据
`text_config.output_gate_type` 区分为 `qwen38_vl`，并把
`chat_template.jinja` 内嵌为 asset）：

```sh
./build/bin/lhm-safetensors-quantize \
    ~/.lhm/models/sources/modelscope/qwen3.8-27b \
    ~/.lhm/models/qwen3.8-27b-q4_k_m.lmf -q q4_k_m
```

Qwen3.8-27B q4_k_m 产物：1199 张量 / 16.12 GiB（视觉塔行宽不整除
Q4_K 超块 256 的张量按既有规则降级为 Q4_0 或保持原 dtype）。

### 4.4 自动化覆盖

- `unittests/test_qwen38.cpp`（7 例：注册别名 / swish 与 sigmoid 配置
  解析 / 图 IR `zs=0|1` / logits 有限性 / prefill≡逐 token /
  reasoning_effort 提示词分支）；
- `tests/make_tiny_qwen38.py` 生成 `tests/tiny_e2e/tiny_qwen38.lmf` 与
  `tiny_qwen38_sigmoid.lmf`；
- `ci/golden/graph_qwen38_f32.txt`。

### 4.5 验证状态

- 转换：Qwen3.8-27B 18 分片 safetensors → q4_k_m lmf 成功（1199 张量）；
  arch 识别为 `qwen38_vl`，`chat_template.jinja` /
  `preprocessor_config.json` / `video_preprocessor_config.json` asset
  均已内嵌；
- 端到端生成：真实权重生成验证待补（本次会话运行环境终端调度故障，
  未能完成 CLI/服务端推理）。

---

## 5. 新增模型的登记要求

接入新模型时，在本文档追加一节，必须包含：

1. 架构名与结构特点（注意力类型、是否支持 think 等）；
2. **官方推荐的采样参数**（thinking / non-thinking / greedy 三档）；
3. 真实权重实测记录：默认参数下多轮 × 多种子压测输出质量；
4. 与官方 chat 模板的对照结论（预填序列逐字比对）。
