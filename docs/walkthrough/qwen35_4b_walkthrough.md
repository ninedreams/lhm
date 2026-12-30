# Qwen3.5-4B 完整流程：下载 → 转换 lmf（Q4_K_M 量化）→ 运行

本文给出从零开始的完整流程：下载 Qwen3.5-4B 官方权重，转换为 lmf 格式并做
Q4_K_M 混合量化，最后用 `lhm-cli` / `lhm-server` 本地推理。

```
ModelScope/HF 下载      lhm-safetensors2lmf         lhm-quantize
Qwen3.5-4B 权重   ───►  f16 lmf（内嵌 tokenizer） ───►  Q4_K_M lmf   ───►  lhm-cli / lhm-server
      └─────────── lhm-safetensors-quantize（一步直达量化 lmf，免中间 f16） ──────────┘
```

---

## 0. 前置条件与构建

依赖均为 `thirdparty/` 下的 git 子模块（fmt / json / gflags / googletest /
spdlog），首次使用先拉全：

```bash
git submodule update --init --recursive
```

构建（macOS，Apple Silicon）：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j8
```

构建产物（`build/` 下）：

| 工具/程序 | 用途 |
|---|---|
| `lhm-safetensors2lmf` | HuggingFace safetensors → lmf 容器（自动内嵌 tokenizer） |
| `lhm-safetensors-quantize` | safetensors 直接量化成 lmf（一步到位，免中间 f16） |
| `lhm-quantize` | lmf 权重量化（Q8_0 / Q4_0 / K-quant 及混合策略） |
| `lhm-lmf-inspect` | 查看 lmf 元数据与张量表 |
| `lhm-cli` | 交互式命令行聊天 |
| `lhm-server` | OpenAI 兼容 HTTP 服务 |

> 所有工具使用 gflags 解析参数，`-flag` 与 `--flag` 等价，`--help` 查看全部选项。

---

## 1. 下载 Qwen3.5-4B 模型

方式 A：ModelScope（国内推荐）：

```bash
pip install modelscope
modelscope download --model Qwen/Qwen3.5-4B
# 默认下载到 ~/.cache/modelscope/hub/models/Qwen/Qwen3.5-4B
```

方式 B：HuggingFace：

```bash
huggingface-cli download Qwen/Qwen3.5-4B
```

下载完成后模型目录中应包含：

```
Qwen3.5-4B/
├── config.json                 # 模型结构配置（必需）
├── model-0000X-of-0000Y.safetensors   # 权重分片（支持多分片）
├── model.safetensors.index.json
├── tokenizer.json              # 分词器（会被内嵌进 lmf）
└── tokenizer_config.json
```

下文以 `MODEL_DIR` 指代该目录，例如：

```bash
MODEL_DIR=~/.cache/modelscope/hub/models/Qwen/Qwen3.5-4B
```

---

## 2. 转换为 lmf 格式（f16 中间产物）

`lmf` 是 lhm 的自包含模型容器：KV 元数据 + 张量表 + 资产区（内嵌
tokenizer.json / tokenizer_config.json）。**转换后单文件即可推理，不再需要散落
的 tokenizer 文件。**

```bash
./build/bin/lhm-safetensors2lmf $MODEL_DIR models/qwen3.5-4b-f16.lmf -dtype f16
```

说明：

- `-dtype f16`：输出张量 dtype 为 f16（推荐，体积约为 f32 的一半）。
- BF16 权重（Qwen3.5 官方即 BF16）会被自动展开为 f32 再压缩，无需手工处理。
- 转换器会自动内嵌 `tokenizer.json` 与 `tokenizer_config.json`。
- 多分片 safetensors 自动合并。

验证转换结果：

```bash
./build/bin/lhm-lmf-inspect models/qwen3.5-4b-f16.lmf
```

### 2.1 一步到位：直接从 safetensors 量化（免中间 f16）

不需要保留 f16 中间产物时，可用 `lhm-safetensors-quantize` 在转换阶段直接量化，
省一轮全量读写与磁盘占用：

```bash
./build/bin/lhm-safetensors-quantize $MODEL_DIR models/qwen3.5-4b-q4_k_m.lmf \
    -q q4_k_m -min_elems 4096
```

- 产物与「先 `lhm-safetensors2lmf` 再 `lhm-quantize`」语义等价，完成后直接跳到第 4 节运行；
- 常见可选参数：`-max_mem_mb 1024`（小内存机器流式量化）、`-keep embed_tokens`
  （指定张量不参与量化）、`-dtype f16`（未量化张量落盘类型，默认 `auto` 跟源类型）；
- 参数与策略说明详见 [docs/quantize.md §5.1](../quantize.md)。

---

## 3. 量化为 Q4_K_M（经 f16 中间产物）

`lhm-quantize` 在 lmf 之上做量化。Q4_K_M 是混合策略：基础 4-bit K-quant（Q4_K），
对精度敏感的层（`.v_proj` / `down_proj` / embedding / lm_head 等）提档到更高精度，体积与精度平衡最佳。

```bash
./build/bin/lhm-quantize models/qwen3.5-4b-f16.lmf \
                          models/qwen3.5-4b-q4_k_m.lmf \
                          -q q4_k_m
```

说明：

- `-q` 支持：`q8_0`、`q4_0`、纯 K-quant（`q2_k` ~ `q8_k`）、混合策略
  （`qX_k_s` 敏感层 +1 档、`qX_k_m` 敏感层 +2 档，顶档 Q8_K 封顶）。
- `-min_elems`（默认 4096）：小于该元素数的张量（norm / gate 等小张量）跳过
  量化，保持原 dtype，避免得不偿失的精度损失。
- 量化过程会透传内嵌 tokenizer，量化后的 lmf 仍是单文件自包含。
- 运行结束会打印量化统计（张量数、体积压缩比）。

检查最终产物：

```bash
./build/bin/lhm-lmf-inspect models/qwen3.5-4b-q4_k_m.lmf
```

Q4_K_M 产物约为 f16 的 1/3 体积（Qwen3.5-4B 约 2.5 GB 左右）。

---

## 4. 运行 lhm-cli（交互式聊天）

```bash
./build/bin/lhm-cli -m models/qwen3.5-4b-q4_k_m.lmf -device metal
```

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `-m` | （必填） | lmf 模型路径 |
| `-device` | `auto` | 推理设备：`auto`（cuda > metal > cpu 自动选择）/ `cpu` / `metal`（Apple GPU）/ `cuda`（NVIDIA GPU） |
| `-ctx` | 0 | 上下文长度（KV cache 上限）：0 = 未指定，默认配合 `-fit_ctx` 按内存自适应；显式设置则为固定值 |
| `-fit_ctx` | true | `-ctx=0` 时按内存预算自适应 ctx 长度（关闭则用模型原生上限） |
| `-temp` / `-top_k` / `-top_p` / `-seed` | 0.7 / 20 / 0.8 / 42 | 采样参数（推荐值，见 `docs/models.md`） |
| `-max_new_tokens` | 512 | 每轮最大生成 token 数 |
| `-log_level` | info | 日志级别 trace/debug/info/warn/error/critical |
| `-log_file` | 空 | 日志滚动文件路径（按天滚动） |
| `-log_max_files` | 7 | 滚动日志保留的最大天数（0 = 不限制） |

启动后进入 REPL，直接输入文本回车对话，`exit` 或 Ctrl-D 退出。

调排查障示例：

```bash
# 查看计算图构建信息（节点数 / 槽位 / 执行后端）与 CUDA Graph 录制结果
./build/bin/lhm-cli -m models/qwen3.5-4b-q4_k_m.lmf -log_level=info

# 逐 token 采样调试
./build/bin/lhm-cli -m models/qwen3.5-4b-q4_k_m.lmf -log_level=debug
```

> 注意：Qwen3.5 只保留计算图执行路径（见 `docs/architecture.md`），
> 不再提供逐层隐状态的 trace 输出；数值对齐排障请直接比对图节点输出。

---

## 5. 运行 lhm-server（OpenAI 兼容 HTTP 服务）

启动：

```bash
./build/bin/lhm-server -m models/qwen3.5-4b-q4_k_m.lmf -port 8080 -device metal
```

参数与 lhm-cli 相同（模型 / 后端 / 采样 / 日志），额外多一个 `-port`（默认 8080）。

服务监听 `127.0.0.1`，提供 OpenAI 风格接口：

**健康检查：**

```bash
curl http://127.0.0.1:8080/health
```

**Chat Completions（非流式）：**

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "介绍一下你自己"}],
    "max_tokens": 256
  }'
```

**流式（SSE）：**

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "写一首关于秋天的诗"}],
    "stream": true
  }'
```

流式输出为 OpenAI `chat.completion.chunk` 事件序列。服务为无状态模式：每个请求
重置 KV cache。

---

## 6. 日志

lhm 使用 spdlog 统一日志，六级 `trace / debug / info / warn / error / critical`，
默认 `info`，格式：

```
[2026-12-10 17:48:36.492] [info] [main.cpp:44] lhm-cli: ready (backend metal)
```

配置方式（仅命令行参数，gflags 默认 `log_level=info`、`log_file` 为空、
`log_max_files=7`）：

```bash
./build/bin/lhm-server -m model.lmf -log_level=debug          # 调整日志级别
./build/bin/lhm-server -m model.lmf -log_file=server.log      # 额外写入滚动文件
./build/bin/lhm-server -m model.lmf -log_max_files=14         # 保留最近 14 天
```

---

## 7. 常见问题

| 问题 | 处理 |
|---|---|
| `usage: ... -m model.lmf` | 没有传 `-m`，模型路径必填 |
| `no model registered for arch '...'` | config.json 的架构不在已实现列表（当前支持 Qwen3.5 lineage） |
| `http: cannot bind port` | 端口被占用，换 `-port` |
| 推理慢 | macOS 上用 `-device metal` 启用 Apple GPU 后端 |
| Metal 不可用 | 确认 Mac 有 Apple Silicon GPU；退回 `-device cpu` |
