# lhm

本地大模型推理框架：结构更清晰、更易扩展、去冗余。

- **duma**：张量计算后端库，Backend 抽象 + CPU / Apple Metal / CUDA 实现（编译期开关，启动期选定）。
- **lmf**：自定义模型容器格式，`lhm-safetensors2lmf` 转换、`lhm-quantize` 量化、`lmf_inspect` 排障。
- **lhm-cli / lhm-server**：交互式 CLI 与 OpenAI 兼容 HTTP 服务（含 SSE 流式）。
- **speculative**（L2 投机解码）：`src/speculative/`，与模型实现分离的 draft/verify 框架：`ngram` / `mtp` / `dflash` / `dflash2` 四种草稿器，模型只需实现 `forward_all` 与可选 `spec_hooks()`。
- **media**（多模态）：自研媒体解码库（PNG / JPEG / GIF / BMP / WAV / MP3 / MJPEG / MP4-MOV(H.264，解码走 thirdparty/openh264)）+ 多模态推理管线（L1 解码 → L2 通用管线 → L3 模型媒体塔）。CLI `/image` 等命令、server OpenAI content 数组、web 附件上传。

## 支持的模型

本项目只专注于 40B 以内参数的模型。

| 架构名（arch） | 模型 | 说明 |
|---|---|---|
| `qwen3.5` | Qwen3.5 | 混合架构：full-attention + Gated DeltaNet 线性注意力，支持 think 模式 |
| `qwen3.8` / `qwen38_vl` | Qwen3.8 | Qwen3.5 架构家族（`output_gate_type=swish`、partial RoPE、reasoning_effort 模板），支持 think 模式与视觉塔 |
| `gemma4` / `gemma4_text` | Gemma4 | 文本 / 多模态模型 |
| `muse_glimmer` | Muse Glimmer 1.5 | sliding/full 混合注意力 + NoPE + gated attention，支持 think 模式与视觉塔（图像 / 视频） |

详见 [支持的模型与推荐参数](docs/models.md)。

## 快速开始

```sh
cmake -B build -DLHM_BUILD_BENCH=ON && cmake --build build -j
ctest --test-dir build               # 单元测试
bash tests/run_tests.sh              # 端到端（CLI + server API）
```

## 文档索引

`docs/` 下共 9 篇核心文档 + `docs/walkthrough/` 模型流程（见文末）：

| 文档 | 内容 | 什么时候看 |
|---|---|---|
| [构建说明](docs/build.md) | 依赖与子模块、CMake 构建步骤与常用开关、ctest / 端到端测试、模型转换与使用 | 首次编译、增删构建开关 |
| [架构与扩展指南](docs/architecture.md) | 总体结构与分层、数据流、计算图执行模型、新增后端 / 新增模型步骤、约束与约定 | 理解代码、做扩展 |
| [lmf 二进制格式规范](docs/lmf_format.md) | 文件布局、元数据 KV / 资产表、张量条目、块量化 dtype、读写实现与设计分析 | 改模型格式或量化实现 |
| [量化标准与支持矩阵](docs/quantize.md) | 8 种量化 dtype 的块布局与数学定义、误差界、混合策略、工具参数、后端支持与已知坑 | 选量化档位、验量化产物、改量化实现 |
| [支持的模型与推荐参数](docs/models.md) | 实测推荐的采样参数与启动示例、新增模型的登记要求 | 调 temp / top_k / top_p、接新模型 |
| [多模态推理](docs/multimodal.md) | M1 媒体解码（自研 PNG / JPEG / GIF / BMP / WAV / MJPEG）→ M2 通用管线 → M3 模型媒体塔的三层设计、CLI `/image` 与 server content 数组、web 附件上传、视觉塔结构要点与测试 | 改动图片 / 音频 / 视频输入链路、接 VL 权重 |
| [CI/CD 流水线](docs/ci.md) | `ci/ci.py` 五档 `base / fast / mid / high / full`、配置与判据、模型获取与量化、完整参数表、报告与 Actions 集成 | 本地跑门禁、改 CI 判据 |
| [Benchmark 说明](docs/benchmark.md) | 业界基准（MLPerf / llama.cpp / vLLM 等）与指标口径、lhm 基准体系与判据、如何跑与校准基线 | 性能对比、调基线 |
| [性能基准](docs/performance.md) | 本机实测环境、算子基准、两模型各量化档位 decode tok/s 与关键观察 | 看实测成绩、选量化档位 |

推荐阅读顺序：`build` → `architecture` → `lmf_format` / `models` → `ci` / `benchmark` → `walkthrough/`（按需选模型）；改多模态链路先读 `multimodal`。

常用入口：`python3 ci/ci.py fast`（快速门禁）、`python3 ci/ci.py ops --tier mid`（算子基准门禁），完整参数见 `docs/ci.md` 与 `docs/benchmark.md`。

## 模型完整流程（docs/walkthrough/）

各模型「下载 → `lhm-safetensors2lmf` 转换 → `lhm-quantize` 量化 → `lhm-cli` / `lhm-server` 运行」的逐步走读；
每篇均给出一条 `lhm-safetensors-quantize` 一步直达量化 lmf 的快捷路径（免中间 f16）：

| 文档 | 模型 | 说明 |
| --- | --- | --- |
| [Qwen3.5-4B 完整流程](docs/walkthrough/qwen35_4b_walkthrough.md) | Qwen/Qwen3.5-4B | 从零跑通第一个真实模型 |
| [Gemma4 完整流程](docs/walkthrough/gemma4_walkthrough.md) | google/gemma-4-E2B-it | 含架构要点、chat 模板 |
| [Qwen3.5-VL 完整流程](docs/walkthrough/qwen35_vl_walkthrough.md) | Qwen3.5-VL | 多模态管线 + 视觉塔端到端走读 |
| [Muse Glimmer 1.5 完整流程](docs/walkthrough/muse_glimmer15_walkthrough.md) | Muse Glimmer 1.5 | sliding/full 混合 + NoPE + gated attention、ATEM 协议 |

其他模型不再示例。

## 开源协议

本项目采用 [Apache License 2.0](LICENSE) 开源；第三方依赖与参考实现的版权声明见 [NOTICE](NOTICE)。
