# lhm

本地大模型推理框架：结构更清晰、更易扩展、去冗余。

- **duma**：张量计算后端库，Backend 抽象 + CPU / Apple Metal / CUDA 实现（编译期开关，启动期选定）。
- **lmf**：自定义模型容器格式，`safetensors2lmf` 转换、`lmf_inspect` 排障。
- **Qwen3.5**：首批支持模型（Gated DeltaNet 线性注意力 + Gated Attention 混合层，GQA + q/k-norm + RoPE + SwiGLU），模型注册器工厂模式。
- **lhm-cli / lhm-server**：交互式 CLI 与 OpenAI 兼容 HTTP 服务（含 SSE 流式）。

## 快速开始

```sh
cmake -B build -DLHM_BUILD_BENCH=ON && cmake --build build -j
ctest --test-dir build               # 单元测试
bash tests/run_tests.sh              # 端到端（CLI + server API）
```

## 文档索引

`docs/` 下共 7 篇，按用途分组：

| 文档 | 内容 | 什么时候看 |
|---|---|---|
| [构建说明](docs/build.md) | 依赖与子模块、CMake 构建步骤与常用开关、ctest / 端到端测试、模型转换与使用 | 首次编译、增删构建开关 |
| [Qwen3.5-4B 完整流程](docs/qwen35_4b_walkthrough.md) | 下载权重 → `safetensors2lmf` 转 f16 → Q4_K_M 量化 → `lhm-cli` / `lhm-server` 运行的逐步走读 | 从零跑通第一个真实模型 |
| [架构与扩展指南](docs/architecture.md) | 总体结构与分层、数据流、计算图执行模型、新增后端 / 新增模型步骤、约束与约定 | 理解代码、做扩展 |
| [lmf 二进制格式规范](docs/lmf_format.md) | 文件布局、元数据 KV / 资产表、张量条目、块量化 dtype、读写实现与设计分析 | 改模型格式或量化实现 |
| [支持的模型与推荐参数](docs/models.md) | Qwen3.5 概况、实测推荐的采样参数与启动示例、新增模型的登记要求 | 调 temp / top_k / top_p、接新模型 |
| [CI/CD 流水线](docs/ci.md) | `ci/ci.py` 四档 `base / fast / mid / full`、配置与判据、模型获取与量化、完整参数表、报告与 Actions 集成 | 本地跑门禁、改 CI 判据 |
| [Benchmark 说明](docs/benchmark.md) | 业界基准（MLPerf / llama.cpp / vLLM 等）与指标口径、lhm 基准体系与判据、如何跑与校准基线 | 性能对比、调基线 |

推荐阅读顺序：`build` → `qwen35_4b_walkthrough` → `architecture` → `lmf_format` / `models` → `ci` / `benchmark`。

常用入口：`python3 ci/ci.py fast`（快速门禁）、`python3 ci/ci.py ops --tier mid`（算子基准门禁），完整参数见 `docs/ci.md` 与 `docs/benchmark.md`。
