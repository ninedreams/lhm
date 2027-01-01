# Benchmark 说明

本文档覆盖三件事：**业界当前怎么测 LLM 推理**、**lhm 自己的基准是什么**、**怎么跑与怎么维护这些基准**。CI 门禁的命令细节见 `docs/ci.md`，构建开关见 `docs/build.md`。

> 业界部分资料检索时间：2026-12-15。基准套件与框架版本迭代很快，正式引用时请同时记录版本 / commit / 驱动 / 模型 hash。

---

## 1. 业界基准现状

### 1.1 四层评测体系

| 层 | 代表工具 | 回答的问题 |
|---|---|---|
| L1 标准合规 | **MLPerf Inference**（最新一轮 v6.1，2026-09-16 发布结果） | 在统一模型、数据、精度与 SLA 下，不同平台是否可比、是否达标 |
| L2 引擎/内核微基准 | **llama.cpp `llama-bench`**、`bench_one_batch`、自定义 GEMM/STREAM | prefill / decode 各自瓶颈在哪，是否打到算力或带宽上限 |
| L3 在线服务基准 | **vLLM `vllm bench serve/throughput`**、**SGLang `bench_serving`**、**TensorRT-LLM `trtllm-bench`** | 不同并发 / 请求速率下 TTFT、TPOT/ITL、E2EL、req/s、output tok/s 的权衡曲线 |
| L4 黑盒产品/API | **Artificial Analysis** | 云端模型与供应商的「智能—速度—成本」权衡 |

### 1.2 MLPerf Inference：场景与指标

MLPerf 用 **LoadGen 控制请求注入方式**，把「性能」拆成若干场景，每个场景有明确主指标与尾延迟约束：

| 场景 | 请求注入 | 主指标 |
|---|---|---|
| Offline | 一次性提交全部 query，最大化批处理 | samples/s 或 **token throughput**，无单请求尾延迟约束 |
| Server | 按泊松到达模拟在线服务 | 满足 P99 延迟 SLA 下的最大 QPS / 吞吐 |
| Interactive | 低延迟交互（v5.0 起引入，v6.1 扩展） | 更严格的 TTFT / TPOT 约束 |
| SingleStream | 上一 query 完成才发下一个，单请求 | 延迟（常报 P90） |
| MultiStream | 每个 query 含固定样本数 | 延迟（常报 P99） |

提交分 **Closed / Open**：Closed 要求模型与参考实现数学等价、精度达到指定比例（如 405B 的 99%），保证结果可比。

LLM 负载的典型 SLA（用作量级参照，不是 lhm 的目标值）：

| 负载 | 场景 | 约束 |
|---|---|---|
| Llama 3.1 405B（v5.0，128K 上下文，平均输入/输出约 9400/680 token） | Server | P99 TTFT = 6s，P99 TPOT = 175ms；Offline 报 token throughput |
| Llama 2 70B Interactive（v5.0） | Interactive | P99 TTFT = 450ms，P99 TPOT = 40ms（25 tok/s/user） |
| Llama 3.1 8B（v5.1） | Server / Interactive | 2s TTFT + 10 tok/s/user / 0.5s TTFT + 33 tok/s/user |
| DeepSeek-R1（v5.1） | Server | TTFT 2s，12.5 tok/s/user（P99），输出可达约 20K token |

v6.1 的变化说明评测重心：**10 个 Datacenter + 6 个 Edge 基准**，新增端到端 RAG（嵌入→检索→重排→LLM 的多模型流水线）与 Edge Agentic Inference（多轮、上下文增长）；GPT-OSS 的 Interactive 场景开始支持投机解码；记录 30 家提交方、120 个系统，超过半数使用新的 API-centric harness（后续由 MLPerf Endpoints 承接数据中心场景）。

### 1.3 框架自带 benchmark 的口径

**llama.cpp `llama-bench`**：内核/引擎级微基准，报告 `pp`（prompt processing/prefill tok/s）与 `tg`（text generation/decode tok/s），默认 `-r 5` 次重复、给 mean ± stddev，支持 `-o json|csv|markdown` 等结构化输出。官方明确说明**不含 tokenization 与 sampling 时间**，且 `tg` 是逐 token 调用 `llama_decode` 后立即同步的纯 decode 口径；因此 `pp` 不等于用户侧 TTFT，`tg` 不等于服务吞吐。必须用 Release 构建（断言/未优化/sanitizer 会触发性能警告）。

**vLLM `vllm bench serve`**：客户端视角的服务基准，核心指标：

```
TPOT   = (E2E latency - TTFT) / (output_tokens - 1)
TTFT   = 首个流式 token 到达 - 请求发出
ITL    = 相邻流式输出 chunk 的间隔
E2EL   = 提交请求 - 最后一个 token
output token throughput = 总输出 token / benchmark duration
request throughput      = 成功请求数 / benchmark duration
```

报告 Mean / Median / P99，并额外给 total token throughput。**投机解码下 ITL 与 TPOT 会明显不同**：一个 chunk 可能含多个 accepted draft token，ITL 只记 chunk 间隔，而 TPOT 按输出 token 数摊销。

**SGLang / TensorRT-LLM**：`sglang.bench_one_batch`（单静态 batch，可分 prefill/decode stage profiling）、`bench_offline_throughput`、`bench_serving`（TTFT/ITL/TPOT/E2E、accept_length、retokenized token 数）；`trtllm-bench throughput|latency` 给出 request throughput、total output/total token throughput、per-user/per-GPU tps、TTFT/TPOT、P50/P90/P95/P99 与 `--warmup`。

**Artificial Analysis**：黑盒云端评测，指标为 TTFT、Time to First Answer Token（推理 token 不计入答案）、Output Speed（含 TTFT 与推理 token）、E2E Time、每 Intelligence Index 任务的耗时/成本；公开方法论中明确 TTFT 含网络延迟、受测试地点影响，并规定失败请求的处理与 token 计数口径。

### 1.4 统一指标与公式

```
E2E latency = queue + TTFT + Σ ITL_i ≈ TTFT + TPOT × (N - 1)
Decode tok/s/user = 1 / TPOT
Output throughput = 总输出 token / 测试时长
Total token throughput = (输入 + 输出 token) / 测试时长

FLOPs(GEMM)        = 2 × M × N × K
GFLOPS             = FLOPs / (sec × 1e9)
Effective BW(GB/s) = bytes_moved / sec
Arithmetic Intensity I = FLOPs / Bytes
P_attainable       = min(P_peak, BW_peak × I)     # Roofline
```

**Prefill**（矩阵×矩阵，compute-bound）主要看 TTFT / prefill tok/s；**Decode**（矩阵×向量，memory-bandwidth-bound）主要看 TPOT / ITL / decode tok/s。FP16/BF16 单 token decode 的 arithmetic intensity 约 1 FLOP/byte，远低于现代加速器的 ridge point，因此量化、减少权重/KV 流量比堆算力更有效；长 prompt 或大 batch prefill 才会进入 compute-bound。

### 1.5 业界公认的测量规范

1. **Release / 优化构建**，记录 OS、CPU/GPU、驱动、框架 commit、模型与量化 hash、精度、KV cache dtype。
2. **Warmup**：丢弃首次（JIT、频率爬升、CUDA Graph/autotune、KV pool 分配）；llama-bench 用 `-r 5`，TRT-LLM 用 `--warmup N`，serving 基准用独立 warmup / measurement window。
3. **重复采样**：内核微基准 ≥ 数十次并给 mean ± stddev；serving 每组并发跑足够长时间至稳态。差异小于波动幅度时不应宣布胜出。
4. **失败与异常单列**：timeout 不能当成功延迟；retokenized token 与服务端上报 token 不一致时两套都留；冷/热启动分开。
5. **呈现**：吞吐用均值，延迟用 P50/P90/P95/P99；同时给 TTFT、TPOT/ITL、E2EL；画 latency–throughput 曲线而不是报单点最优。

### 1.6 主要参考

- MLCommons, *MLPerf Inference v6.1 results*（2026-09-16）：https://mlcommons.org/2026/09/mlperf-inference-v6-1-results/
- MLCommons, *MLPerf Inference v5.0 Advances Language Model Capabilities for GenAI*：https://mlcommons.org/2025/04/llm-inference-v5/
- MLPerf Inference 文档 / 场景定义：https://docs.mlcommons.org/inference/
- llama.cpp `llama-bench` 参数与输出：`tools/llama-bench` README（llama.cpp 仓库）
- vLLM benchmarking CLI 指标定义：https://docs.vllm.ai/en/latest/benchmarking/cli/
- SGLang benchmark & profiling：https://sglang.org/zh/developer_guide/benchmark_and_profiling
- TensorRT-LLM `trtllm-bench`：https://nvidia.github.io/TensorRT-LLM/1.2.0/commands/trtllm-bench.html
- Artificial Analysis 性能方法论：https://artificialanalysis.ai/methodology/performance-benchmarking
- Roofline 与 LLM 推理性能模型（综述性资料，公式口径见 §1.4）

---

## 2. lhm 的基准体系

lhm 采用**三层**：算子微基准（可执行文件）→ 模型端到端基准（真实 4B 模型问答）→ CI 门禁（对照基线判定）。

| 层 | 实现 | 主要指标 |
|---|---|---|
| 算子/内核 | `lhm-bench-matmul`、`lhm-bench-duma-ops`、`lhm-bench-cuda` | GFLOPS/MFLOPS、Melem/s、MB/s、ms、内存池复用率 |
| 模型端到端 | `ci.py model`，Qwen3.5-4B × 量化 × 后端 × cli/server × 题集 | `median_tps`、`pass_ratio`、单题耗时、输出质量 |
| 门禁 | `ci/baselines.json` + `ci.py ops/model` | `at_least` / `at_most` 门槛、校准值、WARN/FAIL |

### 2.1 与业界口径的对照

| 我们的指标 | 业界近似 | 差异与注意 |
|---|---|---|
| cli/server 的 decode `token/s` | llama-bench `tg`、1/TPOT | 取自引擎统计块（cli 的 `[prompt … \| decode …]` / server 的 `/health.last_stats.gen_tps`），是引擎内部解码速率，**不含排队、网络、tokenization**；不能直接当端到端服务吞吐 |
| `median_tps`（组合内各题 tps 中位数） | per-user output throughput | 我们用中位数抗离群；业界常报 mean 与分位数 |
| `pass_ratio`（题目通过率） | MLPerf 的精度门（Closed Division 99%/99.9%） | 我们用乱码/复读/截断判据 + 单题超时，是**输出质量门**，不是任务准确率；没有 ROUGE/ExactMatch 之类打分 |
| `max_question_secs` | TTFT / TPOT 的 SLA | 单题端到端时间上限，不区分 prefill 与 decode |
| `matmul_512_gflops` / `gemv_4096x2560_mflops` | GEMM/STREAM 微基准、roofline | 只测算子，未标定硬件峰值带宽/算力，不做 roofline 分析 |
| `transpose_2d_1024_mb_s`、`buffer_pool_*_ms` | 有效带宽 / 内存分配开销 | 前者是有效 MB/s，后者是内存池复用率与总耗时 |
| best-of-3 取 `at_least` 最大 / `at_most` 最小 | warmup + 重复采样 + mean ± stddev | **口径偏乐观**：抗瞬时噪声但不反映方差；业界正式报告通常给均值与标准差 |

**当前没有覆盖的业界维度**：TTFT、ITL/TPOT 分布、P50/P99 尾延迟、并发 QPS / request-rate、latency–throughput 曲线、prefill 批量吞吐（主路径 `forward()` 仍逐 token 递推）、跨后端数值一致性 golden、能效/功耗。这是后续演进方向，不是已实现能力。

### 2.2 三个算子基准程序

均由 `benchmark/CMakeLists.txt` 在 `LHM_BUILD_BENCH=ON` 时构建，产物在 `build/bin/`。

#### `lhm-bench-matmul`（全后端 GEMM）

- 遍历 `available_backends()`；每个后端跑 `{128³, 50 iters}` 与 `{512³, 10 iters}` 两组，先 `ctx.matmul` 一次 warmup。
- 计算 `2·M·K·N·iters / elapsed / 1e9` → GFLOPS；后端不可用打印 `skipped`。
- 输出列：`backend M K N GFLOPS`。**CI 只解析 `512 512 512` 行**，映射为 `<backend>/matmul_512_gflops`。

#### `lhm-bench-duma-ops`（CPU 参考 kernel，9 项）

固定 `Context("cpu")` 与 `std::mt19937 rng(42)`，通过 `ctx.backend()->dispatch(OpCode::…)` 调用 duma CPU kernel，输出 `op / ms / throughput`：

| 输出项 | 形状 / 重复次数 | throughput 口径 |
|---|---|---|
| `gemv 4096x2560` | (4096,2560)@(2560,)，rep=200 | Mflop/s = `2·M·K/ms/1e3` |
| `matmul 512^3` | 512³，rep=1 | Mflop/s（与 `lhm-bench-matmul` 的 GFLOPS 是两个不同指标） |
| `rmsnorm 4096x2560` | rep=50 | Melem/s |
| `silu 1M` / `softmax 1M` / `add 1M` | 1<<20 元素，各 1 次 | ms |
| `copy f32->f16 1M` | 1<<20 元素，1 次 | ms |
| `transpose_2d 1024^2` | 8×8 分块，rep=20 | MB/s = `2·n²·4 / MiB / sec` |
| `buffer pool 256KB` | 10000 次 alloc/free | 复用次数 / 总次数 |

形状不是随机的：`hidden=2560`、投影行 4096/2560 对应 Qwen3.5-4B 的 decode 权重投影。**注意**：这里走的是 `duma::cpu::ops_cpu` 的 OpCode 粒度参考实现；它与真实推理主路径 `lhm::ops` 的 fused kernel 共用唯一一份 L0 数学 `duma::ref`（`duma/include/duma/reference_ops.h`），因此数值可互为 golden，但形状校验、广播、线程池分片仍各自定义。这个 benchmark 衡量 duma 抽象层内核的回归（也是 CPU 参考数学的回归），不等价于端到端算子性能。

#### `lhm-bench-cuda`（CUDA 专用）

- `Context("cuda")` 的 matmul：128³ / 512³ / 1024³，各先 warmup 一次。
- 量化 gemv：`cuda_gemv` API，权重随机字节填充（Q4_K/Q6_K/Q8_K，cols=2560，rows=4096/2560，rep=200），**只测吞吐、不验证数值正确性**；另有融合双矩阵 `gemv2` 与 batch prefill `gemm`（batch 16/64/256）。
- 无 CUDA 时全部打印 skipped 并正常退出。CI 从输出行尾数值取最小，记为 `cuda/cuda_gemv_min_gflops`；`baselines.json` 的 `cuda` 段目前为空，因此**该指标在 CUDA 机器上会产生 WARN「无基线」**，需要 `ops --update-baseline` 校准。

### 2.3 判据（`ci/baselines.json`）

算子门槛按 `(backend, metric)` 判定，`direction=at_least`（越大越好）/ `at_most`（越小越好，指标名以 `_ms` 结尾的自动归此类）。`--update-baseline` 用实测值留 `tolerance.ops_headroom_pct=25%` 余量写回。当前门槛：

| backend / metric | direction | limit |
|---|---|---|
| cpu/matmul_512_gflops | ≥ | 18.6 |
| cpu/gemv_4096x2560_mflops | ≥ | 1690.0 |
| cpu/matmul_512_mflops | ≥ | 20160.0 |
| cpu/rmsnorm_4096x2560_melem_s | ≥ | 755.0 |
| cpu/transpose_2d_1024_mb_s | ≥ | 13910.0 |
| cpu/silu_1m_ms | ≤ | 3.3 |
| cpu/softmax_1m_ms | ≤ | 5.9 |
| cpu/add_1m_ms | ≤ | 0.8 |
| cpu/copy_f32_f16_1m_ms | ≤ | 0.4 |
| cpu/buffer_pool_256kb_ms | ≤ | 0.9 |
| metal/matmul_512_gflops | ≥ | 153.8 |
| cuda/* | — | 空，待校准 |

模型基准判据：`model.default`（`min_decode_tps=1.0`、`max_question_secs=600`、`min_pass_ratio=0.6`、`max_tokens=512`），被 `model.backends.<name>` 覆盖（cpu 1.0/600/512、metal 4.0/240/512、cuda 15.0/90/512），再被 `model.per_model.<模型名>` 覆盖（大模型输出更长：muse-glimmer-1.5-30b / qwen3.8-27b / gemma4-26b-a4b-it 均为 3072，gemma4-e2b-it 1024；CI 同时以 `-ctx 8096` 固定约 8K 上下文减少 KV 内存），再乘 `quant_tps_factor`（q4_k_m=1.0、q6_k_m=0.7、q2_k_m=1.6…），最后被 `model.calibrated[模型名][backend][quant]` 的实测值整体覆盖。题目通过需同时满足乱码/复读/截断三判据与单题超时；组合通过需 `median_tps ≥ limit` 且 `pass_ratio ≥ 0.6`。

### 2.4 已知限制

- `duma` 后端抽象/参考 kernel 不参与真实推理主路径，算子基准只能挡住参考实现的回退，挡不住主路径算子改动。
- `lhm-bench-cuda` 的量化权重是随机字节，只测吞吐不校验结果；无 CUDA 单测与跨后端数值一致性测试。
- 部分 CPU 算子只测 1 次、无显式 warmup，靠 CI 层 best-of-3 抗噪；没有标准差报告。
- 无 TTFT/ITL/P99、无并发与 QPS、无 prefill 批量图、无 roofline 峰值标定。
- 实测 `metal/q6_k_m ≈ 1.70 tok/s`，比 `q4_k_m ≈ 8.0` 慢约 4.7 倍，已按实测校准门槛，根因未查。

---

## 3. 如何测试 benchmark

### 3.1 构建

```sh
# 方式一：手工（同 docs/build.md）
cmake -S . -B build -DLHM_BUILD_BENCH=ON -DLHM_BUILD_TESTS=ON \
      -DLHM_BUILD_TOOLS=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j

# 方式二：交给 CI 的 build 阶段（首次会自动 configure，参数同上）
python3 ci/ci.py build
```

**务必用 RelWithDebInfo/Release**：Debug、断言开启或 sanitizer 构建下的算子数据没有参考意义（与 llama-bench 的 Release 要求同理）。

### 3.2 直接跑算子基准

```sh
./build/bin/lhm-bench-matmul      # 全后端 GEMM GFLOPS
./build/bin/lhm-bench-duma-ops    # CPU 9 项参考 kernel
./build/bin/lhm-bench-cuda        # CUDA matmul + 量化 gemv/gemv2/gemm（无 GPU 自动跳过）
```

本机（Apple Silicon，cpu+metal，RelWithDebInfo）实测示例：

```
$ ./build/bin/lhm-bench-matmul
backend           M          K          N       GFLOPS
cpu             128        128        128        31.25
cpu             512        512        512        25.52
metal           128        128        128        16.98
metal           512        512        512       315.63

$ ./build/bin/lhm-bench-duma-ops
op                                     ms     throughput
gemv 4096x2560                      8.699       2410.77 Mflop/s
matmul 512^3                        9.399      28560.38 Mflop/s
rmsnorm 4096x2560                   9.652       1086.35 Melem/s
silu 1M                             1.647
softmax 1M                          2.957
add 1M                              0.382
copy f32->f16 1M                    0.217
transpose_2d 1024^2                 0.399       20039.2 MB/s
buffer pool 256KB                   0.428          9999 reuse / 10000 alloc
```

单次运行只是**采样**，不构成判定；判定由门禁完成。

### 3.3 跑算子门禁（推荐）

```sh
python3 ci/ci.py ops --tier mid                    # best-of-3 + 逐项对照基线
python3 ci/ci.py ops --tier mid --ops-samples 5    # 机器负载波动大时加大采样
python3 ci/ci.py mid --only ops                   # 等价：只跑 ops 阶段
python3 ci/ci.py full --dry-run                    # 先看矩阵与题数，不执行
```

`judge_ops` 会跑 `lhm-bench-matmul` / `lhm-bench-duma-ops`（有 cuda 时加 `lhm-bench-cuda`）N 次，解析成 `(backend, metric)` 后对 `at_least` 取多次最大值、`at_most` 取最小值，再逐项比门槛。本机实测输出：

```
[ok  ] ops        cpu/gemv_4096x2560_mflops     2419.110 >= 1690.000 (best/3)
[ok  ] ops        cpu/transpose_2d_1024_mb_s   20498.400 >= 13910.000 (best/3)
[ok  ] ops        metal/matmul_512_gflops        315.260 >= 153.800 (best/3)
汇总: PASS=12 FAIL=0 SKIP=0 WARN=0 INFO=0  报告 .../ci/out/report.md
```

两类情况记 **WARN** 不算通过：采到数值但基线未定义；基线已定义却本次没采到（后端不可用或 benchmark 跳过）。原始输出在 `ci/out/logs/bench_*.txt`，逐项结果与 metrics 在 `ci/out/report.json`。

### 3.4 跑模型端到端基准

```sh
# 默认（fast）：q4_k_m，2 题，auto 设备，cli + server
python3 ci/ci.py fast

# 单组合复测
python3 ci/ci.py model --tier mid --quant q4_k_m --clients cli --devices metal --questions 3

# mid / full 全矩阵（需 ~/.lhm/models 下有量化模型，或允许现场量化）
python3 ci/ci.py mid
python3 ci/ci.py full --allow-quantize
python3 ci/ci.py fetch --tier full --allow-quantize       # 先预置 9 种量化模型
```

模型、量化、后端、题数、题集、客户端都可配，详见 `docs/ci.md`。cli 客户端一次进程送 N 题再 `exit`，靠 stderr 统计块切分回答；server 走 `/v1/chat/completions` + `/health.last_stats`。

### 3.5 校准与维护基线

```sh
# 算子：把当前机器实测值写入 baselines.json（校准时强制只采 1 次，留 25% 余量）
python3 ci/ci.py ops --tier mid --update-baseline

# 模型：把某组合的 median tok/s 写入 calibrated（留 20% 余量）
python3 ci/ci.py model --tier mid --quant q6_k_m --clients cli --devices metal \
        --questions 5 --update-baseline
```

校准流程建议：**安静机器 → 先不加 `--update-baseline` 连跑 3~5 次看波动 → 再校准 → review `git diff ci/baselines.json` → 提交**。基线是跨机器共用的判据，不要用刚 build 完、有其他负载的瞬时值覆盖。

新增算子基准的最小步骤：

1. 在 `bench_duma_ops.cpp`（或 `bench_matmul.cpp`）加测量并打印可解析的行；
2. 在 `ci/ci.py` 的 `OP_MAP` / `parse_ops` 增加映射（指标名以 `_ms` 结尾自动视为 `at_most`）；
3. `ci/baselines.json` 加对应门槛，或用 `--update-baseline` 生成；
4. `python3 ci/ci.py ops --tier mid` 确认不再出现「无基线」WARN。

### 3.6 可复现实验规范（结合业界方法论）

**我们当前已做到**：RelWithDebInfo 构建；随机数据固定 seed（`lhm-bench-duma-ops` 42、`lhm-bench-cuda` 123/7/99）；`lhm-bench-matmul` / `lhm-bench-cuda` 每个形状有 warmup；CI 层 best-of-3；模型基准 greedy + 固定 `seed=42`，取 median；题集与量化系数版本化在 `ci/` 下；报告含 `generated_at`、profile、后端列表。

**跑正式对比时仍建议**：

- 关闭后台重负载，**不要刚 `cmake --build` 完立刻测**（曾出现 `transpose_2d` 从 ~20000 MB/s 掉到 11843 MB/s 的假失败）；必要时 `--ops-samples 5`。
- 记录机器、系统版本、后端（CPU 型号 / Metal / CUDA 驱动）、构建 commit、`baselines.json` 与 `config.json` 的 hash。
- 同一组合至少连跑 3 轮，看波动再下结论；**差异小于跨轮波动不要宣布性能提升/回退**。
- 变更判据时区分「性能真的回退」与「换机器/换编译选项导致口径变化」，用 `--update-baseline` 前先复核。
- 报告里同时写清指标口径（引擎 decode tok/s ≠ 服务 output throughput，`median_tps` 是中位数不是均值），避免与业界数字直接对比。

### 3.7 排障速查

| 现象 | 处理 |
|---|---|
| `lhm-bench-matmul: no backends` | 后端注册表为空，检查构建与 `lhm-duma-smoke` 输出 |
| 输出里某后端 `skipped` | 该后端不可用或构造抛异常；`--backends` 可覆盖探测结果做 dry-run |
| `[warn] 无基线（…）` | 新指标或新后端（如 cuda），跑 `ops --update-baseline` |
| `[warn] 本次未采集到指标` | 基线存在但本机没跑到该后端，属预期；不是性能回退 |
| `transpose` 等单项偶发 FAIL | 瞬时噪声，复跑或加大 `--ops-samples`，不要直接下调门槛 |
| 模型组合 SKIP | 缺量化模型，见 `docs/ci.md` 的模型获取链路 |
| CLI `gen_tps` 与手算不一致 | cli 统计块只统计 decode，不含 prompt 与进程启动；server 取 `/health.last_stats` |
