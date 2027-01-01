# CI/CD 流水线（ci/ci.py）

`ci/ci.py` 是 lhm 唯一的 CI 入口：**本地与 GitHub Actions 调用同一脚本、同一份配置、同一套判据**，避免「CI 一套、本地一套」。五档 `base / fast / mid / high / full` 由配置驱动，可在任意机器上单独跑某一档、某一阶段或某一个矩阵单元。

## 1. 组成与设计

| 文件 | 作用 |
|---|---|
| `ci/ci.py` | 流水线主体：构建、后端发现、四阶段执行、判定、报告、模型获取 |
| `ci/config.json` | 默认参数（`defaults`）、五档 profile（`profiles`）、参数组合（`param_cases`） |
| `ci/baselines.json` | 唯一判据源：算子门槛、模型基础判据 × 量化系数、实测校准值、容差 |
| `ci/questions_bench.json` | 基准题集，当前 30 题（中文 20 + 英文 10） |
| `ci/check_layers.py` + `ci/layers.json` | 分层冻结：依赖方向静态检查与现状违规基线（ratchet） |
| `ci/check_graph.py` + `ci/golden/` | 图结构冻结：`lhm-graph-dump` 输出逐行比对 golden |
| `tools/graph_dump/` | 打印任意 .lmf 的 decode 计算图稳定快照（不含指针地址） |
| `.github/workflows/ci.yml` | PR/push 快速门 + nightly/manual 重矩阵 |
| `ci/out/` | 报告与日志（已被 `.gitignore` 忽略） |

配置优先级：`config.json:defaults` → 所选 profile → 命令行覆盖。`--dry-run` 打印的就是最终生效矩阵。

算子/模型基准的指标口径、业界对照与测量规范见 `docs/benchmark.md`。

各档共用的四个阶段（`STAGES`）：

```
build  → ops → model → params
编译     算子   模型     参数组合
单测     基准   基准     组合验证
e2e
```

其中 `build` 阶段内含 cmake configure/build、`ctest` 与 `tests/run_tests.sh` 三部分。

## 2. 先决条件

- macOS（arm64 可直接测 Metal）、CMake ≥ 3.16、AppleClang ≥ 14、Python 3（仅标准库）。
- git 子模块已拉取（googletest 等），见 `docs/build.md`。
- 需要自动下载模型时安装 `huggingface_hub` 与 `modelscope`（提供 `hf` / `modelscope` CLI）；本机实测 `/Users/mac/env-python312/bin` 下可用。
- 基准模型：配置成列表并按本机内存/显存自动二选一（`ci/config.json`）：内存与显存均 `< memory_threshold_gb`（默认 24G，按 `max(RAM, VRAM)` 判定，macOS 统一内存按 RAM）**或设备探测到的后端只有 `cpu`（无加速器，不论内存多大）**，用 `models`（默认 `qwen3.5-4b` + `gemma4-e2b-it`，2B 级别名 `gemma4-2b`）；内存或显存任一 `>= 24G` 且存在加速器后端（metal/cuda）用 `models_large_memory`（`muse-glimmer-1.5-30b`、`qwen3.8-27b`、`gemma4-26b-a4b-it`）。**大模型档强制剔除 `cpu`**：即使 profile 的 `devices` 列表或 `--devices` 里写了 `cpu`，也只跑 `metal`/`cuda`（大模型 CPU 推理太慢，无意义）。量化文件放 `~/.lhm/models/`，若已手工备好可完全离线运行；没备好权重的模型整组记 SKIP，不影响其它模型。`--memory-gb` 可覆盖探测值，`--model-set small|large` 可强制模型集（`forced-small` / `forced-large`），`--model` 可点名任一模型集里的模型。

首次运行不需要预先 `cmake`：`ci.py` 的 `build` 阶段会自行 configure。

## 3. 快速开始

```sh
# 最常用：编译 + 单测 + e2e + cli/server 各 2 题
python3 ci/ci.py fast

# 编译 + 算子基准（benchmark/ 下三个 bench_* 程序，= build + ops）
python3 ci/ci.py benchmark

# 先看这次会跑什么，不执行
python3 ci/ci.py full --dry-run

# 只跑某一阶段 / 某一档的某一阶段
python3 ci/ci.py ops --tier mid
python3 ci/ci.py model --tier mid --quant q6_k_m --clients server --devices metal
python3 ci/ci.py params --tier full --param-cases spec_once,sampling_high

# 查看探测到的后端 / 准备模型
python3 ci/ci.py backends
python3 ci/ci.py fetch --quant q6_k_m
```

任何**正常执行**（非 `--dry-run` / `config` / `backends`）都会打印矩阵、逐项结果、汇总，并写报告；退出码仅在存在 `FAIL` 时为 1。

## 4. 五档矩阵

配置见 `ci/config.json:profiles`。各档 `devices` 是待跑设备类型列表（支持 `cuda` / `metal` / `cpu`），运行时按 `lhm-duma-smoke` 探测到的可用后端过滤，未探测到的类型跳过并记 INFO，过滤后为空回退 `auto`；`auto` 仍可选（引擎自动选最适配后端），`all` 表示探测到的全部后端。`--devices` 可覆盖 profile 设置。

| 档 | stages | clients | quants | devices | questions | param_cases | ops |
|---|---|---|---|---|---|---|---|
| `base` | build, model | cli | q4_k_m | auto | 2 | 无 | 否 |
| `fast` | build, model, params | cli, server | q4_k_m | cuda, metal | 5 | 4 个 | 否 |
| `mid` | build, ops, model, params | cli, server | q4_k_m, q5_k_m, q6_k_m | cuda, metal | 10（7 中 3 英） | 10 个 | 是 |
| `high` | build, ops, model, params | cli, server | q4_k_m, q5_k_m, q6_k_m, q8_0, q4_0 | cuda, metal, cpu | 20（13 中 7 英） | 16 个 | 是 |
| `full` | build, ops, model, params | cli, server | 9 种 | cuda, metal, cpu | `all`（题集全量，当前 30） | 19 个 | 是 |

full 的 9 种量化：`q2_k_m, q3_k_m, q4_k_m, q5_k_m, q6_k_m, q8_0, q4_k_s, q6_k_s, q8_k`。

**模型集按设备与内存/显存自动选择（五档一致）**：`ci.py` 每次运行都会探测 RAM 与 GPU 显存（macOS 统一内存取 RAM；GPU 显存取 `nvidia-smi`，无则只看 RAM）与可用后端（`lhm-duma-smoke`）。**若探测到的后端只有 `cpu`（无 metal/cuda 加速器），不论内存多大都只跑默认小模型集**（`qwen3.5-4b` + `gemma4-e2b-it`）；否则内存或显存任一 `>= memory_threshold_gb`（默认 24G，即 `max(RAM, VRAM)`）跑 `defaults.models_large_memory`（`muse-glimmer-1.5-30b`、`qwen3.8-27b`、`gemma4-26b-a4b-it`，各自 `quants` 限定为 `q4_k_m`），两者都 `< 24G` 跑 `defaults.models`。**大模型档下设备矩阵强制剔除 `cpu`**（即使 `devices` 列表或 `--devices` 写了 `cpu` 也只跑 metal/cuda；显式点名大模型集中的模型同样进入大模型档）。`--dry-run` 会打印 `memory: ram=… vram=… usable=… select=… threshold=… model_set=default|large`（CPU-only 时显示 `default(cpu-only)`）；`--memory-gb 16` 可本地模拟低内存档位，`--backends cpu` 可模拟 CPU-only 设备；profile 显式写了 `models` 时以 profile 为准。模型条目可配 `flags`（如 muse 的 `think/temp/top_k/top_p/seed`）覆盖该模型的启动 flags。

矩阵规模 = `len(quants) × len(devices) × len(clients)` 个 model case，以及 `len(param_cases) × len(params_clients) × len(params_devices)` 个 params case（`params_devices` 默认 `["auto"]`，设备维长度为 1；`devices=auto` 设备维长度为 1，`all` 与列表按本机探测到的可用后端过滤后计数）：

| 档 | model cases | params cases | 说明 |
|---|---|---|---|
| base | 1 | 0 | 2 题（`devices=auto`） |
| fast | 8 | 26 | 5 题（cuda、metal 两种设备；params 跑 4 个 case） |
| mid | 24 | 28 | 每题 10 个问题（cuda、metal 两种设备；params 跑 10 个 case） |
| high | 60 | 32 | 每题 20 个问题（cuda、metal、cpu 三种设备；params 跑 16 个 case） |
| full | 108 | 38 | 每题 30 个问题（cuda、metal、cpu 三种设备；params 跑 19 个 case） |

`--dry-run` 输出示例（mid）：

```
tier=mid  stages=build,ops,model,params
models=qwen3.5-4b[hf=Qwen/Qwen3.5-4B ... quants=q4_k_m,q6_k_m], gemma4-e2b-it[hf=google/gemma-4-E2B-it ... quants=q4_k_m,q6_k_m]
quants=q4_k_m,q5_k_m,q6_k_m  clients=cli,server  devices=cuda,metal
questions=10 (题集 30, 中/英 20/10; 取题 中/英 7/3; request=10, balanced=True)  models_dir=~/.lhm/models
param_cases=greedy_base,spec_once,sampling_low,sampling_mid,multimodal  params_clients=cli,server  params_devices=auto
model cases=24  params cases=10  hf=Qwen/Qwen3.5-4B ms=Qwen/Qwen3.5-4B probe=3s
```

## 5. 子命令与执行范围

`step` 位置参数取值：

| 值 | 含义 |
|---|---|
| `base` / `fast` / `mid` / `high` / `full` | 按 profile 的 `stages` 依次执行整档 |
| `benchmark` | 复合入口：`build + ops`（编译 + 单测 + e2e，再跑算子基准），配置取 `profiles.benchmark` |
| `build` / `ops` / `model` / `params` | 只执行单个阶段，配置默认取 `--tier`（缺省 `fast`） |
| `fetch` | 只为 `quants` 列表准备模型，不跑任何阶段 |
| `backends` | 只打印探测到的后端名，用于脚本组合 |
| `config` | 只打印最终矩阵（等价于 `--dry-run`） |

范围控制：

- `--tier <档>`：单阶段执行时选用哪一档的配置；**对整档 step 无效**（step 自身决定档位）。
- `--only build,model`：覆盖 profile 的阶段列表，可与整档 step 组合，例如 `ci.py fast --only model`。
- `--dry-run`：只打印矩阵，不执行、不写报告。
- `--profile NAME`（或环境变量 `LHM_CI_PROFILE`）：只影响报告里的 profile 标签，不影响判据。workflow 用 `github-macos-14` / `self-hosted-models` 区分来源。

## 6. 阶段详解

### 6.1 build — 编译、单测、端到端

1. 若 `build/CMakeCache.txt` 不存在，执行 `cmake -S . -B build -DLHM_BUILD_BENCH=ON -DLHM_BUILD_TESTS=ON -DLHM_BUILD_TOOLS=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo`。
2. `cmake --build build -j`。
3. `ctest --test-dir build -N`，解析 `Total Tests`，**为 0 直接 FAIL**（防止空测试静默通过）。
4. `ctest --test-dir build --output-on-failure`。
5. `bash tests/run_tests.sh`（CLI、server API/SSE、量化混合策略）。
6. `step_freeze`：冻结判据（分层依赖方向 + 计算图 dump golden，见下）。

任一步失败即中止该阶段；后续阶段仍会执行并在报告中标红。

#### 冻结线（freeze 组）

后续分层改造（KernelTable / 图 IR / 粒度统一）的**回退基线**，各档共用，随 `build` 阶段自动执行，报告中以 `freeze/` 分组：

| 项 | 判据 | 受控更新 |
|---|---|---|
| `layers/<rule>` | 11 条分层/同源规则（7 条 `hard` + 4 条 `ratchet`）。`hard` 规则必须恒为 0；`ratchet` 规则以 `ci/layers.json` 的现状违规数为上限，**只允许持平或下降**。规则 glob 匹配不到任何文件（路径失效）一律判 FAIL，避免"空转 PASS" | `python3 ci/check_layers.py --update-baseline` |
| `lhm-graph-dump/tiny_f32` | `lhm-graph-dump -m tests/tiny_e2e/tiny.lmf` 与 `ci/golden/graph_tiny_f32.txt` 逐行一致 | `python3 ci/check_graph.py --update-golden` |
| `lhm-graph-dump/gemma4_f32` | 同上，对 `tests/tiny_e2e/tiny_gemma4.lmf`（`tests/make_tiny_gemma4.py` 生成，混合注意力 + PLE + GeGLU + KV 共享） | 同上 |
| `lhm-graph-dump/qwen4_f32` | 同上，对 `tests/tiny_e2e/tiny_qwen4.lmf`（`tests/make_tiny_qwen4.py` 生成，超连接 + interleaved qkvz + DeltaNet） | 同上 |
| `lhm-graph-dump/qwen38_f32` | 同上，对 `tests/tiny_e2e/tiny_qwen38.lmf`（`tests/make_tiny_qwen38.py` 生成，Qwen3.8 `output_gate_type=swish` + partial RoPE） | 同上 |
| `lhm-graph-dump/muse_glimmer_f32` | 同上，对 `tests/tiny_e2e/tiny_muse_glimmer.lmf`（`tests/make_tiny_muse_glimmer.py` 生成，sliding/full 混合 + NoPE full 层 + gated attention + QK plain norm） | 同上 |
| `lhm-graph-dump/qwen35_4b_q4km` | 同上，对 `~/.lhm/models/qwen3.5-4b-q4_k_m.lmf`（本机 412 行）；模型缺失记 SKIP 不判失败 | 同上 |

`lhm-graph-dump` 输出字段固定、不含指针地址（设备指针仅以 `devmask` 表示是否绑定），因此同一模型在 cpu/metal/cuda 下应得到同一份 dump。

dump 格式为 **v2**：每行在原有的定长列后追加两个投影列——`|st=` 图外状态声明（`id:kind:elems:shared_of`，Gemma4 YOCO 的 KV 跨层共享即靠 `shared_of` 体现），`|a=attrs 明细`（8 类 attrs 全部投影：维度、开关位、`softcap`、`row_perm` 条数与指纹、以及每个指针是否在场；`ExtensionAttrs` 由 L3 描述符的 `dump_attrs` 投影，输出与原先 typed attrs 逐字一致）。

golden 共 7 份：`check_graph.py` 冻结 6 份（tiny 29 行 / gemma4 122 行 / qwen4 28 行 / qwen38 29 行 / muse_glimmer 65 行 / qwen35-4b 412 行），第 7 份量化 tiny（`graph_tiny_quant_q4km.txt`，29 行）由 `ctest` 的 `backend_golden` 比对——量化 fixture 在测试进程内确定性生成到 `build/unittests/`，不入库，所以它不能进 `check_graph.py` 的 case 列表（没有稳定的 .lmf 路径）。`backend_golden` 同时校验 CPU→Metal 数值一致性。维护入口：`python3 ci/check_graph.py --update-golden` 刷前 6 份，`LHM_UPDATE_GOLDEN=1 ./build/bin/test_backend_golden` 刷量化那份。

**能力位与执行器契约**由 `ctest` 的 `backend_caps` 目标（`unittests/test_backend_caps.cpp`，4 例）守卫：`KernelCapability::snapshot_safe` 默认必须是 `false`（fail-closed，漏声明的算子只会关掉投机，不会误开）；`KernelTable` 里每个已注册的 `(op, backend)` 都必须显式声明它；`BackendCapability` 的路径形态位（`device_resident` / `graph_capture`）与可用性无关，只有两者同时就绪才允许设备执行器，且 `DeviceGraphExecutor::freeze_plan` 在能力位不足时显式拒绝。另有模型侧契约（`test_gemma4` / `test_qwen4`）：对设备驻留后端 `init` 必须返回 false。

**判定语义**：`check_layers.py` 新增违规即 FAIL；违规数下降时提示收紧基线（不判失败），这样重构每完成一步都能把 ratchet 拧低一格，且任何回退都会被立刻发现。`--json` 输出供 `ci.py` 展开成逐项报告。

`model_no_op_switch` 与 `modelbase_no_backend_bools` 两条基线均已收紧，后续若再出现 `case OpType::` 或 `metal_gemv_/cuda_gemv_` 会立即 FAIL。`ctest` 的 `backend_golden` 另有两例 `KernelTable` 判据：表单元覆盖（12 个 OpType × {Cpu, Metal} = 24 格，CUDA 侧 12 个算子单独断言）与能力位、以及 `kernels::Plan` 按节点顺序冻结 / 缺 kernel 显式失败。

另有 3 条 ratchet 归零：`graph_header_no_duma`、
`graph_api_no_backend_name`、`runtime_no_device_api`（runtime
的显存预留改经 `KernelTable::set_vram_reserve()` 下发）。新增 ctest 目标
`graph_ir`（`unittests/test_graph_ir.cpp`）：13 例负向校验（slot 越界、
attrs/op 不符、形状、重复写、in-place 别名、未定义输入/乱序、StateRef
缺失/重复/非单调被拒）与 5 例正向（合法图 finalize、TensorDesc/稳定
dump、liveness 压缩、中性 capture/launch API、clear 后重建）。
`ci/check_layers.py` 的 `graph_no_device_api` 硬规则现在覆盖
`graph/**`，保证 L1 不直连设备 API。图 IR 不改槽位布局：
`lhm-graph-dump` 六份 golden（tiny 29 行 / gemma4 122 行 / qwen4 28 行 /
qwen38 29 行 / muse_glimmer 65 行 / qwen35-4b 412 行）逐行一致，生产用
`finalize(false)`，liveness 压缩只由单测显式开启。

`model_no_raw_device_state` 也已收紧——至此 11 条规则、4 条 ratchet
**全部为 0**；`src/models/**`（含 ModelBase）再出现
`alloc_dev / h2d / d2h / gemv_dev / begin_capture / end_capture` 立即 FAIL
（只认 L0 的设备 API 名；`device_resident / graph_capture` 是
`BackendCapability` 字段，模型层读能力位是允许的，不计违规）。
另有 `hard` 规则 `model_no_backend_include`：`src/models/**` 不得
`#include` `duma/cuda_* / duma/metal_*`——模型层要设备加速只能走
`kernels/fused_backend.h` 的中性接口（`gemv_dispatch` /
`ple_prepare_device` / `bind_moe_accel`），Metal MoE 融合与 CUDA PLE
预计算的实现都留在 `src/kernels/fused_backend.cpp`。这条规则是
按照“Extension 把 fused 算子下放到 L3”之后的边界新加的，0 容忍。
另有 `hard` 规则 `model_no_executor`：`Executor` 实现只能落在
`src/kernels/`（CUDA 执行器已从 `qwen35.cpp` 迁到
`graph_exec_cuda.cpp`），模型层再定义执行器立即 FAIL。
`math_single_source_ref`：禁止 `src/models/**`、`src/kernels/*` 与
`duma/src/cpu/` 各自实现 `std::pow` / `std::exp(-x)` / `std::tanh` /
sigmoid / GELU 常数 / RoPE 频率等数学原语（须委托 `duma::ref`），
必须委托 `duma::ref`，防止唯一化之后再次分叉。
新增 ctest 目标 `lowering`（`unittests/test_lowering.cpp`，8 例）：
`lower()` 覆盖全部 12 个 OpType（`Extension` 的 L0 投影由 L3 描述符的
`lower` 提供，`finalize` 校验其非空）、融合节点展开成 L0 OpCode、未知 op 被
`finalize` 拒；以及 `duma::cpu`(OpCode) ↔ `lhm::ops`(fused) ↔
`duma::ref` 的跨实现数值一致性（silu / rmsnorm / softmax / add / mul /
rope，误差 <1e-4）。`test_duma_cpu` 的 15 例继续作为 OpCode kernel 的
golden；`ops` best-of-3 的 12 项门槛用于卡住合并后的 CPU 参考算子性能。

### 6.2 ops — 算子基准

采集三个 benchmark 的输出并解析为 `(backend, metric)` 数值：

- `lhm-bench-matmul`：各后端 512³ matmul（GFLOPS）；
- `lhm-bench-duma-ops --backend <cpu|metal|cuda>`：逐后端采集 9 项指标（GFLOPS/MFLOPS/Melem/s/ms/MB/s）；默认 `cpu`，后端不支持的算子记为 `skipped` 并跳过；
- `lhm-bench-cuda`：仅当探测到 cuda 时跑，取最小 GFLOPS。

**best-of-N 抗噪**：默认 `--ops-samples 3`，`at_least` 指标取多次最大值、`at_most` 取最小值，避免刚构建完的瞬时负载造成假失败；`--update-baseline` 时只采 1 次。

逐项对照 `baselines.json:ops[<backend>_<arch>][metric]` 的 `direction`（`at_least` / `at_most`）与 `limit`；每个探测到的后端单独测、单独判（如 `cpu_arm64` / `metal_arm64` / `cuda_x86_64`），互不混用低门槛的 CPU 基线。`cuda_*` 初始门槛暂与 `metal_arm64` 保持一致，待 CUDA 机器上 `--update-baseline` 校准。两类情况记 **WARN** 而非通过：采到数值但基线未定义；基线已定义却本次没采到（后端不可用或 benchmark 跳过）。原始输出存 `ci/out/logs/bench_*.txt`。

校准：`python3 ci/ci.py ops --tier mid --update-baseline`，按各后端实测值留 `tolerance.ops_headroom_pct`（默认 25%）余量写回 `baselines.json`（按 `<backend>_<arch>` 键，逐后端独立写入）。

### 6.3 model — 模型基准矩阵

对每个 `quant × device × client` 组合：

1. `ensure_model` 解析模型路径（见 §8），失败则对该组合的所有 device/client 记 **SKIP** 并给出原因。
2. 用 `base_flags(cfg)` 启动引擎：`temp=0, top_k=0, top_p=1.0, seed=42, spec=false, repeat_penalty=1.1`。重复惩罚保持引擎默认值，否则 4B greedy 会复读退化被质量判据抓到。
3. `server` 客户端：启 `lhm-server`、等待 `/health` 的 `model=loaded`，逐题 POST `/v1/chat/completions`，从 `/health.last_stats` 取 `gen_tps` / `gen_tokens`，用 `finish_reason` 判截断。
4. `cli` 客户端：**一次进程**把 N 题逐行写入 stdin 再送 `exit`，按 stderr 的统计块 `[prompt … | decode …]` 切分 stdout 回答，解析 decode token/s、生成 token 数与「设备:」行。避免每题重载 2.5GiB 模型；解析题数不符会直接报错。
5. 显式 `-device` 会与实际后端比对，不一致即 FAIL。

每题判据（任一不满足则该题不通过）：

- `quality_issues` 内联三件套：`check_garbled`（U+FFFD / 控制字符 / mojibake）、`check_repetition`（同一行重复 ≥3 次、16 字片段循环 ≥4 次；Markdown 结构行与仅字段名的标签行如 `- **时间复杂度**：` 不计入同一行统计）、`check_truncation`（`finish_reason=length`，或达到 `max_tokens` 且结尾无收尾标点）。语义与原 `tests/scripts/run_model_test.py` 一致，**已内联，不依赖该脚本**。
- 单题耗时 ≤ `max_question_secs`。

组合判据：`median(tps) ≥ min_decode_tps`、`通过率 ≥ min_pass_ratio`；未校准的基线会在说明里标注「未校准基线」。单题质量问题不单独一票否决，只要通过率仍达阈值即组合通过（problems 仅在通过率不达标时作为诊断信息附带）。限值来源见 §7.2。

**取题**：`ci/questions_bench.json` 为纯字符串数组。`questions` 支持正整数或 `all`（题集全量，新增题目自动纳入）；`balanced_languages: true` 时按中英文比例配额（`str.isascii()` 分区），否则取前 n 题。题数超过题集时记 WARN 并按题集上限运行。可用 `--balanced-languages` 给任意档临时开启。

校准：`python3 ci/ci.py model --tier mid --quant q6_k_m --clients server --devices metal --update-baseline`，把实测 median 留 `model_headroom_pct`（默认 20%）写入 `baselines.json:model.calibrated[模型名][backend][quant]`。多模型时用 `--model` 逐个校准，不同模型的门槛互不覆盖。

### 6.4 params — 参数组合

验证 `temp / top_k / top_p / spec / spec_draft_len / think / multimodal` 的组合。这些是**启动期 flags**，所以每个 case 都要独立起进程：

- fixture 固定为 `tests/tiny_e2e/tiny.lmf`（随机权重微型模型），提示词 `hello world`，`max_tokens=24`。
- 每个 case 在**同一 flags 下重启两次**，断言两次输出逐字一致（seed 在 `Engine::load` 时初始化）。
- server 客户端额外调用 `check_health_params()`，逐项比对 `/health.params` 的参数快照，证明 flags 真的透传。
- `same_as`：输出必须与参照 case 逐字一致（例如 `spec_once` / `topk1_argmax` 参照 `greedy_base`）。
- 只校验输出可解码（乱码、非字符串、生成 0 token）；截断/复读判据留给真实模型的 model 阶段。

内置 19 个 case（见 `config.json:param_cases`），按四条轴组合覆盖：投机解码（spec）、采样（`sampling_low/mid/high`、`nucleus_tight`、`topk1_argmax`）、think 模式、multimodal 模式。基础单轴：`greedy_base`、`spec_once`、`greedy_spec_draft8`、`spec_stochastic`、`multimodal`（`-multimodal=true`，输出须与 `greedy_base` 等价）、`think_greedy`（`-think=true`）、各采样档。组合轴：`think_multimodal`（= `think_greedy`）、`spec_multimodal`（= `greedy_base`）、`spec_think`、`spec_think_multimodal`（= `spec_think`）、`sampling_think`、`sampling_multimodal`（= `sampling_mid`）、`sampling_think_multimodal`（= `sampling_think`）、`spec_sampling_think_multimodal`（四轴全开，spec 强制 greedy 忽略采样，= `spec_think_multimodal`）。fast 只跑 4 个（四个轴各取一：`greedy_base`、`spec_once`、`multimodal`、`think_greedy`）；mid 跑 10 个（fast 4 个 + `spec_multimodal`、`think_multimodal`、`spec_think`、`spec_think_multimodal` 组合与 `sampling_mid`、`spec_sampling_think_multimodal`）；high 跑 16 个（再加 `greedy_spec_draft8`、`spec_stochastic`、`sampling_low`、`sampling_think`、`sampling_multimodal`、`sampling_think_multimodal`）；full 跑全部 19 个。参数组合默认只在 `auto` 设备跑（`params_devices` 可配）；server 侧 `/health.params` 额外校验 `ctx` / `think` / `multimodal` 快照。

server 与 cli 均支持 `-repeat_penalty` / `-repeat_last_n` 并下发
`SampleParams`；`-spec` 默认 `false`，设为 `true` 时强制开启投机解码并
忽略采样参数（greedy 验证），因此 cli/server 的 spec case 即使带
`repeat_penalty`/`temp` 也真实生效。`GenStats` 的 `spec_active / spec_turns /
spec_accepted` 分统计经 `/health.last_stats` 透传，可断言 draft/verify
真实跑过（`tests/run_tests.sh` §5 含 trace 断言：`spec: active=true` +
`spec: draft/verify` 逐轮出现）。

### 6.5 后端发现

`detect_backends()` 运行 `build/bin/lhm-duma-smoke`，从 `(backends: cpu metal)` 解析名字；解析不到则 WARN 并回退 `cpu`。`--backends cpu,metal` 可覆盖探测结果；模型矩阵按 profile 的 `devices` 列表（`cuda` / `metal` / `cpu`）展开，列表会与探测结果取交集，未探测到的类型跳过并记 INFO；`auto` 不展开后端维度，`all` / `--all-backends` 展开为探测到的全部后端。参数组合默认只跑 `params_devices=["auto"]`。ops 阶段在探测到 `cuda` 时额外跑 `lhm-bench-cuda`。

## 7. 配置详解

### 7.1 `ci/config.json`

`defaults` 常用字段：

| 字段 | 默认 | 说明 |
|---|---|---|
| `models` | `[qwen3.5-4b, gemma4-e2b-it]` | **默认模型列表**（可用内存/显存 < 阈值时使用），每项见下表；`name` 决定 `<name>-<quant>.lmf` 命名 |
| `models_large_memory` | `[muse-glimmer-1.5-30b, qwen3.8-27b, gemma4-26b-a4b-it]` | **大内存模型列表**（内存或显存任一 >= 阈值且存在加速器后端时使用；此档不跑 cpu），字段同 `models` |
| `memory_threshold_gb` | 24 | 内存/显存阈值（GiB）：`max(RAM, VRAM) <` 该值，或设备只有 `cpu` 后端时用 `models`；否则用 `models_large_memory`（且设备矩阵剔除 cpu） |
| `hf_probe_secs` | 3 | HF API 探测超时（逐模型探测） |
| `models_dir` | `~/.lhm/models` | 量化模型、f16 源、下载源目录 |
| `questions_file` | `ci/questions_bench.json` | 题集（相对仓库根或绝对路径） |
| `ctx` | 8096 | 固定上下文长度（下发 `-ctx`，不传则引擎按内存自适应 fit_ctx；默认约 8K 可减少 KV cache 内存占用） |
| `temp` / `top_k` / `top_p` / `seed` / `spec` | 0 / 0 / 1.0 / 42 / false | 模型基准的默认 flags |
| `allow_quantize` | true | 缺量化模型时从 f16 现场生成 |
| `auto_fetch` | true | 缺 f16 时自动下载并转换 |
| `quant_min_elems` | 4096 | `lhm-quantize -min_elems` |
| `fetch_timeout` / `convert_timeout` / `quantize_timeout` | 7200 / 3600 / 3600 | 各步超时（秒） |
| `params_model` / `params_prompt` / `params_max_tokens` | tiny.lmf / `hello world` / 24 | 参数组合 fixture |

`defaults.models[]` 每项字段：

| 字段 | 必填 | 说明 |
|---|---|---|
| `name` | 是 | 模型短名，决定 `models_dir/<name>-<quant>.lmf` 与 `sources/<源>/<name>/` |
| `aliases` | 否 | 别名数组，`--model` 可用别名点名（如 gemma4 的 `gemma4-2b`），文件命名仍用 `name` |
| `hf_repo` | 二选一 | HuggingFace 仓库 id（`hf_repo` 3s 探测可达时优先） |
| `ms_repo` | 二选一 | ModelScope 仓库 id（HF 不可达时回退） |
| `enabled` | 否 | 默认 true；置 false 保留条目不跑（显式 `--model` 点名仍生效） |
| `quants` | 否 | 该模型的量化子集，与全局 `quants` 取交集；配了就在该模型上覆盖档位差异 |
| `flags` | 否 | 该模型专用的启动 flags 覆盖（如 `think` / `temp` / `top_k` / `top_p` / `seed`），与 `base_flags` 合并后下发 CLI/server |
| `note` | 否 | 纯说明，便于以后扩展时读得懂 |

扩展示例（加第三个模型只加一条，不需要改代码）：

```json
{"name": "qwen4-8b", "hf_repo": "Qwen/Qwen4-8B", "ms_repo": "Qwen/Qwen4-8B",
 "quants": ["q4_k_m"], "note": "交织 qkvz，验证 row_perm 窄投影"}
```

`profiles.<tier>` 字段：`stages`、`clients`、`quants`、`devices`（`auto` / `all` / `cuda`/`metal`/`cpu` 列表）、`questions`（正整数或 `all`）、`balanced_languages`、`param_cases`、`params_clients`、`params_devices`（默认 `["auto"]`）、`ops`（仅作标记，实际是否跑 ops 由 `stages` 决定）。

`param_cases.<name>`：`flags`（各启动期 flags）与可选 `same_as`。`flags` 里 cli 支持 `repeat_penalty`，server 不支持（由 `SERVER_FLAGS` / `CLI_FLAGS` 白名单过滤）。

> 注意：`defaults` 里的 `device` 与 `max_tokens`、以及命令行 `--max-tokens` 目前**未参与判定**。模型阶段的 `max_tokens` 完全来自 `baselines.json` 的 `model.default/backends[].max_tokens`；设备由 `devices` / `--devices` 决定。要调整生成长度请改 `baselines.json`。运行时默认（`lhm-cli -max_new_tokens`、`lhm-server -max_new_tokens` 请求缺省、web）为 2048，是独立的交互上限，不影响 CI 判据长度（CI 请求都显式传 `max_tokens`）。

### 7.2 `ci/baselines.json`

- `tolerance`：`ops_headroom_pct=25`、`model_headroom_pct=20`，仅 `--update-baseline` 校准时用。
- `ops[backend][metric]`：`direction` + `limit`，可选 `measured`（校准时写入）。单位在指标名后缀： `_ms` 视为 `at_most`，其余视为 `at_least`。
- `model.default`：`min_decode_tps=1.0`、`max_question_secs=600`、`min_pass_ratio=0.6`、`max_tokens=512`。
- `model.backends.<name>`：覆盖 default，当前 cpu（1.0 tok/s / 600s / 512）、metal（4.0 / 240 / 512）、cuda（15.0 / 90 / 512）。
- `model.quant_tps_factor.<quant>`：吞吐门槛系数，例如 q6_k_m=0.7、q2_k_m=1.6。
- `model.per_model.<name>`：按模型的额外门槛覆盖（`default` / `backends`），用于不同尺寸模型输出长度差别大时单独设限；当前为 gemma4-e2b-it（max_tokens=1024）与三个大模型 muse-glimmer-1.5-30b / qwen3.8-27b / gemma4-26b-a4b-it（max_tokens=3072，大模型输出更长、muse 的 think 思考段还占用生成 token；muse 另有 cpu max_question_secs=1200）。
- `model.calibrated[模型名][backend][quant]`：实测固化值，`min_decode_tps` / `measured_median_tps` / `calibrated`。**按模型分层**——4B 与 2B 的 tok/s 不在一个量级，混用会让小模型的实测值把大模型的门槛拉歪。校准命令示例：`python3 ci/ci.py model --tier mid --model muse-glimmer,qwen3.8,gemma4-26b --quant q4_k_m --clients cli --devices metal --update-baseline`。

限值优先级：`calibrated[模型][后端][量化]` > `per_model` > `default × 后端覆盖 × 量化系数`。即先按后端与量化估算，再被实测校准值整体覆盖。当前已校准（均为 `metal` / `q4_k_m`，另 `qwen3.5-4b` 还有 `q6_k_m`）：`qwen3.5-4b`=6.39、`gemma4-e2b-it`=8.33、`muse-glimmer-1.5-30b`=12.02、`qwen3.8-27b`=13.62、`gemma4-26b-a4b-it`=36.2（`min_decode_tps`，取实测 median 留 20% 余量）；`qwen3.5-4b` 的 `metal/q6_k_m=1.36`。旧版扁平结构（`calibrated[backend][quant]`）在读取时自动迁移到列表第一个模型名下，无需手工改历史提交。

### 7.3 题集

`ci/questions_bench.json` 是字符串数组，按「中文在前、英文在后」组织，题目自带字数上限避免打满 `max_tokens`。增删题目后：full 的 `questions: "all"` 会自动纳入；`balanced_languages` 会按新比例自动配额，不需要改题数。

## 8. 模型获取与量化

`ensure_model(cfg, spec, quant, rep)` 对 `models` 列表逐项执行，查找顺序：

1. `--model-path`（显式 `.lmf`，跳过命名与量化解析；要求列表只选出一个模型，否则报错）；
2. `models_dir/<name>-<quant>.lmf`；
3. 只读回退 `ROOT/models/<name>-<quant>.lmf`；
4. `--allow-quantize` 允许时，由 f16 现场量化；
5. f16 缺失且 `auto_fetch` 允许时，下载并转换。

获取链路：

```
hf_reachable(3s, 该模型 hf_repo) ── 通 ─→ hf download --local-dir ~/.lhm/models/sources/hf/<name>
        │
        └── 不通（WARN） ─→ modelscope download --model <ms_repo> --local_dir ~/.lhm/models/sources/modelscope/<name>
                                    ↓
                    lhm-safetensors2lmf <repo> <name>-f16.lmf -dtype f16
                                    ↓
                    lhm-quantize <f16> <name>-<quant>.lmf -q <quant> -min_elems 4096
```

要点：

- `usable()` 以文件 > 1024 字节判定有效，转换/量化中断留下的空壳会被删除并重试，不会污染后续运行。
- 下载与量化日志分别写入 `ci/out/logs/download_<name>_<源>.txt`、`quantize_<name>_<quant>.txt`（多模型因此不会互相覆盖）；下载源目录带 `config.json` 与 `*.safetensors` 时复用缓存。
- `--no-fetch` 禁用下载/转换（但允许现场量化已有 f16）；`--no-quantize` 禁止现场量化，缺模型只报 SKIP；`--allow-quantize` 显式打开（workflow 的 matrix job 使用）。
- `python3 ci/ci.py fetch --quant q6_k_m` 会为列表里每个模型准备该量化并逐项给出 PASS/FAIL，适合预置缓存；`--model gemma4-2b`（别名）可只准备一个。
- workflow 的 `gate` job 用 `actions/cache` 缓存 `~/.lhm/models/*.lmf`，key 绑定 `ci/config.json` 的 hash。

## 9. 完整命令行参数

| 参数 | 说明 |
|---|---|
| `step` | 必填，见 §5 |
| `--tier {base,fast,mid,high,full}` | 单阶段执行时取哪一档配置 |
| `--only a,b` | 覆盖 profile 的阶段列表 |
| `--dry-run` | 只打印矩阵 |
| `--profile NAME` / `LHM_CI_PROFILE` | 报告里的 profile 标签 |
| `--model-set auto\|small\|large` | **强制模型集**，覆盖按内存/显存自动二选一：`small` 只在 `models`（小模型 `qwen3.5-4b` / `gemma4-e2b-it`），`large` 只在 `models_large_memory`（大模型 `muse-glimmer-1.5-30b` / `qwen3.8-27b` / `gemma4-26b-a4b-it`）。矩阵打印为 `model_set=default(forced-small)` / `large(forced-large)`；`large` 仍强制剔除 `cpu` |
| `--model NAME[,NAME]` | 模型名过滤（默认按设备与内存/显存自动选 `models` 或 `models_large_memory`；设备只有 cpu 时始终用 `models`）；可点名任一模型集里的 name/alias；点名大模型集中的模型会进入大模型档（不跑 cpu），点名小模型集中的模型回落到默认档（不沿用自动选中的大模型档）；未在列表里的名字按临时实验处理，文件为 `<name>-<quant>.lmf` |
| `--memory-gb N` | 覆盖探测到的可用内存/显存（GiB），用于模型集选择（本地模拟档位） |
| `--model-path PATH` | 直接指定 .lmf（只能与单个模型搭配） |
| `--quant q4_k_m,q6_k_m` | 量化矩阵 |
| `--clients cli,server` | 模型矩阵客户端 |
| `--devices auto\|all\|cpu,metal` | 模型矩阵设备（覆盖 profile）；给具体后端时**同时作为 params 阶段设备**（`params_devices` 跟随），快速验证不必另配 |
| `--params-devices cpu,metal` | 参数组合阶段设备，覆盖 `params_devices`（优先级高于 `--devices`） |
| `--all-backends` | 等价于 `--devices all` |
| `--backends cpu,metal` | 覆盖 `detect_backends()` 结果 |
| `--questions N\|all` | 题数；非法值直接报错 |
| `--balanced-languages` | 取题按中英文比例配额 |
| `--questions-file PATH` | 自定义题集 |
| `--param-cases a,b\|all` | 只跑指定参数组合；`all` 展开为 `config.json:param_cases` 全部 case |
| `--params-clients cli,server` | 参数组合的客户端 |
| `--max-tokens N` | 保留参数，当前不影响 model 阶段（见 §7.1） |
| `--models-dir PATH` | 量化模型目录 |
| `--hf-repo ID` / `--ms-repo ID` | 覆盖下载仓库 |
| `--hf-probe-secs SEC` | HF 探测超时 |
| `--quant-min-elems N` | 量化最小张量元素数 |
| `--no-fetch` / `--allow-quantize` / `--no-quantize` | 获取与量化开关 |
| `--update-baseline` | 用实测刷新 ops/model 门槛 |
| `--ops-samples N` | 算子基准采样次数（默认 3） |

## 10. 典型场景

```sh
# 本地改完代码，先过快速门（约 1~2 分钟，auto=metal）
python3 ci/ci.py fast

# 只复测一个模型组合，不跑编译/算子/参数
python3 ci/ci.py model --tier mid --quant q4_k_m --clients cli --devices metal --questions 3

# 只验证投机解码与采样组合
python3 ci/ci.py params --tier full --param-cases spec_once,spec_stochastic,sampling_high
# 快速验证全部参数组合（强制小模型档 + 只跑 metal，避免 CPU 拖慢）：
python3 ci/ci.py params --tier fast --param-cases all --devices metal --model-set small
# 强制大模型集 + metal 跑整档 fast（覆盖配置里的自动模型集与设备矩阵）：
python3 ci/ci.py fast --model-set large --devices metal

# 算子性能波动，加大采样次数
python3 ci/ci.py ops --tier mid --ops-samples 5

# 换一台 CUDA 机器，看矩阵是否正确展开
python3 ci/ci.py mid --dry-run --backends cpu,metal,cuda

# 离线环境：只用已备好的模型，禁止下载与量化
python3 ci/ci.py fast --no-fetch --no-quantize

# 自定义题集 / 自定义模型目录
python3 ci/ci.py fast --questions-file /tmp/my_questions.json --questions 5 \
    --models-dir /tmp/lhm-models --model my-model

# 校准 q4_k_m 在 metal 上的吞吐门槛
python3 ci/ci.py model --tier mid --quant q4_k_m --clients cli --devices metal \
    --questions 5 --update-baseline

# 为 full 预置 9 种量化（耗时，需联网）
python3 ci/ci.py fetch --tier full --allow-quantize
```

## 11. 报告、日志与退出码

- `ci/out/report.json`：`generated_at`、`profile`（`<profile>/<tier>`）、`backends`、`summary`、逐项 `items`（`group / name / status / detail / metrics`）。
- `ci/out/report.md`：Markdown 表格；若设置 `GITHUB_STEP_SUMMARY`，同一内容追加写入 Step Summary。
- `ci/out/logs/`：benchmark 原始输出、下载/量化日志、每个 model/params case 的进程日志（文件名由 case 标签清洗而来）。
- 状态语义：`PASS` 通过；`FAIL` 判据不通过或启动/请求失败；`SKIP` 缺少模型等原因跳过；`WARN` 基线缺失、指标未采集、HF 不可达、题数不足等需注意但不算失败；`INFO` 提示性信息（如本机未探测到 `cuda`/`metal` 后端而跳过对应设备），不计入告警。
- **退出码**：存在任意 `FAIL` 返回 1，否则 0（WARN / SKIP 不影响）；`--dry-run`、`config`、`backends` 恒为 0。

## 12. GitHub Actions 集成

`.github/workflows/ci.yml` 的触发与 job：

| 触发 | job | 档位 | runner |
|---|---|---|---|
| `push(main)` / `pull_request` | `gate` | fast | `macos-14` |
| `workflow_dispatch`（默认 fast） | `gate` | 所选 tier，选 full 时 gate 仍跑 fast | `macos-14` |
| `schedule`（每日 UTC 18:00） | `matrix` | mid | `[self-hosted, macOS, arm64, lhm-models]` |
| `workflow_dispatch` 选 full | `matrix` | full | 同上 |

`gate` 装 `huggingface_hub` / `modelscope`、缓存 `~/.lhm/models/*.lmf`，把 dispatch 的 `tier / quant / questions / model` 输入转成命令行参数，最后上传 `ci/out/` artifact。`matrix` 的 `timeout-minutes: 720`，调用 `python3 ci/ci.py "$TIER" --allow-quantize`。环境变量 `LHM_CI_PROFILE` 只用于报告标签区分。

self-hosted runner 需要预置 4B f16 或可联网下载；装了 CUDA 时 `lhm-duma-smoke` 会自动把 cuda 纳入矩阵。

## 13. 排障与已知限制

| 现象 | 原因 / 处理 |
|---|---|
| `detect_backends` WARN 回退 cpu | `build/bin/lhm-duma-smoke` 缺失或输出格式变化；先跑 `ci.py build`，或 `--backends` 手动指定 |
| 模型组合大量 SKIP | 缺量化模型。检查 `~/.lhm/models/`，用 `ci.py fetch --quant <q>` 或 `--allow-quantize`；`--no-quantize` 下不会自动生成 |
| ops 单项 FAIL 但复跑通过 | 瞬时负载噪声。用 `--ops-samples 5` 或 `ops --update-baseline` 重校准 |
| `[warn] 本次未采集到指标` | 基线定义了该后端指标但本次没跑（如无 CUDA 的机器上 cuda 指标），属预期 |
| `cli 只解析到 X/Y 题` | cli 输出的统计块格式变化或中途异常；看 `ci/out/logs/model_*.txt` |
| `题集只有 N 题，少于请求的 M 题` | `--questions` 超过题集长度，按题集上限运行并 WARN |
| spec 组合输出与 `greedy_base` 等价但怀疑未启用投机 | 检查 `-spec true` 是否透传与模型是否支持投机（不支持时加载显式失败）；`/health.last_stats.spec_active` 应为 true |
| `q6_k_m` 明显慢于 `q4_k_m` | 本机实测 metal 约 1.70 vs 8.0 tok/s，已按实测校准门槛；根因尚未排查 |
| `--dry-run` 显示 `params cases=N` 但没跑 | 参数组合只在 `stages` 含 `params` 时执行；用 `--only params` |
| `freeze/layers/*` FAIL | 新增了违反分层方向的 include 或 `case OpType`；先 `python3 ci/check_layers.py` 看命中文件，确认是有意收敛再 `--update-baseline` |
| `freeze/lhm-graph-dump/*` FAIL | 图结构变化或 golden 过期。重构期间若确实要改图，先确认改动意图，再 `--update-golden` 并写明原因 |

其他设计边界：算子基准不含 CUDA 单测；参数矩阵默认只在 `auto` 设备跑；质量判据内联后不再依赖 `tests/scripts/run_model_test.py`；`--max-tokens` 与 `defaults.max_tokens/device` 为保留项，改动生成长度请走 `baselines.json`。
