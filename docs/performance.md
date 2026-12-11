# 性能基准

lhm 在本机的实测性能数据（测试环境、算子基准、模型推理性能与结论）。

### 测试环境

| 项目 | 值 |
|---|---|
| 操作系统 | macOS 27.2.1 (Build 26B131) |
| CPU | Apple M4 Max（14 核） |
| GPU | Apple M4 Max（Metal 4） |
| 内存 | 36 GB |
| 架构 | arm64 |
| 构建类型 | RelWithDebInfo |
| 后端 | Metal（`-device metal`） |
| 客户端 | lhm-cli |
| 题数 | 5 题（中文 3 + 英文 2） |
| 采样参数 | temp=0, top_k=0, top_p=1.0, seed=42, spec=false, repeat_penalty=1.1 |
| 构建 commit | ea6f149 |

### 算子基准

| 指标 | 值 |
|---|---|
| CPU matmul 512³ | 32.28 GFLOPS |
| Metal matmul 512³ | 711.20 GFLOPS |
| CPU gemv 4096×2560 | 4276.72 Mflop/s |
| CPU matmul 512³ | 34989.36 Mflop/s |
| CPU rmsnorm 4096×2560 | 1862.19 Melem/s |
| CPU transpose_2d 1024² | 27454.1 MB/s |

### 模型推理性能（decode tok/s）

指标口径：引擎内部 decode 速率（不含 prompt 处理、tokenization、网络），取 5 题中位数。

#### Qwen3.5-4B

| 量化 | 模型大小 | decode tok/s（中位数） | 通过率 | 备注 |
|---|---|---|---|---|
| f16 | 8.69 GiB | 33.83 | 5/5 | 基线 |
| q8_0 | 4.62 GiB | 54.71 | 5/5 | |
| q6_k_m | 3.73 GiB | 60.95 | 5/5 | |
| q4_k_m | 2.69 GiB | 70.01 | 5/5 | |
| q3_k_m | 2.15 GiB | 69.20 | 2/5 | 输出质量下降（截断/解析失败） |
| q2_k_m | 1.60 GiB | 73.76 | 0/5 | 输出质量严重退化（截断） |

#### Gemma4-E2B（2B）

| 量化 | 模型大小 | decode tok/s（中位数） | 通过率 | 备注 |
|---|---|---|---|---|
| f16 | 8.69 GiB | 33.61 | 5/5 | 基线 |
| q8_0 | 4.63 GiB | 42.32 | 5/5 | |
| q6_k_m | 3.64 GiB | 41.70 | 5/5 | |
| q4_k_m | 2.58 GiB | 46.72 | 5/5 | |
| q3_k_m | 2.04 GiB | 43.25 | 5/5 | |
| q2_k_m | 1.50 GiB | 45.15 | 0/5 | 输出质量严重退化（重复） |

### 关键观察

1. **量化加速比**：Qwen3.5-4B 从 f16 到 q4_k_m，decode 速度从 33.83 → 70.01 tok/s（**2.07×**），模型体积缩小 3.2×。Gemma4-E2B 从 f16 到 q4_k_m，33.61 → 46.72 tok/s（**1.39×**），体积缩小 3.4×。
2. **q4_k_m 是最佳平衡点**：两个模型在 q4_k_m 下均保持 5/5 通过率，且速度接近峰值。
3. **q2_k_m 不可用**：两个模型在 q2_k_m 下输出质量严重退化（Qwen3.5 截断、Gemma4 重复），不建议使用。
4. **q3_k_m 边界**：Qwen3.5-4B 在 q3_k_m 下出现 3/5 题失败（截断/解析），Gemma4-E2B 仍保持 5/5 通过。
5. **Metal 后端优势**：Metal matmul 512³ 达 711 GFLOPS，是 CPU（32 GFLOPS）的 22×，decode 性能主要受 Metal gemv 带宽限制。
6. **Qwen3.5 比 Gemma4 更受益于量化**：Qwen3.5-4B 的 decode 速度随量化降低提升更显著（f16→q4_k_m 2.07× vs 1.39×），可能与其混合注意力架构（Gated DeltaNet 线性注意力层）在低精度下带宽瓶颈更明显有关。
