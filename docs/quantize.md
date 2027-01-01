# 量化标准与支持矩阵（quant）

项目里所有量化/反量化只有**一处实现**：`quant/quant.{h,cpp}`。
`tools/quantize`（可执行文件 `lhm-quantize`）用它写权重，运行时 `ModelBase` 用它读权重，写读同源，
不存在「量化工具和推理内核各写一遍」的漂移可能。

lmf 以**逐张量 dtype** 记录量化类型（见 [lmf 格式规范](lmf_format.md)），
因此同一文件里可以混装 f16 / Q6_K / Q4_K（典型就是 `q4_k_m` 混合策略），
量化与反量化全部以张量为单位，无全局状态。

## 1. 支持清单

| 类型 | dtype 码 | 块/超块 | 块布局 | 字节/权重 | 压缩(对 f16 / f32) | 误差界 | CPU | Metal | CUDA |
|---|---|---|---|---|---|---|---|---|---|
| f16（基线，非块量化） | 1 | — | 原生半精度 | 2.0 | 1.0× / 2.0× | — | ✅ | ✅ | ✅ |
| Q8_0 | 8 | 32 | `fp16 d + int8[32]` | 1.0625 | 1.88× / 3.76× | amax/127 | ✅ 通用 | ✅ 融合 kernel | ✅ |
| Q4_0 | 9 | 32 | `fp16 d + u8 nibble[16]` | 0.5625 | 3.56× / 7.11× | amax/8 | ✅ 通用 | ✅ 融合 kernel | ✅ |
| Q2_K | 10 | 256 | `fp16 d + 16×4bit scale + 2bit 位流` | 0.2891 | 6.92× / 13.84× | maxamax/3 | ✅ 通用 | ✅ 融合 kernel | ✅ |
| Q3_K | 11 | 256 | 同上，3bit 位流 | 0.4141 | 4.83× / 9.66× | maxamax/7 | ✅ 通用 | ✅ 融合 kernel | ✅ |
| Q4_K | 12 | 256 | 同上，4bit 位流 | 0.5391 | 3.71× / 7.42× | maxamax/15 | ✅ **SIMD 融合** | ✅ 融合 kernel | ✅ |
| Q5_K | 13 | 256 | 同上，5bit 位流 | 0.6641 | 3.01× / 6.02× | maxamax/31 | ✅ 通用 | ✅ 融合 kernel | ✅ |
| Q6_K | 14 | 256 | 同上，6bit 位流 | 0.7891 | 2.53× / 5.07× | maxamax/63 | ✅ **SIMD 融合** | ✅ 融合 kernel | ✅ |
| Q8_K | 15 | 256 | `fp16 d + int8[256]` | 1.0078 | 1.98× / 3.97× | maxamax/127 | ✅ 通用 | ✅ 融合 kernel | ✅ |

口径说明：

- **通用** = `dequant_row` 整行反量化到 rowbuf 再 `dot_f32`（结果正确，性能一般）。
- **SIMD 融合** = `src/models/kquant_dot.h` 在寄存器内完成「解包 → 减 mid → 乘因子 → FMA」，
  免去 rowbuf 往返；`LHM_KQ_FUSED`（arm64 NEON 或 x86-64 AVX2+FMA）下编译。
- **⚠️ 回退 CPU** = 后端无该 dtype 的 gemv kernel，`gemv_dispatch` 落回 CPU
  参考路径（数值一致，速度不同）。首次派发时打一条 WARN
  （`src/kernels/kernels_host.cpp` 的 `warn_gemv_fallback`，每个
  (backend, dtype) 一次），不会静默降速。
- Metal 的 dtype 位掩码写死在 `duma/src/kernel_table.cpp`（f16 + 8…15，
  即 `(1u << 1) | 0xff00u`），gemv 与 gemv2 均覆盖；不含 f32（dtype 0 走 CPU）。
  CUDA 支持 1、8、9、10…15（`duma/src/cuda/cuda_gemv.cu` 的 `dtype_supported`），
  **不含 f32**（dtype 0 走 CPU）。

dtype 码在 `src/lmf/lmf.h` 有常量（`kLmfDtypeQ8_0 = 8` / `kLmfDtypeQ4_0 = 9`），
其余量化码只在 `quant/quant.h` 的 `enum class Type` 与
`src/models/model_base.cpp` 的 `dtype_to_type` 维护。未知 dtype 码**必须报错**，
不会静默按 f16 解读（否则表现为读错长度的垃圾数值）。

## 2. 基础块量化（block = 32，ggml 兼容）

块大小 32、布局与 ggml 的 Q8_0 / Q4_0 一致（dtype 码也沿用 8/9），
但容器是 lmf 而非 gguf，**文件层面不能互相读取**。

### Q8_0

```
struct Q8Block {            // 34 字节 / 32 元素
    uint16_t d;             // fp16 scale = amax / 127
    int8_t   qs[32];        // q = round(x / d)，clamp 到 [-127, 127]
};
x ≈ q * d
```

`d = amax/127` 之后要落盘成 fp16，舍入可能让 `|q|` 越过 127，编码端因此
显式钳位（`quant.cpp`）；`amax == 0` 时 `d = 0`、`qs` 全零。

### Q4_0

```
struct Q4Block {            // 18 字节 / 32 元素
    uint16_t d;             // fp16 scale = amax / -8（注意是负 scale，ggml 约定）
    uint8_t  qs[16];        // nibble：低 4 位 = 偶数下标，高 4 位 = 奇数下标
};
q = round(x / d) + 8  ∈ [0, 15]        // 无符号编址
x ≈ (q - 8) * d
```

尾块不足 32 元素时，padding nibble 填中值 8（解码后为 0），字节数仍按整块计。
反量化里 `(int)(byte & 0x0f) - 8` 必须先转 `int` 再减，否则 unsigned 回绕
（`quant.cpp` 有注释与修复记录）。

## 3. K-quant（super-block = 256，自研编码）

**与 ggml/gguf 的 Q*_K 不兼容**：数学框架（`QK_K = 256`、16 个 sub-block × 16 元素）
类似，但块头布局、scale 取整方式、位流排布都是本项目自定，同名不同物。
因此既不能把 llama.cpp 的量化权重喂给 lhm，也不能把 lmf 的 Q4_K 交给 llama.cpp。

### 块布局

```
[ fp16 d | 16 × 4bit scales（8 字节，偶 sub-block 低 nibble，奇 sub-block 高 nibble） | LSB-first 位流 ]
  2B        8B                                                                         256*bits/8 B
```

`KHead` 固定 10 字节（`static_assert(sizeof(KHead) == 10)`）。
位流区长度对 bits ∈ {2,3,4,5,6} 均整除 256：64 / 96 / 128 / 160 / 192 字节，
加上 10 字节头正好是 74 / 106 / 138 / 170 / 202。

### 编解码公式

```
d    = max_j(amax_j) / 15               // 超块全局 scale，落盘为 fp16
sc_j = min(15, ceil(amax_j / d))        // sub-block 相对 scale；向上取整保证 s_j = d*sc_j >= amax_j
sc_j = 0 ⇒ 该 sub-block 全零

mid  = (2^bits - 1) / 2                 // Q2:1.5  Q3:3.5  Q4:7.5  Q5:15.5  Q6:31.5
L    = 2^bits - 1
q    = round(x / s_j * mid + mid) ∈ [0, L]
x̂   = (q - mid) / mid * s_j
```

两点实现细节（改动时容易踩）：

1. `d` 必须**先舍入成 fp16 再参与 `sc_j` 与位流编码**（`quant.cpp`）。
   否则解码端用 `fp16(d)` 反算时 `sc_j` 会越界，误差从局部噪声变成系统性偏置。
2. `d = maxamax/15` 保证 `ceil(amax_max/d) = 15` 恰好占满 4 bit，不会溢出到 16。

### 误差界

```
|x - x̂| <= d * sc_j / (2 * mid) = maxamax / L
```

即 Q2_K ≤ maxamax/3、Q4_K ≤ maxamax/15、Q6_K ≤ maxamax/63（fp16 scale 的相对误差
~2^-11 可忽略）。单测 `KRoundTripErrorBounds` 按 `maxamax/(2^bits-1) + 0.1%` 逐类型验证。

### 尾块与全零

超块不足 256 元素时头部与位流区整体清零后写入（`quant.cpp`），
未使用位置解码为中值 0；字节数按 `ceil(n/256)` 个整超块计
（`quant::nbytes` 与 `lmf_tensor_nbytes` 由单测强制一致）。

### Q8_K

不带头部 scale 表：`[fp16 d | int8[256]]`，`d = amax/127`，误差界 maxamax/127，
等价于「超块 256 版 Q8_0」，用于对照 32 块与 256 超块的精度/性能差异。

## 4. 混合策略（qX_k_s / qX_k_m）

不同张量对量化误差的敏感度差一个数量级，按张量名逐张量提档：

| 策略 | 规则 |
|---|---|
| `qX_k` | 所有可量化张量用基准档 X |
| `qX_k_s` | 敏感层提 **1** 档，其余 X |
| `qX_k_m` | 敏感层提 **2** 档，其余 X |

档位序 `Q2_K < Q3_K < Q4_K < Q5_K < Q6_K < Q8_K`，提升越界时钳到 Q8_K
（如 `q8_k_m` 的敏感层仍是 Q8_K）。后缀只对 K-quant 合法：
`q8_0_s` / `q4_0_m` 会被 `mix_valid` 拒绝，因为它们不在档位表内（`rank_of < 0`）。

敏感层名单硬编码在 `quant/quant.cpp` 的 `is_sensitive()`：

| 张量名子串 | 原因 |
|---|---|
| `.v_proj.` | attention 的 V 输出直接进残差流，量化误差无衰减 |
| `.down_proj.` | FFN 输出直接进残差流，同理（这两类约占 20% 参数量） |
| `.linear_attn.conv1d.` | Gated DeltaNet 每通道仅 kernel 个元素（如 `[8192,1,4]`），256 超块跨 64 通道共享 scale，实测相对误差 ~18%（同层其余张量 ~9%） |
| `.linear_attn.in_proj_a.` | 衰减门控（sigmoid），误差经递归状态指数复利放大 |
| `.linear_attn.in_proj_b.` | 注入门控（beta），逐 token 复合放大 |
| `.embed_tokens.` / `lm_head.` | token embedding 与输出投影（tied 时同一张量），每个 token 的输入向量与 logits 都直接用它，4-bit 误差同时污染整条残差流与输出分布 |

实测依据（`quant.h` 注释）：Qwen3.5 上这三个线性注意力小张量不提档时，
`q4_k_m` 出现复读 / 中途重开 / 字符级重复；提档后生成质量恢复到与 f16 一致。
embedding / lm_head 不提档时，Qwen3.5-4B q4_k_m 的 top-2 token logit 间距
可被量化噪声压到 ~1（`你好` 的首 token `你好` 17.26 与 `<` 16.28），默认采样
下低概率命中格式标签 token，输出 `<function_call></function_call>` 空壳；
提档后 logits 与 f16 对齐（17.58 / 15.59），多种子默认采样恢复正常。

模型结构变化（MoE 专家、Gemma 的 PLE 等）不会自动进入敏感层名单，
靠 `-min_elems`（小张量不量化）和 `-keep`（名字黑名单）兜底。

## 5. 工具用法

```sh
# 常用：Q4_K 混合策略（CI 主推路径）
./build/bin/lhm-quantize in.lmf out.lmf -q q4_k_m

# 指定最小量化元素数（默认 4096，小于此值的张量保持原 dtype）
./build/bin/lhm-quantize in.lmf out.lmf -q q6_k_m -min_elems 8192

# 对照实验：保持某类张量原 dtype
./build/bin/lhm-quantize in.lmf out.lmf -q q4_k -keep conv1d

# 小内存机器：单张量峰值内存预算（MB），超预算按 256 元素分块流式量化
./build/bin/lhm-quantize in.lmf out.lmf -q q4_k_m -max_mem_mb 1024

# 严格模式：行宽与量化块不对齐时直接失败（默认跳过并告警）
./build/bin/lhm-quantize in.lmf out.lmf -q q4_k_m -strict
```

| 参数 | 默认 | 含义 |
|---|---|---|
| `-q` | `q8_0` | 主模型量化类型（`q8_0 q4_0 q2_k…q8_k`）或混合策略（`qX_k_s` / `qX_k_m`） |
| `-assistant_q` | 空 | `assistant.*` 前缀张量（drafter）的独立量化策略，取值同 `-q`；**不设置时默认与 `-q` 一致**。不支持 `f16`/`bf16`/`fp8`，若希望 assistant 保持原 dtype 不量化可用 `-keep assistant.` |
| `-min_elems` | 4096 | 元素数低于该值的张量跳过量化（norm / bias / 小 embedding） |
| `-max_mem_mb` | 4096 | 单张量量化峰值内存预算；超过则按 256 元素对齐分块 |
| `-keep` | 空 | 逗号分隔子串列表，名字命中的张量保持原 dtype（对主模型与 assistant 同时生效） |
| `-strict` | false | 行宽与量化块不对齐时报错退出；默认跳过该张量并告警（产物始终可加载） |

`f16` 不是 quantize 的合法 `-q` 值（会提示改用 `safetensors2lmf -dtype f16`）。

**输出参数传目录（两个量化工具通用）**：位置参数 `<out.lmf>` 若指向一个**已存在的目录**，
工具会自动在该目录下生成文件名，命名规则为 `<模型名>-<q>[-draft_<assistant_q>].lmf`
（第二段带 `draft_` 前缀标明 draft 策略，仅在显式传入非空 `-assistant_q` 时追加）：

- `lhm-quantize` 的 `<模型名>` 取输入 lmf 文件名去掉 `.lmf`（如 `base-f16.lmf`
  → `base-f16-q4_k_m-draft_q8_0.lmf`）。
- `lhm-safetensors-quantize` 的 `<模型名>` 取 `model_dir` 的目录名（兼容 ModelScope
  缓存路径 `.../<org>--<model>/snapshots/master` 及 `org--model` 前缀，提取出
  `<model>`，如 `Demo-7B-q4_k_m.lmf`）。
- 若输出路径不是已存在的目录，则原样作为文件路径使用（不自动创建目录）。
  工具结束时打印的最终路径即实际落盘位置。

### 5.1 直接从 safetensors 量化（一步到位）

`lhm-safetensors-quantize` 在转换阶段直接量化：safetensors 源张量解码/归一化到
f32 后立即按 `-q` 策略块量化写入 lmf，无需先落一份 f16/f32 中间文件，省一轮
全量读写与磁盘占用。

```sh
./build/bin/lhm-safetensors-quantize <model_dir> out.lmf -q q4_k_m -min_elems 4096

# 小内存机器流式量化；保留指定张量不量化；未量化张量统一落盘为 f16
./build/bin/lhm-safetensors-quantize <model_dir> out.lmf -q q4_k_m \
    -max_mem_mb 1024 -keep embed_tokens -dtype f16

# 主模型 q4_k_m、drafter（assistant.*）独立用 q8_0（DFlash2 推荐组合）
./build/bin/lhm-safetensors-quantize <model_dir> out.lmf -q q4_k_m \
    -assistant <drafter_dir> -assistant_q q8_0
```

**主模型与 assistant 双策略**：两个量化工具（`lhm-quantize` 与
`lhm-safetensors-quantize`）都支持 `-assistant_q`。归一化后名字以 `assistant.`
开头的张量按 `-assistant_q` 选择策略，其余张量按 `-q`；省略 `-assistant_q`
时 assistant 完全沿用 `-q`。`-min_elems` / `-keep` / `-strict` / `-max_mem_mb`
对两侧同样适用。指定了不同的 `-assistant_q` 时，除 `quant` KV 外会额外写入
`quant.assistant` KV 标签（同样只写不读，仅作记录）。典型用途是 DFlash2 drafter
对权重量化噪声比主模型敏感：主模型用 `q4_k_m` 控体积的同时，drafter 用
`-assistant_q q8_0` 保住草稿接受率。

参数含义与 `lhm-quantize` 一致（`-q / -assistant_q / -min_elems / -keep / -strict / -max_mem_mb`），
另有 `-dtype auto|f32|f16|bf16|fp8` 控制**未参与量化**的张量（1D、元素数不足、
命中 `-keep`、行宽不对齐）的落盘类型，默认 `auto` 按源类型。产物语义与
"先 `lhm-safetensors2lmf` 再 `lhm-quantize`" 等价，但源 BF16/FP8 直接进入量化，
不经过中间 f16 舍入。

输出形如（有跳过项时追加一行标注）：

```
quantize: base.lmf -> base-q4km.lmf [-q q4_k_m]
  quantized: 197 tensors, kept: 24 tensors
  weights: 7510.32 MB -> 2024.11 MB (27.0%)
```

```
  quantized: 0 tensors, kept: 28 tensors（其中 15 个行宽未对齐被跳过: model.embed_tokens.weight(8/32), ...）
```

四个实现约束值得记住：

1. **分块与整体逐字节一致**：量化编码是纯块局部的（基础块 32 / 超块 256），
   分块边界按 256 对齐，因此 `-max_mem_mb` 触发流式量化不改变产物字节。
2. **资产与 KV 透传**：tokenizer 等内嵌资产原样拷贝，量化后仍是单文件自包含。
3. **只量化 f32/f16 源张量**（dtype 0/1），I64/U8 等直接透传。
4. **`quant` KV 只是标签**：工具写入 `quant = "<策略>"`，但 `src/` 里没有任何读取方，
   运行时完全按张量 dtype 判定（见第 9 节第 2 条）。

写盘前的两道硬门禁（缺失会产出"工具成功、加载期必失败"的坏文件）：

- **行宽块对齐预检**：待量化张量的 `cols = dims[1:].product()` 若不是所选类型的
  块大小整数倍，默认跳过该张量（保持原 dtype）并 WARN，`-strict` 时直接失败。
  只按连续元素流反量化的张量（1D，及 `[C,1,K]` 形态的 conv1d）不参与该检查。
- **拒绝已量化输入**：输入文件里已有 dtype 8…15 的张量时立即失败并列出样例——
  对量化文件再跑一次只会输出 `quantized: 0` 并把 `quant` 标签改写成新策略名，
  产物完全没变。换档请回到 f32/f16 源重量化。

若全部张量都被跳过（`quantized: 0`，例如 `-min_elems` 设得过大），工具会额外打
一条 WARN 说明"产物权重与输入等价，只是多了 quant 标签"。

## 6. 硬约束与加载期校验

| 约束 | 适用范围 | 违反后果 |
|---|---|---|
| `cols % 32 == 0` | Q8_0 / Q4_0 的 gemv/gemm 权重 | 加载失败：`行宽 N 不是量化块 32 的整数倍` |
| `cols % 256 == 0` | Q2_K…Q8_K 的 gemv/gemm 权重 | 加载失败：`行宽 N 不是量化块 256 的整数倍` |
| 期望字节数 == 文件内字节数 | 全部张量 | 加载失败（`dtype` 与 `config` 错配 / 文件损坏） |
| 只量化 `elems >= min_elems` 的 f32/f16 | 工具侧 | 小张量保持 f32/f16，精度优先 |
| 行宽块对齐预检（写盘前） | 工具侧，非 1D 且非 `[C,1,K]` 的张量 | 默认跳过 + WARN，`-strict` 直接失败 |

对齐约束的来源：`dequant_row` 按 `row * cols` 定位块起点，行宽不是块整数倍时
整行反量化会跨块错位（`src/models/model_base.cpp` 有详细注释）。
所以 **K-quant 要求 hidden_size / intermediate_size 是 256 的倍数**
（Qwen3.5-4B 的 2560 / 9216 满足；任意自定义小模型不一定满足）。

例外：只经 `load_f32vec` 读取的张量（`model.norm.weight`、各层 norm、`A_log`、
`dt_bias`、`conv1d` 等）按**连续元素流**反量化，不受行宽约束，因此
`[8192,1,4]` 这类小列宽 3D 张量可以放心量化。

`lhm-lmf-inspect` 可直接核对产物：

```sh
./build/bin/lhm-lmf-inspect out.lmf | grep -E "q4_k|q6_k"   # 混合策略：两类都应出现
```

## 7. 后端支持与内核位置

| 环节 | 代码位置 | 说明 |
|---|---|---|
| 编解码标准 | `quant/quant.cpp` | `quantize_f32` / `dequant_f32` / `nbytes`，全库唯一 |
| lmf 字节数 | `src/lmf/lmf.cpp` | 按 dtype 码换算，必须与 `quant::nbytes` 一致（单测绑定） |
| 加载期校验 | `src/models/model_base.cpp` | `dtype_to_type` + `find_wmat` 对齐/尺寸检查 |
| CPU 通用路径 | `src/models/model_base.cpp` | `dequant_row` + `dot_f32` |
| CPU 融合 Q4_K | `src/models/model_base.cpp` | NEON / AVX2 移位分道，`kquant_dot.h` |
| CPU 融合 Q6_K | `src/models/model_base.cpp` | 标量滑窗 + 向量点积 |
| CPU 融合 Q4_K 双矩阵 | `src/models/model_base.cpp` | gate/up 共用一次 x 预排列 |
| Metal | `duma/src/metal/metal_gemv.mm` | f16 + Q8_0/Q4_0/Q2_K..Q8_K；gemv 与 gemv2 融合 kernel 均覆盖 |
| CUDA | `duma/src/cuda/cuda_gemv.cu` | dtype 1、8、9、10…15；`shape_ok` 校验块对齐 |
| 后端能力表 | `duma/src/kernel_table.cpp` | Metal 的 `gemv_dtypes` 位掩码 |

调试开关：`LHM_NO_KQ_FUSED=1 lhm-cli ...` 可全局禁用 CPU 融合路径，
回落「反量化 + dot」通用路径，用于 A/B 数值对照。

## 8. 测试与 CI 覆盖

单测（`unittests/test_quant.cpp`）：

- `KNbytesLayout`：六种 K-quant 的块字节数、尾块向上取整、与 `lmf_tensor_nbytes` 交叉校验。
- `KRoundTripErrorBounds`：逐类型往返误差不超 `maxamax/(2^bits-1)`。
- `KZeroAndTail`：全零超块 + 非整块尾（513 = 2×256 + 1）。
- `MixPolicy`：`_s` / `_m` 提档与钳位、纯策略、非敏感层不变。
- 基础块相关：Q8_0 / Q4_0 往返、零块、尾块 padding。

端到端（`tests/run_tests.sh` 第 6 步）覆盖四条量化路径：

1. **未对齐模型**（tiny，hidden=8）：`quantize` 默认跳过行宽未对齐的张量并告警，
   产物必须仍能用 `lhm-cli` 加载并出词（防"工具成功、加载期必失败"回归）；
2. 同一模型加 `-strict` 必须**在写盘前失败**；
3. **对齐模型**（`make_tiny_e2e.py --hidden 256 --inter 512` 现场生成）：
   `-q q4_k_m -strict` 通过，`lhm-lmf-inspect` 校验 Q4_K / Q6_K 混合比例，
   再真正 `lhm-cli` 跑一次推理；`-q q8_0 -strict` 校验基础块路径；
4. **已量化输入**再喂给 `quantize` 必须被拒绝。

跨后端内核（`unittests/test_backend_golden.cpp` 的 `MetalGemvKernelMatchesCpu`）：
对 f16 与全部量化 dtype（Q8_0/Q4_0/Q2_K..Q8_K）分别比对 Metal `gemv_dtype` /
`gemv2_dtype` 内核结果与 CPU 反量化参考，必须逐行在容差内一致。

CI（`ci/config.json` profiles，详见 [CI 文档](ci.md)）：

| 档 | quants |
|---|---|
| `base` / `fast` | `q4_k_m` |
| `mid` | `q4_k_m, q5_k_m, q6_k_m` |
| `high` | `q4_k_m, q5_k_m, q6_k_m, q8_0, q4_0` |
| `full` | `q2_k_m, q3_k_m, q4_k_m, q5_k_m, q6_k_m, q8_0, q4_k_s, q6_k_s, q8_k` |

`q4_0` 由 `high` 档覆盖、`q8_k` 由 `full` 档覆盖（两者不作主推，但每档均有
端到端回归）；改动 `quant.cpp` 对应分支时跑 `high` / `full` 即可验证。

## 9. 已知限制与坑

1. **`quant` KV 只写不读**：`tools/quantize/main.cpp` 写入策略名，但 `src/` 无读取方。
   拷到别的机器、改名、手改成 `q4_k` 都不影响推理行为（真正的判据是张量 dtype 与
   `config` 形状）。别把它当校验依据。
2. **与 ggml 不兼容**：只有 Q8_0 / Q4_0 的块布局与 ggml 相同；K-quant 是自研编码，
   同名不可互换，也不能拿 llama.cpp 的量化产物直接转 lmf。
3. **敏感层名单是结构硬编码**，新架构（MoE 专家、PLE 等）不会自动提档。
4. **设备 kernel 覆盖不全**：Metal 的 gemv/gemv2 已覆盖 f16 与全部量化 dtype
   （8…15），但 f32（dtype 0）仍无 Metal 设备内核，CUDA 也不含 f32。这类权重会在
   首次派发时打一条 WARN（如 `backend=metal 无 f32 的 gemv 设备内核…回退 CPU`，
   每个 (backend, dtype) 一次），不再静默降速。另外批量 `gemm` 目前只在 CUDA 下沉，
   Metal 仍走 host 批量路径。
5. **对齐预检的豁免依赖张量形态**：1D 与 `[C,1,K]` conv1d 被视为"连续元素流"而不检查
   行宽。若将来出现"3D 但走 find_wmat 展平"的卷积权重（如视觉塔 conv3d），其对齐
   问题只能靠加载期 `find_wmat` 报错兜底——写这类模型时请显式 `-strict` 跑一遍。

## 10. 新增一种量化 dtype 的步骤

1. `quant/quant.h`：`enum class Type` 加码，`name()` / `parse()` 加映射，
   在头注释补块布局与误差界；若是新块大小，新增常量。
2. `quant/quant.cpp`：`nbytes()` 加分支；`quantize_f32` / `dequant_f32` 加编解码；
   混合策略需同步 `kRank`（只对 K-quant 档位表生效）。
3. `src/lmf/lmf.cpp`：`lmf_tensor_nbytes` 同步字节换算（两处必须一致）。
4. `src/models/model_base.cpp`：`dtype_to_type` 加码，否则加载期会被判非法 dtype。
5. `unittests/test_quant.cpp`：加 nbytes、往返误差、零块/尾块用例，并交叉校验 lmf 字节数。
6. 后端（可选）：`duma/src/kernel_table.cpp` 的 `gemv_dtypes`、`metal_gemv.mm` /
   `cuda_gemv.cu` 增加内核；不加则自动走 CPU 通用路径。
7. `ci/config.json`：把新类型加进 `full` 档 quants，避免长期无覆盖。
8. 文档：本文第 1 节表格、`lmf_format.md` 的 dtype 表同步。

## 11. 选型建议

| 场景 | 推荐 | 理由 |
|---|---|---|
| 默认 / CI 主推 | `-q q4_k_m` | 3.7× 压缩，敏感层自动升 Q6_K，CPU 与 Metal 都有融合内核 |
| 要质量、能接受体积 | `-q q6_k_m` | 2.5× 压缩，误差界 maxamax/63 |
| 近似无损基线 | `-q q8_0`（或 f16） | 1.9× 压缩；q8_0 块 32 兼容 ggml 布局 |
| 极限压缩 / 内存受限 | `-q q2_k_m` | 6.9× 压缩；CPU / CUDA / Metal 均有对应 gemv 内核 |
| 不建议为主推 | `-q q8_k`、`-q q4_0` | q8_k 收益不如 q8_0（体积/精度接近、内核覆盖少）；q4_0 CPU 无融合内核、精度不如 q4_k；二者已在 CI 覆盖（`high` 含 q4_0、`full` 含 q8_k）做回归验证 |
