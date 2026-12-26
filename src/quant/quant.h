// quant - lhm 集中量化标准（block quantization standard）。
//
// 本文件是全项目唯一的量化/反量化实现：tools/quantize 写入量化权重，
// 模型推理侧按同一标准反量化，保证数值语义一致。
//
// ============ 一、基础块量化（block = 32，ggml 兼容）============
//   Q8_0: 34 字节/块  = [fp16 scale d | int8 q[32]]      q = round(x/d), d = amax/127
//   Q4_0: 18 字节/块  = [fp16 scale d | u8 nibbles[16]]  q = round(x/d)+8 ∈ [0,15], d = amax/8
//   FP8 : 34 字节/块  = [fp16 scale d | fp8_e4m3 q[32]]  d = amax/448, q = e4m3(x/d)；
//         无 scale 的裸 fp8 无法表示权重级小值（±448 范围外/精度不足），
//         因此与 Q8_0 同块结构、每 32 元素共享一个 fp16 scale（E4M3FN 编码）
//   （Q4_0 nibble 打包：低 4 位 = 偶数下标元素，高 4 位 = 奇数下标元素）
//
// ============ 二、K-quant（super-block = 256，自研编码）============
// 类比 K-quant（Q2_K..Q8_K），编码为本项目自行设计，
// 注意与 ggml 不兼容。数学框架（QK_K = 256，16 sub-block × 16 元素）：
//
//   每超块布局：[fp16 d | 16×4-bit scales（8 字节） | LSB-first 位流数据]
//     d    = max_j(amax_j) / 15          （超块全局 scale，fp16 存储）
//     sc_j = min(15, ceil(amax_j / d))   （sub-block 相对 scale；向上取整
//                                        保证 s_j = d*sc_j >= amax_j 不超界）
//     sc_j = 0 表示该 sub-block 全零
//   每元素（bits = 2..6，mid = (2^bits-1)/2，L = 2^bits-1）：
//     q = round(x / s_j * mid + mid) ∈ [0, L]
//     x ≈ (q - mid) / mid * s_j
//   误差界：|x - x̂| <= d*sc_j / (2*mid) = maxamax / L
//          （fp16 d 的相对误差 ~2^-11 可忽略）
//
//   类型        块布局                          字节/256   误差界       bit/权重
//   Q2_K(10)  [d|scales|2-bit 位流×256]         74     maxamax/3     2.3125
//   Q3_K(11)  [d|scales|3-bit 位流×256]        106     maxamax/7     3.3125
//   Q4_K(12)  [d|scales|4-bit 位流×256]        138     maxamax/15    4.3125
//   Q5_K(13)  [d|scales|5-bit 位流×256]        170     maxamax/31    5.3125
//   Q6_K(14)  [d|scales|6-bit 位流×256]        202     maxamax/63    6.3125
//   Q8_K(15)  [fp16 d | int8 q[256]]           258     maxamax/127   8.0625
//
// ============ 三、Qx_K_S/M 混合策略 ============
// 不同张量对量化敏感度不同：attention.v / ffn.down 的输出直接进残差，
// 用更高精度类型；其余用基准类型。由 quantize 工具按张量名选择：
//   qX_k   ：全部基准类型 X
//   qX_k_s ：wv/down 提升一档；其余 X
//   qX_k_m ：wv/down 提升两档；其余 X
// 档位顺序：Q2_K < Q3_K < Q4_K < Q5_K < Q6_K < Q8_K
//
// F16 为基本半精度（非块量化），一并纳入本标准以便统一处理。
#pragma once

#include <cstdint>
#include <string>

namespace lhm::quant {

// dtype 代码与 lmf 一致
enum class Type : uint32_t {
    F16  = 1,
    BF16 = 5,   // 原生 bfloat16（2 字节/元素，非块量化）
    Q8_0 = 8,
    Q4_0 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    FP8  = 16,  // 块缩放 FP8（E4M3FN）：[fp16 d | 32 × e4m3]
};

constexpr int kBlockSize = 32;   // 基础块量化（Q8_0/Q4_0）
constexpr int kQK_K      = 256;  // K-quant 超块
constexpr int kKSub      = 16;   // K-quant sub-block 大小（256/16）

// 名称 <-> 类型："f16"/"fp8"/"q8_0"/"q4_0"/"q2_k".."q8_k"
const char* name(Type t);
bool        parse(const std::string& s, Type& out);

// 混合策略（tools/quantize 的 -q 取值）：纯类型名（"q4_k"）或
// "qX_k_s"/"qX_k_m"。返回张量 `tensor_name` 在该策略下应使用的类型。
Type mix_pick(const std::string& policy, const std::string& tensor_name);

// -q 取值合法性（"q4_k_m"、"q6_k"、"q8_0"、"f16"...）
bool mix_valid(const std::string& policy);

// n 个元素的张量在该类型下的总字节数（含块尾部填充）
uint64_t nbytes(Type t, uint64_t n);

// f32 -> 量化（dst 容量必须 >= nbytes(t, n)）
void quantize_f32(Type t, const float* src, uint64_t n, void* dst);

// 量化 -> f32（dst 容量必须 >= n）
void dequant_f32(Type t, const void* src, uint64_t n, float* dst);

// ---- f16 helpers（各 scale 以 fp16 存储）---------------------------------
uint16_t f32_to_f16_bits(float v);
float    f16_bits_to_f32(uint16_t h);

} // namespace lhm::quant
