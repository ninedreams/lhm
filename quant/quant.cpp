// quant 集中量化标准实现：Q8_0 / Q4_0 / FP8 块量化（block=32）+ F16。
#include "quant/quant.h"

#include "common/f16.h"

#include <cmath>
#include <cstring>

namespace lhm::quant {

// Q8_0 块布局（ggml 兼容）：fp16 scale + 32 x int8        -> 34 字节
struct Q8Block {
    uint16_t d;
    int8_t   qs[kBlockSize];
};
static_assert(sizeof(Q8Block) == 34, "Q8_0 block must be 34 bytes");

// Q4_0 块布局（ggml 兼容）：fp16 scale + 16 字节 nibble   -> 18 字节
struct Q4Block {
    uint16_t d;
    uint8_t  qs[kBlockSize / 2];
};
static_assert(sizeof(Q4Block) == 18, "Q4_0 block must be 18 bytes");

// FP8 块布局：fp16 scale + 32 x E4M3FN  -> 34 字节
struct FP8Block {
    uint16_t d;
    uint8_t  q[kBlockSize];
};
static_assert(sizeof(FP8Block) == 34, "FP8 block must be 34 bytes");

// FP8 E4M3FN -> f32：1 符号 / 4 指数(bias 7) / 3 尾数；无 inf，
// S.1111.111 为 NaN，最大值 ±448。
static inline float fp8_e4m3_to_f32(uint8_t b) {
    const bool     neg = (b & 0x80) != 0;
    const uint32_t e   = (b >> 3) & 0xF;
    const uint32_t m   = b & 0x7;
    if (e == 0xF && m == 0x7) return std::nanf("");
    const float v = e == 0
                        ? (float)m * std::ldexp(1.0f, -9)  // 次正规
                        : (1.0f + (float)m / 8.0f) *
                              std::ldexp(1.0f, (int)e - 7);
    return neg ? -v : v;
}

// f32 -> FP8 E4M3FN（就近舍入，饱和到 ±448；NaN 保留为 0x7F）。
static inline uint8_t f32_to_fp8_e4m3(float x) {
    if (std::isnan(x)) return 0x7F;
    const bool  neg  = std::signbit(x);
    float       ax   = std::fabs(x);
    const uint8_t sg = neg ? 0x80u : 0x00u;
    if (ax > 448.f) ax = 448.f;
    if (ax == 0.f) return sg;
    if (ax < std::ldexp(1.0f, -6)) {  // 次正规区
        long m = std::lround(ax * 512.0f);  // / 2^-9
        if (m > 8) m = 8;
        if (m == 8) return (uint8_t)(sg | 0x08u);  // 进位到最小正规数
        return (uint8_t)(sg | (uint8_t)m);
    }
    int   e    = 0;
    float mant = std::frexp(ax, &e);  // ax = mant * 2^e, mant ∈ [0.5, 1)
    int   E    = e - 1 + 7;           // 偏置指数
    long  m    = std::lround((mant * 2.f - 1.f) * 8.f);
    if (m == 8) { m = 0; ++E; }
    if (E > 15 || (E == 15 && m > 6)) { E = 15; m = 6; }  // 饱和到 448
    return (uint8_t)(sg | (uint8_t)((E << 3) | m));
}

const char* name(Type t) {
        switch (t) {
            case Type::F16:  return "f16";
            case Type::BF16: return "bf16";
            case Type::Q8_0: return "q8_0";
        case Type::Q4_0: return "q4_0";
        case Type::Q2_K: return "q2_k";
        case Type::Q3_K: return "q3_k";
        case Type::Q4_K: return "q4_k";
        case Type::Q5_K: return "q5_k";
        case Type::Q6_K: return "q6_k";
        case Type::Q8_K: return "q8_k";
        case Type::FP8:  return "fp8";
    }
    return "?";
}

bool parse(const std::string& s, Type& out) {
        if (s == "f16")  { out = Type::F16;  return true; }
        if (s == "bf16") { out = Type::BF16; return true; }
        if (s == "fp8")  { out = Type::FP8;  return true; }
    if (s == "q8_0") { out = Type::Q8_0; return true; }
    if (s == "q4_0") { out = Type::Q4_0; return true; }
    if (s == "q2_k") { out = Type::Q2_K; return true; }
    if (s == "q3_k") { out = Type::Q3_K; return true; }
    if (s == "q4_k") { out = Type::Q4_K; return true; }
    if (s == "q5_k") { out = Type::Q5_K; return true; }
    if (s == "q6_k") { out = Type::Q6_K; return true; }
    if (s == "q8_k") { out = Type::Q8_K; return true; }
    return false;
}

// K-quant 档位表：敏感层提升用（_s 提升 1 档，_m 提升 2 档）
static const Type kRank[] = {
    Type::Q2_K, Type::Q3_K, Type::Q4_K, Type::Q5_K, Type::Q6_K, Type::Q8_K,
};
static int rank_of(Type t) {
    for (int i = 0; i < (int)(sizeof(kRank) / sizeof(kRank[0])); ++i)
        if (kRank[i] == t) return i;
    return -1;  // 非 K-quant 类型
}

static bool is_sensitive(const std::string& tensor_name) {
    // MoE 专家权重数量巨大（如 Qwen4 40 层 × 256 专家 × 3 投影），逐个
    // 提档会让 q4_k_m 产物体积暴涨数 GB（Qwen4-35B 从 29.4GiB 涨到
    // 32.0GiB，超出本机内存/共享缓冲预算），因此专家权重统一保持基档，
    // 仅 shared / dense 权重参与敏感层提档。
    if (tensor_name.find(".mlp.experts.") != std::string::npos)
        return false;
    // v_proj / down_proj 的输出直接进残差流，量化误差放大最明显。
    if (tensor_name.find(".v_proj.") != std::string::npos ||
        tensor_name.find(".down_proj") != std::string::npos)
        return true;
    // Gated DeltaNet（Qwen3.5 线性注意力层）递归链小张量：
    //   conv1d    —— 每通道仅 kernel 个元素（如 [8192,1,4]），256 元素
    //                块跨 64 通道共享 scale，误差翻倍（实测 rel ~18%，
    //                同层其余张量 ~9%）
    //   in_proj_a —— 衰减门控（sigmoid），误差经递归状态指数复利放大
    //   in_proj_b —— 注入门控（beta），同理逐 token 复合
    // 实测：三者保持高精度后 q4_k_m 生成质量恢复（f16 对照一致），
    // 否则输出复读/中途重开/字符级重复。
    if (tensor_name.find(".linear_attn.conv1d.") != std::string::npos ||
        tensor_name.find(".linear_attn.in_proj_a.") != std::string::npos ||
        tensor_name.find(".linear_attn.in_proj_b.") != std::string::npos)
        return true;
    // embedding / lm_head（tied 时同一张量）：每个 token 的输入向量与
    // 输出投影都直接用它，4-bit 误差会同时污染整条残差流与 logits。
    // 实测 q4_k 下 top-2 token 的 logit 间距可被噪声压到 ~1，默认采样
    // （temp 0.7 / top_k 20 / top_p 0.8）会低概率命中格式标签 token
    // （如 '<' 后续接出 <function_call></function_call> 空壳）。
    if (tensor_name.find(".embed_tokens.") != std::string::npos ||
        tensor_name.find("lm_head.") != std::string::npos)
        return true;
    return false;
}

Type mix_pick(const std::string& policy, const std::string& tensor_name) {
    Type base;
    std::string p = policy;
    int  boost = 0;
    if (p.size() > 2 && p.compare(p.size() - 2, 2, "_s") == 0) {
        boost = 1;
        p.resize(p.size() - 2);
    } else if (p.size() > 2 && p.compare(p.size() - 2, 2, "_m") == 0) {
        boost = 2;
        p.resize(p.size() - 2);
    }
    if (!parse(p, base)) return base;  // 无效策略由调用方先校验
    const int r = rank_of(base);
    if (r < 0 || boost == 0 || !is_sensitive(tensor_name)) return base;
    constexpr int kMaxRank = (int)(sizeof(kRank) / sizeof(kRank[0])) - 1;
    return kRank[r + boost > kMaxRank ? kMaxRank : r + boost];
}

bool mix_valid(const std::string& policy) {
    std::string p = policy;
    if (p.size() > 2) {
        const std::string suf = p.substr(p.size() - 2);
        if (suf == "_s" || suf == "_m") {
            p.resize(p.size() - 2);
            Type t;
            return parse(p, t) && rank_of(t) >= 0;
        }
    }
    Type t;
    return parse(p, t);
}

// K-quant 块布局（自研编码，见 quant.h 注释）：
//   [fp16 d | 16x4-bit scales (8 字节) | LSB-first 位流]
// 位流区字节长度 = kQK_K * bits / 8（256 与 2/3/4/5/6 均整除）。
struct KHead {
    uint16_t d;
    uint8_t  scales[8];  // 16 x 4-bit：偶 sub-block 低 nibble
};

static int k_bits(Type t) {
    switch (t) {
        case Type::Q2_K: return 2;
        case Type::Q3_K: return 3;
        case Type::Q4_K: return 4;
        case Type::Q5_K: return 5;
        case Type::Q6_K: return 6;
        default: return 0;  // Q8_K 走专用布局
    }
}

// LSB-first 位流写：val < 2^bits，允许跨 2 字节；area 为位流区字节数
static void put_bits(uint8_t* dst, uint64_t bitpos, uint32_t val, int bits,
                     uint64_t area) {
    const uint16_t w = (uint16_t)(val << (bitpos & 7));
    dst[bitpos >> 3] |= (uint8_t)(w & 0xff);
    const uint64_t next = (bitpos >> 3) + 1;
    if ((w >> 8) != 0 && next < area)
        dst[next] |= (uint8_t)(w >> 8);
    (void)bits;
}

// get_bits 已被反量化快路径（字节对齐解包 / 64-bit 滑窗）取代，
// 仅保留 put_bits（量化编码端仍在用）。

uint64_t nbytes(Type t, uint64_t n) {
    const uint64_t nblocks = (n + kBlockSize - 1) / kBlockSize;
    const uint64_t nqk     = (n + kQK_K - 1) / kQK_K;
    switch (t) {
                case Type::F16:  return n * 2;
                case Type::BF16: return n * 2;
                case Type::Q8_0: return nblocks * sizeof(Q8Block);
        case Type::Q4_0: return nblocks * sizeof(Q4Block);
        case Type::Q2_K: return nqk * (sizeof(KHead) + kQK_K * 2 / 8);
        case Type::Q3_K: return nqk * (sizeof(KHead) + kQK_K * 3 / 8);
        case Type::Q4_K: return nqk * (sizeof(KHead) + kQK_K * 4 / 8);
        case Type::Q5_K: return nqk * (sizeof(KHead) + kQK_K * 5 / 8);
        case Type::Q6_K: return nqk * (sizeof(KHead) + kQK_K * 6 / 8);
        case Type::Q8_K: return nqk * (2 + kQK_K);  // fp16 d + int8[256]
        case Type::FP8:  return nblocks * sizeof(FP8Block);
    }
    return 0;
}
static_assert(sizeof(KHead) == 10, "K-quant head must be 10 bytes");

// ---- f16 helpers ----------------------------------------------------------
// 用编译器原生半精度转换（IEEE round-to-nearest-even），
// 避免手写位运算的舍入/次正规数边界错误。跨平台别名见 common/f16.h。

uint16_t f32_to_f16_bits(float v) {
    return lhm::f32_to_f16_bits(v);
}

float f16_bits_to_f32(uint16_t h) {
    return lhm::f16_bits_to_f32(h);
}

// ---- bf16 helpers ---------------------------------------------------------
// f32 -> bf16：取高 16 位，round-to-nearest-even；NaN 保留为 quiet NaN。
static uint16_t f32_to_bf16_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u)  // NaN
        return (uint16_t)((u >> 16) | 0x0040u);
    const uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rounding) >> 16);
}

// bf16 -> f32：低 16 位补零即可（bf16 是 f32 的高 16 位截断）。
static float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---- quantize / dequantize -------------------------------------------------

void quantize_f32(Type t, const float* src, uint64_t n, void* dst) {
    switch (t) {
        case Type::Q8_0: {
            auto* out = (Q8Block*)dst;
            for (uint64_t b = 0, off = 0; off < n; ++b) {
                const uint64_t len = std::min<uint64_t>(kBlockSize, n - off);
                float amax = 0.f;
                for (uint64_t i = 0; i < len; ++i)
                    amax = std::max(amax, std::fabs(src[off + i]));
                Q8Block& blk = out[b];
                const float d = amax / 127.f;
                blk.d = f32_to_f16_bits(d == 0.f ? 0.f : d);
                if (d == 0.f) {
                    std::memset(blk.qs, 0, sizeof(blk.qs));
                } else {
                    for (uint64_t i = 0; i < len; ++i) {
                        // clamp: fp16 scale rounding can push |q| past 127,
                        // which would overflow int8
                        long q = std::lround(src[off + i] / d);
                        if (q > 127) q = 127;
                        if (q < -127) q = -127;
                        blk.qs[i] = (int8_t)q;
                    }
                    for (uint64_t i = len; i < kBlockSize; ++i)
                        blk.qs[i] = 0;
                }
                off += len;
            }
            return;
        }
        case Type::Q4_0: {
            auto* out = (Q4Block*)dst;
            for (uint64_t b = 0, off = 0; off < n; ++b) {
                const uint64_t len = std::min<uint64_t>(kBlockSize, n - off);
                float amax = 0.f;
                for (uint64_t i = 0; i < len; ++i)
                    amax = std::max(amax, std::fabs(src[off + i]));
                Q4Block& blk = out[b];
                const float d = amax / -8.f;
                blk.d = f32_to_f16_bits(d == 0.f ? 0.f : d);
                if (d == 0.f) {
                    std::memset(blk.qs, 0, sizeof(blk.qs));
                } else {
                    uint8_t nib[kBlockSize];
                    for (uint64_t i = 0; i < len; ++i) {
                        int q = (int)std::lround(src[off + i] / d) + 8;
                        if (q < 0) q = 0;
                        if (q > 15) q = 15;
                        nib[i] = (uint8_t)q;
                    }
                    for (uint64_t i = len; i < kBlockSize; ++i) nib[i] = 8;
                    for (uint64_t i = 0; i < kBlockSize / 2; ++i)
                        blk.qs[i] = (uint8_t)(nib[2 * i] | (nib[2 * i + 1] << 4));
                }
                off += len;
            }
            return;
        }
        case Type::FP8: {
            auto* out = (FP8Block*)dst;
            for (uint64_t b = 0, off = 0; off < n; ++b) {
                const uint64_t len = std::min<uint64_t>(kBlockSize, n - off);
                float amax = 0.f;
                for (uint64_t i = 0; i < len; ++i)
                    amax = std::max(amax, std::fabs(src[off + i]));
                FP8Block& blk = out[b];
                float d = amax / 448.f;
                d = f16_bits_to_f32(f32_to_f16_bits(d));
                blk.d = f32_to_f16_bits(d == 0.f ? 0.f : d);
                if (d == 0.f) {
                    std::memset(blk.q, 0, sizeof(blk.q));
                } else {
                    for (uint64_t i = 0; i < len; ++i)
                        blk.q[i] = f32_to_fp8_e4m3(src[off + i] / d);
                    for (uint64_t i = len; i < kBlockSize; ++i) blk.q[i] = 0;
                }
                off += len;
            }
            return;
        }
                case Type::F16: {
                    auto* out = (uint16_t*)dst;
                    for (uint64_t i = 0; i < n; ++i) out[i] = f32_to_f16_bits(src[i]);
                    return;
                }
                case Type::BF16: {
                    auto* out = (uint16_t*)dst;
                    for (uint64_t i = 0; i < n; ++i)
                        out[i] = f32_to_bf16_bits(src[i]);
                    return;
                }
        case Type::Q2_K:
        case Type::Q3_K:
        case Type::Q4_K:
        case Type::Q5_K:
        case Type::Q6_K: {
            const int      bits = k_bits(t);
            const float    mid  = (float)((1u << bits) - 1) / 2.f;
            const uint64_t area = (uint64_t)kQK_K * bits / 8;
            for (uint64_t b = 0, off = 0; off < n; ++b) {
                const uint64_t len =
                    std::min<uint64_t>(kQK_K, n - off);
                // 1) per sub-block amax
                float amax[kKSub] = {0.f};
                for (uint64_t i = 0; i < len; ++i) {
                    const int j = (int)(i / (kQK_K / kKSub));
                    amax[j] =
                        std::max(amax[j], std::fabs(src[off + i]));
                }
                float maxamax = 0.f;
                for (int j = 0; j < kKSub; ++j)
                    maxamax = std::max(maxamax, amax[j]);
                // d = maxamax/15：保证 sc_max = ceil(amax_j/d) = 15 不超 4-bit。
                // d 落盘为 fp16，编码必须先舍入成 fp16 再算 sc_j 和位流，
                // 否则解码端用 fp16(d) 反算时 sc_j 会越界
                float d = maxamax / 15.f;
                d = f16_bits_to_f32(f32_to_f16_bits(d));
                // 2) 头部：fp16 d + 16x4-bit scales（ceil 保证 s_j>=amax_j）
                uint8_t* block = (uint8_t*)dst + b * (sizeof(KHead) + area);
                KHead*   head  = (KHead*)block;
                head->d = f32_to_f16_bits(d);
                std::memset(head->scales, 0, sizeof(head->scales));
                uint8_t* data = block + sizeof(KHead);
                std::memset(data, 0, (size_t)area);
                if (d <= 0.f) {  // 全零超块
                    off += len;
                    continue;
                }
                int sc[kKSub];
                for (int j = 0; j < kKSub; ++j) {
                    float q = std::ceil(amax[j] / d);
                    if (q < 1) q = 1;
                    if (q > 15) q = 15;  // 4-bit 上限
                    sc[j] = amax[j] <= 0.f ? 0 : (int)q;
                    const int nb = j / 2;  // 4-bit 打包：偶低奇高
                    head->scales[nb] |=
                        (uint8_t)((j & 1) ? (sc[j] << 4) : sc[j]);
                }
                // 3) 位流：q = round(x / s_j * mid + mid)
                for (uint64_t i = 0; i < len; ++i) {
                    const int j = (int)(i / (kQK_K / kKSub));
                    const float s = d * (float)sc[j];
                    uint32_t q;
                    if (s <= 0.f) {
                        q = (uint32_t)mid;
                    } else {
                        const float v = src[off + i] / s * mid + mid;
                        long     r = std::lround(v);
                        if (r < 0) r = 0;
                        if (r > (1L << bits) - 1) r = (1L << bits) - 1;
                        q = (uint32_t)r;
                    }
                    put_bits(data, i * bits, q, bits, area);
                }
                off += len;
            }
            return;
        }
        case Type::Q8_K: {
            for (uint64_t b = 0, off = 0; off < n; ++b) {
                const uint64_t len =
                    std::min<uint64_t>(kQK_K, n - off);
                float amax = 0.f;
                for (uint64_t i = 0; i < len; ++i)
                    amax = std::max(amax, std::fabs(src[off + i]));
                uint8_t* block = (uint8_t*)dst + b * (2 + kQK_K);
                // 部分超块时尾部字节必须清零，否则未初始化内存被写入文件
                std::memset(block, 0, 2 + kQK_K);
                const float d = amax / 127.f;
                const uint16_t dh = f32_to_f16_bits(d);
                std::memcpy(block, &dh, 2);
                int8_t* q = (int8_t*)(block + 2);
                for (uint64_t i = 0; i < len; ++i) {
                    long r = d <= 0.f ? 0 : std::lround(src[off + i] / d);
                    if (r > 127) r = 127;
                    if (r < -127) r = -127;
                    q[i] = (int8_t)r;
                }
                off += len;
            }
            return;
        }
    }
}

void dequant_f32(Type t, const void* src, uint64_t n, float* dst) {
    switch (t) {
        case Type::Q8_0: {
            const auto* in = (const Q8Block*)src;
            for (uint64_t b = 0, off = 0; off < n; ++b) {
                const uint64_t len = std::min<uint64_t>(kBlockSize, n - off);
                const Q8Block& blk = in[b];
                const float    d   = f16_bits_to_f32(blk.d);
                for (uint64_t i = 0; i < len; ++i)
                    dst[off + i] = (float)blk.qs[i] * d;
                off += len;
            }
            return;
        }
        case Type::Q4_0: {
            const auto* in = (const Q4Block*)src;
            for (uint64_t b = 0, off = 0; off < n; ++b) {
                const uint64_t len = std::min<uint64_t>(kBlockSize, n - off);
                const Q4Block& blk = in[b];
                const float    d   = f16_bits_to_f32(blk.d);
                for (uint64_t i = 0; i < len; i += 2) {
                    const uint8_t byte = blk.qs[i / 2];
                    // 注意：先转 int 再减 8。直接 (byte & 0x0fu) - 8 会因
                    // 0x0fu 为 unsigned 导致无符号回绕（0u-8 = 4294967288）。
                    dst[off + i] = (float)((int)(byte & 0x0f) - 8) * d;
                    if (i + 1 < len)
                        dst[off + i + 1] = (float)((int)(byte >> 4) - 8) * d;
                }
                off += len;
            }
            return;
        }
        case Type::FP8: {
            const auto* in = (const FP8Block*)src;
            for (uint64_t b = 0, off = 0; off < n; ++b) {
                const uint64_t len = std::min<uint64_t>(kBlockSize, n - off);
                const FP8Block& blk = in[b];
                const float     d   = f16_bits_to_f32(blk.d);
                for (uint64_t i = 0; i < len; ++i)
                    dst[off + i] = fp8_e4m3_to_f32(blk.q[i]) * d;
                off += len;
            }
            return;
        }
                case Type::F16: {
                    const auto* in = (const uint16_t*)src;
                    for (uint64_t i = 0; i < n; ++i) dst[i] = f16_bits_to_f32(in[i]);
                    return;
                }
                case Type::BF16: {
                    const auto* in = (const uint16_t*)src;
                    for (uint64_t i = 0; i < n; ++i) dst[i] = bf16_bits_to_f32(in[i]);
                    return;
                }
        case Type::Q2_K:
        case Type::Q3_K:
        case Type::Q4_K:
        case Type::Q5_K:
        case Type::Q6_K: {
            // 反量化热路径（wgemv 每 token 全量权重走这里）：
            //  - 每 sub-block 只做 1 次除法（f_j = d*sc_j/mid 服务 16 元素），
            //    替代原来逐元素的 ((q-mid)/mid)*s（每元素 1 次除法）；
            //  - bits=2/4 字节对齐，直接位移解包，不走通用 get_bits；
            //  - bits=3/5/6 用 64-bit 滑窗按需补位，area 是 8 的倍数。
            const int      bits    = k_bits(t);
            const float    mid     = (float)((1u << bits) - 1) / 2.f;
            const float    inv_mid = 1.f / mid;
            const uint64_t area    = (uint64_t)kQK_K * bits / 8;
            const uint64_t sub     = kQK_K / kKSub;  // 每 sub-block 元素数
            for (uint64_t b = 0, off = 0; off < n; ++b) {
                const uint64_t len =
                    std::min<uint64_t>(kQK_K, n - off);
                const uint8_t* block =
                    (const uint8_t*)src + b * (sizeof(KHead) + area);
                const KHead* head = (const KHead*)block;
                const float  d    = f16_bits_to_f32(head->d);
                const uint8_t* data = block + sizeof(KHead);
                // 解包 16 x 4-bit scales，并预计算每 sub-block 常量因子
                float f[kKSub];
                for (int j = 0; j < kKSub; ++j) {
                    const uint8_t byte = head->scales[j / 2];
                    const int sc = (j & 1) ? (byte >> 4) : (byte & 0x0f);
                    f[j] = d * (float)sc * inv_mid;
                }
                if (bits == 4) {  // 字节对齐：每字节 2 元素
                    for (uint64_t i = 0; i < len; i += 2) {
                        const uint8_t byte = data[i >> 1];
                        dst[off + i] =
                            ((float)(byte & 0x0f) - mid) * f[i / sub];
                        if (i + 1 < len)
                            dst[off + i + 1] =
                                ((float)(byte >> 4) - mid) * f[(i + 1) / sub];
                    }
                } else if (bits == 2) {  // 字节对齐：每字节 4 元素
                    for (uint64_t i = 0; i < len; i += 4) {
                        const uint8_t byte = data[i >> 2];
                        dst[off + i] =
                            ((float)(byte & 0x03) - mid) * f[i / sub];
                        if (i + 1 < len)
                            dst[off + i + 1] =
                                ((float)((byte >> 2) & 0x03) - mid) *
                                f[(i + 1) / sub];
                        if (i + 2 < len)
                            dst[off + i + 2] =
                                ((float)((byte >> 4) & 0x03) - mid) *
                                f[(i + 2) / sub];
                        if (i + 3 < len)
                            dst[off + i + 3] =
                                ((float)(byte >> 6) - mid) *
                                f[(i + 3) / sub];
                    }
                } else {  // 3/5/6 bit：64-bit 滑窗提取
                    uint64_t w   = 0;
                    int      have = 0;  // 窗口内已积累的 bit 数
                    uint64_t bp   = 0;  // 下一个待读字节
                    const uint64_t mask = (1ull << bits) - 1;
                    for (uint64_t i = 0; i < len; ++i) {
                        while (have < bits) {
                            w |= (uint64_t)(bp < area ? data[bp] : 0)
                                 << have;
                            ++bp;
                            have += 8;
                        }
                        const uint32_t q = (uint32_t)(w & mask);
                        w >>= bits;
                        have -= bits;
                        dst[off + i] = ((float)q - mid) * f[i / sub];
                    }
                }
                off += len;
            }
            return;
        }
        case Type::Q8_K: {
            for (uint64_t b = 0, off = 0; off < n; ++b) {
                const uint64_t len =
                    std::min<uint64_t>(kQK_K, n - off);
                const uint8_t* block =
                    (const uint8_t*)src + b * (2 + kQK_K);
                uint16_t dh;
                std::memcpy(&dh, block, 2);
                const float d = f16_bits_to_f32(dh);
                const int8_t* q = (const int8_t*)(block + 2);
                for (uint64_t i = 0; i < len; ++i)
                    dst[off + i] = (float)q[i] * d;
                off += len;
            }
            return;
        }
    }
}

} // namespace lhm::quant
