// kquant_dot.h — K-quant（Q4_K / Q6_K）单块融合反量化 + 点积内核。
//
// wgemv 热路径核心：避免"整行反量化写回 rowbuf 再点积"的访存往返，
// 直接在寄存器内完成 widen(u8->f32) / 减 mid / 乘 sub-block 因子 / 与 x
// 段 FMA。数值与 quant.cpp 快路径一致：
//   Q4_K：f_j = d*sc_j/7.5，val = (nib - 7.5) * f_j
//   Q6_K：f_j = d*sc_j/31.5，val = (q - 31.5) * f_j
//
// 块布局（与 src/quant/quant.cpp 的 KHead 编码一致）：
//   Q4_K：KHead{fp16 d, 8B scales} + 128B 位流（每字节 2 元素，256 元素）
//   Q6_K：KHead{fp16 d, 8B scales} + 192B 位流（每 sub-block 96bit = 12B）
//
// 三路实现按编译目标自动选择：arm64 NEON / x86-64 AVX2+FMA / 标量参考。
// 标量参考同时作为单元测试的数值基准来源之一（与 quant.cpp 交叉验证）。
#pragma once

#include <cstring>

#include "quant/quant.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace lhm {

// 单个 256 元素 Q4_K 块与 x 段（256 元素）的点积累加（block 指向块首，
// x 与块内元素一一对应）。init 为外部传入的初始累加值。
inline float dot_q4k_block(const uint8_t* block, const float* x, float init) {
    uint16_t dh;
    std::memcpy(&dh, block, 2);
    const float    d    = quant::f16_bits_to_f32(dh);
    const uint8_t* sc8  = block + 2;
    const uint8_t* data = block + 10;
    float         acc   = init;

#if defined(__AVX2__) && defined(__FMA__)
    // AVX2：每 sub-block 8 字节 -> 16 nibble -> 16 f32 一次完成。
    // 注意 _mm256_cvtepu8_epi32 只转换低 8 字节，16 元素拆两段。
    const __m256 mid   = _mm256_set1_ps(7.5f);
    __m256       vacc0 = _mm256_setzero_ps();
    __m256       vacc1 = _mm256_setzero_ps();
    for (int sb = 0; sb < 16; ++sb) {
        const uint8_t scb = sc8[sb >> 1];
        const int     sc  = (sb & 1) ? (scb >> 4) : (scb & 0x0f);
        const float   f   = d * (float)sc * (1.f / 7.5f);
        const __m128i b   = _mm_loadl_epi64((const __m128i*)(data + sb * 8));
        const __m128i lo  = _mm_and_si128(b, _mm_set1_epi8(0x0f));
        const __m128i hi  =
            _mm_and_si128(_mm_srli_epi16(b, 4), _mm_set1_epi8(0x0f));
        const __m128i q   = _mm_unpacklo_epi8(lo, hi);   // e0..e15
        const __m256 fv   = _mm256_set1_ps(f);
        // vacc += vals * x（注意 _mm256_fmadd_ps(a,b,c) = a*b+c）
        vacc0 = _mm256_fmadd_ps(
            _mm256_mul_ps(_mm256_sub_ps(
                              _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q)),
                              mid), fv),
            _mm256_loadu_ps(x + sb * 16), vacc0);
        vacc1 = _mm256_fmadd_ps(
            _mm256_mul_ps(_mm256_sub_ps(
                              _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                                  _mm_unpackhi_epi64(q, q))), mid),
                          fv),
            _mm256_loadu_ps(x + sb * 16 + 8), vacc1);
    }
    const __m256 vacc = _mm256_add_ps(vacc0, vacc1);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(vacc),
                          _mm256_extractf128_ps(vacc, 1));
    __m128 h = _mm_movehl_ps(s, s);
    s        = _mm_add_ps(s, h);
    h        = _mm_shuffle_ps(s, s, _MM_SHUFFLE(3, 3, 1, 1));
    return _mm_cvtss_f32(_mm_add_ss(s, h)) + acc;
#elif defined(__aarch64__)
    for (int sb = 0; sb < 16; sb += 2) {
        const uint8_t scb = sc8[sb / 2];
        const float f0 = d * (float)(scb & 0x0f) * (1.f / 7.5f);
        const float f1 = d * (float)(scb >> 4) * (1.f / 7.5f);
        const uint8x16_t q  = vld1q_u8(data + (sb / 2) * 16);
        const uint8x16_t lo = vandq_u8(q, vdupq_n_u8(0x0f));
        const uint8x16_t hi = vshrq_n_u8(q, 4);
        const uint8x16_t z0 = vzip1q_u8(lo, hi);  // e0..e15
        const uint8x16_t z1 = vzip2q_u8(lo, hi);  // e16..e31
        // 每 16B 位流 -> 32 元素 = 2 个 sub-block，一次 NEON 完成
        // widen / 减 mid / 乘 sub-block 因子 / 与 x 段 FMA。
        auto fma16 = [&](uint8x16_t qq, const float* xx, float f) {
            const uint16x8_t w0 = vmovl_u8(vget_low_u8(qq));
            const uint16x8_t w1 = vmovl_u8(vget_high_u8(qq));
            const float32x4_t m = vdupq_n_f32(7.5f);
            const float32x4_t fv = vdupq_n_f32(f);
            float32x4_t vacc2 = vdupq_n_f32(0.f);
            const float32x4_t a0 =
                vcvtq_f32_u32(vmovl_u16(vget_low_u16(w0)));
            const float32x4_t a1 =
                vcvtq_f32_u32(vmovl_u16(vget_high_u16(w0)));
            const float32x4_t a2 =
                vcvtq_f32_u32(vmovl_u16(vget_low_u16(w1)));
            const float32x4_t a3 =
                vcvtq_f32_u32(vmovl_u16(vget_high_u16(w1)));
            vacc2 = vfmaq_f32(vacc2, vmulq_f32(vsubq_f32(a0, m), fv),
                              vld1q_f32(xx));
            vacc2 = vfmaq_f32(vacc2, vmulq_f32(vsubq_f32(a1, m), fv),
                              vld1q_f32(xx + 4));
            vacc2 = vfmaq_f32(vacc2, vmulq_f32(vsubq_f32(a2, m), fv),
                              vld1q_f32(xx + 8));
            vacc2 = vfmaq_f32(vacc2, vmulq_f32(vsubq_f32(a3, m), fv),
                              vld1q_f32(xx + 12));
            return vaddvq_f32(vacc2);
        };
        acc += fma16(z0, x + (size_t)sb * 16, f0);
        acc += fma16(z1, x + (size_t)sb * 16 + 16, f1);
    }
    return acc;
#else
    // 标量参考（数值基准，非热路径）。
    for (int sb = 0; sb < 16; ++sb) {
        const uint8_t scb = sc8[sb >> 1];
        const int     sc  = (sb & 1) ? (scb >> 4) : (scb & 0x0f);
        const float   f   = d * (float)sc * (1.f / 7.5f);
        for (int i = 0; i < 16; ++i) {
            const uint8_t byte = data[sb * 8 + (i >> 1)];
            const int nib = (i & 1) ? (byte >> 4) : (byte & 0x0f);
            acc += ((float)nib - 7.5f) * f * x[sb * 16 + i];
        }
    }
    return acc;
#endif
}

#if defined(__AVX2__) && defined(__FMA__)
// ---- Q4_K AVX2 快速内核（x86 wgemv/wgemv2 热路径）---------------------
//
// 替代上面 AVX2 路径的 unpack 链（unpacklo/unpackhi/cvtepu8 全落
// Intel shuffle 端口 p5，实测单线程仅 ~2.7 elem/cycle，p5 饱和）。
// 改用 256-bit 移位分道解包（零 shuffle，slli/srli 走 p0/p1）：
//   32B 位流段 = 64 nibble；u32 lane k = 字节 4k..4k+3，
//   值 8k+j 位于 lane 本地 bit 4j → T_j = (v << (28-4j)) >> 28
// f 按 sub-block 折入 FMA（lane 对 {2s, 2s+1} 同属 sub-block s）：
//   t = val * f4 - 7.5f * f4（一条 FMA），再与 x 段 FMA 累加。
// x 经 8x8 转置预排列（每 wgemv 一次，全行复用）：
//   xp[64g + 8j + k] = x[64g + 8k + j]（q4k_permute_x64）
// 8 个独立 256-bit 累加器跨块复用，行末 q4k_hsum 一次归约。

// x 的一个 64 元素段做 8x8 转置（须 64 元素对齐）
inline void q4k_permute_x64(const float* x, float* xp) {
    for (int j = 0; j < 8; ++j)
        for (int k = 0; k < 8; ++k)
            xp[8 * j + k] = x[8 * k + j];
}

inline void dot_q4k_block_v(const uint8_t* block, const float* xp,
                            __m256 (&acc)[8]) {
    uint16_t dh;
    std::memcpy(&dh, block, 2);
    const float    d    = quant::f16_bits_to_f32(dh);
    const uint8_t* sc8  = block + 2;
    const uint8_t* data = block + 10;
    const __m256   neg_mid = _mm256_set1_ps(-7.5f);
    for (int g = 0; g < 4; ++g) {  // 4 组 x 32B = 128B 位流
        // 组 g 覆盖 sub-block 4g..4g+3 → scale nibbles 在
        // sc8[2g]（s=4g,4g+1）与 sc8[2g+1]（s=4g+2,4g+3）
        const uint8_t sc0 = sc8[2 * g];
        const uint8_t sc1 = sc8[2 * g + 1];
        const float f0 = d * (float)(sc0 & 0x0f) * (1.f / 7.5f);
        const float f1 = d * (float)(sc0 >> 4) * (1.f / 7.5f);
        const float f2 = d * (float)(sc1 & 0x0f) * (1.f / 7.5f);
        const float f3 = d * (float)(sc1 >> 4) * (1.f / 7.5f);
        const __m256 f4 =
            _mm256_setr_ps(f0, f0, f1, f1, f2, f2, f3, f3);
        const __m256 c4 = _mm256_mul_ps(f4, neg_mid);
        const __m256i v = _mm256_loadu_si256(
            (const __m256i*)(data + (size_t)g * 32));
        for (int j = 0; j < 8; ++j) {
            const __m256i t = _mm256_srli_epi32(
                _mm256_slli_epi32(v, 28 - 4 * j), 28);
            const __m256 tv =
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(t), f4, c4);
            acc[j] = _mm256_fmadd_ps(
                tv, _mm256_loadu_ps(xp + (size_t)g * 64 + 8 * j),
                acc[j]);
        }
    }
}

inline float q4k_hsum(const __m256 (&acc)[8]) {
    __m256 s = _mm256_add_ps(acc[0], acc[1]);
    s = _mm256_add_ps(s, acc[2]);
    s = _mm256_add_ps(s, acc[3]);
    s = _mm256_add_ps(s, acc[4]);
    s = _mm256_add_ps(s, acc[5]);
    s = _mm256_add_ps(s, acc[6]);
    s = _mm256_add_ps(s, acc[7]);
    const __m128 lo = _mm256_castps256_ps128(s);
    const __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128       s2 = _mm_add_ps(lo, hi);
    const __m128 h  = _mm_movehl_ps(s2, s2);
    s2              = _mm_add_ps(s2, h);
    const __m128 h2 = _mm_shuffle_ps(s2, s2, _MM_SHUFFLE(3, 3, 1, 1));
    return _mm_cvtss_f32(_mm_add_ss(s2, h2));
}
#endif

// 单个 256 元素 Q6_K 块与 x 段的点积累加（block 指向块首）。
// Q6_K 布局：KHead(10B) + 192B 位流；每个 sub-block 恰 96 bit = 12 字节
// （sub-block 起点字节对齐）。标量滑窗解包 16 个 6-bit 值进栈缓冲，
// 转 (q-31.5)*f 后与 x 段做向量点积；免去 dequant 全行写回 + 重读。
inline float dot_q6k_block(const uint8_t* block, const float* x, float init) {
    uint16_t dh;
    std::memcpy(&dh, block, 2);
    const float    d    = quant::f16_bits_to_f32(dh);
    const uint8_t* sc8  = block + 2;
    const uint8_t* data = block + 10;
    float         acc   = init;

    float t[16];
    for (int sb = 0; sb < 16; ++sb) {
        const uint8_t scb = sc8[sb >> 1];
        const int     sc  = (sb & 1) ? (scb >> 4) : (scb & 0x0f);
        const float   f   = d * (float)sc * (1.f / 31.5f);
        const uint8_t* p  = data + (size_t)sb * 12;
        uint64_t w   = 0;
        int      have = 0, bp = 0;
        for (int i = 0; i < 16; ++i) {
            while (have < 6) {
                w |= (uint64_t)p[bp++] << have;
                have += 8;
            }
            t[i] = ((float)(uint32_t)(w & 63ull) - 31.5f) * f;
            w >>= 6;
            have -= 6;
        }
#if defined(__AVX2__) && defined(__FMA__)
        // acc += t · x（_mm256_fmadd_ps(a,b,c) = a*b+c）
        __m256 vacc = _mm256_fmadd_ps(_mm256_loadu_ps(t),
                                      _mm256_loadu_ps(x + sb * 16),
                                      _mm256_setzero_ps());
        vacc = _mm256_fmadd_ps(_mm256_loadu_ps(t + 8),
                               _mm256_loadu_ps(x + sb * 16 + 8), vacc);
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(vacc),
                              _mm256_extractf128_ps(vacc, 1));
        __m128 h = _mm_movehl_ps(s, s);
        s        = _mm_add_ps(s, h);
        h        = _mm_shuffle_ps(s, s, _MM_SHUFFLE(3, 3, 1, 1));
        acc += _mm_cvtss_f32(_mm_add_ss(s, h));
#elif defined(__aarch64__)
        float32x4_t s = vdupq_n_f32(0.f);
        for (int k = 0; k < 4; ++k)
            s = vfmaq_f32(s, vld1q_f32(t + 4 * k),
                          vld1q_f32(x + (size_t)sb * 16 + 4 * k));
        acc += vaddvq_f32(s);
#else
        for (int i = 0; i < 16; ++i) acc += t[i] * x[sb * 16 + i];
#endif
    }
    return acc;
}

#if defined(__AVX2__) && defined(__FMA__)
// ---- Q6_K AVX2 快速内核（x86 wgemv 热路径）--------------------------
//
// 替代 dot_q6k_block 的标量滑窗解包（perf 实测占 decode 总 CPU ~41%）。
// 位流布局：值 4k+r（k,r ∈ [0,4)）位于字节 3k 起的 u32 的 bit 6r：
//   T_r = (W << (26-6r)) >> 26，W 为按 {3k,3k+1,3k+2} 分道的 4×u32
// 每条 6-bit 值仅 2 条移位指令；12B 位流经 8B+4B 两次安全载入（不越
// 界）。x 按下式预排列后与 T_r 一一对位做 FMA：
//   xp[4r + k] = x[4k + r]（q6k_permute_x16，每 wgemv 一次，全行复用）
// 4 个独立 128-bit 累加器跨块复用保证 FMA 流水线并行，行末统一 hsum。

// 预排列 x 的一个 16 元素段（sub-block 对齐）
inline void q6k_permute_x16(const float* x, float* xp) {
    for (int r = 0; r < 4; ++r)
        for (int k = 0; k < 4; ++k) xp[4 * r + k] = x[4 * k + r];
}

// vacc 为 4 路横向累加器（调用前清零，跨块累加，勿中途 hsum）
inline void dot_q6k_block_v(const uint8_t* block, const float* xp,
                            __m128 (&acc)[4]) {
    uint16_t dh;
    std::memcpy(&dh, block, 2);
    const float    d    = quant::f16_bits_to_f32(dh);
    const uint8_t* sc8  = block + 2;
    const uint8_t* data = block + 10;
    // 分道 shuffle：lane k = 字节 {3k, 3k+1, 3k+2}（低 3 字节，高位补 0）
    const __m128i shuf =
        _mm_setr_epi8(0, 1, 2, static_cast<char>(-128), 3, 4, 5,
                      static_cast<char>(-128), 6, 7, 8,
                      static_cast<char>(-128), 9, 10, 11,
                      static_cast<char>(-128));
    const __m128 mid = _mm_set1_ps(31.5f);
    for (int sb = 0; sb < 16; ++sb) {
        const uint8_t scb = sc8[sb >> 1];
        const int     sc  = (sb & 1) ? (scb >> 4) : (scb & 0x0f);
        const __m128  fs  = _mm_set1_ps(d * (float)sc * (1.f / 31.5f));
        const uint8_t* p  = data + (size_t)sb * 12;
        int            w32;
        std::memcpy(&w32, p + 8, 4);  // 字节 8..11（末尾 4B，安全载入）
        // 12B 位流 -> 4 个 u32 分道（{字节 0..7} | {8..11}）
        const __m128i v12 =
            _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)p),
                               _mm_cvtsi32_si128(w32));
        const __m128i w4 = _mm_shuffle_epi8(v12, shuf);
        for (int r = 0; r < 4; ++r) {
            const __m128i t =
                _mm_srli_epi32(_mm_slli_epi32(w4, 26 - 6 * r), 26);
            const __m128 v =
                _mm_mul_ps(_mm_sub_ps(_mm_cvtepi32_ps(t), mid), fs);
            acc[r] = _mm_fmadd_ps(
                v, _mm_loadu_ps(xp + (size_t)sb * 16 + 4 * r), acc[r]);
        }
    }
}

// 4 路累加器横向求和（行末调用一次）
inline float q6k_hsum(const __m128 (&acc)[4]) {
    const __m128 s  = _mm_add_ps(_mm_add_ps(acc[0], acc[1]),
                                _mm_add_ps(acc[2], acc[3]));
    const __m128 h  = _mm_movehl_ps(s, s);
    const __m128 s2 = _mm_add_ps(s, h);
    const __m128 h2 = _mm_shuffle_ps(s2, s2, _MM_SHUFFLE(3, 3, 1, 1));
    return _mm_cvtss_f32(_mm_add_ss(s2, h2));
}
#endif

} // namespace lhm
