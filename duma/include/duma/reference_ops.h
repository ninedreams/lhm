// L0 CPU 参考算子。
//
// 融合 host kernel 与 OpCode 参考 kernel 共用同一份数学实现：
//   - src/models/ops/ops.cpp（lhm::ops，模型图执行用的 fused host kernel）
//   - duma/src/cpu/ops_cpu.cpp（duma::cpu，OpCode 粒度的参考 kernel）
// rmsnorm / silu / softmax / rope 的数学各写了一遍，跨后端数值 golden
// 因此无法保证同源。现在标量/逐行数学只在这一份 L0 头文件里定义，
// 两套 kernel 都委托到 duma::ref；每个调用方仍保留自己的形状校验、
// 广播规则、并行分片与融合策略。
//
// 依赖方向：L2(lhm::ops) → L0(duma::ref) ← L0(duma::cpu kernels)。
// 保持 inline：热路径（swiglu 1M / silu 1M / rmsnorm 10M）无额外调用开销，
// 与合并前的 codegen 等价，ops benchmark 门槛不因重构波动。
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace duma::ref {

// ---- 逐元素激活 ------------------------------------------------------------
inline float silu(float x) { return x / (1.f + std::exp(-x)); }
inline float softplus(float x) {
    return x > 20.f ? x : std::log1p(std::exp(x));
}

// ---- 归一化 ----------------------------------------------------------------
template <bool GemmaStyle>
inline void rmsnorm_impl(const float* x, const float* w, int64_t n,
                         float eps, float* out, int64_t sx = 1) {
    float ss = 0.f;
    for (int64_t i = 0; i < n; ++i) {
        const float v = x[i * sx];
        ss += v * v;
    }
    const float inv = 1.f / std::sqrt(ss / (float)n + eps);
    for (int64_t i = 0; i < n; ++i) {
        const float v = x[i * sx];
        out[i] = v * inv * (GemmaStyle ? (1.f + w[i]) : w[i]);
    }
}
// Gemma 风格：out = x * rsqrt(mean(x²)+eps) * (1+w)
inline void rmsnorm_eps(const float* x, const float* w, int64_t n,
                        float eps, float* out, int64_t sx = 1) {
    rmsnorm_impl<true>(x, w, n, eps, out, sx);
}
// 普通风格：out = x * rsqrt(mean(x²)+eps) * w
inline void rmsnorm_gated(const float* x, const float* w, int64_t n,
                          float eps, float* out, int64_t sx = 1) {
    rmsnorm_impl<false>(x, w, n, eps, out, sx);
}
// L2 归一化（fla 风格，eps 加在范数平方上）
inline void l2norm_row(const float* x, int64_t n, float* out) {
    constexpr float kL2Eps = 1e-6f;
    float ss = 0.f;
    for (int64_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.f / std::sqrt(ss + kL2Eps);
    for (int64_t i = 0; i < n; ++i) out[i] = x[i] * inv;
}
// 稳定 softmax（最后一维逐行）：out[i] = exp(x[i]-max)/Σ
inline void softmax_row(const float* x, int64_t n, float* out) {
    float mx = x[0];
    for (int64_t i = 1; i < n; ++i) mx = std::max(mx, x[i]);
    float sum = 0.f;
    for (int64_t i = 0; i < n; ++i) {
        out[i] = std::exp(x[i] - mx);
        sum += out[i];
    }
    const float inv = 1.f / sum;
    for (int64_t i = 0; i < n; ++i) out[i] *= inv;
}

// ---- 残差 / 逐元素二元 -----------------------------------------------------
inline void residual_add(float* dst, const float* src, int64_t n) {
    for (int64_t i = 0; i < n; ++i) dst[i] += src[i];
}
template <bool Mul>
inline void binary_op(const float* a, const float* b, int64_t n,
                      int64_t bn, bool broadcast, float* c) {
    for (int64_t i = 0; i < n; ++i) {
        const float v = b[broadcast ? i % bn : i];
        c[i] = Mul ? a[i] * v : a[i] + v;
    }
}
inline void add_broadcast(const float* a, const float* b, int64_t n,
                          int64_t bn, bool broadcast, float* c) {
    binary_op<false>(a, b, n, bn, broadcast, c);
}
inline void mul_broadcast(const float* a, const float* b, int64_t n,
                          int64_t bn, bool broadcast, float* c) {
    binary_op<true>(a, b, n, bn, broadcast, c);
}

// ---- SwiGLU ----------------------------------------------------------------
// gu 布局 [gate(0:I) | up(I:2I)]，原地写回 gate 段的 [d0,d1)。
inline void swiglu_chunk(float* gu, int64_t inter, int64_t d0, int64_t d1) {
    for (int64_t d = d0; d < d1; ++d)
        gu[(size_t)d] = silu(gu[(size_t)d]) * gu[(size_t)(inter + d)];
}

// ---- RoPE ------------------------------------------------------------------
// 频率/角度数学唯一实现：rotate_half 表（lhm::ops）与交错旋转
// （duma::cpu::rope）共用，避免两套 pow/cos/sin 漂移。
inline float rope_freq(int j, int rot_dim, float theta) {
    return std::pow(theta, (float)-2.0 * j / (float)rot_dim);
}
inline void rope_angles(float pos, int j, int rot_dim, float theta,
                        float& c, float& s) {
    const float ang = pos * rope_freq(j, rot_dim, theta);
    c = std::cos(ang);
    s = std::sin(ang);
}
// 位置 p 的 cos/sin 表（half 个频率）
inline void rope_tables(int p, int half, int rot_dim, float theta,
                        float* cos_out, float* sin_out) {
    for (int j = 0; j < half; ++j)
        rope_angles((float)p, j, rot_dim, theta,
                    cos_out[(size_t)j], sin_out[(size_t)j]);
}
// rotate_half 风格：前 half 与后 half 配对旋转，其余维度不变
inline void rope_apply(float* x, int half, const float* cos, const float* sin) {
    for (int d = 0; d < half; ++d) {
        const float x1 = x[d], x2 = x[d + half];
        x[d]        = x1 * cos[d] - x2 * sin[d];
        x[d + half] = x2 * cos[d] + x1 * sin[d];
    }
}

} // namespace duma::ref
