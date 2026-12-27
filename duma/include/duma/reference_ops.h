// L0 CPU 参考算子：进程内所有 host 侧数学的唯一实现。
//
// 调用方（都委托到 duma::ref，只保留各自的形状校验 / 广播规则 / 并行
// 分片 / 融合策略）：
//   - src/models/ops/ops.cpp        融合 host kernel（图执行）
//   - duma/src/cpu/ops_cpu.cpp      OpCode 粒度的参考 kernel
//   - src/models/{gemma,qwen}/*.cpp 模型的图外前置计算（RoPE 表、视觉塔、
//                                   PLE 门控）与 layer_scalar / softcap
//   - src/sampling/sampler.cpp      采样前的概率归一
//   - src/kernels/*.cpp             host kernel 的门控与 softcap 收尾
//
// 因此 rmsnorm / silu / softmax / rope 这些标量、逐行数学**只有这一份**：
// 任何调用点都不允许再手写 max + exp + 求和 + 归一的循环，否则同一条
// 数学会在不同模型上漂出 ulp 级差异，golden 与"抽查某个模型"都不再能
// 证明另一个模型的数值（审查 2026-12-22 的"数学同源"问题即此类）。
//
// 依赖方向：L2(lhm::ops) → L0(duma::ref) ← L0(duma::cpu kernels)，
// 模型层与采样器只依赖本头文件（header-only，不引入链接依赖）。
// 保持 inline：热路径（swiglu 1M / silu 1M / rmsnorm 10M）无额外调用
// 开销，与合并前的 codegen 等价。
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace duma::ref {

// ---- 逐元素激活 ------------------------------------------------------------
inline float silu(float x) { return x / (1.f + std::exp(-x)); }

// tanh 近似的 GELU（Gemma 系 GeGLU 用的门控激活）。
// 与 HF ``gelu_pytorch_tanh`` 同式：0.5x(1+tanh(0.7978845608(x+0.044715x³)))
inline float gelu_tanh(float x) {
    const float c = 0.7978845608028654f;   // sqrt(2/pi)
    const float inner = c * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.f + std::tanh(inner));
}
// erf 精确版 GELU（HF nn.GELU() 默认近似，与 gelu_tanh 不同）：
// 0.5x(1+erf(x/sqrt(2)))。视觉塔 merger 使用。
inline float gelu_erf(float x) {
    return 0.5f * x * (1.f + std::erf(x * 0.70710678118654752f));
}
inline float softplus(float x) {
    return x > 20.f ? x : std::log1p(std::exp(x));
}

// sigmoid：门控权重的唯一实现。Qwen3.5 的 attention output gate、Qwen4 的
// DeltaNet z 门 / MoE shared-expert 标量门 / 超连接 inject 权重 / QSA 门、
// VL 视觉塔的 gate 全部走这里——模型层不得再手写 1/(1+exp(-x))。
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

// 除式调用点专用：out = a / (1+e^-x) 保持「先求和再除」的原始舍入顺序
// （与 a*sigmoid(x) 差 1 ulp），但分母数学与 sigmoid 同源，不允许各写一份。
inline float sigmoid_denom(float x) { return 1.f + std::exp(-x); }

// logit softcapping：s = cap*tanh(s/cap)（cap <= 0 表示关闭）。
// attention 打分截断与 LMHead 尾部截断共用，模型层不再手写 tanh。
inline float softcap(float x, float cap) {
    return cap > 0.f ? cap * std::tanh(x / cap) : x;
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
// 无仿射 RMSNorm（Gemma4 v_norm 这类"只归一化、不乘权重"）：
// out = x / sqrt(mean(x²)+eps)。与上面两个变体同一份循环顺序，只是没有 w。
inline void rmsnorm_plain(const float* x, int64_t n, float eps, float* out) {
    float ss = 0.f;
    for (int64_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.f / std::sqrt(ss / (float)n + eps);
    for (int64_t i = 0; i < n; ++i) out[i] = x[i] * inv;
}
// L2 归一化（fla 风格，eps 加在范数平方上）
inline void l2norm_row(const float* x, int64_t n, float* out) {
    constexpr float kL2Eps = 1e-6f;
    float ss = 0.f;
    for (int64_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.f / std::sqrt(ss + kL2Eps);
    for (int64_t i = 0; i < n; ++i) out[i] = x[i] * inv;
}
// 稳定 softmax（逐行）：out[i] = exp(x[i]-max) / Σexp。
// 允许 in-place（x == out）。n 必须 > 0，调用方负责（空行没有定义）。
//
// 这是注意力打分 / MoE router / 采样概率的唯一实现：模型层不再各写一份
// max-exp-求和 循环（否则同一条数学在不同模型上会有 ulp 级分叉）。
//
// Acc 是求和累加类型：默认 float（与历史 golden 逐位一致）；Qwen3.5-VL
// 视觉塔一直用 double 累加更大 patch 数，保持 double 以做到零数值变化。
template <class Acc = float>
inline void softmax_row(const float* x, int64_t n, float* out) {
    float mx = x[0];
    for (int64_t i = 1; i < n; ++i) mx = std::max(mx, x[i]);
    Acc sum = 0;
    for (int64_t i = 0; i < n; ++i) {
        out[i] = std::exp(x[i] - mx);
        sum += out[i];
    }
    const float inv = 1.f / (float)sum;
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
