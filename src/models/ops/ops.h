// 通用模型算子库（后端无关的 host kernel）。
//
// 设计原则：
//   1. 所有函数是 lhm::ops 命名空间下的自由函数，参数显式传入，
//      不依赖任何模型类成员；
//   2. 与图 IR 的 typed attrs 对齐，注册式 kernel 可直接调用；
//      数学实现委托 L0 duma::ref（唯一 CPU 参考算子），本层只保留
//      形状/广播约定、线程池分片与融合策略；
//   3. 本文件只提供 host kernel；后端在启动时一次性选定，不按算子动态
//      派发：host 执行器调用这里的 CPU kernel（gemv 另经 ModelBase::wgemv
//      分到 Metal/CUDA），CUDA 设备执行器调用 duma::cuda 设备 kernel；
//   4. 新模型接入时只需 build_compute_graph 声明节点序列 + 权重映射，
//      无需重写 attention / MLP / norm 等通用 kernel；
//   5. 多线程通过调用方传入的 ThreadPool& 实现（模型持有持久线程池，
//      ops 函数不创建/销毁线程）。
#pragma once

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <vector>

#include "duma/reference_ops.h"
#include "models/model_base.h"
#include "models/thread_pool.h"

namespace lhm {
namespace ops {

// ---------------------------------------------------------------------------
// 硬上限（kernel 内部使用定长栈数组/共享内存，与 CUDA kernel 的线程数绑定）
// ---------------------------------------------------------------------------
// attention: 每 head 的 q/输出暂存为 float[kMaxHeadDim]（ops.cpp），且 CUDA
//   kernel 以 256 threads/block、1 thread/element 处理 head_dim。
constexpr int kMaxHeadDim   = 256;
// DeltaNet: q/k/state 行的暂存为 float[kMaxLinHeadDim]（ops.cpp + CUDA
//   kernel 的 __shared__ 数组）。
constexpr int kMaxLinHeadDim = 128;

// ---------------------------------------------------------------------------
// 逐元素激活
// ---------------------------------------------------------------------------

// SiLU / Swish 与 Softplus：唯一实现在 L0 duma::ref
inline float silu(float x) { return duma::ref::silu(x); }

// Softplus（数值稳定版，beta=1）：x > 20 时直接线性
inline float softplus(float x) { return duma::ref::softplus(x); }

// ---------------------------------------------------------------------------
// 归一化
// ---------------------------------------------------------------------------

// RMSNorm（Gemma 风格）：out = x * rsqrt(mean(x²)+eps) * (1+w)
// 适用于 Qwen3.5 的层 norm / q_norm / k_norm / final norm。
void rmsnorm_eps(const float* x, const float* w, int n, float eps,
                 float* out);

// RMSNorm（普通风格）：out = x * rsqrt(mean(x²)+eps) * w
// 适用于 deltanet 的 gated norm（Qwen3_5RMSNormGated）。
void rmsnorm_gated(const float* x, const float* w, int n, float eps,
                   float* out);

// L2 归一化（fla 风格，eps 加在范数平方上）：out = x / sqrt(||x||² + eps)
void l2norm(const float* x, int n, float* out);

// ---------------------------------------------------------------------------
// 残差连接
// ---------------------------------------------------------------------------

// dst[i] += src[i]（in-place）
void residual_add(float* dst, const float* src, int n);

// ---------------------------------------------------------------------------
// SwiGLU MLP 激活
// ---------------------------------------------------------------------------

// gu 布局：[gate(0:I) | up(I:2I)]，原地写回 gate 段：
//   gu[i] = silu(gate[i]) * up[i]
// 多线程并行（inter >= 8192 时分片）。
void swiglu(float* gu, int64_t inter, ThreadPool& tp);

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------

// 计算位置 p 的 cos/sin 表（half 个频率，rot_dim 为旋转维度）。
// 结果写入 cos_out / sin_out（各 half 个 float）。
void rope_tables(int p, int half, int rot_dim, float rope_theta,
                 float* cos_out, float* sin_out);

// 对 x (HD,) 应用 partial RoPE（前 half*2 个维度旋转，其余不变）。
// cos/sin 各 half 个元素。
void rope_apply(float* x, int HD, int half, const float* cos,
                const float* sin);

// ---------------------------------------------------------------------------
// Attention Decode（GQA + per-head QK-norm + partial RoPE + KV cache +
// softmax + sigmoid gate）
//
// 参数与图 IR 的 AttnAttrs 对齐。
// qbuf: (NH, 2*HD) 每 head [q | gate]
// kbuf: (NK, HD)
// vbuf: (NK, HD)
// out:  (NH, HD)
// k_cache / v_cache: (max_ctx, NK*HD) 持久 KV cache
// ctx_pos: 当前 token 位置（0-based）
// ctx_rope_cos / ctx_rope_sin: (half,) 当前位置的 RoPE 表
// ---------------------------------------------------------------------------
struct AttnDecodeParams {
    int NH = 0;          // 注意力头数
    int NK = 0;          // KV 头数（GQA）
    int HD = 0;          // head dim
    int half = 0;        // RoPE 旋转维度 / 2
    float scale = 0.f;   // 1/sqrt(HD)
    float eps = 1e-5f;   // QK-norm eps
    const float* q_norm_w = nullptr;  // (HD,)
    const float* k_norm_w = nullptr;  // (HD,)
    float* k_cache = nullptr;         // (max_ctx, NK*HD)
    float* v_cache = nullptr;         // (max_ctx, NK*HD)
};

void attention_decode(const AttnDecodeParams& p, const float* qbuf,
                      const float* kbuf, const float* vbuf, float* out,
                      int ctx_pos, const float* rope_cos,
                      const float* rope_sin, ThreadPool& tp);

// ---------------------------------------------------------------------------
// DeltaNet Step（深度可分离因果卷积 + silu → per-v-head recurrent gated
// delta rule → gated RMSNorm * silu(z)）
//
// 参数与图 IR 的 DeltaAttrs 对齐。
// qkv_in: (C,) 卷积输入（原地改写为卷积输出）
// z:      (nv*dv,)
// a:      (nv,)
// b:      (nv,)
// out:    (nv*dv,)
// ---------------------------------------------------------------------------
struct DeltaNetParams {
    int nk = 0;    // 线性注意力 k-head 数
    int nv = 0;    // 线性注意力 v-head 数
    int dk = 0;    // key dim
    int dv = 0;    // value dim
    int kw = 0;    // conv kernel size
    float eps = 1e-5f;
    const float* conv_w  = nullptr;  // (C, kw) 展平
    const float* a_log   = nullptr;  // (nv,)
    const float* dt_bias = nullptr;  // (nv,)
    const float* gnorm   = nullptr;  // (dv,)
    float* dn_state     = nullptr;   // (nv, dk, dv) 持久递推状态
    float* dn_conv_hist = nullptr;   // (kw-1, C) 卷积历史
};

void deltanet_step(const DeltaNetParams& p, float* qkv_in, const float* z,
                   const float* a, const float* b, float* out,
                   ThreadPool& tp);

} // namespace ops
} // namespace lhm
