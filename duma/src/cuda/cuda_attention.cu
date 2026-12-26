// duma CUDA attention kernel（单 token decode）。
//
// 支持 Qwen3.5 gated full attention 与 Gemma4 变体（plain Q/K norm、
// 无权 V norm、sliding window、logit softcap、无输出 gate、YOCO 共享层
// 只读缓存）：
//   1. q_norm (per-head RMSNorm) + RoPE
//   2. scores[t] = dot(q, K[t]) * scale（可 softcap），t ∈ [lo, T)
//   3. online softmax（逐 token 流式累计 m/l/o，固定共享内存）
//   4. o[d] = Σ_t probs[t] * V[t][d]
//   5. o *= sigmoid(gate)（仅 q_gate 语义）
// 同时写入 KV cache（k 过 k_norm + rope，v 原样或过无权 RMSNorm）。
//
// 共享内存固定 kThreads 个 float（仅 reduce 暂存），上下文长度不受设备
// 共享内存上限约束；max_t 作为越界防御上限。HD 上限 kThreads*4（每个
// 线程至多负责 4 个输出维，Gemma4 full 层 global_head_dim=512 可覆盖）。
#include <cstdio>

#include <cuda_runtime.h>

#include "duma/cuda_gemv.h"

namespace duma::cuda {

namespace {

constexpr int kThreads = 256;
constexpr int kMaxOutPerThread = 4;   // HD <= kThreads * 4

// per-head RMSNorm：
//   use_w=true, plus_one=true  → x * rsqrt(mean(x²)+eps) * (1+w)（Qwen）
//   use_w=true, plus_one=false → x * rsqrt(mean(x²)+eps) * w      （Gemma）
//   use_w=false                → x * rsqrt(mean(x²)+eps)          （V norm）
__device__ inline void rmsnorm_head(const float* x, const float* w, int n,
                                    float eps, bool use_w, bool plus_one,
                                    float* out, float* sdata) {
    const int tid = threadIdx.x;
    float ss = 0.f;
    for (int i = tid; i < n; i += kThreads) ss += x[i] * x[i];
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_down_sync(0xffffffff, ss, off);
    const int warp = tid / 32;
    const int lane = tid % 32;
    if (lane == 0) sdata[warp] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (kThreads / 32)) ? sdata[tid] : 0.f;
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffff, v, off);
        if (tid == 0) sdata[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(sdata[0] / (float)n + eps);
    for (int i = tid; i < n; i += kThreads) {
        const float scale = use_w ? (plus_one ? (1.f + w[i]) : w[i]) : 1.f;
        out[i] = x[i] * inv * scale;
    }
    // 屏障：out 的每个元素由不同线程写入，紧随其后的 rope 要跨线程读。
    __syncthreads();
}

// RoPE (rotate_half 风格；cos/sin 由调用方按 partial rotary 填入恒等项)
__device__ inline void rope_head(float* x, const float* cos_b,
                                 const float* sin_b, int half, int n) {
    (void)n;
    const int tid = threadIdx.x;
    for (int d = tid; d < half; d += kThreads) {
        const float x1 = x[d], x2 = x[d + half];
        x[d]        = x1 * cos_b[d] - x2 * sin_b[d];
        x[d + half] = x2 * cos_b[d] + x1 * sin_b[d];
    }
}

// KV cache 写入：k 过 per-head RMSNorm + RoPE，v 原样或过无权 RMSNorm。
// 必须单独 launch（在 attention 之前）：跨 block 写/读同一行存在竞态。
__global__ void k_kv_append(const float *__restrict__ k_raw,
                            const float *__restrict__ v_raw,
                            const float *__restrict__ k_norm_w,
                            float *__restrict__ k_cache,
                            float *__restrict__ v_cache,
                            const float *__restrict__ cos_b,
                            const float *__restrict__ sin_b, int NK, int HD,
                            int half, float rms_eps, const int *__restrict__ p_dev,
                            int plain_norm, int v_norm) {
    const int head = blockIdx.x;
    const int tid  = threadIdx.x;
    const int p    = *p_dev;
    __shared__ float sdata[kThreads];
    float *kc = k_cache + (size_t)p * NK * HD + (size_t)head * HD;
    rmsnorm_head(k_raw + (size_t)head * HD, k_norm_w, HD, rms_eps,
                 /*use_w=*/true, /*plus_one=*/plain_norm == 0, kc, sdata);
    rope_head(kc, cos_b, sin_b, half, HD);
    float *vc = v_cache + (size_t)p * NK * HD + (size_t)head * HD;
    const float *vj = v_raw + (size_t)head * HD;
    if (v_norm) {
        rmsnorm_head(vj, nullptr, HD, rms_eps, /*use_w=*/false,
                     /*plus_one=*/false, vc, sdata);
    } else {
        for (int d = tid; d < HD; d += kThreads) vc[d] = vj[d];
    }
}

__global__ void k_attention_decode(const float *__restrict__ q_raw,
                                   const float *__restrict__ k_raw,
                                   const float *__restrict__ v_raw,
                                   const float *__restrict__ q_norm_w,
                                   float *__restrict__ k_cache,
                                   float *__restrict__ v_cache,
                                   const float *__restrict__ cos_buf,
                                   const float *__restrict__ sin_buf,
                                   float *__restrict__ attn_out,
                                   int NH, int NK, int HD, int half,
                                   const int *__restrict__ p_dev,
                                   int max_t, float scale, float rms_eps,
                                   int q_gate, int plain_norm, int window,
                                   float softcap) {
    (void)k_raw;
    (void)v_raw;
    const int head = blockIdx.x;  // 当前 head 索引 [0, NH)
    const int g    = head / (NH / NK);  // 对应的 kv head 索引
    const int tid  = threadIdx.x;
    const int p    = *p_dev;  // 从设备内存读位置（CUDA Graph 录制时指针固定）
    const int T    = p + 1;

    __shared__ float sdata[kThreads];

    // ---- 1. q_norm + rope ------------------------------------------
    const int qstride = q_gate ? 2 * HD : HD;
    const float* q_in = q_raw + (size_t)head * qstride;
    const float* gate = q_gate ? q_in + HD : nullptr;
    float* qh = attn_out + (size_t)head * HD;  // 临时复用输出缓冲
    rmsnorm_head(q_in, q_norm_w, HD, rms_eps, /*use_w=*/true,
                 /*plus_one=*/plain_norm == 0, qh, sdata);
    rope_head(qh, cos_buf, sin_buf, half, HD);
    __syncthreads();

    // ---- 2. online softmax -----------------------------------------
    const float* Krow = k_cache + (size_t)g * HD;
    const float* Vrow = v_cache + (size_t)g * HD;
    const int64_t kvstride = (int64_t)NK * HD;
    const int nT = (T <= max_t) ? T : max_t;   // max_t 仅作越界防御
    const int lo = (window > 0 && nT > window) ? (nT - window) : 0;

    float m = -INFINITY;
    float l = 0.f;
    float o_acc[kMaxOutPerThread];
#pragma unroll
    for (int j = 0; j < kMaxOutPerThread; ++j) o_acc[j] = 0.f;
    for (int t = lo; t < nT; ++t) {
        const float* kt = Krow + (size_t)t * kvstride;
        float acc = 0.f;
        for (int d = tid; d < HD; d += kThreads) acc += qh[d] * kt[d];
        for (int off = 16; off > 0; off >>= 1)
            acc += __shfl_down_sync(0xffffffff, acc, off);
        const int warp = tid / 32;
        const int lane = tid % 32;
        if (lane == 0) sdata[warp] = acc;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < (kThreads / 32)) ? sdata[tid] : 0.f;
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_down_sync(0xffffffff, v, off);
            if (tid == 0) sdata[0] = v;
        }
        __syncthreads();
        float s = sdata[0] * scale;
        if (softcap > 0.f) s = softcap * tanhf(s / softcap);
        const float new_m = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.f : expf(m - new_m);
        const float w = expf(s - new_m);
        l = l * alpha + w;
        const float* vt = Vrow + (size_t)t * kvstride;
#pragma unroll
        for (int j = 0; j < kMaxOutPerThread; ++j) {
            const int d = tid + j * kThreads;
            if (d < HD) o_acc[j] = o_acc[j] * alpha + w * vt[d];
        }
        m = new_m;
        // 屏障：下一轮 lane 0 会覆写 sdata[0]，须等所有线程读完本轮 s。
        __syncthreads();
    }

    // ---- 3. 归一化 + 可选 sigmoid gate -------------------------------
#pragma unroll
    for (int j = 0; j < kMaxOutPerThread; ++j) {
        const int d = tid + j * kThreads;
        if (d >= HD) continue;
        float o = o_acc[j] / l;
        if (gate) o = o / (1.f + expf(-gate[d]));
        attn_out[(size_t)head * HD + d] = o;
    }
}

}  // namespace

bool attention_prepare(int max_t) {
    // online softmax 只用固定共享内存（kThreads 个 float），与 max_ctx 无关；
    // 这里仅确认 CUDA 设备可用，不再因上下文长度拒绝启用设备执行。
    if (max_t < 1) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
    return true;
}

bool attention_decode(const AttnArgs& a) {
    if (a.max_t < 1 || a.NH <= 0 || a.NK <= 0 || a.HD <= 0 || a.half < 0 ||
        a.HD > kThreads * kMaxOutPerThread || (a.NH % a.NK) != 0)
        return false;
    // 必须使用 c.stream（与 gemv_dev 同 stream），否则 CUDA Graph 录制时
    // kernel 在默认 stream 上 launch，不会被捕获到 Graph 中。
    cudaStream_t s = (cudaStream_t)duma::cuda::stream();
    if (a.write_kv) {
        k_kv_append<<<a.NK, kThreads, 0, s>>>(
            a.k_raw, a.v_raw, a.k_norm_w, a.k_cache, a.v_cache, a.cos_buf,
            a.sin_buf, a.NK, a.HD, a.half, a.rms_eps, a.p_dev,
            a.plain_norm, a.v_norm);
    }
    k_attention_decode<<<a.NH, kThreads, 0, s>>>(
        a.q_raw, a.k_raw, a.v_raw, a.q_norm_w, a.k_cache, a.v_cache,
        a.cos_buf, a.sin_buf, a.attn_out, a.NH, a.NK, a.HD, a.half,
        a.p_dev, a.max_t, a.scale, a.rms_eps, a.q_gate, a.plain_norm,
        a.window, a.softcap);
    if (cudaGetLastError() != cudaSuccess) return false;
    return true;
}

}  // namespace duma::cuda
