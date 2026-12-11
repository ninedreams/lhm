// duma CUDA attention kernel（Qwen3.5 gated full attention，单 token decode）。
//
// 一个 block 处理一个 head 的完整 attention：
//   1. q_norm (per-head RMSNorm) + RoPE
//   2. scores[t] = dot(q, K[t]) * scale, t ∈ [0, T)
//   3. softmax(scores)
//   4. o[d] = Σ_t probs[t] * V[t][d]
//   5. o *= sigmoid(gate)
// 同时写入 KV cache（k 过 k_norm + rope，v 原样）。
//
// Grid: NH blocks; Block: 256 threads (HD=256 时 1 thread/element)。
//
// 共享内存：动态分配 (kThreads + max_t) 个 float（reduce 暂存 + 每 token
// 一个 score）。max_t 由调用方传入（= 模型 max_ctx），加载期经
// attention_prepare 校验设备上限，超出即拒绝启用 CUDA —— 绝不静默截断
// 上下文（旧实现 kMaxT=4096 会在 -ctx 更大时丢掉前半段历史）。
#include <cstdio>

#include <cuda_runtime.h>

#include "duma/cuda_gemv.h"

namespace duma::cuda {

namespace {

constexpr int kThreads = 256;  // HD <= 256（模型层加载期校验）

// per-head RMSNorm (Gemma 风格: x * rsqrt(mean(x^2)+eps) * (1+w))
// sdata: 外部提供的 shared memory（kThreads 个 float）
__device__ inline void rmsnorm_head(const float* x, const float* w, int n,
                                    float eps, float* out, float* sdata) {
    const int tid = threadIdx.x;
    float ss = 0.f;
    for (int i = tid; i < n; i += kThreads) ss += x[i] * x[i];
    // block reduce
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_down_sync(0xffffffff, ss, off);
    }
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
    for (int i = tid; i < n; i += kThreads)
        out[i] = x[i] * inv * (1.f + w[i]);
    // 屏障：out 的每个元素由不同线程写入，而紧随其后的 rope_head 要读
    // out[d] 与 out[d+half]（d 与 d+half 通常落在不同 warp）。缺此屏障
    // 会读到上一 token 的残值 → KV cache / q 一半维度是脏数据。
    // 函数内所有线程必经此处、无分叉返回，故在函数末尾统一加屏障。
    __syncthreads();
}

// RoPE (partial, rotate_half 风格)
__device__ inline void rope_head(float* x, const float* cos_b,
                                 const float* sin_b, int half, int n) {
    const int tid = threadIdx.x;
    for (int d = tid; d < half; d += kThreads) {
        const float x1 = x[d], x2 = x[d + half];
        x[d]        = x1 * cos_b[d] - x2 * sin_b[d];
        x[d + half] = x2 * cos_b[d] + x1 * sin_b[d];
    }
}

// KV cache 写入：k 过 per-head RMSNorm + RoPE，v 原样拷贝。
// 必须单独 launch（在 attention 之前）：原先放在 k_attention_decode 里由
// head<NK 的 block 写、其它 block 读同一行，属跨 block 竞态，读到未写入
// 的当前行会污染分数。
__global__ void k_kv_append(const float *__restrict__ k_raw, const float *__restrict__ v_raw,
                            const float *__restrict__ k_norm_w, float *__restrict__ k_cache,
                            float *__restrict__ v_cache, const float *__restrict__ cos_b,
                            const float *__restrict__ sin_b, int NK, int HD, int half,
                            float rms_eps, const int *__restrict__ p_dev) {
    const int head = blockIdx.x;
    const int tid  = threadIdx.x;
    const int p    = *p_dev;
    __shared__ float sdata[kThreads];
    float *kc = k_cache + (size_t)p * NK * HD + (size_t)head * HD;
    rmsnorm_head(k_raw + (size_t)head * HD, k_norm_w, HD, rms_eps, kc, sdata);
    rope_head(kc, cos_b, sin_b, half, HD);
    float *vc = v_cache + (size_t)p * NK * HD + (size_t)head * HD;
    for (int d = tid; d < HD; d += kThreads) vc[d] = v_raw[(size_t)head * HD + d];
}

__global__ void k_attention_decode(const float *__restrict__ q_raw,     // (NH, 2*HD)
                                   const float *__restrict__ k_raw,     // (NK, HD)
                                   const float *__restrict__ v_raw,     // (NK, HD)
                                   const float *__restrict__ q_norm_w,  // (HD,)
                                   const float *__restrict__ k_norm_w,  // (HD,)
                                   float *__restrict__ k_cache,         // (ctx_len, NK*HD)
                                   float *__restrict__ v_cache,         // (ctx_len, NK*HD)
                                   const float *__restrict__ cos_buf,   // (half,)
                                   const float *__restrict__ sin_buf,   // (half,)
                                   float *__restrict__ attn_out,        // (NH, HD)
                                   int NH, int NK, int HD, int half,
                                   const int *__restrict__ p_dev,  // 设备端位置（CUDA Graph 兼容）
                                   int max_t,  // 共享内存中 scores 的容量（= 模型 max_ctx）
                                   float scale, float rms_eps) {
    const int head = blockIdx.x;  // 当前 head 索引 [0, NH)
    const int grp  = NK;          // GQA: head -> kv group
    const int g    = head / (NH / NK);  // 对应的 kv head 索引
    const int tid  = threadIdx.x;
    const int p    = *p_dev;  // 从设备内存读位置（CUDA Graph 录制时指针固定）
    const int T    = p + 1;

    // 动态共享内存布局：[kThreads 个 reduce 暂存 | max_t 个 score]
    extern __shared__ float smem[];
    float* sdata    = smem;
    float* s_scores = smem + kThreads;

    // ---- 1. q_norm + rope ------------------------------------------
    // q_raw[head] = [q (HD) | gate (HD)]
    const float* q_in  = q_raw + (size_t)head * 2 * HD;
    const float* gate  = q_in + HD;
    float* qh = attn_out + (size_t)head * HD;  // 临时复用输出缓冲
    rmsnorm_head(q_in, q_norm_w, HD, rms_eps, qh, sdata);  // 末尾自带屏障
    rope_head(qh, cos_buf, sin_buf, half, HD);
    // 屏障：rope 只改前 2*half 维，打分需读全部 HD 维（跨线程写后读）
    __syncthreads();

    // ---- 2. KV cache append 已由 k_kv_append 单独完成（见 wrapper）----

    // ---- 3. scores = q · K[0..T-1] * scale -------------------------
    // K cache 布局: (ctx_len, NK*HD)，head g 的 K[t] 在
    //   k_cache[t * NK * HD + g * HD + d]
    const float* Krow = k_cache + (size_t)g * HD;
    const float* Vrow = v_cache + (size_t)g * HD;
    const int64_t kvstride = (int64_t)NK * HD;

    // 每线程负责 HD/kThreads 个 d 维度的部分积，block reduce 得 score
    // T 由模型层在 host 侧保证 <= max_t（attention_prepare 已按 max_ctx
    // 校验过设备共享内存上限），此处限制仅作越界防御。
    const int nT = (T <= max_t) ? T : max_t;

    for (int t = 0; t < nT; ++t) {
        const float* kt = Krow + (size_t)t * kvstride;
        // dot(qh, kt, HD)：每线程部分积
        float acc = 0.f;
        for (int d = tid; d < HD; d += kThreads)
            acc += qh[d] * kt[d];
        // block reduce
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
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
        if (tid == 0) s_scores[t] = sdata[0] * scale;
        __syncthreads();
    }

    // ---- 4. softmax ------------------------------------------------
    if (tid == 0) {
        float mx = s_scores[0];
        for (int t = 1; t < nT; ++t) mx = fmaxf(mx, s_scores[t]);
        float sum = 0.f;
        for (int t = 0; t < nT; ++t) {
            s_scores[t] = expf(s_scores[t] - mx);
            sum += s_scores[t];
        }
        const float inv = 1.f / sum;
        for (int t = 0; t < nT; ++t) s_scores[t] *= inv;
    }
    __syncthreads();

    // ---- 5. o = Σ_t probs[t] * V[t]，再乘 sigmoid(gate) --------------
    // 每线程负责 HD/kThreads 个 d（HD <= kThreads）
    for (int d = tid; d < HD; d += kThreads) {
        float acc = 0.f;
        for (int t = 0; t < nT; ++t) {
            const float wgt = s_scores[t];
            if (wgt <= 0.f) continue;
            const float* vt = Vrow + (size_t)t * kvstride;
            acc += wgt * vt[d];
        }
        attn_out[(size_t)head * HD + d] = acc / (1.f + expf(-gate[d]));
    }
}

} // namespace

bool attention_prepare(int max_t) {
    if (max_t < 1) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;

    const size_t need = (size_t)(kThreads + (size_t)max_t) * sizeof(float);
    const size_t cap  = (size_t)prop.sharedMemPerBlockOptin;
    if (need > cap) {
        const size_t fit =
            (cap >= (size_t)kThreads * sizeof(float))
                ? cap / sizeof(float) - (size_t)kThreads
                : 0;
        std::fprintf(stderr,
                     "duma::cuda: attention 需要 %zu KB/block 共享内存"
                     "(max_ctx=%d)，设备上限 %zu KB，最多支持 %zu 个 token；"
                     "请减小 -ctx 或改用 cpu 后端\n",
                     need >> 10, max_t, cap >> 10, fit);
        return false;
    }
    // 超过 48KB 默认上限时必须显式 opt-in，且须在 CUDA Graph 录制之前完成
    // （capture 期间调用 cudaFuncSetAttribute 非法）。
    if (cudaFuncSetAttribute(k_attention_decode,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)need) != cudaSuccess) {
        std::fprintf(stderr,
                     "duma::cuda: attention 动态共享内存 opt-in 失败"
                     "(max_ctx=%d, %zu KB)\n",
                     max_t, need >> 10);
        return false;
    }
    return true;
}

bool attention_decode(const float *q_raw, const float *k_raw, const float *v_raw,
                      const float *q_norm_w, const float *k_norm_w, float *k_cache, float *v_cache,
                      const float *cos_buf, const float *sin_buf, float *attn_out, int NH, int NK,
                      int HD, int half, const int *p_dev, int max_t, float scale,
                      float rms_eps) {
    if (max_t < 1 || NH <= 0 || NK <= 0 || HD <= 0 || half < 0 ||
        HD > kThreads || (NH % NK) != 0)
        return false;
    // 必须使用 c.stream（与 gemv_dev 同 stream），否则 CUDA Graph 录制时
    // kernel 在默认 stream 上 launch，不会被捕获到 Graph 中。
    cudaStream_t s = (cudaStream_t)duma::cuda::stream();
    const size_t smem = (size_t)(kThreads + (size_t)max_t) * sizeof(float);
    // 先落 KV cache（独立 kernel，保证 attention 读到本 token 的 k/v）
    k_kv_append<<<NK, kThreads, 0, s>>>(k_raw, v_raw, k_norm_w, k_cache, v_cache, cos_buf, sin_buf,
                                        NK, HD, half, rms_eps, p_dev);
    k_attention_decode<<<NH, kThreads, smem, s>>>(q_raw, k_raw, v_raw, q_norm_w, k_norm_w, k_cache,
                                                  v_cache, cos_buf, sin_buf, attn_out, NH, NK, HD,
                                                  half, p_dev, max_t, scale, rms_eps);
    if (cudaGetLastError() != cudaSuccess) return false;
    return true;
}

} // namespace duma::cuda
