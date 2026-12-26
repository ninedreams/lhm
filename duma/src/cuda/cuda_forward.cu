// duma CUDA 全 forward pass kernel（Qwen3.5 decode 单 token）。
//
// 提供模型层全 GPU forward 所需的逐元素/小矩阵 kernel：
//   - rmsnorm：Gemma 式 (1+w) 缩放
//   - swiglu：silu(gate) * up
//   - residual_add：x += out
//   - deltanet：conv1d + l2norm + recurrent gated delta rule + gated norm
//
// 所有 kernel 使用调用方传入的 cudaStream_t（与 gemv_dev 同 stream，
// 保证顺序）。
#include <cuda_runtime.h>

#include "duma/cuda_gemv.h"

namespace duma::cuda {

namespace {

constexpr int kThreads = 256;

// ---- RMSNorm (Gemma: x * rsqrt(mean(x^2)+eps) * (1+w)) ----------------
__global__ void k_rmsnorm(const float* __restrict__ x,
                          const float* __restrict__ w,
                          float* __restrict__ out,
                          int n, float eps) {
    const int tid = threadIdx.x;
    float ss = 0.f;
    for (int i = tid; i < n; i += kThreads) ss += x[i] * x[i];
    __shared__ float sdata[kThreads];
    // warp 内归约只能从 off=16 起（__shfl_down_sync 不跨 warp；off>=32
    // 时 lane+off 越界返回自身，会把 ss 重复累加导致 norm 值错误）
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    const int warp = tid / 32, lane = tid % 32;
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
}

// ---- SwiGLU: out[i] = silu(gate[i]) * up[i] ----------------------------
__global__ void k_swiglu(const float* __restrict__ gate,
                         const float* __restrict__ up,
                         float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g / (1.f + __expf(-g))) * up[i];
    }
}

// ---- Residual add: x[i] += out[i] --------------------------------------
__global__ void k_residual_add(float* __restrict__ x,
                               const float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += out[i];
}

// ---- DeltaNet recurrent step（单 token decode）-------------------------
// 每 block 处理一个 v-head。
__global__ void k_deltanet(const float* __restrict__ qkv,
                           const float* __restrict__ z,
                           const float* __restrict__ a,
                           const float* __restrict__ b,
                           const float* __restrict__ conv_w,
                           float* __restrict__ conv_hist,
                           float* __restrict__ state,
                           const float* __restrict__ a_log,
                           const float* __restrict__ dt_bias,
                           const float* __restrict__ gnorm,
                           float* __restrict__ out,
                           int nklin, int nv, int dk, int dv, int KW,
                           float rms_eps) {
    const int head = blockIdx.x;
    if (head >= nv) return;
    const int tid = threadIdx.x;
    const int rep = nv / nklin;
    const int kh = head / rep;
    const int C = 2 * nklin * dk + nv * dv;
    const int hist_rows = KW - 1;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_z[128];
    __shared__ float s_u[128];
    __shared__ float s_red[32];

    const int v_off = 2 * nklin * dk + head * dv;
    const int q_off = kh * dk;
    const int k_off = nklin * dk + kh * dk;

    // conv1d + silu for q
    for (int d = tid; d < dk; d += kThreads) {
        const int ch = q_off + d;
        float acc = 0.f;
        for (int j = 0; j < hist_rows; ++j)
            acc += conv_w[(size_t)ch * KW + j] *
                   conv_hist[(size_t)j * C + ch];
        acc += conv_w[(size_t)ch * KW + KW - 1] * qkv[ch];
        s_q[d] = acc / (1.f + __expf(-acc));
    }
    // conv1d + silu for k
    for (int d = tid; d < dk; d += kThreads) {
        const int ch = k_off + d;
        float acc = 0.f;
        for (int j = 0; j < hist_rows; ++j)
            acc += conv_w[(size_t)ch * KW + j] *
                   conv_hist[(size_t)j * C + ch];
        acc += conv_w[(size_t)ch * KW + KW - 1] * qkv[ch];
        s_k[d] = acc / (1.f + __expf(-acc));
    }
    // conv1d + silu for v
    for (int d = tid; d < dv; d += kThreads) {
        const int ch = v_off + d;
        float acc = 0.f;
        for (int j = 0; j < hist_rows; ++j)
            acc += conv_w[(size_t)ch * KW + j] *
                   conv_hist[(size_t)j * C + ch];
        acc += conv_w[(size_t)ch * KW + KW - 1] * qkv[ch];
        s_v[d] = acc / (1.f + __expf(-acc));
    }
    for (int d = tid; d < dv; d += kThreads)
        s_z[d] = z[head * dv + d];
    __syncthreads();

    // l2norm(q) * qscale
    {
        const float qscale = 1.f / sqrtf((float)dk);
        float ss = 0.f;
        for (int d = tid; d < dk; d += kThreads) ss += s_q[d] * s_q[d];
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
        const int warp = tid / 32, lane = tid % 32;
        if (lane == 0) s_red[warp] = ss;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < (kThreads / 32)) ? s_red[tid] : 0.f;
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_down_sync(0xffffffff, v, off);
            if (tid == 0) s_red[0] = v;
        }
        __syncthreads();
        const float inv = rsqrtf(s_red[0] + 1e-6f);
        for (int d = tid; d < dk; d += kThreads)
            s_q[d] *= inv * qscale;
    }
    // 屏障：下一段会覆写共享归约缓冲 s_red，必须等所有线程读完 s_red[0]
    __syncthreads();
    // l2norm(k)
    {
        float ss = 0.f;
        for (int d = tid; d < dk; d += kThreads) ss += s_k[d] * s_k[d];
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
        const int warp = tid / 32, lane = tid % 32;
        if (lane == 0) s_red[warp] = ss;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < (kThreads / 32)) ? s_red[tid] : 0.f;
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_down_sync(0xffffffff, v, off);
            if (tid == 0) s_red[0] = v;
        }
        __syncthreads();
        const float inv = rsqrtf(s_red[0] + 1e-6f);
        for (int d = tid; d < dk; d += kThreads)
            s_k[d] *= inv;
    }
    __syncthreads();

    // beta, g, decay（g = -exp(A_log) * softplus(a + dt_bias)，与 CPU 一致）
    const float beta = 1.f / (1.f + __expf(-b[head]));
    const float a_val = a[head] + dt_bias[head];
    const float sp = (a_val > 20.f) ? a_val : __logf(1.f + __expf(a_val));
    const float g = -__expf(a_log[head]) * sp;
    const float decay = __expf(g);

    // recurrent state update
    float* S = state + (size_t)head * dk * dv;
    for (int idx = tid; idx < dk * dv; idx += kThreads)
        S[idx] *= decay;
    __syncthreads();

    // u = (v - S^T k) * beta
    for (int d = tid; d < dv; d += kThreads) {
        float acc = 0.f;
        for (int e = 0; e < dk; ++e) acc += S[(size_t)e * dv + d] * s_k[e];
        s_u[d] = (s_v[d] - acc) * beta;
    }
    __syncthreads();

    // S += k u^T
    for (int idx = tid; idx < dk * dv; idx += kThreads) {
        const int e = idx / dv;
        const int d = idx % dv;
        S[idx] += s_k[e] * s_u[d];
    }
    __syncthreads();

    // o = S^T q
    for (int d = tid; d < dv; d += kThreads) {
        float acc = 0.f;
        for (int e = 0; e < dk; ++e) acc += S[(size_t)e * dv + d] * s_q[e];
        out[head * dv + d] = acc;
    }

    // gated rmsnorm
    {
        float* oh = out + head * dv;
        float ss = 0.f;
        for (int d = tid; d < dv; d += kThreads) ss += oh[d] * oh[d];
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
        const int warp = tid / 32, lane = tid % 32;
        if (lane == 0) s_red[warp] = ss;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < (kThreads / 32)) ? s_red[tid] : 0.f;
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_down_sync(0xffffffff, v, off);
            if (tid == 0) s_red[0] = v;
        }
        __syncthreads();
        const float inv = rsqrtf(s_red[0] / (float)dv + rms_eps);
        // gated RMSNorm：x * inv * w * silu(z)（w 不带 1+，与
        // ops::rmsnorm_gated 一致）
        for (int d = tid; d < dv; d += kThreads) {
            const float zg = s_z[d] / (1.f + __expf(-s_z[d]));
            oh[d]          = oh[d] * inv * gnorm[d] * zg;
        }
    }

    // conv_hist shift 由独立 kernel 在 k_deltanet 之后执行（跨 block 写
    // 与其它 head 的读存在竞态，不能在本 kernel 内完成）。
}

// 因果卷积历史前移 + 写入当前 token 的 qkv（必须在 k_deltanet 之后单独
// launch：k_deltanet 的多个 block 都会读 conv_hist，block 内写会与其竞态）。
__global__ void k_conv_hist_shift(const float *__restrict__ qkv, float *__restrict__ conv_hist,
                                  int C, int hist_rows) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C)
        return;
    for (int j = 0; j + 1 < hist_rows; ++j)
        conv_hist[(size_t)j * C + ch] = conv_hist[(size_t)(j + 1) * C + ch];
    conv_hist[(size_t)(hist_rows - 1) * C + ch] = qkv[ch];
}

// ---- Gemma4 扩展：plain RMSNorm / Scale / GeGLU / softcap / PLE ----------
// plain RMSNorm：out = x * rsqrt(mean(x^2)+eps) * w（不带 1+）
__global__ void k_rmsnorm_plain(const float* __restrict__ x,
                                const float* __restrict__ w,
                                float* __restrict__ out, int n, float eps) {
    const int tid = threadIdx.x;
    float ss = 0.f;
    for (int i = tid; i < n; i += kThreads) ss += x[i] * x[i];
    __shared__ float sdata[kThreads];
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_down_sync(0xffffffff, ss, off);
    const int warp = tid / 32, lane = tid % 32;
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
        out[i] = x[i] * inv * w[i];
}

__global__ void k_scale_inplace(float* __restrict__ x, int n, float s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

// GeGLU: out[i] = gelu_tanh(a[i]) * b[off_b + i]
__global__ void k_geglu(const float* __restrict__ a,
                        const float* __restrict__ b,
                        float* __restrict__ out, int n, int64_t off_b) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = a[i];
    const float c = 0.7978845608028654f;
    const float inner = c * (v + 0.044715f * v * v * v);
    const float g = 0.5f * v * (1.f + tanhf(inner));
    out[i] = g * b[off_b + i];
}

__global__ void k_softcap(float* __restrict__ x, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

// PLE 逐层归一化 + per-layer embedding 融合：每 block 处理一层切片
__global__ void k_ple_finalize(float* __restrict__ u,
                               const float* __restrict__ pe,
                               const float* __restrict__ norm_w,
                               int ple_dim, int n_layers, float eps,
                               float pe_scale, float inv_sqrt_h) {
    const int l = blockIdx.x;
    if (l >= n_layers) return;
    const int tid = threadIdx.x;
    float* ul = u + (size_t)l * ple_dim;
    const float* pel = pe + (size_t)l * ple_dim;
    float ss = 0.f;
    for (int i = tid; i < ple_dim; i += kThreads) {
        const float t = ul[i] * inv_sqrt_h;
        ss += t * t;
    }
    __shared__ float sdata[kThreads];
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_down_sync(0xffffffff, ss, off);
    const int warp = tid / 32, lane = tid % 32;
    if (lane == 0) sdata[warp] = ss;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (kThreads / 32)) ? sdata[tid] : 0.f;
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffff, v, off);
        if (tid == 0) sdata[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(sdata[0] / (float)ple_dim + eps);
    const float inv_sqrt2 = 0.70710678118654752f;
    for (int i = tid; i < ple_dim; i += kThreads) {
        const float t = ul[i] * inv_sqrt_h;
        ul[i] = (t * inv * norm_w[i] + pe_scale * pel[i]) * inv_sqrt2;
    }
}

}  // namespace

// ---- 公共 API -----------------------------------------------------------
// 内部使用 cuda_gemv 的 Ctx stream（与 gemv_dev 同 stream，保证顺序）。

namespace {
// 获取 stream（从 cuda_gemv 的 Ctx 单例）
cudaStream_t get_stream() {
    // 通过 cuda_gemv.cu 暴露的 stream() 获取
    return (cudaStream_t)duma::cuda::stream();
}
}  // namespace

void rmsnorm_dev(const float* x, const float* w, float* out, int n,
                 float eps) {
    k_rmsnorm<<<1, kThreads, 0, get_stream()>>>(x, w, out, n, eps);
}

void swiglu_dev(const float* gate, const float* up, float* out, int n) {
    const int blocks = (n + kThreads - 1) / kThreads;
    k_swiglu<<<blocks, kThreads, 0, get_stream()>>>(gate, up, out, n);
}

void residual_add_dev(float* x, const float* out, int n) {
    const int blocks = (n + kThreads - 1) / kThreads;
    k_residual_add<<<blocks, kThreads, 0, get_stream()>>>(x, out, n);
}

void deltanet_step_dev(const DeltaNetArgs& a) {
    k_deltanet<<<a.nv, kThreads, 0, get_stream()>>>(
        a.qkv, a.z, a.a, a.b, a.conv_w, a.conv_hist, a.state, a.a_log,
        a.dt_bias, a.gnorm, a.out,
        a.nk, a.nv, a.dk, a.dv, a.kw, a.rms_eps);
    // conv 历史前移：必须等所有 head 都读完旧历史（单独 kernel 天然串行）
    const int C         = 2 * a.nk * a.dk + a.nv * a.dv;
    const int hist_rows = a.kw - 1;
    if (hist_rows > 0 && C > 0) {
        const int blocks = (C + kThreads - 1) / kThreads;
        k_conv_hist_shift<<<blocks, kThreads, 0, get_stream()>>>(a.qkv, a.conv_hist,
                                                                 C, hist_rows);
    }
}

void rmsnorm_plain_dev(const float* x, const float* w, float* out, int n,
                       float eps) {
    k_rmsnorm_plain<<<1, kThreads, 0, get_stream()>>>(x, w, out, n, eps);
}

void scale_dev(float* x, int n, float s) {
    if (n <= 0) return;
    const int blocks = (n + kThreads - 1) / kThreads;
    k_scale_inplace<<<blocks, kThreads, 0, get_stream()>>>(x, n, s);
}

void geglu_dev(const float* a, const float* b, float* out, int n,
               int64_t off_b) {
    if (n <= 0) return;
    const int blocks = (n + kThreads - 1) / kThreads;
    k_geglu<<<blocks, kThreads, 0, get_stream()>>>(a, b, out, n, off_b);
}

void softcap_dev(float* x, int n, float cap) {
    if (n <= 0 || cap <= 0.f) return;
    const int blocks = (n + kThreads - 1) / kThreads;
    k_softcap<<<blocks, kThreads, 0, get_stream()>>>(x, n, cap);
}

bool ple_prepare_dev(uint32_t dtype, const uint8_t* proj_w,
                     const float* x_dev, const float* pe_dev, float* u_dev,
                     const float* norm_w_dev, int hidden, int ple_dim,
                     int n_layers, float eps, float pe_scale,
                     float inv_sqrt_h) {
    if (!proj_w || !x_dev || !pe_dev || !u_dev || !norm_w_dev || hidden <= 0 ||
        ple_dim <= 0 || n_layers <= 0)
        return false;
    const uint32_t rows = (uint32_t)(n_layers * ple_dim);
    if (!duma::cuda::gemv_dev(dtype, proj_w, x_dev, u_dev, rows,
                              (uint32_t)hidden))
        return false;
    k_ple_finalize<<<n_layers, kThreads, 0, get_stream()>>>(
        u_dev, pe_dev, norm_w_dev, ple_dim, n_layers, eps, pe_scale,
        inv_sqrt_h);
    return cudaGetLastError() == cudaSuccess;
}

void* stream() {
    // 返回 cuda_gemv 的 Ctx stream
    // 这里需要访问 Ctx 单例——通过 extern 声明
    extern cudaStream_t lhm_cuda_gemv_stream();
    return (void*)lhm_cuda_gemv_stream();
}

}  // namespace duma::cuda
