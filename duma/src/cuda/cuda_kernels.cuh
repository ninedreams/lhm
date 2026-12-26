// duma CUDA kernels（cuda_backend 与 cuda_gemv 共用）。
// 全部 f32 计算、行主序；语义与 src/cpu/ops_cpu.cpp 参考实现一致。
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace duma::cuda {

// ---- 元素级 ---------------------------------------------------------------

static __global__ void k_add(const float* __restrict__ a, const float* __restrict__ b,
                      float* __restrict__ c, size_t n, size_t bn,
                      int broadcast) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    c[i] = a[i] + (broadcast ? b[i % bn] : b[i]);
}

static __global__ void k_mul(const float* __restrict__ a, const float* __restrict__ b,
                      float* __restrict__ c, size_t n, size_t bn,
                      int broadcast) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    c[i] = a[i] * (broadcast ? b[i % bn] : b[i]);
}

static __global__ void k_silu(const float* __restrict__ x, float* __restrict__ y,
                       size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    y[i] = v / (1.0f + __expf(-v));
}

static __global__ void k_scale(const float* __restrict__ x, float* __restrict__ y,
                        float s, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = x[i] * s;
}

// f32 -> f16（round-to-nearest-even，与 __fp16 转换一致）
static __global__ void k_copy_f32_to_f16(const float* __restrict__ src,
                                  __half* __restrict__ dst, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2half_rn(src[i]);
}

// ---- 归约类（每 block 一行）-----------------------------------------------

// block 归约辅助：shared 数组 + 树形归约（blockDim.x 为 2 的幂）
template <int BLOCK>
__device__ __forceinline__ float block_reduce_sum(float v,
                                                  float* shared) {
    const int tid = threadIdx.x;
    shared[tid] = v;
    __syncthreads();
    for (int s = BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }
    return shared[0];
}

template <int BLOCK>
__device__ __forceinline__ float block_reduce_max(float v,
                                                  float* shared) {
    const int tid = threadIdx.x;
    shared[tid] = v;
    __syncthreads();
    for (int s = BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] = fmaxf(shared[tid], shared[tid + s]);
        __syncthreads();
    }
    return shared[0];
}

// y[r,:] = x[r,:] * rsqrt(mean(x^2)+eps) * w[:]；eps=1e-5（同 CPU/Metal）
template <int BLOCK>
static __global__ void k_rmsnorm(const float* __restrict__ x,
                          const float* __restrict__ w,
                          float* __restrict__ y, uint32_t n) {
    __shared__ float shared[BLOCK];
    const uint32_t r = blockIdx.x;
    const float* xr = x + (size_t)r * n;
    float*       yr = y + (size_t)r * n;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += BLOCK) {
        const float v = xr[i];
        ss += v * v;
    }
    const float total = block_reduce_sum<BLOCK>(ss, shared);
    __syncthreads();
    const float inv = rsqrtf(total / (float)n + 1e-5f);
    for (uint32_t i = threadIdx.x; i < n; i += BLOCK)
        yr[i] = xr[i] * inv * w[i];
}

// softmax along the last dim（两遍：max -> exp/sum -> 归一）
template <int BLOCK>
static __global__ void k_softmax(const float* __restrict__ x,
                          float* __restrict__ y, uint32_t n) {
    __shared__ float shared[BLOCK];
    const uint32_t r = blockIdx.x;
    const float* xr = x + (size_t)r * n;
    float*       yr = y + (size_t)r * n;
    float mx = -INFINITY;
    for (uint32_t i = threadIdx.x; i < n; i += BLOCK)
        mx = fmaxf(mx, xr[i]);
    mx = block_reduce_max<BLOCK>(mx, shared);
    __syncthreads();
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += BLOCK) {
        const float e = __expf(xr[i] - mx);
        yr[i] = e;
        sum += e;
    }
    sum = block_reduce_sum<BLOCK>(sum, shared);
    __syncthreads();
    const float inv = 1.0f / sum;
    for (uint32_t i = threadIdx.x; i < n; i += BLOCK)
        yr[i] *= inv;
}

// ---- RoPE ------------------------------------------------------------------
// grid = (hd/2 * rows)；i = pair index, r = 行（位置 pos0 + r）
static __global__ void k_rope(const float* __restrict__ q, float* __restrict__ y,
                       float theta, float pos0, uint32_t hd, size_t total) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const uint32_t i = (uint32_t)(idx % (hd / 2));
    const uint32_t r = (uint32_t)(idx / (hd / 2));
    const float pos   = pos0 + (float)r;
    const float freq  = powf(theta, -(float)(2 * i) / (float)hd);
    const float ang   = pos * freq;
    const float c = cosf(ang), s = sinf(ang);
    const float x0 = q[(size_t)r * hd + 2 * i];
    const float x1 = q[(size_t)r * hd + 2 * i + 1];
    y[(size_t)r * hd + 2 * i]     = x0 * c - x1 * s;
    y[(size_t)r * hd + 2 * i + 1] = x0 * s + x1 * c;
}

// ---- GEMV / MATMUL ---------------------------------------------------------

// y[M] = A[M,K] @ x[K]：每 block 一行，BLOCK 线程跨 K 累加 + 树形归约
template <int BLOCK>
static __global__ void k_gemv(const float* __restrict__ a, const float* __restrict__ x,
                       float* __restrict__ y, uint32_t m, uint32_t k) {
    __shared__ float shared[BLOCK];
    const uint32_t row = blockIdx.x;
    const float* arow = a + (size_t)row * k;
    float acc = 0.0f;
    for (uint32_t i = threadIdx.x; i < k; i += BLOCK)
        acc += arow[i] * x[i];
    acc = block_reduce_sum<BLOCK>(acc, shared);
    if (threadIdx.x == 0) y[row] = acc;
}

// C[M,N] = A[M,K] @ B[K,N]：16x16 输出 tile，BK=16，shared 分块
#define DUMA_MM_TILE 16
static __global__ void k_matmul(const float* __restrict__ a,
                         const float* __restrict__ b,
                         float* __restrict__ c,
                         uint32_t M, uint32_t N, uint32_t K) {
    __shared__ float As[DUMA_MM_TILE][DUMA_MM_TILE + 1];
    __shared__ float Bs[DUMA_MM_TILE][DUMA_MM_TILE + 1];
    const uint32_t m0 = blockIdx.y * DUMA_MM_TILE;
    const uint32_t n0 = blockIdx.x * DUMA_MM_TILE;
    const uint32_t tm = m0 + threadIdx.y;
    const uint32_t tn = n0 + threadIdx.x;
    float acc = 0.0f;
    for (uint32_t k0 = 0; k0 < K; k0 += DUMA_MM_TILE) {
        const uint32_t tk = k0 + threadIdx.x;
        const uint32_t tk2 = k0 + threadIdx.y;
        As[threadIdx.y][threadIdx.x] =
            (tm < M && tk < K) ? a[(size_t)tm * K + tk] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] =
            (tk2 < K && tn < N) ? b[(size_t)tk2 * N + tn] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (uint32_t k = 0; k < DUMA_MM_TILE; ++k)
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (tm < M && tn < N) c[(size_t)tm * N + tn] = acc;
}
#undef DUMA_MM_TILE

// ---- KV cache / transpose --------------------------------------------------

// k/v (rows, hd) 写入 cache (capacity, hd) 的 start 行；start 由设备端
// i64 标量给出（kv_cache_append 的第 5 个输入张量）。
static __global__ void k_kv_cache_append(const float* __restrict__ k,
                                  const float* __restrict__ v,
                                  float* __restrict__ kc,
                                  float* __restrict__ vc,
                                  const int64_t* __restrict__ start,
                                  uint32_t hd, size_t elems) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elems) return;
    const size_t off = (size_t)(*start) * hd;
    kc[off + i] = k[i];
    vc[off + i] = v[i];
}

// out[N,M] = in[M,N]（2D 转置）
static __global__ void k_transpose_2d(const float* __restrict__ in,
                               float* __restrict__ out,
                               uint32_t M, uint32_t N) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)M * N) return;
    const uint32_t m = (uint32_t)(idx / N);
    const uint32_t n = (uint32_t)(idx % N);
    out[(size_t)n * M + m] = in[idx];
}

// ---- 量化 gemv（cuda_gemv 用）----------------------------------------------
//
// K-quant 位流读取：LSB-first，与 src/quant/quant.cpp 解码端一致。
// 每线程处理一个 sub-block（16 元素），warp 归约得行点积。

// y[row] = W[row,:] @ x。W 行主序 K-quant（super-block 256）。
// 每行一个 warp（32 线程 = 32 sub-block 覆盖 2 个超块），warp 归约。
template <int BITS>
static __global__ void k_gemv_kq(const uint8_t* __restrict__ w,
                          const float* __restrict__ x,
                          float* __restrict__ y,
                          uint32_t rows, uint32_t cols) {
    constexpr uint32_t SB   = 256;                 // super-block 元素数
    constexpr uint32_t SUB  = 16;                  // sub-block 元素数
    constexpr int      HEAD = 10;                  // fp16 d + 8B scales
    constexpr int      AREA = SB * BITS / 8;       // 位流字节数
    constexpr int      ROWB = HEAD + AREA;         // 每超块字节数
    const float mid     = (float)((1 << BITS) - 1) * 0.5f;
    const float inv_mid = 1.0f / mid;

    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31;
    const uint8_t* rowp = w + (size_t)row * ((size_t)(cols >> 8) * ROWB);
    float acc = 0.0f;
    // 线程 lane 处理全局 sub-block 序号 s = lane, lane+32, ...
    for (uint32_t s = lane; s < (cols >> 4); s += 32) {
        const uint32_t blk = s >> 4;               // 超块号
        const uint32_t sb  = s & 15;               // 块内 sub-block 号
        const uint8_t* bp  = rowp + (size_t)blk * ROWB;
        const float d = __half2float(*(const __half*)bp);
        const uint8_t scb = bp[2 + (sb >> 1)];
        const int sc = (sb & 1) ? (scb >> 4) : (scb & 0x0f);
        const float f = d * (float)sc * inv_mid;
        const uint8_t* bits =
            bp + HEAD + (size_t)sb * (SUB * BITS / 8);
        const float* xs = x + (size_t)s * SUB;
        // 内联位流解包 + 点积（免 out16 数组中转）
        constexpr int BYTES = SUB * BITS / 8;
        uint8_t buf[BYTES];
        #pragma unroll
        for (int i = 0; i < BYTES; ++i) buf[i] = bits[i];
        constexpr uint32_t MASK = (1u << BITS) - 1;
        #pragma unroll
        for (int i = 0; i < (int)SUB; ++i) {
            const int bitpos = i * BITS;
            uint32_t q = 0;
            #pragma unroll
            for (int b = 0; b < BITS; ++b) {
                const int t = bitpos + b;
                q |= (uint32_t)((buf[t >> 3] >> (t & 7)) & 1) << b;
            }
            acc += (((float)q - mid) * f) * xs[i];
        }
    }
    // warp 归约
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// 融合版：y1 = W1 @ x, y2 = W2 @ x（同形状同 dtype，一次内核）
template <int BITS>
static __global__ void k_gemv2_kq(const uint8_t* __restrict__ w1,
                           const uint8_t* __restrict__ w2,
                           const float* __restrict__ x,
                           float* __restrict__ y1,
                           float* __restrict__ y2,
                           uint32_t rows, uint32_t cols) {
    constexpr uint32_t SB   = 256;
    constexpr uint32_t SUB  = 16;
    constexpr int      HEAD = 10;
    constexpr int      AREA = SB * BITS / 8;
    constexpr int      ROWB = HEAD + AREA;
    const float mid     = (float)((1 << BITS) - 1) * 0.5f;
    const float inv_mid = 1.0f / mid;

    const uint32_t row  = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31;
    const size_t   rowbytes = (size_t)(cols >> 8) * ROWB;
    const uint8_t* r1 = w1 + (size_t)row * rowbytes;
    const uint8_t* r2 = w2 + (size_t)row * rowbytes;
    float a1 = 0.0f, a2 = 0.0f;
    for (uint32_t s = lane; s < (cols >> 4); s += 32) {
        const uint32_t blk = s >> 4;
        const uint32_t sb  = s & 15;
        const uint8_t* b1 = r1 + (size_t)blk * ROWB;
        const uint8_t* b2 = r2 + (size_t)blk * ROWB;
        const float d1 = __half2float(*(const __half*)b1);
        const float d2 = __half2float(*(const __half*)b2);
        const uint8_t s1 = b1[2 + (sb >> 1)];
        const uint8_t s2 = b2[2 + (sb >> 1)];
        const int sc1 = (sb & 1) ? (s1 >> 4) : (s1 & 0x0f);
        const int sc2 = (sb & 1) ? (s2 >> 4) : (s2 & 0x0f);
        const float f1 = d1 * (float)sc1 * inv_mid;
        const float f2 = d2 * (float)sc2 * inv_mid;
        const uint8_t* bt1 = b1 + HEAD + (size_t)sb * (SUB * BITS / 8);
        const uint8_t* bt2 = b2 + HEAD + (size_t)sb * (SUB * BITS / 8);
        const float* xs = x + (size_t)s * SUB;
        constexpr int BYTES = SUB * BITS / 8;
        uint8_t buf1[BYTES], buf2[BYTES];
        #pragma unroll
        for (int i = 0; i < BYTES; ++i) {
            buf1[i] = bt1[i];
            buf2[i] = bt2[i];
        }
        constexpr uint32_t MASK = (1u << BITS) - 1;
        #pragma unroll
        for (int i = 0; i < (int)SUB; ++i) {
            const int bitpos = i * BITS;
            uint32_t q1 = 0, q2 = 0;
            #pragma unroll
            for (int b = 0; b < BITS; ++b) {
                const int t = bitpos + b;
                q1 |= (uint32_t)((buf1[t >> 3] >> (t & 7)) & 1) << b;
                q2 |= (uint32_t)((buf2[t >> 3] >> (t & 7)) & 1) << b;
            }
            const float xv = xs[i];
            a1 += (((float)q1 - mid) * f1) * xv;
            a2 += (((float)q2 - mid) * f2) * xv;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
        a2 += __shfl_down_sync(0xffffffffu, a2, off);
    }
    if (lane == 0) {
        y1[row] = a1;
        y2[row] = a2;
    }
}

// Q8_K：[fp16 d | int8 q[256]]，258 字节/超块
static __global__ void k_gemv_q8k(const uint8_t* __restrict__ w,
                           const float* __restrict__ x,
                           float* __restrict__ y,
                           uint32_t rows, uint32_t cols) {
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31;
    const uint8_t* rowp = w + (size_t)row * ((size_t)(cols >> 8) * 258);
    float acc = 0.0f;
    for (uint32_t s = lane; s < (cols >> 5); s += 32) {
        const uint32_t blk = s >> 3;
        const uint32_t sb  = s & 7;   // 8 段 int8 × 32
        const uint8_t* bp = rowp + (size_t)blk * 258;
        const float d = __half2float(*(const __half*)bp);
        const int8_t* q = (const int8_t*)(bp + 2) + (size_t)sb * 32;
        const float* xs = x + (size_t)s * 32;
        #pragma unroll
        for (int i = 0; i < 32; ++i) acc += (float)q[i] * d * xs[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// Q8_0：[fp16 d | int8 q[32]]，34 字节/块
static __global__ void k_gemv_q8_0(const uint8_t* __restrict__ w,
                            const float* __restrict__ x,
                            float* __restrict__ y,
                            uint32_t rows, uint32_t cols) {
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31;
    const uint8_t* rowp = w + (size_t)row * ((size_t)(cols >> 5) * 34);
    float acc = 0.0f;
    for (uint32_t s = lane; s < (cols >> 5); s += 32) {
        const uint8_t* bp = rowp + (size_t)s * 34;
        const float d = __half2float(*(const __half*)bp);
        const int8_t* q = (const int8_t*)(bp + 2);
        const float* xs = x + (size_t)s * 32;
        #pragma unroll
        for (int i = 0; i < 32; ++i) acc += (float)q[i] * d * xs[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// Q4_0：[fp16 d | u8 nibbles[16]]，18 字节/块；低 nibble = 偶下标
static __global__ void k_gemv_q4_0(const uint8_t* __restrict__ w,
                            const float* __restrict__ x,
                            float* __restrict__ y,
                            uint32_t rows, uint32_t cols) {
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31;
    const uint8_t* rowp = w + (size_t)row * ((size_t)(cols >> 5) * 18);
    float acc = 0.0f;
    for (uint32_t s = lane; s < (cols >> 5); s += 32) {
        const uint8_t* bp = rowp + (size_t)s * 18;
        const float d = __half2float(*(const __half*)bp);
        const uint8_t* nb = bp + 2;
        const float* xs = x + (size_t)s * 32;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint8_t byte = nb[i];
            acc += (float)((int)(byte & 0x0f) - 8) * d * xs[2 * i];
            acc += (float)((int)(byte >> 4) - 8) * d * xs[2 * i + 1];
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// F32：直接点积（tiny fixture / 未量化权重）
static __global__ void k_gemv_f32(const float* __restrict__ w,
                           const float* __restrict__ x,
                           float* __restrict__ y,
                           uint32_t rows, uint32_t cols) {
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31;
    const float* rowp = w + (size_t)row * cols;
    float acc = 0.0f;
    for (uint32_t i = lane; i < cols; i += 32) acc += rowp[i] * x[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// F16：2 字节/元素
static __global__ void k_gemv_f16(const uint8_t* __restrict__ w,
                           const float* __restrict__ x,
                           float* __restrict__ y,
                           uint32_t rows, uint32_t cols) {
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31;
    const __half* rowp = (const __half*)w + (size_t)row * cols;
    float acc = 0.0f;
    for (uint32_t i = lane; i < cols; i += 32)
        acc += __half2float(rowp[i]) * x[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// ---- 批量 gemm（prefill / 投机 verify）------------------------------------
// Y[t*R + r] = W[r,:] @ X[t*K + t']。每 block 一行（256 线程），
// 逐 token 串行归约：权重行驻 L2，反量化数据复用 n 次。

template <int BLOCK, int BITS>
static __global__ void k_gemm_kq(const uint8_t* __restrict__ w,
                          const float* __restrict__ X,
                          float* __restrict__ Y,
                          int n, uint32_t rows, uint32_t cols) {
    constexpr uint32_t SUB  = 16;
    constexpr int      HEAD = 10;
    constexpr int      AREA = 256 * BITS / 8;
    constexpr int      ROWB = HEAD + AREA;
    const float mid     = (float)((1 << BITS) - 1) * 0.5f;
    const float inv_mid = 1.0f / mid;

    const uint32_t row = blockIdx.x;
    const uint8_t* rowp = w + (size_t)row * ((size_t)(cols >> 8) * ROWB);
    __shared__ float shared[BLOCK];
    for (int t = 0; t < n; ++t) {
        const float* xs = X + (size_t)t * cols;
        float acc = 0.0f;
        // 每线程跨 sub-block 步进 BLOCK
        for (uint32_t s = threadIdx.x; s < (cols >> 4); s += BLOCK) {
            const uint32_t blk = s >> 4;
            const uint32_t sb  = s & 15;
            const uint8_t* bp = rowp + (size_t)blk * ROWB;
            const float d = __half2float(*(const __half*)bp);
            const uint8_t scb = bp[2 + (sb >> 1)];
            const int sc = (sb & 1) ? (scb >> 4) : (scb & 0x0f);
            const float f = d * (float)sc * inv_mid;
            const uint8_t* bits =
                bp + HEAD + (size_t)sb * (SUB * BITS / 8);
            const float* xv = xs + (size_t)s * SUB;
            constexpr int BYTES = SUB * BITS / 8;
            uint8_t buf[BYTES];
            #pragma unroll
            for (int i = 0; i < BYTES; ++i) buf[i] = bits[i];
            #pragma unroll
            for (int i = 0; i < (int)SUB; ++i) {
                const int bitpos = i * BITS;
                uint32_t q = 0;
                #pragma unroll
                for (int b = 0; b < BITS; ++b) {
                    const int tt = bitpos + b;
                    q |= (uint32_t)((buf[tt >> 3] >> (tt & 7)) & 1) << b;
                }
                acc += (((float)q - mid) * f) * xv[i];
            }
        }
        acc = block_reduce_sum<BLOCK>(acc, shared);
        __syncthreads();
        if (threadIdx.x == 0) Y[(size_t)t * rows + row] = acc;
    }
}

// 批量 gemm（基础块 / Q8_K）：每 block 一行，逐 token 归约。
// CH = 每线程处理的连续段元素数（Q8_0/Q4_0: 32 / Q8_K 段 32）。
template <int BLOCK>
static __global__ void k_gemm_q8_0(const uint8_t* __restrict__ w,
                            const float* __restrict__ X,
                            float* __restrict__ Y,
                            int n, uint32_t rows, uint32_t cols) {
    __shared__ float shared[BLOCK];
    const uint32_t row = blockIdx.x;
    const uint8_t* rowp = w + (size_t)row * ((size_t)(cols >> 5) * 34);
    for (int t = 0; t < n; ++t) {
        const float* xs = X + (size_t)t * cols;
        float acc = 0.0f;
        for (uint32_t s = threadIdx.x; s < (cols >> 5); s += BLOCK) {
            const uint8_t* bp = rowp + (size_t)s * 34;
            const float d = __half2float(*(const __half*)bp);
            const int8_t* q = (const int8_t*)(bp + 2);
            const float* xv = xs + (size_t)s * 32;
            #pragma unroll
            for (int i = 0; i < 32; ++i) acc += (float)q[i] * d * xv[i];
        }
        acc = block_reduce_sum<BLOCK>(acc, shared);
        __syncthreads();
        if (threadIdx.x == 0) Y[(size_t)t * rows + row] = acc;
    }
}

template <int BLOCK>
static __global__ void k_gemm_q4_0(const uint8_t* __restrict__ w,
                            const float* __restrict__ X,
                            float* __restrict__ Y,
                            int n, uint32_t rows, uint32_t cols) {
    __shared__ float shared[BLOCK];
    const uint32_t row = blockIdx.x;
    const uint8_t* rowp = w + (size_t)row * ((size_t)(cols >> 5) * 18);
    for (int t = 0; t < n; ++t) {
        const float* xs = X + (size_t)t * cols;
        float acc = 0.0f;
        for (uint32_t s = threadIdx.x; s < (cols >> 5); s += BLOCK) {
            const uint8_t* bp = rowp + (size_t)s * 18;
            const float d = __half2float(*(const __half*)bp);
            const uint8_t* nb = bp + 2;
            const float* xv = xs + (size_t)s * 32;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint8_t byte = nb[i];
                acc += (float)((int)(byte & 0x0f) - 8) * d * xv[2 * i];
                acc += (float)((int)(byte >> 4) - 8) * d * xv[2 * i + 1];
            }
        }
        acc = block_reduce_sum<BLOCK>(acc, shared);
        __syncthreads();
        if (threadIdx.x == 0) Y[(size_t)t * rows + row] = acc;
    }
}

template <int BLOCK>
static __global__ void k_gemm_q8k(const uint8_t* __restrict__ w,
                           const float* __restrict__ X,
                           float* __restrict__ Y,
                           int n, uint32_t rows, uint32_t cols) {
    __shared__ float shared[BLOCK];
    const uint32_t row = blockIdx.x;
    const uint8_t* rowp = w + (size_t)row * ((size_t)(cols >> 8) * 258);
    for (int t = 0; t < n; ++t) {
        const float* xs = X + (size_t)t * cols;
        float acc = 0.0f;
        for (uint32_t s = threadIdx.x; s < (cols >> 5); s += BLOCK) {
            const uint32_t blk = s >> 3;
            const uint32_t sb  = s & 7;
            const uint8_t* bp = rowp + (size_t)blk * 258;
            const float d = __half2float(*(const __half*)bp);
            const int8_t* q = (const int8_t*)(bp + 2) + (size_t)sb * 32;
            const float* xv = xs + (size_t)s * 32;
            #pragma unroll
            for (int i = 0; i < 32; ++i) acc += (float)q[i] * d * xv[i];
        }
        acc = block_reduce_sum<BLOCK>(acc, shared);
        __syncthreads();
        if (threadIdx.x == 0) Y[(size_t)t * rows + row] = acc;
    }
}

} // namespace duma::cuda
