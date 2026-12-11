// duma CPU kernels: f32 reference implementations (OpCode 粒度).
// Correctness first; Accelerate/vDSP optimizations are a later iteration.
//
// 与模型层 lhm::ops 的重复数学已合并到 L0 duma::ref（唯一 CPU 参考
// 算子），本文件只保留 OpCode 的形状校验、stride/广播规则与张量适配。
#include "cpu/ops_cpu.h"

#include "duma/reference_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>

// 跨平台半精度原生类型：ARM 用 __fp16，其他平台（x86-64 等）用 _Float16。
#if defined(__arm__) || defined(__aarch64__)
using duma_f16_native = __fp16;
#else
using duma_f16_native = _Float16;
#endif

namespace duma::cpu {

namespace {

inline const float* f32p(const Tensor& t) {
    return (const float*)t.data();
}
inline float* f32p_m(Tensor& t) {
    return (float*)t.data();
}

void require_f32(const Tensor& t, const char* what) {
    check(t.dtype() == DType::F32, std::string(what) + ": f32 only for now");
}

} // namespace

// C[M,N] += A[M,K] @ B[K,N] (row-major, strided inputs supported)
void matmul(const std::vector<Tensor*>& ins) {
    check(ins.size() == 3, "matmul: expect (a, b, c)");
    Tensor& A = *ins[0];
    Tensor& B = *ins[1];
    Tensor& C = *ins[2];
    require_f32(A, "matmul");
    require_f32(B, "matmul");
    require_f32(C, "matmul");
    check(A.ndim() == 2 && B.ndim() == 2 && C.ndim() == 2,
          "matmul: 2D tensors required");
    const int64_t M = A.dim(0), K = A.dim(1), N = B.dim(1);
    check(B.dim(0) == K && C.dim(0) == M && C.dim(1) == N,
          "matmul: shape mismatch");

    const float* pa = f32p(A);
    const float* pb = f32p(B);
    float*       pc = f32p_m(C);
    const int64_t sa0 = A.strides()[0], sa1 = A.strides()[1];
    const int64_t sb0 = B.strides()[0], sb1 = B.strides()[1];
    const int64_t sc0 = C.strides()[0], sc1 = C.strides()[1];

    for (int64_t m = 0; m < M; ++m) {
        const float* arow = pa + m * sa0;
        float*       crow = pc + m * sc0;
        for (int64_t n = 0; n < N; ++n) crow[n * sc1] = 0.f;
        for (int64_t k = 0; k < K; ++k) {
            const float av = arow[k * sa1];
            if (av == 0.f) continue;
            const float* brow = pb + k * sb0;
            for (int64_t n = 0; n < N; ++n)
                crow[n * sc1] += av * brow[n * sb1];
        }
    }
}

// y[M] = A[M,K] @ x[K]
void gemv(const std::vector<Tensor*>& ins) {
    check(ins.size() == 3, "gemv: expect (a, x, y)");
    Tensor& A = *ins[0];
    Tensor& x = *ins[1];
    Tensor& y = *ins[2];
    require_f32(A, "gemv");
    check(A.ndim() == 2 && x.ndim() == 1 && y.ndim() == 1,
          "gemv: rank mismatch");
    const int64_t M = A.dim(0), K = A.dim(1);
    check(x.dim(0) == K && y.dim(0) == M, "gemv: shape mismatch");

    const float* pa = f32p(A);
    const float* px = f32p(x);
    float*       py = f32p_m(y);
    const int64_t sa0 = A.strides()[0], sa1 = A.strides()[1];

    for (int64_t m = 0; m < M; ++m) {
        const float* arow = pa + m * sa0;
        float acc = 0.f;
        for (int64_t k = 0; k < K; ++k) acc += arow[k * sa1] * px[k];
        py[m] = acc;
    }
}

// c = a + b, b broadcasts along dim 0 of a
void add(const std::vector<Tensor*>& ins) {
    check(ins.size() == 3, "add: expect (a, b, c)");
    Tensor& A = *ins[0];
    Tensor& B = *ins[1];
    Tensor& C = *ins[2];
    require_f32(A, "add");
    const int64_t n = A.numel();
    check(C.numel() == n, "add: output size mismatch");
    check(B.numel() == n || (B.ndim() == 1 && n % B.numel() == 0 &&
          B.numel() == (A.ndim() == 1 ? n : A.dim(A.ndim() - 1))),
          "add: b must match a or its last dim");
    const bool broadcast = B.numel() != n;
    const int64_t bn = B.numel();
    const float* pa = f32p(A);
    const float* pb = f32p(B);
    float*       pc = f32p_m(C);
    duma::ref::add_broadcast(pa, pb, n, bn, broadcast, pc);
}

// c = a * b, same broadcast rule as add
void mul(const std::vector<Tensor*>& ins) {
    check(ins.size() == 3, "mul: expect (a, b, c)");
    Tensor& A = *ins[0];
    Tensor& B = *ins[1];
    Tensor& C = *ins[2];
    require_f32(A, "mul");
    const int64_t n = A.numel();
    check(C.numel() == n, "mul: output size mismatch");
    const bool broadcast = B.numel() != n;
    const int64_t bn = B.numel();
    if (broadcast) check(n % bn == 0, "mul: bad broadcast shape");
    const float* pa = f32p(A);
    const float* pb = f32p(B);
    float*       pc = f32p_m(C);
    duma::ref::mul_broadcast(pa, pb, n, bn, broadcast, pc);
}

// out = silu(in); in-place allowed
void silu(const std::vector<Tensor*>& ins) {
    check(ins.size() == 2, "silu: expect (x, out)");
    Tensor& X = *ins[0];
    Tensor& Y = *ins[1];
    require_f32(X, "silu");
    check(X.numel() == Y.numel(), "silu: size mismatch");
    const float* px = f32p(X);
    float*       py = f32p_m(Y);
    const int64_t n = X.numel();
    for (int64_t i = 0; i < n; ++i) py[i] = duma::ref::silu(px[i]);
}

// out = gelu_tanh(in); in-place allowed（Gemma4 GeGLU 的门控激活）
void gelu(const std::vector<Tensor*>& ins) {
    check(ins.size() == 2, "gelu: expect (x, out)");
    Tensor& X = *ins[0];
    Tensor& Y = *ins[1];
    require_f32(X, "gelu");
    check(X.numel() == Y.numel(), "gelu: size mismatch");
    const float* px = f32p(X);
    float*       py = f32p_m(Y);
    const int64_t n = X.numel();
    for (int64_t i = 0; i < n; ++i) py[i] = duma::ref::gelu_tanh(px[i]);
}

// out = in * scalar; in-place allowed
void scale(const std::vector<Tensor*>& ins,
           const std::vector<float>& fargs) {
    check(ins.size() == 2, "scale: expect (x, out)");
    check(fargs.size() == 1, "scale: expect 1 scalar arg");
    Tensor& X = *ins[0];
    Tensor& Y = *ins[1];
    check(X.numel() == Y.numel(), "scale: size mismatch");
    const float s = fargs[0];
    const float* px = f32p(X);
    float*       py = f32p_m(Y);
    const int64_t n = X.numel();
    for (int64_t i = 0; i < n; ++i) py[i] = px[i] * s;
}

// out[r,:] = rmsnorm(x[r,:]) * weight[:]  ; x (rows,n) w (n,) out (rows,n)
void rmsnorm(const std::vector<Tensor*>& ins) {
    check(ins.size() == 3, "rmsnorm: expect (x, w, out)");
    Tensor& X = *ins[0];
    Tensor& W = *ins[1];
    Tensor& Y = *ins[2];
    require_f32(X, "rmsnorm");
    check(X.ndim() == 2, "rmsnorm: x must be 2D");
    const int64_t rows = X.dim(0), n = X.dim(1);
    check(W.numel() == n && Y.numel() == X.numel(),
          "rmsnorm: shape mismatch");
    constexpr float eps = 1e-5f;
    const float* px = f32p(X);
    const float* pw = f32p(W);
    float*       py = f32p_m(Y);
    const int64_t sx0 = X.strides()[0], sx1 = X.strides()[1];
    for (int64_t r = 0; r < rows; ++r)
        duma::ref::rmsnorm_gated(px + r * sx0, pw, n, eps, py + r * n, sx1);
}

// out = softmax(in) along the last dim; in-place allowed
void softmax(const std::vector<Tensor*>& ins) {
    check(ins.size() == 2, "softmax: expect (x, out)");
    Tensor& X = *ins[0];
    Tensor& Y = *ins[1];
    require_f32(X, "softmax");
    check(X.ndim() >= 1 && Y.shape() == X.shape(),
          "softmax: shape mismatch");
    const int64_t n = X.dim(X.ndim() - 1);
    const int64_t rows = X.numel() / n;
    const float* px = f32p(X);
    float*       py = f32p_m(Y);
    for (int64_t r = 0; r < rows; ++r)
        duma::ref::softmax_row(px + r * n, n, py + r * n);
}

// RoPE: q (rows, head_dim) rotated in place into out.
// fargs: [theta, position]. rows are consecutive positions pos..pos+rows-1.
void rope(const std::vector<Tensor*>& ins,
          const std::vector<float>& fargs) {
    check(ins.size() == 2, "rope: expect (q, out)");
    check(fargs.size() == 2, "rope: expect fargs [theta, pos]");
    Tensor& Q = *ins[0];
    Tensor& Y = *ins[1];
    require_f32(Q, "rope");
    check(Q.ndim() == 2 && Y.shape() == Q.shape(), "rope: shape mismatch");
    const int64_t rows = Q.dim(0), hd = Q.dim(1);
    check(hd % 2 == 0, "rope: head_dim must be even");
    const float theta = fargs[0];
    const float pos0  = fargs[1];
    const float* pq = f32p(Q);
    float*       py = f32p_m(Y);
    const int64_t sq0 = Q.strides()[0], sq1 = Q.strides()[1];
    for (int64_t r = 0; r < rows; ++r) {
        const float pos = pos0 + (float)r;
        for (int64_t i = 0; i < hd / 2; ++i) {
            float c = 0.f, s = 0.f;
            duma::ref::rope_angles(pos, (int)i, (int)hd, theta, c, s);
            const float x0 = pq[r * sq0 + (2 * i) * sq1];
            const float x1 = pq[r * sq0 + (2 * i + 1) * sq1];
            py[r * hd + 2 * i]     = x0 * c - x1 * s;
            py[r * hd + 2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

// out = in (dtype cast allowed；strided 源支持，如转置视图 densify)
void copy(const std::vector<Tensor*>& ins) {
    check(ins.size() == 2, "copy: expect (src, dst)");
    Tensor& S = *ins[0];
    Tensor& D = *ins[1];
    check(S.numel() == D.numel(), "copy: size mismatch");
    check(D.is_contiguous(), "copy: dst must be contiguous");

    // 快路径：双方均 dense 且同 dtype —— 纯 memcpy
    if (S.dtype() == D.dtype() && S.is_contiguous()) {
        std::memcpy(D.data(), S.data(),
                    (size_t)S.numel() * dtype_size(S.dtype()));
        return;
    }
    // strided 源（如转置视图 -> contiguous()）：按 stride 逐元素寻址。
    // 最内维（stride==1）一行一次 memcpy，避免每元素一次除法。
    const int64_t n  = S.numel();
    const Shape&  st = S.strides();
    const int64_t nd = (int64_t)st.size();
    const int64_t inner =
        (nd > 0 && st[(size_t)nd - 1] == 1) ? S.dim(nd - 1) : 1;

    if (S.dtype() == D.dtype() && S.dtype() == DType::F32) {
        const float* ps = f32p(S);
        float*       pd = f32p_m(D);
        for (int64_t i = 0; i < n; i += inner) {
            int64_t off = 0, rem = i;
            for (int64_t d = nd - 1; d >= 0; --d) {
                off += (rem % S.dim(d)) * st[(size_t)d];
                rem /= S.dim(d);
            }
            std::memcpy(pd + i, ps + off, sizeof(float) * (size_t)inner);
        }
        return;
    }
    check(S.dtype() == DType::F32 && D.dtype() == DType::F16,
          "copy: only f32->f16 cast supported");
    const float* ps = f32p(S);
    uint16_t*   pd = (uint16_t*)D.data();
    // 快路径：源 dense（常见），无逐元素 div/mod 寻址开销
    if (S.is_contiguous()) {
        for (int64_t i = 0; i < n; ++i) {
            // 编译器原生半精度转换（IEEE round-to-nearest-even）
            const duma_f16_native h = (duma_f16_native)ps[i];
            std::memcpy(&pd[i], &h, 2);
        }
        return;
    }
    for (int64_t i = 0; i < n; ++i) {
        int64_t off = 0, rem = i;
        for (int64_t d = nd - 1; d >= 0; --d) {
            off += (rem % S.dim(d)) * st[(size_t)d];
            rem /= S.dim(d);
        }
        const duma_f16_native h = (duma_f16_native)ps[off];
        std::memcpy(&pd[i], &h, 2);
    }
}

// kv_cache_append: k/v (rows, hd) written into cache (capacity, hd) at row
// `start`. ins: [k, v, k_cache, v_cache, start_scalar_tensor]
void kv_cache_append(const std::vector<Tensor*>& ins) {
    check(ins.size() == 5, "kv_cache_append: expect (k, v, kc, vc, start)");
    Tensor& K = *ins[0];
    Tensor& V = *ins[1];
    Tensor& KC = *ins[2];
    Tensor& VC = *ins[3];
    Tensor& ST = *ins[4];
    require_f32(K, "kv_cache_append");
    check(K.shape() == V.shape() && KC.shape() == VC.shape(),
          "kv_cache_append: shape mismatch");
    check(ST.dtype() == DType::I64 && ST.numel() == 1,
          "kv_cache_append: start must be i64 scalar");
    const int64_t start = *(const int64_t*)ST.data();
    const int64_t rows = K.dim(0), hd = K.dim(1);
    check(KC.dim(0) >= start + rows && KC.dim(1) == hd,
          "kv_cache_append: cache overflow");
    const float* pk = f32p(K);
    const float* pv = f32p(V);
    float* pkc = f32p_m(KC);
    float* pvc = f32p_m(VC);
    std::memcpy(pkc + start * hd, pk, sizeof(float) * (size_t)(rows * hd));
    std::memcpy(pvc + start * hd, pv, sizeof(float) * (size_t)(rows * hd));
}

// out = transpose(in) for 2D dense tensors。
// 注意：仅当消费方需要连续布局时才走本拷贝内核；常规转置应优先使用
// Context::transpose()（零拷贝 shape/stride 视图，不搬运数据）。
// 拷贝实现为 8x8 分块（cache blocking）：写侧按行连续推进，避免朴素
// 逐元素转置的整列跳跃（每次写都 miss L1）。
void transpose_2d(const std::vector<Tensor*>& ins) {
    check(ins.size() == 2, "transpose_2d: expect (src, dst)");
    Tensor& S = *ins[0];
    Tensor& D = *ins[1];
    require_f32(S, "transpose_2d");
    check(S.ndim() == 2 && D.ndim() == 2, "transpose_2d: 2D required");
    const int64_t M = S.dim(0), N = S.dim(1);
    check(D.dim(0) == N && D.dim(1) == M, "transpose_2d: shape mismatch");
    const float* ps = f32p(S);
    float*       pd = f32p_m(D);
    constexpr int64_t B = 8;  // 分块边长（2KB/块 @f32，驻 L1）
    for (int64_t m0 = 0; m0 < M; m0 += B) {
        const int64_t m1 = std::min(m0 + B, M);
        for (int64_t n0 = 0; n0 < N; n0 += B) {
            const int64_t n1 = std::min(n0 + B, N);
            for (int64_t m = m0; m < m1; ++m) {
                const float* srow = ps + m * N + n0;
                float*       dcol = pd + n0 * M + m;
                for (int64_t n = n0; n < n1; ++n, dcol += M)
                    *dcol = *srow++;
            }
        }
    }
}

} // namespace duma::cpu
