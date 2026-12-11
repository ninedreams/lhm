// duma - op codes shared between graph/dispatch and backends.
#pragma once

#include <cstdint>

namespace duma {

enum class OpCode : uint32_t {
    NOOP = 0,

    // BLAS-level
    MATMUL,     // C = A @ B;  A (M,K) B (K,N) -> C (M,N)
    GEMV,       // y = A @ x;  A (M,K) x (K,) -> y (M,)

    // Elementwise
    ADD,        // c = a + b (broadcast on dim 0 of b allowed)
    MUL,        // c = a * b (broadcast on dim 0 of b allowed)
    SILU,       // x * sigmoid(x), in-place capable, out may alias in
    GELU,       // gelu_tanh(x)，in-place capable（仅 CPU：设备端未下沉）
    SCALE,      // c = a * scalar

    // Normalization / activation
    RMSNORM,    // (rows, n) x (n,) -> (rows, n)
    SOFTMAX,    // last-dim softmax, in-place capable
    ROPE,       // RoPE: q rows in-place-ish; args via extra ins
    COPY,       // out = in (with dtype cast)

    // Attention helpers
    KV_CACHE_APPEND, // append k,v rows into cache tensors

    // Misc
    TRANSPOSE_2D,    // dense 2D transpose (metadata view also possible)
};

const char* op_name(OpCode op);

} // namespace duma
