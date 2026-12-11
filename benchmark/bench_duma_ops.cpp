// duma 核心算子 benchmark：gemv / matmul / rmsnorm / silu / softmax / add /
// copy(f32->f16) / transpose_2d / Buffer 内存池。
//
// x86-64 下 -march=x86-64-v3 由顶层 CMake 自动开启（AVX2+FMA 生效）。
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "cpu/ops_cpu.h"
#include "duma/duma.h"

using namespace duma;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0)
        .count();
}

TensorPtr t32(Context& ctx, const Shape& shape,
              const std::vector<float>& values) {
    return ctx.tensor_from(DType::F32, shape, values.data(),
                           values.size() * sizeof(float));
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng) {
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

} // namespace

int main() {
    Context ctx("cpu");
    std::mt19937 rng(42);
    printf("%-28s %12s %14s\n", "op", "ms", "throughput");

    // ---- gemv: (4096, 2560) @ (2560,) —— decode 权重投影形状 -----------
    {
        const int64_t M = 4096, K = 2560;
        auto          a = t32(ctx, {M, K}, rand_vec(M * K, rng));
        auto          x = t32(ctx, {K}, rand_vec(K, rng));
        auto          y = ctx.tensor(DType::F32, {M});
        std::vector<Tensor*> ins{a.get(), x.get(), y.get()};
        auto t0 = Clock::now();
        int  rep = 200;
        for (int i = 0; i < rep; ++i)
            ctx.backend()->dispatch(OpCode::GEMV, ins, {});
        const double ms = ms_since(t0) / rep;
        printf("%-28s %12.3f %13.2f Mflop/s\n", "gemv 4096x2560", ms,
               2.0 * M * K / ms / 1e3);
    }

    // ---- matmul: 512^3 -------------------------------------------------
    {
        const int64_t n = 512;
        auto          a = t32(ctx, {n, n}, rand_vec(n * n, rng));
        auto          b = t32(ctx, {n, n}, rand_vec(n * n, rng));
        auto          c = ctx.tensor(DType::F32, {n, n});
        std::vector<Tensor*> ins{a.get(), b.get(), c.get()};
        auto t0 = Clock::now();
        ctx.backend()->dispatch(OpCode::MATMUL, ins, {});
        const double ms = ms_since(t0);
        printf("%-28s %12.3f %13.2f Mflop/s\n", "matmul 512^3", ms,
               2.0 * n * n * n / ms / 1e3);
    }

    // ---- rmsnorm: (4096, 2560) ------------------------------------------
    {
        const int64_t rows = 4096, n = 2560;
        auto          x = t32(ctx, {rows, n}, rand_vec(rows * n, rng));
        auto          w = t32(ctx, {n}, rand_vec(n, rng));
        auto          y = ctx.tensor(DType::F32, {rows, n});
        std::vector<Tensor*> ins{x.get(), w.get(), y.get()};
        auto t0 = Clock::now();
        int  rep = 50;
        for (int i = 0; i < rep; ++i)
            ctx.backend()->dispatch(OpCode::RMSNORM, ins, {});
        const double ms = ms_since(t0) / rep;
        printf("%-28s %12.3f %13.2f Melem/s\n", "rmsnorm 4096x2560", ms,
               (double)rows * n / ms / 1e3);
    }

    // ---- softmax / silu / add: 1M 元素 ----------------------------------
    {
        const int64_t n = 1 << 20;
        auto          a = t32(ctx, {n}, rand_vec(n, rng));
        auto          b = t32(ctx, {n}, rand_vec(n, rng));
        auto          y = ctx.tensor(DType::F32, {n});
        std::vector<Tensor*> ins2{a.get(), y.get()};
        auto t0 = Clock::now();
        ctx.backend()->dispatch(OpCode::SILU, ins2, {});
        printf("%-28s %12.3f\n", "silu 1M", ms_since(t0));

        t0 = Clock::now();
        ctx.backend()->dispatch(OpCode::SOFTMAX, ins2, {});
        printf("%-28s %12.3f\n", "softmax 1M", ms_since(t0));

        std::vector<Tensor*> ins3{a.get(), b.get(), y.get()};
        t0 = Clock::now();
        ctx.backend()->dispatch(OpCode::ADD, ins3, {});
        printf("%-28s %12.3f\n", "add 1M", ms_since(t0));
    }

    // ---- copy: f32 -> f16（1M 元素 cast）--------------------------------
    {
        const int64_t n = 1 << 20;
        auto          a = t32(ctx, {n}, rand_vec(n, rng));
        auto          d = ctx.tensor(DType::F16, {n});
        std::vector<Tensor*> ins{a.get(), d.get()};
        auto t0 = Clock::now();
        ctx.backend()->dispatch(OpCode::COPY, ins, {});
        printf("%-28s %12.3f\n", "copy f32->f16 1M", ms_since(t0));
    }

    // ---- transpose_2d: 1024^2（8x8 分块）--------------------------------
    {
        const int64_t n = 1024;
        auto          a = t32(ctx, {n, n}, rand_vec(n * n, rng));
        auto          d = ctx.tensor(DType::F32, {n, n});
        std::vector<Tensor*> ins{a.get(), d.get()};
        auto t0 = Clock::now();
        int  rep = 20;
        for (int i = 0; i < rep; ++i)
            ctx.backend()->dispatch(OpCode::TRANSPOSE_2D, ins, {});
        const double ms = ms_since(t0) / rep;
        printf("%-28s %12.3f %13.1f MB/s\n", "transpose_2d 1024^2", ms,
               2.0 * n * n * 4 / 1024 / 1024 / (ms / 1000));
    }

    // ---- Buffer 内存池：同尺寸 alloc/free 循环 ---------------------------
    {
        const size_t bytes = 256 * 1024;  // 256KB
        const int    rep = 10000;
        const size_t reused0 = duma::cpu::pool_reused_allocs();
        auto t0 = Clock::now();
        for (int i = 0; i < rep; ++i) {
            auto buf = ctx.backend()->alloc(bytes);  // 命中池直接复用
        }
        const double ms = ms_since(t0);
        printf("%-28s %12.3f %13zu reuse / %d alloc\n",
               "buffer pool 256KB", ms, duma::cpu::pool_reused_allocs() - reused0, rep);
    }

    printf("bench_duma_ops: DONE\n");
    return 0;
}
