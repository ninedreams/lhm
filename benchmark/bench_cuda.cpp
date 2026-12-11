// CUDA 后端 benchmark：matmul（duma Context）+ 量化 gemv/gemm（cuda_gemv API）。
// 对标 bench_matmul.cpp 风格；无 GPU 时自动跳过。
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "duma/cuda_gemv.h"
#include "duma/duma.h"

using namespace duma;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ---- matmul via duma Context -------------------------------------------
void bench_matmul() {
    try {
        Context ctx("cuda");
    } catch (...) {
        std::printf("matmul: cuda backend unavailable, skipped\n");
        return;
    }
    std::printf("\n--- matmul (cuda backend) ---\n");
    std::printf("%-10s %-10s %-10s %12s\n", "M", "K", "N", "GFLOPS");
    const std::vector<std::tuple<int, int, int, int>> shapes = {
        {128, 128, 128, 100},
        {512, 512, 512, 20},
        {1024, 1024, 1024, 5},
    };
    for (auto& [m, k, n, iters] : shapes) {
        try {
            Context ctx("cuda");
            std::mt19937 rng(42);
            std::uniform_real_distribution<float> dist(-1.f, 1.f);
            std::vector<float> a((size_t)m * k), b((size_t)k * n);
            for (auto& x : a) x = dist(rng);
            for (auto& x : b) x = dist(rng);
            auto ta = ctx.tensor_from(DType::F32, {m, k}, a.data(), a.size() * 4);
            auto tb = ctx.tensor_from(DType::F32, {k, n}, b.data(), b.size() * 4);
            auto tc = ctx.tensor(DType::F32, {m, n});
            std::vector<Tensor*> ins{ta.get(), tb.get(), tc.get()};
            ctx.backend()->dispatch(OpCode::MATMUL, ins, {}); // warmup
            const auto t0 = Clock::now();
            for (int i = 0; i < iters; ++i)
                ctx.backend()->dispatch(OpCode::MATMUL, ins, {});
            const double ms = ms_since(t0) / iters;
            const double gflops = 2.0 * m * k * n / ms / 1e3;
            std::printf("%-10d %-10d %-10d %12.2f\n", m, k, n, gflops);
        } catch (const std::exception& e) {
            std::printf("%-10d %-10d %-10d %12s\n", m, k, n, "error");
        }
    }
}

// ---- 量化 gemv / gemm via cuda_gemv API ---------------------------------
// 构造随机量化权重（随机字节填充，仅测吞吐不验证数值正确性）。
struct QuantWeight {
    std::vector<uint8_t> data;
    uint32_t rows = 0, cols = 0;
    uint32_t dtype = 0;

    // 每行字节数
    size_t row_bytes() const {
        switch (dtype) {
            case 8:  return (size_t)(cols >> 5) * 34;   // Q8_0
            case 9:  return (size_t)(cols >> 5) * 18;   // Q4_0
            case 12: return (size_t)(cols >> 8) * 138;  // Q4_K
            case 14: return (size_t)(cols >> 8) * 202;  // Q6_K
            case 15: return (size_t)(cols >> 8) * 258;  // Q8_K
            default: return 0;
        }
    }
    void init(uint32_t r, uint32_t c, uint32_t dt) {
        rows = r; cols = c; dtype = dt;
        data.resize(row_bytes() * rows);
        std::mt19937 rng(123);
        std::uniform_int_distribution<int> byte(0, 255);
        for (auto& b : data) b = (uint8_t)byte(rng);
    }
};

void bench_quant_gemv() {
    if (!duma::cuda::gemv_supported()) {
        std::printf("\n--- quant gemv/gemm: cuda gemv not supported, skipped ---\n");
        return;
    }
    std::printf("\n--- quant gemv (cuda_gemv API) ---\n");
    std::printf("%-12s %-8s %-8s %12s %12s\n", "dtype", "rows", "cols",
                "gemv ms", "GFLOPS");

    // 对标 Qwen3.5-4B: hidden=2560, 各投影矩阵 rows 不同
    const uint32_t cols = 2560;
    const std::vector<std::tuple<const char*, uint32_t, uint32_t, int>> cases = {
        {"Q4_K", 12, 4096, 200},   // q_proj
        {"Q4_K", 12, 2560, 200},   // v_proj
        {"Q6_K", 14, 4096, 200},   // q_proj q6
        {"Q6_K", 14, 2560, 200},   // v_proj q6
        {"Q8_K", 15, 4096, 200},   // q_proj q8k
    };

    for (auto& [name, dt, rows, rep] : cases) {
        QuantWeight w;
        w.init(rows, cols, dt);
        if (!duma::cuda::register_weights(w.data.data(), w.data.size())) {
            std::printf("%-12s %-8u %-8u %12s\n", name, rows, cols, "reg_fail");
            continue;
        }
        std::vector<float> x(cols), y(rows);
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        for (auto& v : x) v = dist(rng);

        // warmup
        duma::cuda::gemv(dt, w.data.data(), x.data(), y.data(), rows, cols);

        const auto t0 = Clock::now();
        for (int i = 0; i < rep; ++i)
            duma::cuda::gemv(dt, w.data.data(), x.data(), y.data(), rows, cols);
        const double ms = ms_since(t0) / rep;
        const double gflops = 2.0 * rows * cols / ms / 1e3;
        std::printf("%-12s %-8u %-8u %12.3f %12.2f\n", name, rows, cols, ms, gflops);
        duma::cuda::unregister_weights(w.data.data());
    }

    // ---- gemv2（融合双矩阵）-------------------------------------------
    std::printf("\n--- quant gemv2 (fused dual) ---\n");
    std::printf("%-12s %-8s %-8s %12s %12s\n", "dtype", "rows", "cols",
                "gemv2 ms", "GFLOPS");
    {
        const uint32_t dt = 12; // Q4_K
        QuantWeight w1, w2;
        w1.init(4096, cols, dt);
        w2.init(4096, cols, dt);
        // 连续注册（模拟同一 mmap 段内两个矩阵）
        std::vector<uint8_t> combined(w1.data.size() + w2.data.size());
        std::memcpy(combined.data(), w1.data.data(), w1.data.size());
        std::memcpy(combined.data() + w1.data.size(), w2.data.data(), w2.data.size());
        if (!duma::cuda::register_weights(combined.data(), combined.size())) {
            std::printf("gemv2: register failed\n");
        } else {
            std::vector<float> x(cols), y1(4096), y2(4096);
            std::mt19937 rng(7);
            std::uniform_real_distribution<float> dist(-1.f, 1.f);
            for (auto& v : x) v = dist(rng);
            const uint8_t* p1 = combined.data();
            const uint8_t* p2 = combined.data() + w1.data.size();
            duma::cuda::gemv2(dt, p1, p2, x.data(), y1.data(), y2.data(), 4096, cols);
            const int rep = 200;
            const auto t0 = Clock::now();
            for (int i = 0; i < rep; ++i)
                duma::cuda::gemv2(dt, p1, p2, x.data(), y1.data(), y2.data(), 4096, cols);
            const double ms = ms_since(t0) / rep;
            const double gflops = 2.0 * 2.0 * 4096 * cols / ms / 1e3;
            std::printf("%-12s %-8u %-8u %12.3f %12.2f\n", "Q4_K", 4096, cols, ms, gflops);
            duma::cuda::unregister_weights(combined.data());
        }
    }

    // ---- gemm（批量 prefill）-------------------------------------------
    std::printf("\n--- quant gemm (batch prefill) ---\n");
    std::printf("%-12s %-8s %-8s %-6s %12s %12s\n", "dtype", "rows", "cols",
                "batch", "gemm ms", "GFLOPS");
    {
        const uint32_t dt = 12; // Q4_K
        const uint32_t rows = 4096;
        QuantWeight w;
        w.init(rows, cols, dt);
        if (!duma::cuda::register_weights(w.data.data(), w.data.size())) {
            std::printf("gemm: register failed\n");
        } else {
            for (int batch : {16, 64, 256}) {
                std::vector<float> X((size_t)batch * cols), Y((size_t)batch * rows);
                std::mt19937 rng(99);
                std::uniform_real_distribution<float> dist(-1.f, 1.f);
                for (auto& v : X) v = dist(rng);
                duma::cuda::gemm(dt, w.data.data(), X.data(), batch, Y.data(), rows, cols);
                const int rep = 50;
                const auto t0 = Clock::now();
                for (int i = 0; i < rep; ++i)
                    duma::cuda::gemm(dt, w.data.data(), X.data(), batch, Y.data(), rows, cols);
                const double ms = ms_since(t0) / rep;
                const double gflops = 2.0 * batch * rows * cols / ms / 1e3;
                std::printf("%-12s %-8u %-8u %-6d %12.3f %12.2f\n",
                            "Q4_K", rows, cols, batch, ms, gflops);
            }
            duma::cuda::unregister_weights(w.data.data());
        }
    }
}

} // namespace

int main() {
    std::printf("=== lhm-bench-cuda ===\n");
    std::printf("cuda gemv_supported: %s\n",
                duma::cuda::gemv_supported() ? "yes" : "no");

    bench_matmul();
    bench_quant_gemv();

    std::printf("\nbench_cuda: DONE\n");
    return 0;
}
