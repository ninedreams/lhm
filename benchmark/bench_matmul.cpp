// matmul benchmark: GFLOPS on each available backend.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <tuple>
#include <vector>

#include "duma/duma.h"

using namespace duma;
using Clock = std::chrono::steady_clock;

namespace {

double bench_one(const std::string& backend, int M, int K, int N,
                 int iters) {
    try {
        Context ctx(backend);
        std::vector<float> a((size_t)M * K), b((size_t)K * N);
        for (size_t i = 0; i < a.size(); ++i)
            a[i] = std::sin((float)i) * 0.5f;
        for (size_t i = 0; i < b.size(); ++i)
            b[i] = std::cos((float)i) * 0.3f;
        auto ta = ctx.tensor_from(DType::F32, {M, K}, a.data(), a.size() * 4);
        auto tb = ctx.tensor_from(DType::F32, {K, N}, b.data(), b.size() * 4);
        ctx.matmul(*ta, *tb); // warmup
        const auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) ctx.matmul(*ta, *tb);
        const double sec =
            std::chrono::duration<double>(Clock::now() - t0).count();
        return 2.0 * M * K * N * iters / sec / 1e9; // GFLOPS
    } catch (const std::exception& e) {
        std::printf("%-8s skipped (%s)\n", backend.c_str(), e.what());
        return -1;
    }
}

} // namespace

int main() {
    const std::vector<std::string> backends = available_backends();
    if (backends.empty()) {
        std::fprintf(stderr, "lhm-bench-matmul: no backends\n");
        return 1;
    }
    std::printf("%-8s %10s %10s %10s %12s\n", "backend", "M", "K", "N",
                "GFLOPS");
    for (auto& be : backends) {
        for (auto& [m, k, n, iters] :
             std::vector<std::tuple<int, int, int, int>>{
                 {128, 128, 128, 50},
                 {512, 512, 512, 10}}) {
            const double g = bench_one(be, m, k, n, iters);
            if (g >= 0)
                std::printf("%-8s %10d %10d %10d %12.2f\n", be.c_str(), m, k,
                            n, g);
        }
    }
    return 0;
}
