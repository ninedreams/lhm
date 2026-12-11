// Metal 量化 gemv 微基准：迭代内核设计的快速回路。
//
// 用法：lhm-bench-metal-gemv [rep]
// 合成 Q4_K / Q6_K 权重矩阵（形状取自 Qwen3.5-4B 解码热点），
// 关闭 profiler 噪声，直接打印每个 shape 的 avg 延迟与有效带宽。
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <unistd.h>
#include <vector>

#include "duma/metal_gemv.h"

namespace {

struct Buf {
    void* p = nullptr;
    size_t bytes = 0;
    explicit Buf(size_t n) : bytes(n) {
        const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
        const size_t len = ((n + ps - 1) / ps) * ps;
        if (posix_memalign(&p, ps, len) != 0 || !p) p = nullptr;
        if (p) duma::metal::register_shared(p, len);
    }
    ~Buf() {
        if (p) {
            duma::metal::unregister_shared(p);
            std::free(p);
        }
    }
    template <class T> T* as() { return (T*)p; }
};

void fill_q4k(uint8_t* w, size_t rows, uint32_t cols) {
    const size_t rb = (size_t)(cols >> 8) * 138;
    for (size_t r = 0; r < rows; ++r)
        for (size_t b = 0; b < rb; b += 138) {
            w[r * rb + b] = 0x00;
            w[r * rb + b + 1] = 0x34;   // f16(0.25) 合法 d
        }
}
void fill_q6k(uint8_t* w, size_t rows, uint32_t cols) {
    const size_t rb = (size_t)(cols >> 8) * 202;
    for (size_t r = 0; r < rows; ++r)
        for (size_t b = 0; b < rb; b += 202) {
            w[r * rb + b] = 0x00;
            w[r * rb + b + 1] = 0x34;
        }
}

template <class Fn>
void bench(const char* name, size_t bytes, int rep, Fn&& fn) {
    // warmup
    duma::metal::begin_batch();
    fn();
    duma::metal::end_batch();
    // 批处理模式下连续 rep 次 dispatch 合并提交，测真实内核吞吐
    // （摊薄 commit+wait 固定开销）。
    duma::metal::begin_batch();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < rep; ++i) fn();
    duma::metal::end_batch();
    double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0)
                    .count();
    const double avg = ms / rep;
    std::printf("%-34s rows=%6zu bytes=%7.2fMB  avg=%8.1f us  bw=%6.1f GB/s\n",
                name, (size_t)0, bytes / 1e6, avg * 1000.0,
                bytes / (avg * 1e6));
}

} // namespace

int main(int argc, char** argv) {
    if (!duma::metal::gemv_supported()) {
        std::fprintf(stderr, "metal gemv unsupported\n");
        return 1;
    }
    const int rep = argc > 1 ? std::atoi(argv[1]) : 50;

    // 热点形状（Qwen3.5-4B q4_k_m）：(rows, cols)
    struct Shape { uint32_t rows, cols; };
    const Shape q4_shapes[] = {
        {8192, 2560},   // qkvz
        {4096, 2560},   // q / z
        {2560, 4096},   // o_proj
        {2560, 9216},   // down
        {9216, 2560},   // gate/up (gemv2)
        {248320, 2560}, // lmhead
    };
    Buf x(9216 * 4);
    for (int i = 0; i < 9216; ++i) x.as<float>()[i] = 0.01f * (float)(i % 17);

    for (const auto& s : q4_shapes) {
        const size_t rb = (size_t)(s.cols >> 8) * 138;
        const size_t wb = (size_t)s.rows * rb;
        Buf w(wb);
        fill_q4k(w.as<uint8_t>(), s.rows, s.cols);
        Buf y((size_t)s.rows * 4);
        char name[64];
        std::snprintf(name, sizeof name, "gemv_q4k %ux%u", s.rows, s.cols);
        bench(name, wb, rep, [&] {
            duma::metal::gemv_dtype(12, w.as<uint8_t>(), x.as<float>(),
                                    y.as<float>(), s.rows, s.cols);
        });
    }
    // gemv2 (gate/up fused)
    {
        const uint32_t rows = 9216, cols = 2560;
        const size_t wb = (size_t)rows * (cols >> 8) * 138;
        Buf w1(wb), w2(wb);
        fill_q4k(w1.as<uint8_t>(), rows, cols);
        fill_q4k(w2.as<uint8_t>(), rows, cols);
        Buf y1((size_t)rows * 4), y2((size_t)rows * 4);
        bench("gemv2_q4k 9216x2560", wb * 2, rep, [&] {
            duma::metal::gemv2_dtype(12, w1.as<uint8_t>(), w2.as<uint8_t>(),
                                     x.as<float>(), y1.as<float>(),
                                     y2.as<float>(), rows, cols);
        });
    }
    // Q6_K 小矩阵（a/b 投影）+ 大矩阵
    const Shape q6_shapes[] = {{32, 2560}, {2560, 2560}, {2560, 9216}};
    for (const auto& s : q6_shapes) {
        const size_t rb = (size_t)(s.cols >> 8) * 202;
        const size_t wb = (size_t)s.rows * rb;
        Buf w(wb);
        fill_q6k(w.as<uint8_t>(), s.rows, s.cols);
        Buf y((size_t)s.rows * 4);
        char name[64];
        std::snprintf(name, sizeof name, "gemv_q6k %ux%u", s.rows, s.cols);
        bench(name, wb, rep, [&] {
            duma::metal::gemv_dtype(14, w.as<uint8_t>(), x.as<float>(),
                                    y.as<float>(), s.rows, s.cols);
        });
    }
    return 0;
}
