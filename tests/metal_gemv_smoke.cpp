// metal_gemv 独立冒烟：合成 Q4_K 矩阵，CPU 反量化 vs Metal gemv 对比。
// 用途：隔离 lhm-cli 卡死问题（是否 register/内核本身挂起）。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "duma/metal_gemv.h"
#include "src/models/model_base.h"

using namespace lhm;

int main() {
    if (!duma::metal::gemv_supported()) {
        std::printf("gemv_supported=false\n");
        return 1;
    }
    const uint32_t rows = 64, cols = 2560;

    // 构造 Q4_K 矩阵（行主序，每行 10 块 × 138B）
    const size_t rowbytes = (size_t)(cols >> 8) * 138;
    const size_t wbytes   = (size_t)rows * rowbytes;
    void* wpage = nullptr;
    if (posix_memalign(&wpage, 4096, wbytes) != 0) return 1;
    auto* w = (uint8_t*)wpage;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> byte(0, 255);
    for (size_t i = 0; i < wbytes; ++i) w[i] = (uint8_t)byte(rng);
    // 随机字节会产生 NaN/Inf 的 f16 d（非法 Q4_K 数据）：每个超块首
    // 2 字节固定为合法 d（f16(0.25) = 0x3400），其余字节均为合法编码。
    for (size_t off = 0; off < wbytes; off += 138) {
        w[off]     = 0x00;
        w[off + 1] = 0x34;
    }

    // x / y（FBuf：页对齐 + 注册）
    FBuf x, y;
    x.assign(cols, 0.f);
    y.assign(rows, 0.f);
    std::printf("wpage=%p x=%p y=%p\n", wpage, (void*)x.data(),
                (void*)y.data());
    for (uint32_t i = 0; i < cols; ++i) x[i] = (float)(i % 17) * 0.01f;

    // 注册权重（模拟 lmf mmap）
    if (!duma::metal::register_shared(wpage, wbytes)) {
        std::printf("register_shared failed\n");
        return 1;
    }

    const bool ok = duma::metal::gemv_q4k(w, x.data(), y.data(), rows, cols);
    std::printf("gemv_q4k ok=%d\n", (int)ok);
    if (!ok) return 1;

    // 校验未注册权重指针必须拒绝（防止越界写）
    std::vector<uint8_t> wbad(rowbytes);
    FBuf y2;
    y2.assign(rows, 0.f);
    const bool bad = duma::metal::gemv_q4k(wbad.data(), x.data(), y2.data(),
                                           rows, cols);
    std::printf("unregistered rejected=%d (expect 1)\n", (int)!bad);

    // 全行 CPU 反量化参考（与 Metal gemv 对比行 0）
    std::vector<float> wrow(cols);
    lhm::quant::dequant_f32(lhm::quant::Type::Q4_K, w, cols, wrow.data());
    float ref = 0.f;
    for (uint32_t i = 0; i < cols; ++i) ref += wrow[i] * x[i];
    const float diff = std::fabs(y[0] - ref);
    std::printf("row0: metal=%.6f ref=%.6f diff=%.2e %s\n", y[0], ref, diff,
                diff < 1e-2 * std::fabs(ref) + 1e-3f ? "OK" : "MISMATCH");

    duma::metal::unregister_shared(wpage);
    std::free(wpage);
    return 0;
}
