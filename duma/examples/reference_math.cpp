// examples/reference_math.cpp — 直接使用 host 侧参考数学 duma::ref。
//
// duma/reference_ops.h 是 header-only 的 L0 数学唯一实现（设备端 kernel、
// 模型层与采样器共用），不需要任何后端即可使用。这里演示常用几项：
//   silu / gelu_tanh / softplus / sigmoid / softcap
//   rmsnorm_{plain,gated,eps} / l2norm_row / softmax_row
//   swiglu_chunk / rope_tables + rope_apply
//
// 用法：
//   ./lhm-duma-example-reference-math
#include <cmath>
#include <cstdio>
#include <vector>

#include "common.h"
#include "duma/reference_ops.h"

using namespace duma;

int main() {
    // ---- 逐元素激活 -------------------------------------------------------
    std::printf("[activations] x = -2, -0.5, 0, 0.5, 2\n");
    for (float x : {-2.f, -0.5f, 0.f, 0.5f, 2.f}) {
        std::printf("  x=%6.2f  silu=%.6f  gelu=%.6f  sigmoid=%.6f  "
                    "softplus=%.6f  softcap(8)=%.6f\n",
                    x, duma::ref::silu(x), duma::ref::gelu_tanh(x),
                    duma::ref::sigmoid(x), duma::ref::softplus(x),
                    duma::ref::softcap(x * 10.f, 8.f));
    }
    ex::expect(ex::near(duma::ref::silu(0.f), 0.f), "silu(0) == 0");
    ex::expect(ex::near(duma::ref::sigmoid(0.f), 0.5f), "sigmoid(0) == 0.5");
    ex::expect(ex::near(duma::ref::softcap(100.f, 8.f), 8.f, 1e-4f),
               "softcap(x, 8) -> 8 as x -> +inf");

    // ---- RMSNorm 三种变体 ---------------------------------------------------
    std::printf("[rmsnorm] x = 1,2,-3,4  w = 1,1.5,0.5,2\n");
    const std::vector<float> x{1, 2, -3, 4};
    const std::vector<float> w{1, 1.5f, 0.5f, 2};
    std::vector<float> plain(4), gated(4), gemma(4);
    duma::ref::rmsnorm_plain(x.data(), 4, 1e-5f, plain.data());
    duma::ref::rmsnorm_gated(x.data(), w.data(), 4, 1e-5f, gated.data());
    duma::ref::rmsnorm_eps(x.data(), w.data(), 4, 1e-5f, gemma.data());
    for (int i = 0; i < 4; ++i)
        std::printf("  i=%d  plain=%.6f  gated=%.6f  gemma(1+w)=%.6f\n",
                    i, plain[(size_t)i], gated[(size_t)i], gemma[(size_t)i]);
    // 归一化后均方根恒为 1（w=1 时）
    const std::vector<float> ones{1, 1, 1, 1};
    std::vector<float> normed(4);
    duma::ref::rmsnorm_gated(x.data(), ones.data(), 4, 1e-5f, normed.data());
    float ss = 0.f;
    for (float v : normed) ss += v * v;
    ex::expect(ex::near(ss / 4.f, 1.f, 1e-3f), "rmsnorm w=1 -> rms == 1");
    bool gemma_ok = true;
    for (int i = 0; i < 4; ++i)
        if (!ex::near(gemma[(size_t)i],
                      plain[(size_t)i] * (1.f + w[(size_t)i]), 1e-5f))
            gemma_ok = false;
    ex::expect(gemma_ok, "rmsnorm_eps (gemma) == plain * (1+w)");

    // ---- softmax ------------------------------------------------------------
    const std::vector<float> s{1.f, 2.f, 3.f};
    std::vector<float> p(3);
    duma::ref::softmax_row(s.data(), 3, p.data());
    float sum = p[0] + p[1] + p[2];
    ex::expect(ex::near(sum, 1.f), "softmax_row sums to 1");
    ex::expect(p[2] > p[1] && p[1] > p[0], "softmax_row preserves order");

    // ---- SwiGLU chunk -------------------------------------------------------
    // gu 布局 [gate I | up I]：out = silu(gate) * up（原地写回 gate 段）
    std::vector<float> gu{1.f, -2.f, /*up*/ 3.f, 4.f};
    duma::ref::swiglu_chunk(gu.data(), 2, 0, 2);
    ex::expect(ex::near(gu[0], duma::ref::silu(1.f) * 3.f) &&
                   ex::near(gu[1], duma::ref::silu(-2.f) * 4.f),
               "swiglu_chunk == silu(gate) * up");

    // ---- RoPE：cos/sin 表 + 旋转 --------------------------------------------
    // rotate_half 风格（前 half 与后 half 配对），2 对 / head_dim=4
    constexpr int half = 2;
    const float theta = 10000.f;
    float cs[half], sn[half];
    duma::ref::rope_tables(3 /*pos*/, half, half * 2, theta, cs, sn);
    std::vector<float> vec{1.f, 2.f, 3.f, 4.f};
    const std::vector<float> before = vec;
    duma::ref::rope_apply(vec.data(), half, cs, sn);
    float n_before = 0.f, n_after = 0.f;
    for (int i = 0; i < 4; ++i) {
        n_before += before[(size_t)i] * before[(size_t)i];
        n_after += vec[(size_t)i] * vec[(size_t)i];
    }
    ex::expect(ex::near(n_before, n_after, 1e-4f),
               "rope_apply preserves vector norm");

    return ex::finish("lhm-duma-example-reference-math");
}
