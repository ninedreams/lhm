// examples/mlp_block.cpp — 一个 pre-norm 残差 MLP block（transformer FFN）。
//
//   h   = rmsnorm(x, ln_w)          (B,H)
//   g   = h @ W_up                  (B,H) @ (H,I) -> (B,I)
//   a   = silu(g)                   (B,I)
//   y   = a @ W_down                (B,I) @ (I,H) -> (B,H)
//   out = x + y                     (B,H)  残差
//
// 逐项与 host 侧手算结果比对，展示多 op 组合时的形状与数值约定。
//
// 用法：
//   ./lhm-duma-example-mlp-block [--backend cpu|metal]
#include <cstdio>
#include <string>
#include <vector>

#include "common.h"
#include "duma/duma.h"
#include "duma/reference_ops.h"

using namespace duma;

int main(int argc, char** argv) {
    const std::string be = ex::pick_backend(argc, argv);
    ex::print_backends();
    std::printf("backend: %s\n", be.c_str());

    constexpr int B = 2, H = 8, I = 16;
    Context ctx(be);

    // 固定输入（避免随机数依赖）
    std::vector<float> x((size_t)(B * H));
    std::vector<float> ln_w((size_t)H);
    std::vector<float> w_up((size_t)(H * I));
    std::vector<float> w_down((size_t)(I * H));
    for (int i = 0; i < B * H; ++i) x[(size_t)i] = 0.1f * (float)(i - 5);
    for (int i = 0; i < H; ++i) ln_w[(size_t)i] = 1.0f + 0.05f * (float)i;
    for (int i = 0; i < H * I; ++i)
        w_up[(size_t)i] = 0.02f * (float)((i * 7) % 11 - 5);
    for (int i = 0; i < I * H; ++i)
        w_down[(size_t)i] = 0.02f * (float)((i * 5) % 13 - 6);

    auto tx = ctx.tensor_from(DType::F32, {B, H}, x.data(),
                              x.size() * sizeof(float), "x");
    auto tln = ctx.tensor_from(DType::F32, {H}, ln_w.data(),
                               ln_w.size() * sizeof(float), "ln_w");
    auto twu = ctx.tensor_from(DType::F32, {H, I}, w_up.data(),
                               w_up.size() * sizeof(float), "w_up");
    auto twd = ctx.tensor_from(DType::F32, {I, H}, w_down.data(),
                               w_down.size() * sizeof(float), "w_down");

    // ---- duma 侧：串联 op ------------------------------------------------
    auto t_h  = ctx.rmsnorm(*tx, *tln);
    auto t_g  = ctx.matmul(*t_h, *twu);
    auto t_a  = ctx.silu(*t_g);
    auto t_y  = ctx.matmul(*t_a, *twd);
    auto t_o  = ctx.add(*tx, *t_y);

    ex::expect(t_h->shape() == Shape({B, H}), "rmsnorm  -> (B,H)");
    ex::expect(t_g->shape() == Shape({B, I}), "matmul   -> (B,I)");
    ex::expect(t_o->shape() == Shape({B, H}), "residual -> (B,H)");

    const auto got = ex::to_vec(*t_o);

    // ---- host 参照 --------------------------------------------------------
    std::vector<float> h_ref((size_t)(B * H)), g_ref((size_t)(B * I));
    std::vector<float> a_ref((size_t)(B * I)), y_ref((size_t)(B * H));
    for (int b = 0; b < B; ++b)
        duma::ref::rmsnorm_gated(x.data() + b * H, ln_w.data(), H, 1e-5f,
                                 h_ref.data() + b * H);
    for (int b = 0; b < B; ++b)
        for (int i = 0; i < I; ++i) {
            float acc = 0.f;
            for (int h = 0; h < H; ++h)
                acc += h_ref[(size_t)(b * H + h)] * w_up[(size_t)(h * I + i)];
            g_ref[(size_t)(b * I + i)] = acc;
        }
    for (int i = 0; i < B * I; ++i)
        a_ref[(size_t)i] = duma::ref::silu(g_ref[(size_t)i]);
    for (int b = 0; b < B; ++b)
        for (int h = 0; h < H; ++h) {
            float acc = 0.f;
            for (int i = 0; i < I; ++i)
                acc += a_ref[(size_t)(b * I + i)] * w_down[(size_t)(i * H + h)];
            y_ref[(size_t)(b * H + h)] = acc;
        }
    std::vector<float> want((size_t)(B * H));
    for (int i = 0; i < B * H; ++i)
        want[(size_t)i] = x[(size_t)i] + y_ref[(size_t)i];

    ex::expect(ex::all_near(got, want, 1e-3f), "MLP block output == host ref");

    std::printf("out[0..3]:");
    for (int i = 0; i < 4; ++i) std::printf(" %.4f", got[(size_t)i]);
    std::printf("\n");
    return ex::finish("lhm-duma-example-mlp-block");
}
