// examples/attention.cpp — 用基础 op 拼一个单头缩放点积注意力。
//
// pipeline：
//   Q(2,4) --rope(theta=10000, pos0=1)--> Qr(2,4)
//   S(2,3) = Qr @ K^T          （K^T 以预置的 (4,3) 值给出）
//   P(2,3) = softmax(S / sqrt(d))
//   O(2,4) = P @ V
// 另外演示 kv_cache_append：把新 K/V 追加到 cache 的指定起始行。
//
// 用法：
//   ./lhm-duma-example-attention [--backend cpu|metal]
#include <cmath>
#include <cstdio>
#include <cstring>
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

    Context ctx(be);

    // ---- 输入 -------------------------------------------------------------
    constexpr int kQ = 2, kK = 3, kD = 4;
    const std::vector<float> q{1, 2, 3, 4, /*row1*/ -1, 0.5f, 2, 1};
    const std::vector<float> kt{                   // K^T (4,3)
        1, 0, -1,
        2, 1, 0,
        0.5f, -0.5f, 1,
        1, 1, -2};
    const std::vector<float> v{                    // V (3,4)
        1, 0, 2, -1,
        0.5f, 1, 0, 1,
        -1, 2, 1, 0};

    auto tq  = ctx.tensor_from(DType::F32, {kQ, kD}, q.data(),
                               q.size() * sizeof(float), "q");
    auto tkt = ctx.tensor_from(DType::F32, {kD, kK}, kt.data(),
                               kt.size() * sizeof(float), "kt");
    auto tv  = ctx.tensor_from(DType::F32, {kK, kD}, v.data(),
                               v.size() * sizeof(float), "v");

    // ---- 1) RoPE：位置 1,2（跨 token 依次递增）----------------------------
    const float kTheta = 10000.f;
    const float kPos0  = 1.f;
    auto tq_rot = ctx.rope(*tq, kTheta, kPos0);

    std::vector<float> qr_ref((size_t)(kQ * kD));
    for (int r = 0; r < kQ; ++r) {
        const float pos = kPos0 + (float)r;
        for (int i = 0; i < kD / 2; ++i) {
            float c = 0.f, s = 0.f;
            duma::ref::rope_angles(pos, i, kD, kTheta, c, s);
            const float x0 = q[(size_t)(r * kD + 2 * i)];
            const float x1 = q[(size_t)(r * kD + 2 * i + 1)];
            qr_ref[(size_t)(r * kD + 2 * i)]     = x0 * c - x1 * s;
            qr_ref[(size_t)(r * kD + 2 * i + 1)] = x0 * s + x1 * c;
        }
    }
    const auto qr = ex::to_vec(*tq_rot);
    ex::expect(ex::all_near(qr, qr_ref), "rope values == interleaved ref");

    // ---- 2) S = Qr @ K^T ---------------------------------------------------
    auto t_s = ctx.matmul(*tq_rot, *tkt);
    ex::expect(t_s->shape() == Shape({kQ, kK}), "S shape == (2,3)");

    // ---- 3) P = softmax(S / sqrt(d)) ---------------------------------------
    auto t_scaled = ctx.scale(*t_s, 1.0f / std::sqrt((float)kD));
    auto t_p      = ctx.softmax(*t_scaled);
    const auto p  = ex::to_vec(*t_p);
    for (int r = 0; r < kQ; ++r) {
        float sum = 0.f;
        for (int c = 0; c < kK; ++c) sum += p[(size_t)(r * kK + c)];
        ex::expect(ex::near(sum, 1.f, 1e-4f),
                   r == 0 ? "row0 of P sums to 1" : "row1 of P sums to 1");
    }

    // ---- 4) O = P @ V ------------------------------------------------------
    auto t_o = ctx.matmul(*t_p, *tv);
    ex::expect(t_o->shape() == Shape({kQ, kD}), "O shape == (2,4)");
    const auto o = ex::to_vec(*t_o);

    // host 侧参照：由 qr_ref / kt / v 手算整条链路
    std::vector<float> s_ref((size_t)(kQ * kK), 0.f);
    for (int r = 0; r < kQ; ++r)
        for (int c = 0; c < kK; ++c) {
            float acc = 0.f;
            for (int d = 0; d < kD; ++d)
                acc += qr_ref[(size_t)(r * kD + d)] * kt[(size_t)(d * kK + c)];
            s_ref[(size_t)(r * kK + c)] = acc;
        }
    std::vector<float> p_ref((size_t)(kQ * kK));
    for (int r = 0; r < kQ; ++r) {
        std::vector<float> row((size_t)kK);
        for (int c = 0; c < kK; ++c)
            row[(size_t)c] =
                s_ref[(size_t)(r * kK + c)] / std::sqrt((float)kD);
        duma::ref::softmax_row(row.data(), kK,
                               p_ref.data() + (size_t)(r * kK));
    }
    std::vector<float> o_ref((size_t)(kQ * kD), 0.f);
    for (int r = 0; r < kQ; ++r)
        for (int d = 0; d < kD; ++d) {
            float acc = 0.f;
            for (int c = 0; c < kK; ++c)
                acc += p_ref[(size_t)(r * kK + c)] * v[(size_t)(c * kD + d)];
            o_ref[(size_t)(r * kD + d)] = acc;
        }
    ex::expect(ex::all_near(o, o_ref, 1e-3f), "attention output == host ref");

    // ---- 5) kv_cache_append -------------------------------------------------
    std::printf("[kv_cache_append] 把 3 行 K/V 写到 8 行 cache 的第 2 行起\n");
    auto t_k  = ctx.tensor_from(DType::F32, {kK, kD}, v.data(),
                                v.size() * sizeof(float), "k_new");
    auto t_v  = ctx.tensor_from(DType::F32, {kK, kD}, kt.data() /*借用同尺寸*/,
                                kt.size() * sizeof(float), "v_new");
    auto t_kc = ctx.tensor(DType::F32, {8, kD}, "k_cache");
    auto t_vc = ctx.tensor(DType::F32, {8, kD}, "v_cache");
    // 先清零（make_tensor 不保证内容为 0）：整块写成 0 作为对照
    for (int i = 0; i < 8 * kD; ++i) {
        t_kc->set_f32(i, 0.f);
        t_vc->set_f32(i, 0.f);
    }
    const int64_t start_row = 2;
    auto t_start = ctx.tensor_from(DType::I64, {1}, &start_row,
                                   sizeof(start_row), "start");
    ctx.kv_cache_append(*t_k, *t_v, *t_kc, *t_vc, *t_start);

    bool cache_ok = true;
    for (int row = 0; row < 8; ++row)
        for (int d = 0; d < kD; ++d) {
            const float want_k =
                (row >= 2 && row < 2 + kK) ? v[(size_t)((row - 2) * kD + d)]
                                           : 0.f;
            const float want_v =
                (row >= 2 && row < 2 + kK) ? kt[(size_t)((row - 2) * kD + d)]
                                           : 0.f;
            if (!ex::near(t_kc->f32(row * kD + d), want_k) ||
                !ex::near(t_vc->f32(row * kD + d), want_v))
                cache_ok = false;
        }
    ex::expect(cache_ok, "cache[2..5) == new K/V, other rows untouched");

    return ex::finish("lhm-duma-example-attention");
}
