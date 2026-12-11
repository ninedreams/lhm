// L1→L0 两级词汇表（lower）+ CPU 参考算子唯一化后的跨实现
// 数值一致性。test_duma_cpu 的 15 例继续作为 OpCode kernel 的 golden。
#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "duma/duma.h"
#include "duma/reference_ops.h"
#include "graph/graph_ir.h"
#include "graph/lowering.h"
#include "models/ops/ops.h"

namespace {

constexpr float kEps = 1e-4f;   // 跨后端/跨实现误差判据

duma::TensorPtr t32(duma::Context& ctx, const duma::Shape& shape,
                    const std::vector<float>& v) {
    return ctx.tensor_from(duma::DType::F32, shape, v.data(),
                           v.size() * sizeof(float));
}

const std::vector<lhm::OpType> kAllOps = {
    lhm::OpType::RMSNorm, lhm::OpType::ResidualAdd, lhm::OpType::Gemv,
    lhm::OpType::Gemv2, lhm::OpType::Gemm, lhm::OpType::AttentionDecode,
    lhm::OpType::DeltaNetStep, lhm::OpType::SwiGLU, lhm::OpType::LMHead,
};

} // namespace

// ---- lower()：全词汇表覆盖 / 无 NOOP / 稳定 -------------------------------
TEST(Lowering, CoversEveryOpType) {
    for (auto op : kAllOps) {
        const auto seq = lhm::lower(op);
        ASSERT_FALSE(seq.empty()) << lhm::op_name(op);
        for (auto c : seq) EXPECT_NE(c, duma::OpCode::NOOP);
        EXPECT_EQ(seq, lhm::lower(op));   // 确定性
    }
    EXPECT_TRUE(lhm::lower(static_cast<lhm::OpType>(99)).empty());
}

TEST(Lowering, FusedNodesExpandToL0Ops) {
    using duma::OpCode;
    EXPECT_EQ(lhm::lower(lhm::OpType::Gemv2),
              (std::vector<OpCode>{OpCode::GEMV, OpCode::GEMV}));
    EXPECT_EQ(lhm::lower(lhm::OpType::SwiGLU),
              (std::vector<OpCode>{OpCode::SILU, OpCode::MUL}));
    EXPECT_EQ(lhm::lower(lhm::OpType::Gemm),
              (std::vector<OpCode>{OpCode::MATMUL}));
    EXPECT_EQ(lhm::lower(lhm::OpType::LMHead),
              (std::vector<OpCode>{OpCode::GEMV}));
    EXPECT_GT(lhm::lower(lhm::OpType::AttentionDecode).size(), 3u);
    EXPECT_GT(lhm::lower(lhm::OpType::DeltaNetStep).size(), 3u);
    for (auto op : kAllOps) EXPECT_EQ(lhm::fused_node(op),
                                      lhm::lower(op).size() > 1);
}

// finalize 会校验每个节点都有 L0 投影，因此未知 OpType 必须显式失败。
TEST(Lowering, FinalizeRejectsOpWithoutLowering) {
    lhm::ComputeGraph g;
    int x = g.alloc(8), y = g.alloc(8);
    g.mark_external_input(x);
    g.add_node(static_cast<lhm::OpType>(99), {x}, {y}, lhm::ElemAttrs{8});
    lhm::GraphBuilder b(g);
    EXPECT_FALSE(b.finalize(false));
    EXPECT_NE(b.error().find("lowering"), std::string::npos);
}

// ---- CPU 参考算子唯一化：duma::cpu(OpCode) ↔ lhm::ops(fused) ↔ duma::ref ----
TEST(ReferenceOpsUnique, Silu) {
    duma::Context ctx("cpu");
    const std::vector<float> x = {1.f, -1.f, 0.f, 3.5f, -8.f};
    auto y = ctx.silu(*t32(ctx, {5}, x));
    std::vector<float> out(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        EXPECT_NEAR(y->f32((int64_t)i), lhm::ops::silu(x[i]), kEps);
        EXPECT_NEAR(y->f32((int64_t)i), duma::ref::silu(x[i]), kEps);
    }
}

TEST(ReferenceOpsUnique, Rmsnorm) {
    duma::Context ctx("cpu");
    const std::vector<float> x = {1, 2, 3, 4, -1, -2, -3, -4};
    const std::vector<float> w = {1.f, 0.5f, -0.25f, 2.f};
    auto y = ctx.rmsnorm(*t32(ctx, {2, 4}, x), *t32(ctx, {4}, w));
    std::vector<float> out(4);
    for (int r = 0; r < 2; ++r) {
        lhm::ops::rmsnorm_gated(x.data() + r * 4, w.data(), 4, 1e-5f,
                                out.data());
        for (int i = 0; i < 4; ++i)
            EXPECT_NEAR(y->f32(r * 4 + i), out[(size_t)i], kEps);
    }
    // Gemma 风格 (1+w) 也走同一份 L0 数学，仅风格分支不同
    std::vector<float> eps_out(4), expect(4);
    lhm::ops::rmsnorm_eps(x.data(), w.data(), 4, 1e-5f, eps_out.data());
    duma::ref::rmsnorm_eps(x.data(), w.data(), 4, 1e-5f, expect.data());
    for (int i = 0; i < 4; ++i) EXPECT_NEAR(eps_out[(size_t)i], expect[(size_t)i], kEps);
}

TEST(ReferenceOpsUnique, Softmax) {
    duma::Context ctx("cpu");
    const std::vector<float> x = {1, 2, 3, 100, 200, 300};
    auto y = ctx.softmax(*t32(ctx, {2, 3}, x));
    std::vector<float> out(6);
    duma::ref::softmax_row(x.data(), 3, out.data());
    duma::ref::softmax_row(x.data() + 3, 3, out.data() + 3);
    for (int i = 0; i < 6; ++i) EXPECT_NEAR(y->f32(i), out[(size_t)i], kEps);
}

// softmax 是"单条数学"：模型层（Gemma4 / Qwen4 / VL 视觉塔）与采样器都
// 必须委托 duma::ref::softmax_row，不允许各写一份 max/exp/求和。这里锁住
// 该函数的三个契约，任何"为了性能再抄一份"的改动都会在此暴露：
//   1) in-place 与 out-of-place 逐位一致（调用点普遍原地调用）；
//   2) double 累加变体与 float 变体只差舍入（同一公式，不是另一套数学）；
//   3) 极值输入不溢出、概率和为 1。
TEST(ReferenceOpsUnique, SoftmaxInPlaceAndAccumulator) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(-40.f, 40.f);
    for (size_t n : {1u, 3u, 257u, 8192u}) {
        std::vector<float> src(n), in_place(n);
        for (size_t i = 0; i < n; ++i) src[i] = u(rng);
        in_place = src;
        duma::ref::softmax_row(in_place.data(), (int64_t)n, in_place.data());
        std::vector<float> out(n);
        duma::ref::softmax_row(src.data(), (int64_t)n, out.data());
        EXPECT_EQ(std::memcmp(in_place.data(), out.data(),
                              n * sizeof(float)), 0)
            << "in-place 与原位外调用必须逐位一致, n=" << n;

        double sum = 0;
        for (float v : out) sum += v;
        EXPECT_NEAR(sum, 1.0, 1e-5) << "n=" << n;

        // double 累加变体：同一条公式，只差求和舍入
        std::vector<float> out_d(n);
        duma::ref::softmax_row<double>(src.data(), (int64_t)n, out_d.data());
        for (size_t i = 0; i < n; ++i)
            EXPECT_NEAR(out_d[i], out[i], 1e-6f) << "idx " << i << ", n=" << n;
    }

    // 极值：exp(x-max) 不会溢出到 inf，结果有限且和为 1
    std::vector<float> ext = {1e30f, -1e30f, 0.f, 1e30f};
    duma::ref::softmax_row(ext.data(), 4, ext.data());
    for (float v : ext) EXPECT_TRUE(std::isfinite(v));
    EXPECT_FLOAT_EQ(ext[0], 0.5f);
    EXPECT_FLOAT_EQ(ext[1], 0.f);
}

TEST(ReferenceOpsUnique, AddMulBroadcast) {
    duma::Context ctx("cpu");
    const std::vector<float> a = {1, 2, 3, 4};
    const std::vector<float> b = {10, 20, 30, 40};
    auto c = ctx.add(*t32(ctx, {4}, a), *t32(ctx, {4}, b));
    auto d = ctx.mul(*t32(ctx, {4}, a), *t32(ctx, {4}, b));
    std::vector<float> ac(4), mc(4);
    duma::ref::add_broadcast(a.data(), b.data(), 4, 4, false, ac.data());
    duma::ref::mul_broadcast(a.data(), b.data(), 4, 4, false, mc.data());
    for (int i = 0; i < 4; ++i) {
        EXPECT_NEAR(c->f32(i), ac[(size_t)i], kEps);
        EXPECT_NEAR(d->f32(i), mc[(size_t)i], kEps);
    }
}

// rope 两套约定不同（rotate_half 表 vs 交错旋转），但频率数学同源：
// duma::cpu::rope 的输出应可由 duma::ref::rope_angles 复算到 <1e-4。
TEST(ReferenceOpsUnique, RopeSharesAngleMath) {
    duma::Context ctx("cpu");
    const float theta = 10000.f;
    const float pos = 3.f;
    const std::vector<float> q = {1.f, 2.f, 3.f, 4.f, -1.f, 0.5f, 2.f, -2.f};
    auto y = ctx.rope(*t32(ctx, {2, 4}, q), theta, pos);
    for (int r = 0; r < 2; ++r) {
        for (int i = 0; i < 2; ++i) {
            float c = 0.f, s = 0.f;
            duma::ref::rope_angles(pos + r, i, 4, theta, c, s);
            const float x0 = q[(size_t)(r * 4 + 2 * i)];
            const float x1 = q[(size_t)(r * 4 + 2 * i + 1)];
            EXPECT_NEAR(y->f32(r * 4 + 2 * i), x0 * c - x1 * s, kEps);
            EXPECT_NEAR(y->f32(r * 4 + 2 * i + 1), x0 * s + x1 * c, kEps);
        }
    }
    // rotate_half 表与逐元素角度数学一致
    std::vector<float> cos_t(2), sin_t(2);
    duma::ref::rope_tables(3, 2, 4, theta, cos_t.data(), sin_t.data());
    for (int j = 0; j < 2; ++j) {
        float c = 0.f, s = 0.f;
        duma::ref::rope_angles(3.f, j, 4, theta, c, s);
        EXPECT_NEAR(cos_t[(size_t)j], c, kEps);
        EXPECT_NEAR(sin_t[(size_t)j], s, kEps);
    }
}
