// Metal backend numeric consistency vs CPU reference.
#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

#include "duma/duma.h"

using namespace duma;

namespace {

constexpr float kEps = 1e-4f;

// Skip-all guard when Metal is unavailable (e.g. VM without GPU).
bool metal_available() {
    for (auto& n : available_backends())
        if (n == "metal") return true;
    return false;

}

TensorPtr t32(Context& ctx, const Shape& shape,
              const std::vector<float>& v) {
    return ctx.tensor_from(DType::F32, shape, v.data(), v.size() * 4);
}

void expect_close(const Tensor& a, const Tensor& b, float eps) {
    ASSERT_EQ(a.numel(), b.numel());
    for (int64_t i = 0; i < a.numel(); ++i)
        ASSERT_NEAR(a.f32(i), b.f32(i), eps) << "at " << i;
}

} // namespace

TEST(DumaMetal, MatmulMatchesCpu) {
    if (!metal_available()) GTEST_SKIP() << "metal unavailable";
    std::vector<float> a(64 * 32), b(32 * 48);
    for (size_t i = 0; i < a.size(); ++i) a[i] = std::sin((float)i) * 0.5f;
    for (size_t i = 0; i < b.size(); ++i) b[i] = std::cos((float)i) * 0.3f;

    Context cpu_ctx("cpu"), mtl_ctx("metal");
    auto ta = t32(cpu_ctx, {64, 32}, a);
    auto tb = t32(cpu_ctx, {32, 48}, b);
    auto rc = cpu_ctx.matmul(*ta, *tb);

    auto ma = t32(mtl_ctx, {64, 32}, a);
    auto mb = t32(mtl_ctx, {32, 48}, b);
    auto rm = mtl_ctx.matmul(*ma, *mb);

    expect_close(*rc, *rm, kEps);
}

TEST(DumaMetal, ElementwiseOpsMatch) {
    if (!metal_available()) GTEST_SKIP() << "metal unavailable";
    const std::vector<float> x{1, -2, 3, 0.5f, -0.25f, 4};
    Context cpu_ctx("cpu"), mtl_ctx("metal");
    auto tx = t32(cpu_ctx, {6}, x);
    auto mx = t32(mtl_ctx, {6}, x);

    auto r_add = cpu_ctx.add(*tx, *tx);
    auto m_add = mtl_ctx.add(*mx, *mx);
    expect_close(*r_add, *m_add, kEps);

    auto r_mul = cpu_ctx.mul(*tx, *tx);
    auto m_mul = mtl_ctx.mul(*mx, *mx);
    expect_close(*r_mul, *m_mul, kEps);

    auto r_silu = cpu_ctx.silu(*tx);
    auto m_silu = mtl_ctx.silu(*mx);
    expect_close(*r_silu, *m_silu, kEps);

    auto r_sc = cpu_ctx.scale(*tx, 0.37f);
    auto m_sc = mtl_ctx.scale(*mx, 0.37f);
    expect_close(*r_sc, *m_sc, kEps);

    auto r_cp = cpu_ctx.to_backend(*tx);
    auto m_cp = mtl_ctx.to_backend(*mx);
    expect_close(*r_cp, *m_cp, kEps);
}

TEST(DumaMetal, NormSoftmaxRopeMatch) {
    if (!metal_available()) GTEST_SKIP() << "metal unavailable";
    std::vector<float> x(4 * 16);
    const std::vector<float> w(16, 1.0f);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = std::sin((float)(i * 7)) * 2.f;

    Context cpu_ctx("cpu"), mtl_ctx("metal");
    auto tx = t32(cpu_ctx, {4, 16}, x);
    auto tw = t32(cpu_ctx, {16}, w);
    auto mx = t32(mtl_ctx, {4, 16}, x);
    auto mw = t32(mtl_ctx, {16}, w);

    auto r_n = cpu_ctx.rmsnorm(*tx, *tw);
    auto m_n = mtl_ctx.rmsnorm(*mx, *mw);
    expect_close(*r_n, *m_n, kEps);

    auto r_s = cpu_ctx.softmax(*r_n);
    auto m_s = mtl_ctx.softmax(*m_n);
    expect_close(*r_s, *m_s, kEps);

    auto r_r = cpu_ctx.rope(*tx, 10000.f, 3.f);
    auto m_r = mtl_ctx.rope(*mx, 10000.f, 3.f);
    expect_close(*r_r, *m_r, kEps);
}
