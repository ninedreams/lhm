// examples/ops_basic.cpp — 基础算子示例。
//
// 覆盖 Context 上的常用 op：matmul / gemv / add / mul / scale / silu /
// rmsnorm / softmax，逐项与 host 侧 duma::ref 参考值比对。
//
// 用法：
//   ./lhm-duma-example-ops-basic [--backend cpu|metal]
#include <cstdio>
#include <vector>

#include "common.h"
#include "duma/duma.h"
#include "duma/reference_ops.h"

using namespace duma;

static void test_matmul(Context& ctx) {
    std::printf("[matmul] (2,3) x (3,2) -> (2,2)\n");
    const std::vector<float> a{1, 2, 3, 4, 5, 6};
    const std::vector<float> b{7, 8, 9, 10, 11, 12};
    auto ta = ctx.tensor_from(DType::F32, {2, 3}, a.data(),
                              a.size() * sizeof(float), "a");
    auto tb = ctx.tensor_from(DType::F32, {3, 2}, b.data(),
                              b.size() * sizeof(float), "b");
    auto tc = ctx.matmul(*ta, *tb);
    ex::expect(tc->shape() == Shape({2, 2}), "shape == (2,2)");
    const std::vector<float> want{58, 64, 139, 154};
    ex::expect(ex::all_near(ex::to_vec(*tc), want), "values == A @ B");
}

static void test_gemv(Context& ctx) {
    std::printf("[gemv] (2,3) x (3,) -> (2,)\n");
    const std::vector<float> a{1, 0, -1, 2, 1, 0};
    const std::vector<float> x{3, 4, 5};
    auto ta = ctx.tensor_from(DType::F32, {2, 3}, a.data(),
                              a.size() * sizeof(float), "a");
    auto tx = ctx.tensor_from(DType::F32, {3}, x.data(),
                              x.size() * sizeof(float), "x");
    auto ty = ctx.gemv(*ta, *tx);
    ex::expect(ty->shape() == Shape({2}), "shape == (2,)");
    // row0 = 1*3 + 0*4 + (-1)*5 = -2; row1 = 2*3 + 1*4 + 0*5 = 10
    ex::expect(ex::all_near(ex::to_vec(*ty), {-2.f, 10.f}), "values == A @ x");
}

static void test_elementwise(Context& ctx) {
    std::printf("[add/mul/scale] (2,3)\n");
    const std::vector<float> a{1, 2, 3, 4, 5, 6};
    const std::vector<float> b{10, 20, 30, 40, 50, 60};
    auto ta = ctx.tensor_from(DType::F32, {2, 3}, a.data(),
                              a.size() * sizeof(float), "a");
    auto tb = ctx.tensor_from(DType::F32, {2, 3}, b.data(),
                              b.size() * sizeof(float), "b");
    auto sum = ctx.add(*ta, *tb);
    ex::expect(ex::all_near(ex::to_vec(*sum),
                            {11, 22, 33, 44, 55, 66}),
               "add: c = a + b");
    auto prod = ctx.mul(*ta, *tb);
    ex::expect(ex::all_near(ex::to_vec(*prod),
                            {10, 40, 90, 160, 250, 360}),
               "mul: c = a * b");
    auto scaled = ctx.scale(*ta, 0.5f);
    ex::expect(ex::all_near(ex::to_vec(*scaled), {0.5f, 1, 1.5f, 2, 2.5f, 3}),
               "scale: c = a * 0.5");
}

static void test_silu(Context& ctx) {
    std::printf("[silu] (4,)\n");
    const std::vector<float> x{-2, -0.5f, 0, 3};
    auto tx = ctx.tensor_from(DType::F32, {4}, x.data(),
                              x.size() * sizeof(float), "x");
    auto ty = ctx.silu(*tx);
    std::vector<float> want;
    for (float v : x) want.push_back(duma::ref::silu(v));
    ex::expect(ex::all_near(ex::to_vec(*ty), want), "values == ref::silu");
}

static void test_rmsnorm(Context& ctx) {
    std::printf("[rmsnorm] (1,4) x (4,)\n");
    const std::vector<float> x{1, 2, -3, 4};
    const std::vector<float> w{1, 1.5f, 0.5f, 2};
    auto tx = ctx.tensor_from(DType::F32, {1, 4}, x.data(),
                              x.size() * sizeof(float), "x");
    auto tw = ctx.tensor_from(DType::F32, {4}, w.data(),
                              w.size() * sizeof(float), "w");
    auto ty = ctx.rmsnorm(*tx, *tw);
    std::vector<float> want(4);
    // kernels 的 rmsnorm 固定 eps = 1e-5（与 ops_cpu 一致）
    duma::ref::rmsnorm_gated(x.data(), w.data(), 4, 1e-5f, want.data());
    ex::expect(ex::all_near(ex::to_vec(*ty), want), "values == ref rmsnorm");
}

static void test_softmax(Context& ctx) {
    std::printf("[softmax] (2,3)\n");
    const std::vector<float> x{1, 2, 3, -1, 0, 1};
    auto tx = ctx.tensor_from(DType::F32, {2, 3}, x.data(),
                              x.size() * sizeof(float), "x");
    auto ty = ctx.softmax(*tx);
    std::vector<float> want(6);
    for (int r = 0; r < 2; ++r)
        duma::ref::softmax_row(x.data() + r * 3, 3, want.data() + r * 3);
    const auto got = ex::to_vec(*ty);
    ex::expect(ex::all_near(got, want), "values == ref softmax");
    float rowsum0 = got[0] + got[1] + got[2];
    float rowsum1 = got[3] + got[4] + got[5];
    ex::expect(ex::near(rowsum0, 1.f) && ex::near(rowsum1, 1.f),
               "each row sums to 1");
}

int main(int argc, char** argv) {
    const std::string be = ex::pick_backend(argc, argv);
    ex::print_backends();
    std::printf("backend: %s\n", be.c_str());

    Context ctx(be);
    test_matmul(ctx);
    test_gemv(ctx);
    test_elementwise(ctx);
    test_silu(ctx);
    test_rmsnorm(ctx);
    test_softmax(ctx);
    return ex::finish("lhm-duma-example-ops-basic");
}
