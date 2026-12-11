#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "duma/duma.h"
#include "cpu/ops_cpu.h"  // CPU Buffer 内存池统计（测试用）

using namespace duma;

namespace {

// Tolerance for f32 reference kernels.
constexpr float kEps = 1e-5f;

TensorPtr t32(Context& ctx, const Shape& shape,
              const std::vector<float>& values) {
    return ctx.tensor_from(DType::F32, shape, values.data(),
                           values.size() * sizeof(float));
}

} // namespace

TEST(DumaCpu, BackendRegistryHasCpu) {
    auto names = available_backends();
    ASSERT_NE(std::find(names.begin(), names.end(), "cpu"), names.end());
}

TEST(DumaCpu, MatmulKnownValues) {
    Context ctx("cpu");
    auto a = t32(ctx, {2, 2}, {1, 2, 3, 4});
    auto b = t32(ctx, {2, 2}, {5, 6, 7, 8});
    auto c = ctx.matmul(*a, *b);
    EXPECT_NEAR(c->f32(0), 19, kEps);
    EXPECT_NEAR(c->f32(1), 22, kEps);
    EXPECT_NEAR(c->f32(2), 43, kEps);
    EXPECT_NEAR(c->f32(3), 50, kEps);
}

TEST(DumaCpu, MatmulNonSquare) {
    Context ctx("cpu");
    auto a = t32(ctx, {2, 3}, {1, 2, 3, 4, 5, 6});
    auto b = t32(ctx, {3, 2}, {7, 8, 9, 10, 11, 12});
    auto c = ctx.matmul(*a, *b); // (2,2)
    EXPECT_NEAR(c->f32(0), 58, kEps);
    EXPECT_NEAR(c->f32(1), 64, kEps);
    EXPECT_NEAR(c->f32(2), 139, kEps);
    EXPECT_NEAR(c->f32(3), 154, kEps);
}

TEST(DumaCpu, AddMul) {
    Context ctx("cpu");
    auto a = t32(ctx, {2, 2}, {1, 2, 3, 4});
    auto b = t32(ctx, {2, 2}, {10, 20, 30, 40});
    auto c = ctx.add(*a, *b);
    EXPECT_NEAR(c->f32(3), 44, kEps);
    auto d = ctx.mul(*a, *b);
    EXPECT_NEAR(d->f32(2), 90, kEps);
}

TEST(DumaCpu, Silu) {
    Context ctx("cpu");
    auto x = t32(ctx, {4}, {1.f, -1.f, 0.f, 10.f});
    auto y = ctx.silu(*x);
    EXPECT_NEAR(y->f32(0), 1.f / (1.f + std::exp(-1.f)), kEps);
    EXPECT_NEAR(y->f32(1), -1.f / (1.f + std::exp(1.f)), kEps);
    EXPECT_NEAR(y->f32(2), 0.f, kEps);
    EXPECT_NEAR(y->f32(3), 10.f, 1e-3f); // saturates to identity
}

TEST(DumaCpu, RmsnormUnitScale) {
    Context ctx("cpu");
    auto x = t32(ctx, {2, 4}, {1, 2, 3, 4, -1, -2, -3, -4});
    auto w = t32(ctx, {4}, {1, 1, 1, 1});
    auto y = ctx.rmsnorm(*x, *w);
    for (int r = 0; r < 2; ++r) {
        float ss = 0;
        for (int i = 0; i < 4; ++i) {
            float v = y->f32(r * 4 + i);
            ss += v * v;
        }
        EXPECT_NEAR(ss, 4.f, 1e-3f); // unit L2 norm per row
    }
}

TEST(DumaCpu, SoftmaxSumsToOne) {
    Context ctx("cpu");
    auto x = t32(ctx, {2, 3}, {1, 2, 3, 100, 200, 300});
    auto y = ctx.softmax(*x);
    for (int r = 0; r < 2; ++r) {
        float sum = 0;
        for (int i = 0; i < 3; ++i) sum += y->f32(r * 3 + i);
        EXPECT_NEAR(sum, 1.f, 1e-4f);
    }
    // numerical stability: huge logits should not overflow
    EXPECT_TRUE(std::isfinite(y->f32(5)));
}

TEST(DumaCpu, RopeRotates) {
    Context ctx("cpu");
    // q at position 0: rotation angle 0 -> unchanged
    auto q0 = t32(ctx, {1, 4}, {1, 2, 3, 4});
    auto y0 = ctx.rope(*q0, 10000.f, 0.f);
    for (int i = 0; i < 4; ++i)
        EXPECT_NEAR(y0->f32(i), q0->f32(i), 1e-5f);

    // position > 0 must change values for non-degenerate frequencies
    auto q1 = t32(ctx, {1, 4}, {1, 0, 1, 0});
    auto y1 = ctx.rope(*q1, 10000.f, 1.f);
    EXPECT_NE(y1->f32(0), q1->f32(0));
}

TEST(DumaCpu, KvCacheAppend) {
    Context ctx("cpu");
    auto k = t32(ctx, {2, 2}, {1, 2, 3, 4});
    auto v = t32(ctx, {2, 2}, {5, 6, 7, 8});
    auto kc = ctx.tensor(DType::F32, {4, 2});
    auto vc = ctx.tensor(DType::F32, {4, 2});
    auto start = ctx.tensor(DType::I64, {1});
    ctx.kv_cache_append(*k, *v, *kc, *vc, *start);
    // rows written at start=0: kc[0..3] = {1,2,3,4}, vc[0..3] = {5,6,7,8}
    EXPECT_EQ(kc->f32(2), 3.f);
    EXPECT_EQ(vc->f32(3), 8.f);
}

TEST(DumaCpu, TensorViews) {
    Context ctx("cpu");
    auto x = t32(ctx, {2, 3}, {1, 2, 3, 4, 5, 6});
    auto row = x->slice(0, 1, 1); // second row view
    EXPECT_EQ(row->dim(0), 1);
    EXPECT_NEAR(row->f32(0), 4, kEps);
    auto col = x->slice(1, 1, 2); // two middle columns
    EXPECT_EQ(col->shape(), (Shape{2, 2}));
}

TEST(DumaCpu, GraphRecordAndReplay) {
    Context ctx("cpu");
    ctx.set_record(true);
    auto a = t32(ctx, {2, 2}, {1, 2, 3, 4});
    auto b = t32(ctx, {2, 2}, {1, 0, 0, 1});
    auto c = ctx.matmul(*a, *b);
    ASSERT_EQ(ctx.graph().size(), 1u);

    // overwrite output, then replay: recorded op must restore it
    c->set_f32(0, -1);
    ctx.graph().replay();
    EXPECT_NEAR(c->f32(0), 1, kEps);
    EXPECT_NEAR(c->f32(3), 4, kEps);
}

// ---- transpose / 内存池（x86-64 优化新增） -------------------------------

TEST(DumaCpu, TransposeViewIsZeroCopy) {
    Context ctx("cpu");
    auto x = t32(ctx, {2, 3}, {1, 2, 3, 4, 5, 6});

    // ctx.transpose：仅交换 shape/stride 的元数据视图，零拷贝
    auto xt = ctx.transpose(*x);
    ASSERT_EQ(xt->shape(), (Shape{3, 2}));
    EXPECT_EQ(xt->buffer().get(), x->buffer().get());  // 同一块内存
    // 行主序 (2,3) strides (3,1) 转置后 -> (3,2) strides (1,3)
    EXPECT_EQ(xt->strides(), (Shape{1, 3}));

    // 取值须按 strides 寻址（Tensor::f32 是裸扁平索引，不感知 stride）
    const float* px = (const float*)x->data();
    const float* pt = (const float*)xt->data();
    EXPECT_EQ(pt, px);
    for (int64_t n = 0; n < 3; ++n)
        for (int64_t m = 0; m < 2; ++m)
            // xt(n,m) = x(m,n)，两者同一块内存
            EXPECT_EQ(pt[n * 1 + m * 3], px[m * 3 + n]);

    // 视图写透：经转置视图写 (1,1)（= 原始 (1,1)），原 tensor 可见
    float* wt = (float*)xt->data();
    wt[1 * 1 + 1 * 3] = 99.f;  // xt(1,1) 偏移 = 1*1 + 1*3
    EXPECT_NEAR(x->f32(4), 99, kEps);

    // 非 2D 输入必须报错
    auto v1 = t32(ctx, {4}, {1, 2, 3, 4});
    EXPECT_THROW(ctx.transpose(*v1), duma::Error);
}

TEST(DumaCpu, Transpose2DBlockedCorrectness) {
    Context ctx("cpu");
    // 覆盖分块边界：奇数尺寸 + 跨 8x8 块
    for (auto [M, N] : std::vector<std::pair<int64_t, int64_t>>{
             {1, 1}, {3, 5}, {8, 8}, {9, 7}, {16, 17}, {33, 65}}) {
        std::vector<float> vals((size_t)(M * N));
        for (size_t i = 0; i < vals.size(); ++i) vals[i] = (float)i + 0.5f;
        auto  src = t32(ctx, {M, N}, vals);
        auto  dst = ctx.tensor(DType::F32, {N, M});
        ctx.backend()->dispatch(OpCode::TRANSPOSE_2D, {src.get(), dst.get()}, {});
        for (int64_t m = 0; m < M; ++m)
            for (int64_t n = 0; n < N; ++n)
                ASSERT_NEAR(dst->f32(n * M + m), (float)(m * N + n) + 0.5f,
                            kEps)
                    << "M=" << M << " N=" << N;
    }
}

TEST(DumaCpu, TransposeThenMatmulStrided) {
    // 转置视图直接喂 matmul（strided 输入），与拷贝版结果一致
    Context ctx("cpu");
    auto a = t32(ctx, {2, 3}, {1, 2, 3, 4, 5, 6});
    auto b = t32(ctx, {2, 2}, {7, 8, 9, 10});

    auto at = ctx.transpose(*a);            // (3,2) 视图，零拷贝
    auto c1 = ctx.matmul(*at, *b);          // (3,2)x(2,2) strided gemm
    auto ac = at->contiguous();             // dense 拷贝版
    auto c2 = ctx.matmul(*ac, *b);
    ASSERT_EQ(c1->numel(), c2->numel());
    for (int64_t i = 0; i < c1->numel(); ++i)
        EXPECT_NEAR(c1->f32(i), c2->f32(i), kEps);
}

TEST(DumaCpu, BufferPoolReuse) {
    // 中间 tensor 释放后归还内存池，同尺寸再分配必须命中复用
    Context ctx("cpu");
    const size_t before = duma::cpu::pool_reused_allocs();
    void* raw1 = nullptr;
    {
        auto t = ctx.tensor(DType::F32, {64, 64});
        t->set_f32(0, 1.f);
        raw1 = t->data();
    }  // dtor：归还入池
    EXPECT_GT(duma::cpu::pool_pooled_blocks(), 0u);
    auto t2 = ctx.tensor(DType::F32, {64, 64});
    EXPECT_EQ(duma::cpu::pool_reused_allocs(), before + 1);
    EXPECT_EQ(t2->data(), raw1);  // 命中同尺寸空闲块，指针级复用
}
