// lhm-duma-smoke：duma 的独立冒烟程序: exercise CPU ops end to end.
#include <cstdio>
#include <vector>

#include "duma/duma.h"

using namespace duma;

static int failures = 0;

#define EXPECT(cond, msg)                                        \
    do {                                                         \
        if (!(cond)) {                                           \
            std::printf("FAIL: %s (line %d)\n", msg, __LINE__);  \
            ++failures;                                          \
        }                                                        \
    } while (0)

static void test_matmul() {
    Context ctx("cpu");
    const std::vector<float> a{1, 2, 3, 4};         // (2,2)
    const std::vector<float> b{5, 6, 7, 8};         // (2,2)
    auto ta = ctx.tensor_from(DType::F32, {2, 2}, a.data(), a.size() * 4);
    auto tb = ctx.tensor_from(DType::F32, {2, 2}, b.data(), b.size() * 4);
    auto tc = ctx.matmul(*ta, *tb);
    EXPECT(tc->f32(0) == 19 && tc->f32(1) == 22 &&
           tc->f32(2) == 43 && tc->f32(3) == 50, "matmul values");
}

static void test_rmsnorm_softmax() {
    Context ctx("cpu");
    const std::vector<float> x{1, 2, 3, 4};
    const std::vector<float> w{1, 1, 1, 1};
    auto tx = ctx.tensor_from(DType::F32, {1, 4}, x.data(), 16);
    auto tw = ctx.tensor_from(DType::F32, {4}, w.data(), 16);
    auto tn = ctx.rmsnorm(*tx, *tw);
    float ss = 0;
    for (int i = 0; i < 4; ++i) ss += tn->f32(i) * tn->f32(i);
    EXPECT(ss > 3.98f && ss < 4.02f, "rmsnorm unit norm");

    auto ts = ctx.softmax(*tn);
    float sum = 0;
    for (int i = 0; i < 4; ++i) sum += ts->f32(i);
    EXPECT(sum > 0.999f && sum < 1.001f, "softmax sums to 1");
}

int main() {
    test_matmul();
    test_rmsnorm_softmax();
    if (failures == 0) {
        std::printf("lhm-duma-smoke: all OK (backends:");
        for (auto& b : available_backends()) std::printf(" %s", b.c_str());
        std::printf(")\n");
        return 0;
    }
    std::printf("lhm-duma-smoke: %d failure(s)\n", failures);
    return 1;
}
