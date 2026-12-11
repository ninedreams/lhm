// K-quant 融合反量化 + 点积内核单元测试（kquant_dot.h）。
//
// 交叉验证：dot_q4k_block / dot_q6k_block（SIMD 融合路径）必须与
// 「quant::dequant_f32 整行反量化 + dot_f32 点积」基准一致。
// 测试同时覆盖：随机数据、全零、极值（饱和）、跨块累加（init 透传）。
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "models/kquant_dot.h"
#include "models/model_base.h"

namespace {

constexpr int    kQK     = 256;  // K-quant 块元素数
constexpr float  kTolRel = 2e-3f;  // f32 累加顺序差异容忍

float ref_dot(const std::vector<uint8_t>& qbuf, lhm::quant::Type t,
              const std::vector<float>& x, float init) {
    std::vector<float> row(kQK);
    lhm::quant::dequant_f32(t, qbuf.data(), kQK, row.data());
    return init + lhm::dot_f32(row.data(), x.data(), kQK);
}

} // namespace

TEST(KQuantDot, Q4KRandomMatchesDequantReference) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);
    std::vector<float> row(kQK), x(kQK);
    for (int t = 0; t < 64; ++t) {
        for (auto& v : row) v = dist(rng);
        for (auto& v : x)   v = dist(rng);
        std::vector<uint8_t> qbuf(lhm::quant::nbytes(lhm::quant::Type::Q4_K,
                                                      kQK));
        lhm::quant::quantize_f32(lhm::quant::Type::Q4_K, row.data(), kQK,
                                 qbuf.data());
        const float ref = ref_dot(qbuf, lhm::quant::Type::Q4_K, x, 0.f);
        const float got = lhm::dot_q4k_block(qbuf.data(), x.data(), 0.f);
        EXPECT_NEAR(got, ref, std::fabs(ref) * kTolRel + 1e-3f) << "t=" << t;
    }
}

TEST(KQuantDot, Q6KRandomMatchesDequantReference) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);
    std::vector<float> row(kQK), x(kQK);
    for (int t = 0; t < 64; ++t) {
        for (auto& v : row) v = dist(rng);
        for (auto& v : x)   v = dist(rng);
        std::vector<uint8_t> qbuf(lhm::quant::nbytes(lhm::quant::Type::Q6_K,
                                                      kQK));
        lhm::quant::quantize_f32(lhm::quant::Type::Q6_K, row.data(), kQK,
                                 qbuf.data());
        const float ref = ref_dot(qbuf, lhm::quant::Type::Q6_K, x, 0.f);
        const float got = lhm::dot_q6k_block(qbuf.data(), x.data(), 0.f);
        EXPECT_NEAR(got, ref, std::fabs(ref) * kTolRel + 1e-3f) << "t=" << t;
    }
}

TEST(KQuantDot, ZeroAndExtremeValues) {
    std::vector<float> x(kQK, 1.f);
    // 全零行：量化后 d=0，任何 x 点积必须为 0
    {
        std::vector<float> row(kQK, 0.f);
        std::vector<uint8_t> qbuf(lhm::quant::nbytes(lhm::quant::Type::Q4_K,
                                                      kQK));
        lhm::quant::quantize_f32(lhm::quant::Type::Q4_K, row.data(), kQK,
                                 qbuf.data());
        EXPECT_EQ(lhm::dot_q4k_block(qbuf.data(), x.data(), 0.f), 0.f);
    }
    // 极值行：正负饱和（触发 nibble clamp）
    {
        std::vector<float> row(kQK);
        for (int i = 0; i < kQK; ++i) row[i] = (i & 1) ? 1e4f : -1e4f;
        std::vector<float> x2(kQK);
        for (int i = 0; i < kQK; ++i) x2[i] = (i & 1) ? 1.f : -1.f;
        for (auto t : {lhm::quant::Type::Q4_K, lhm::quant::Type::Q6_K}) {
            std::vector<uint8_t> qbuf(lhm::quant::nbytes(t, kQK));
            lhm::quant::quantize_f32(t, row.data(), kQK, qbuf.data());
            const float ref = ref_dot(qbuf, t, x2, 0.f);
            const float got = t == lhm::quant::Type::Q4_K
                                  ? lhm::dot_q4k_block(qbuf.data(),
                                                       x2.data(), 0.f)
                                  : lhm::dot_q6k_block(qbuf.data(),
                                                       x2.data(), 0.f);
            EXPECT_NEAR(got, ref, std::fabs(ref) * kTolRel + 1e-2f);
        }
    }
}

TEST(KQuantDot, InitAccumulatorPassthrough) {
    // init 必须原样叠加进结果（wgemv 跨块累加依赖该语义）
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> row(kQK), x(kQK);
    for (auto& v : row) v = dist(rng);
    for (auto& v : x)   v = dist(rng);
    std::vector<uint8_t> qbuf(lhm::quant::nbytes(lhm::quant::Type::Q4_K,
                                                  kQK));
    lhm::quant::quantize_f32(lhm::quant::Type::Q4_K, row.data(), kQK,
                             qbuf.data());
    const float init = 12.5f;
    const float ref  = ref_dot(qbuf, lhm::quant::Type::Q4_K, x, init);
    EXPECT_NEAR(lhm::dot_q4k_block(qbuf.data(), x.data(), init), ref,
                std::fabs(ref) * kTolRel + 1e-3f);
}

#if defined(__AVX2__) && defined(__FMA__)
TEST(KQuantDot, Q4KFastAVX2KernelMatchesReference) {
    // dot_q4k_block_v（wgemv/wgemv2 热路径）必须与 dequant 基准一致：
    // x 经 q4k_permute_x64 8x8 转置；覆盖随机/全零/极值/跨块累加。
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);
    std::vector<float> row(kQK), x(kQK), xp(kQK);
    const auto check = [&](const std::vector<float>& rr,
                           const std::vector<float>& xx) {
        std::vector<uint8_t> qbuf(lhm::quant::nbytes(
            lhm::quant::Type::Q4_K, kQK));
        lhm::quant::quantize_f32(lhm::quant::Type::Q4_K, rr.data(), kQK,
                                 qbuf.data());
        for (int g = 0; g < kQK / 64; ++g)
            lhm::q4k_permute_x64(xx.data() + g * 64, xp.data() + g * 64);
        __m256 acc[8];
        for (auto& a : acc) a = _mm256_setzero_ps();
        lhm::dot_q4k_block_v(qbuf.data(), xp.data(), acc);
        const float got = lhm::q4k_hsum(acc);
        const float ref = ref_dot(qbuf, lhm::quant::Type::Q4_K, xx, 0.f);
        EXPECT_NEAR(got, ref, std::fabs(ref) * kTolRel + 1e-3f);
    };
    for (int t = 0; t < 64; ++t) {
        for (auto& v : row) v = dist(rng);
        for (auto& v : x)   v = dist(rng);
        check(row, x);
    }
    for (auto& v : row) v = 0.f;  // 全零行
    check(row, x);
    for (int i = 0; i < kQK; ++i)  // 极值饱和
        row[i] = (i & 1) ? 1e4f : -1e4f;
    check(row, x);
}

TEST(KQuantDot, Q6KFastAVX2KernelMatchesReference) {
    // dot_q6k_block_v（wgemv 热路径）必须与 dequant 基准一致：
    // 覆盖随机数据、全零、极值饱和，与标量版 dot_q6k_block 互验。
    std::mt19937 rng(2024);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);
    std::vector<float> row(kQK), x(kQK), xp(kQK);
    const auto check = [&](const std::vector<float>& rr,
                           const std::vector<float>& xx) {
        std::vector<uint8_t> qbuf(lhm::quant::nbytes(
            lhm::quant::Type::Q6_K, kQK));
        lhm::quant::quantize_f32(lhm::quant::Type::Q6_K, rr.data(), kQK,
                                 qbuf.data());
        for (int s = 0; s < kQK / 16; ++s)
            lhm::q6k_permute_x16(xx.data() + s * 16, xp.data() + s * 16);
        __m128 acc[4] = {_mm_setzero_ps(), _mm_setzero_ps(),
                         _mm_setzero_ps(), _mm_setzero_ps()};
        lhm::dot_q6k_block_v(qbuf.data(), xp.data(), acc);
        const float got_fast = lhm::q6k_hsum(acc);
        const float got_ref  = lhm::dot_q6k_block(qbuf.data(), xx.data(),
                                                  0.f);
        const float ref = ref_dot(qbuf, lhm::quant::Type::Q6_K, xx, 0.f);
        EXPECT_NEAR(got_fast, ref, std::fabs(ref) * kTolRel + 1e-3f);
        EXPECT_NEAR(got_ref, ref, std::fabs(ref) * kTolRel + 1e-3f);
    };
    for (int t = 0; t < 64; ++t) {
        for (auto& v : row) v = dist(rng);
        for (auto& v : x)   v = dist(rng);
        check(row, x);
    }
    // 全零行
    for (auto& v : row) v = 0.f;
    check(row, x);
    // 极值饱和
    for (int i = 0; i < kQK; ++i) row[i] = (i & 1) ? 1e4f : -1e4f;
    check(row, x);
}
#endif
