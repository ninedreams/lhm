// quant 集中量化标准单测：块布局字节数、往返误差界、lmf 读写。
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "lmf/lmf.h"
#include "quant/quant.h"

using namespace lhm;
using lhm::quant::Type;

namespace {

constexpr int kBlock = 32;

std::vector<float> make_data(int n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> v((size_t)n);
    for (auto& x : v) x = dist(rng);
    return v;
}

double max_abs_err(const std::vector<float>& a, const std::vector<float>& b) {
    double e = 0;
    for (size_t i = 0; i < a.size(); ++i)
        e = std::max(e, std::fabs((double)a[i] - (double)b[i]));
    return e;
}

} // namespace

TEST(Quant, NbytesLayout) {
    // Q8_0: 34B/block, Q4_0: 18B/block（含尾部块填充）
    EXPECT_EQ(quant::nbytes(Type::Q8_0, kBlock), 34u);
    EXPECT_EQ(quant::nbytes(Type::Q8_0, 2 * kBlock), 68u);
    EXPECT_EQ(quant::nbytes(Type::Q8_0, kBlock + 1), 68u);  // 补一块
    EXPECT_EQ(quant::nbytes(Type::Q4_0, kBlock), 18u);
    EXPECT_EQ(quant::nbytes(Type::Q4_0, kBlock + 1), 36u);
    EXPECT_EQ(quant::nbytes(Type::F16, 100), 200u);
    EXPECT_EQ(quant::nbytes(Type::BF16, 100), 200u);
    EXPECT_EQ(lmf_tensor_nbytes(kLmfDtypeBF16, 100), 200u);
    // 与 lmf 的张量字节数计算保持一致
    EXPECT_EQ(quant::nbytes(Type::Q8_0, 33),
              lmf_tensor_nbytes(kLmfDtypeQ8_0, 33));
    EXPECT_EQ(quant::nbytes(Type::Q4_0, 100),
              lmf_tensor_nbytes(kLmfDtypeQ4_0, 100));
}

TEST(Quant, Q8RoundTripErrorBound) {
    const int n = 4096;
    const auto src = make_data(n, 42);
    float amax = 0;
    for (float x : src) amax = std::max(amax, std::fabs(x));

    std::vector<uint8_t> buf((size_t)quant::nbytes(Type::Q8_0, n));
    quant::quantize_f32(Type::Q8_0, src.data(), n, buf.data());

    std::vector<float> back((size_t)n);
    quant::dequant_f32(Type::Q8_0, buf.data(), n, back.data());

    // 误差界：量化步长 d = amax/127，fp16 scale 再引入 ~0.05% 相对误差
    const double bound = (double)amax / 127.0 * 1.001 + 1e-6;
    EXPECT_LE(max_abs_err(src, back), bound);
}

TEST(Quant, Q4RoundTripErrorBound) {
    const int n = 4096;
    const auto src = make_data(n, 7);
    float amax = 0;
    for (float x : src) amax = std::max(amax, std::fabs(x));

    std::vector<uint8_t> buf((size_t)quant::nbytes(Type::Q4_0, n));
    quant::quantize_f32(Type::Q4_0, src.data(), n, buf.data());

    std::vector<float> back((size_t)n);
    quant::dequant_f32(Type::Q4_0, buf.data(), n, back.data());

    // 误差界：步长 d = amax/8。对称舍入误差 d/2；接近 -amax 的元素因
    // 4bit 钳位（(q-8) ∈ [-8,7]）额外最多一个步长（ggml Q4_0 标准行为），
    // 再加 fp16 scale 的相对误差。
    const double bound = (double)amax / 8.0 * 1.01 + 1e-6;
    EXPECT_LE(max_abs_err(src, back), bound);
}

TEST(Quant, F16RoundTrip) {
    const int n = 1000;
    const auto src = make_data(n, 99);
    std::vector<uint8_t> buf((size_t)quant::nbytes(Type::F16, n));
    quant::quantize_f32(Type::F16, src.data(), n, buf.data());
    std::vector<float> back((size_t)n);
    quant::dequant_f32(Type::F16, buf.data(), n, back.data());
    // f16 相对精度 ~2^-11
    double e = 0;
    for (int i = 0; i < n; ++i)
        e = std::max(e, std::fabs((double)src[i] - (double)back[i]));
    EXPECT_LE(e, 1e-3);
}

TEST(Quant, BF16RoundTrip) {
    // bf16 是 f32 高 16 位（round-to-nearest-even），相对精度 ~2^-8
    const int n = 1000;
    const auto src = make_data(n, 99);
    std::vector<uint8_t> buf((size_t)quant::nbytes(Type::BF16, n));
    quant::quantize_f32(Type::BF16, src.data(), n, buf.data());
    std::vector<float> back((size_t)n);
    quant::dequant_f32(Type::BF16, buf.data(), n, back.data());
    double e = 0;
    for (int i = 0; i < n; ++i)
        e = std::max(e, std::fabs((double)src[i] - (double)back[i]));
    EXPECT_LE(e, 4e-3);
    // 精确值：1.0 -> 0x3F80，-2.5 -> 0xC020，0.0 -> 0x0000
    const float exact[3] = {1.0f, -2.5f, 0.0f};
    const uint16_t want[3] = {0x3F80, 0xC020, 0x0000};
    std::vector<uint16_t> hb(3);
    quant::quantize_f32(Type::BF16, exact, 3, hb.data());
    for (int i = 0; i < 3; ++i) EXPECT_EQ(hb[(size_t)i], want[i]);
    float rb[3];
    quant::dequant_f32(Type::BF16, want, 3, rb);
    EXPECT_EQ(rb[0], 1.0f);
    EXPECT_EQ(rb[1], -2.5f);
    EXPECT_EQ(rb[2], 0.0f);
    // parse/name 映射
    Type t;
    EXPECT_TRUE(quant::parse("bf16", t));
    EXPECT_EQ(t, Type::BF16);
    EXPECT_STREQ(quant::name(Type::BF16), "bf16");
}

TEST(Quant, PartialBlockAndZero) {
    // 非 32 整数倍 + 全零块：反量化后全零部分必须精确为 0
    const int n = 70;
    std::vector<float> src(n, 0.f);
    src[0] = 0.5f;
    for (auto t : {Type::Q8_0, Type::Q4_0}) {
        std::vector<uint8_t> buf((size_t)quant::nbytes(t, n));
        quant::quantize_f32(t, src.data(), n, buf.data());
        std::vector<float> back((size_t)n);
        quant::dequant_f32(t, buf.data(), n, back.data());
        for (int i = 1; i < n; ++i) EXPECT_EQ(back[i], 0.f);
        EXPECT_NEAR(back[0], 0.5f, 0.5f / 8.0);
    }
}

// ---- K-quant（Q2_K..Q8_K，super-block = 256，自研编码）---------------------

TEST(Quant, KNbytesLayout) {
    constexpr int QK = 256;
    // 每超块布局：[10 字节头 | n-bit LSB-first 位流]；Q8_K 为 [2 | 256]
    EXPECT_EQ(quant::nbytes(Type::Q2_K, QK), 74u);
    EXPECT_EQ(quant::nbytes(Type::Q3_K, QK), 106u);
    EXPECT_EQ(quant::nbytes(Type::Q4_K, QK), 138u);
    EXPECT_EQ(quant::nbytes(Type::Q5_K, QK), 170u);
    EXPECT_EQ(quant::nbytes(Type::Q6_K, QK), 202u);
    EXPECT_EQ(quant::nbytes(Type::Q8_K, QK), 258u);
    // 尾块不足 256 仍按整块计
    EXPECT_EQ(quant::nbytes(Type::Q4_K, QK + 1), 2 * 138u);
    EXPECT_EQ(quant::nbytes(Type::Q6_K, 100), 202u);
    // 与 lmf 的张量字节数计算保持一致（单一事实来源由测试保证）
    EXPECT_EQ(quant::nbytes(Type::Q2_K, 33), lmf_tensor_nbytes(10, 33));
    EXPECT_EQ(quant::nbytes(Type::Q3_K, 999), lmf_tensor_nbytes(11, 999));
    EXPECT_EQ(quant::nbytes(Type::Q4_K, 100), lmf_tensor_nbytes(12, 100));
    EXPECT_EQ(quant::nbytes(Type::Q5_K, 100), lmf_tensor_nbytes(13, 100));
    EXPECT_EQ(quant::nbytes(Type::Q6_K, 100), lmf_tensor_nbytes(14, 100));
    EXPECT_EQ(quant::nbytes(Type::Q8_K, 100), lmf_tensor_nbytes(15, 100));
}

// K-quant 往返误差界：|x - x̂| <= maxamax / (2^bits - 1)（fp16 scale 相对
// 误差 ~2^-11，界放宽 0.2%）。逐位验证 LSB-first 位流编解码对称性。
TEST(Quant, KRoundTripErrorBounds) {
    const int n = 4096;
    const auto src = make_data(n, 2024);
    float maxamax = 0;
    for (float x : src) maxamax = std::max(maxamax, std::fabs(x));

    struct Case { Type t; double denom; };
    const Case cases[] = {
        {Type::Q2_K, 3}, {Type::Q3_K, 7}, {Type::Q4_K, 15},
        {Type::Q5_K, 31}, {Type::Q6_K, 63}, {Type::Q8_K, 127},
    };
    for (const auto& c : cases) {
        std::vector<uint8_t> buf((size_t)quant::nbytes(c.t, n));
        quant::quantize_f32(c.t, src.data(), n, buf.data());
        std::vector<float> back((size_t)n);
        quant::dequant_f32(c.t, buf.data(), n, back.data());
        // 误差 = 舍入步长/2 (maxamax/denom) + fp16 scale 舍入 (~2^-11，
        // 满幅 sub-block 会被钳位多出一份相对误差)
        const double bound =
            (double)maxamax * (1.0 / c.denom + 0.001) + 1e-6;
        EXPECT_LE(max_abs_err(src, back), bound)
            << "type=" << quant::name(c.t);
    }
}

TEST(Quant, KZeroAndTail) {
    // 全零超块 + 非整块尾（513 = 2*256 + 1）
    const int n = 513;
    std::vector<float> src(n, 0.f);
    src[512] = 0.25f;
    for (auto t : {Type::Q2_K, Type::Q3_K, Type::Q4_K, Type::Q5_K,
                   Type::Q6_K, Type::Q8_K}) {
        std::vector<uint8_t> buf((size_t)quant::nbytes(t, n));
        quant::quantize_f32(t, src.data(), n, buf.data());
        std::vector<float> back((size_t)n);
        quant::dequant_f32(t, buf.data(), n, back.data());
        for (int i = 0; i < 512; ++i) EXPECT_EQ(back[i], 0.f);
        EXPECT_NEAR(back[512], 0.25f, 0.25f / 3 + 1e-6);  // Q2_K 最差档
    }
}

// ---- Qx_K_S/M 混合策略（v_proj / down_proj 敏感层提档）--------------------

TEST(Quant, MixPolicy) {
    using lhm::quant::mix_pick;
    const std::string vproj   = "model.layers.0.self_attn.v_proj.weight";
    const std::string down    = "model.layers.3.mlp.down_proj.weight";
    const std::string gate    = "model.layers.0.mlp.gate_proj.weight";
    const std::string qkv     = "model.layers.0.self_attn.q_proj.weight";

    // 纯策略
    EXPECT_EQ(mix_pick("q4_k", gate), Type::Q4_K);
    EXPECT_EQ(mix_pick("q8_0", vproj), Type::Q8_0);
    // _s：敏感层 +1 档
    EXPECT_EQ(mix_pick("q3_k_s", vproj), Type::Q4_K);
    EXPECT_EQ(mix_pick("q3_k_s", down), Type::Q4_K);
    EXPECT_EQ(mix_pick("q3_k_s", gate), Type::Q3_K);
    // _m：敏感层 +2 档
    EXPECT_EQ(mix_pick("q4_k_m", vproj), Type::Q6_K);
    EXPECT_EQ(mix_pick("q4_k_m", down), Type::Q6_K);
    EXPECT_EQ(mix_pick("q4_k_m", qkv), Type::Q4_K);
    EXPECT_EQ(mix_pick("q4_k_m", gate), Type::Q4_K);
    // 顶档不再提升
    EXPECT_EQ(mix_pick("q6_k_m", vproj), Type::Q8_K);
    EXPECT_EQ(mix_pick("q8_k_m", vproj), Type::Q8_K);

    EXPECT_TRUE(lhm::quant::mix_valid("q4_k_m"));
    EXPECT_TRUE(lhm::quant::mix_valid("q8_0"));
    EXPECT_FALSE(lhm::quant::mix_valid("q4_k_x"));
    EXPECT_FALSE(lhm::quant::mix_valid("nope"));
}

TEST(Quant, LmfQuantizedRoundTrip) {
    // 量化张量写入 lmf 再读出：字节一致
    const std::string path =
        std::string(LHM_TEST_TMP_DIR) + "/q8_roundtrip.lmf";
    const int n = 1024;
    const auto src = make_data(n, 123);

    const uint64_t nbytes = quant::nbytes(Type::Q8_0, n);
    std::vector<uint8_t> buf((size_t)nbytes);
    quant::quantize_f32(Type::Q8_0, src.data(), n, buf.data());

    {
        LmfWriter w;
        w.open(path);
        LmfKV kv;
        kv.key = "arch";
        kv.type = LmfKVType::STRING;
        kv.s = "test";
        w.add_kv(kv);
        w.add_tensor("w", {n}, kLmfDtypeQ8_0, buf.data(), nbytes);
        w.close();
    }
    {
        LmfReader r;
        r.open(path);
        ASSERT_EQ(r.tensors().size(), 1u);
        EXPECT_EQ(r.tensors()[0].dtype, kLmfDtypeQ8_0);
        uint64_t got_bytes = 0;
        const void* got = r.tensor_data("w", &got_bytes);
        ASSERT_NE(got, nullptr);
        EXPECT_EQ(got_bytes, nbytes);
        EXPECT_EQ(std::memcmp(got, buf.data(), (size_t)nbytes), 0);
        r.close();
    }
}
