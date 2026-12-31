// End-to-end model test: 加载 tests/tiny_e2e/tiny_qwen4.lmf（由
// tests/make_tiny_qwen4.py 生成），覆盖 Qwen4 的
// load_weights → 图构建 → prefill/decode。
//
// Qwen4（Qwen3.8-Flash-Next）此前既无权重也无测试，图路径从未被真实
// 执行过。本用例第一次把 HcMix/HcCombine（超连接）、interleaved qkvz
// 的 row_perm 分段投影、DeltaNet、SwiGLU 全部跑在 CI 里。
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "lmf/lmf.h"
#include "models/model.h"
#include "models/model_registry.h"

using namespace lhm;

namespace {

const char* kFixture = LHM_TEST_FIXTURE_DIR "/tiny_qwen4.lmf";

struct Loaded {
    LmfReader              lmf;
    std::unique_ptr<Model> model;
    bool                   ok = false;

    explicit Loaded(const char* path = kFixture) {
        lmf.open(path);
        const std::string arch = parse_arch(lmf);
        if (arch.empty()) return;
        model = ModelRegistry::instance().create(arch);
        if (!model) return;
        const ModelConfig cfg = model->parse_config(lmf);
        if (!model->init(cfg, "cpu")) return;
        ok = model->load_weights(lmf);
    }
};

} // namespace

TEST(Qwen4, RegistryHasQwen4) {
    EXPECT_TRUE(ModelRegistry::instance().has("qwen4"));
    EXPECT_TRUE(ModelRegistry::instance().has("qwen4exp"));
}

TEST(Qwen4, ParseConfigAndLoad) {
    Loaded L;
    ASSERT_TRUE(L.ok) << "tiny_qwen4.lmf 加载失败";
    const ModelConfig cfg = L.model->parse_config(L.lmf);
    EXPECT_EQ(cfg.arch, "qwen4");
    EXPECT_EQ(cfg.n_layers, 2);
    EXPECT_GT(cfg.hc_mult, 1);        // 超连接必须显式配置，不允许静默推导
    EXPECT_GT(cfg.hc_low_rank, 0);
    EXPECT_EQ(cfg.n_experts, 0);      // dense 分支
    EXPECT_EQ((int)L.model->vocab_size(), cfg.vocab_size);
}

// 图结构断言：超连接与 DeltaNet 必须真的在 IR 里（Qwen4 的唯一执行路径）
TEST(Qwen4, ComputeGraphEmitted) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    const std::string dump = L.model->dump_compute_graph();
    ASSERT_FALSE(dump.empty()) << "decode 图未构建";
    EXPECT_NE(dump.find("|HcMix|"), std::string::npos);
    EXPECT_NE(dump.find("|HcCombine|"), std::string::npos);
    EXPECT_NE(dump.find("|DeltaNetStep|"), std::string::npos);
    EXPECT_NE(dump.find("|SwiGLU|"), std::string::npos);
    EXPECT_NE(dump.find("|LMHead|"), std::string::npos);
}

// interleaved qkvz 的 row_perm 分段投影：物理行数(24) > 逻辑行数(16/8)，
// finalize 必须接受这种"带 perm 的窄投影"。曾经的 check_shapes 要求
// 物理行==逻辑行，导致 Qwen4 用真实（交织）权重时永远建不出图。
TEST(Qwen4, InterleavedQkvzProjection) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    const std::string dump = L.model->dump_compute_graph();
    ASSERT_FALSE(dump.empty());
    // 分段投影：qkv 段 rows=16（w=24x16）、z 段 rows=8
    EXPECT_NE(dump.find("w=24x16@0|w2=-|n=0|rows=16|cols=16"), std::string::npos)
        << "未找到 qkv 段的窄投影节点";
    EXPECT_NE(dump.find("rows=8|cols=16"), std::string::npos)
        << "未找到 z 段的窄投影节点";
}

TEST(Qwen4, ForwardProducesFiniteLogits) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    const int V = L.model->vocab_size();
    L.model->reset_state();

    auto pre = L.model->forward({1, 2, 3}, 0);
    ASSERT_EQ((int)pre.size(), V);
    for (float x : pre) EXPECT_TRUE(std::isfinite(x));

    for (int p = 3; p < 6; ++p) {
        auto lg = L.model->forward({(p % 5) + 1}, p);
        ASSERT_EQ((int)lg.size(), V);
        for (float x : lg) EXPECT_TRUE(std::isfinite(x));
    }
}

TEST(Qwen4, PrefillMatchesTokenByToken) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    const std::vector<int> toks = {4, 2, 6};

    L.model->reset_state();
    auto pre = L.model->forward(toks, 0);
    ASSERT_FALSE(pre.empty());

    L.model->reset_state();
    std::vector<float> step;
    for (size_t i = 0; i < toks.size(); ++i)
        step = L.model->forward({toks[i]}, (int)i);

    ASSERT_EQ(pre.size(), step.size());
    double max_rel = 0;
    for (size_t i = 0; i < pre.size(); ++i) {
        const double d = std::fabs((double)pre[i] - (double)step[i]);
        const double s = std::max(1.0, std::fabs((double)pre[i]));
        max_rel = std::max(max_rel, d / s);
    }
    EXPECT_LT(max_rel, 2e-5) << "prefill 与逐 token 结果不一致（图/状态路径分叉）";
}

// 批量 prefill 一致性：长度 > kBatchMinPrefix(8) 的 prompt 走批量层栈图
//（Hc/PLE/MoE rows 批量 + QSA/DeltaNet n 批量 + Gemm/row_perm 批量投影）。
TEST(Qwen4, BatchPrefillMatchesTokenByToken) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    const int V = L.model->vocab_size();
    std::vector<int> toks;
    for (int i = 0; i < 12; ++i) toks.push_back((i * 5 + 1) % V);

    L.model->reset_state();
    auto pre = L.model->forward(toks, 0);
    ASSERT_FALSE(pre.empty());

    L.model->reset_state();
    std::vector<float> step;
    for (size_t i = 0; i < toks.size(); ++i)
        step = L.model->forward({toks[i]}, (int)i);

    ASSERT_EQ(pre.size(), step.size());
    double max_rel = 0;
    for (size_t i = 0; i < pre.size(); ++i) {
        ASSERT_TRUE(std::isfinite(pre[i]));
        const double d = std::fabs((double)pre[i] - (double)step[i]);
        const double s = std::max(1.0, std::fabs((double)pre[i]));
        max_rel = std::max(max_rel, d / s);
    }
    EXPECT_LT(max_rel, 2e-5) << "批量 prefill 与逐 token 结果不一致";
}

TEST(Qwen4, DecodeDeterministic) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    L.model->reset_state();
    (void)L.model->forward({1, 2}, 0);
    auto a = L.model->forward({5}, 2);

    L.model->reset_state();
    (void)L.model->forward({1, 2}, 0);
    auto b = L.model->forward({5}, 2);

    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) EXPECT_EQ(a[i], b[i]);
}
// 后端契约：Qwen4 只有 host 内核（无设备执行器）。设备驻留后端（CUDA）
// 必须显式失败，且 init 必须真的 probe 过后端能力（此前完全忽略 backend，
// 引擎以为在 GPU、实际跑 CPU）。
TEST(Qwen4, RejectsDeviceResidentBackend) {
    LmfReader lmf;
    lmf.open(kFixture);
    auto model = ModelRegistry::instance().create(parse_arch(lmf));
    ASSERT_TRUE(model);
    EXPECT_FALSE(model->has_device_executor());
    const ModelConfig cfg = model->parse_config(lmf);
    EXPECT_FALSE(model->init(cfg, "cuda"))
        << "Qwen4 在设备驻留后端上必须失败（缺设备执行器）";
}

// 无 forward_all 批量 verify → 投机必须保持不支持（不得误开）。
TEST(Qwen4, SpeculativeStaysDisabled) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    EXPECT_FALSE(L.model->supports_speculative());
}
