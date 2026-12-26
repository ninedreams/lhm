// End-to-end model test: 加载 tests/tiny_e2e/tiny_gemma4.lmf（由
// tests/make_tiny_gemma4.py 生成，结构覆盖 sliding/full 混合层、
// 逐层异构 head_dim、KV 跨层共享、double-wide MLP、PLE、GeGLU、
// 非 1 的 layer_scalar、final_logit_softcapping），跑通
// load_weights → 图构建 → prefill/decode。
//
// Gemma4 是从"手写 step"迁到计算图的模型，却长期没有任何自动化覆盖：
// 本用例保证迁移后的图路径（emit_stack → GraphBuilder::finalize →
// KernelTable 计划冻结）在 CI 里真实执行。
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "duma/cuda_gemv.h"
#include "lmf/lmf.h"
#include "models/model.h"
#include "models/model_registry.h"

using namespace lhm;

namespace {

const char* kFixture = LHM_TEST_FIXTURE_DIR "/tiny_gemma4.lmf";

// 每例独立实例：图/状态互不影响
struct Loaded {
    LmfReader        lmf;
    std::unique_ptr<Model> model;
    bool ok = false;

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

std::vector<int> repeat_positions(int n, int start = 0) {
    std::vector<int> v((size_t)n);
    for (int i = 0; i < n; ++i) v[(size_t)i] = start + i;
    return v;
}

} // namespace

TEST(Gemma4, RegistryHasGemma4) {
    EXPECT_TRUE(ModelRegistry::instance().has("gemma4"));
    EXPECT_TRUE(ModelRegistry::instance().has("gemma4_text"));
}

TEST(Gemma4, ParseConfigAndLoad) {
    Loaded L;
    ASSERT_TRUE(L.ok) << "tiny_gemma4.lmf 加载失败";
    const ModelConfig cfg = L.model->parse_config(L.lmf);
    EXPECT_EQ(cfg.arch, "gemma4");
    EXPECT_EQ(cfg.n_layers, 6);
    // 逐层异构 head_dim：full 层 global_head_dim = 2 * head_dim
    EXPECT_EQ(cfg.global_head_dim, 2 * cfg.head_dim);
    EXPECT_GT(cfg.hidden_size_per_layer_input, 0);   // PLE 分支
    EXPECT_GT(cfg.num_kv_shared_layers, 0);          // YOCO 共享 KV
    EXPECT_EQ((int)L.model->vocab_size(), cfg.vocab_size);
}

// 图必须真的建好：节点序列里要出现 Gemma4 专属算子（PLE / GeGLU /
// layer_scalar 的 Scale），否则说明迁移后的路径退化成了别的东西。
TEST(Gemma4, ComputeGraphEmitted) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    const std::string dump = L.model->dump_compute_graph();
    ASSERT_FALSE(dump.empty()) << "decode 图未构建";
    EXPECT_NE(dump.find("|PlePrepare|"), std::string::npos);   // PLE 全局投影
    EXPECT_NE(dump.find("|GeGLU|"), std::string::npos);        // gated MLP
    EXPECT_NE(dump.find("|Scale|"), std::string::npos);        // layer_scalar / embed scale
    EXPECT_NE(dump.find("|Gemv2|"), std::string::npos);        // gate/up 同源双投影
    EXPECT_NE(dump.find("|AttentionDecode|"), std::string::npos);
    EXPECT_NE(dump.find("|LMHead|"), std::string::npos);
}

TEST(Gemma4, ForwardProducesFiniteLogits) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    const int V = L.model->vocab_size();
    L.model->reset_state();

    // prefill：sliding 层 window 截断 + full 层 partial rope 同时生效
    auto pre = L.model->forward({1, 2, 3, 4}, 0);
    ASSERT_EQ((int)pre.size(), V);
    for (float x : pre) EXPECT_TRUE(std::isfinite(x));

    // decode：KV-shared 层复用前层 cache，再逐 token 推进
    for (int p = 4; p < 8; ++p) {
        auto lg = L.model->forward({(p % 7) + 1}, p);
        ASSERT_EQ((int)lg.size(), V);
        for (float x : lg) EXPECT_TRUE(std::isfinite(x));
        // final_logit_softcapping 生效：|logit| <= cap
        for (float x : lg) EXPECT_LE(std::fabs(x), 30.f + 1e-3f);
    }
}

// 图执行必须与"逐 token 喂同一序列"一致：这是状态（KV/窗口）与位置
// 处理正确性的核心断言，能抓住 KV-shared 层错层、rope 表错位。
TEST(Gemma4, PrefillMatchesTokenByToken) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    const std::vector<int> toks = {3, 5, 2, 6};

    L.model->reset_state();
    auto pre = L.model->forward(toks, 0);
    ASSERT_FALSE(pre.empty());

    L.model->reset_state();
    std::vector<float> step;
    for (size_t i = 0; i < toks.size(); ++i) {
        step = L.model->forward({toks[i]}, (int)i);
        if (i + 1 < toks.size()) {
            // 中间位置也要有限（不是 NaN 传播到最后才炸）
            for (float x : step) ASSERT_TRUE(std::isfinite(x));
        }
    }
    ASSERT_EQ(pre.size(), step.size());
    double max_rel = 0;
    for (size_t i = 0; i < pre.size(); ++i) {
        const double d = std::fabs((double)pre[i] - (double)step[i]);
        const double s = std::max(1.0, std::fabs((double)pre[i]));
        max_rel = std::max(max_rel, d / s);
    }
    EXPECT_LT(max_rel, 2e-5) << "prefill 与逐 token 结果不一致（图/状态路径分叉）";
}

// 同一起点重复执行必须逐位一致（图执行无隐藏随机/未初始化读）
TEST(Gemma4, DecodeDeterministic) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    L.model->reset_state();
    (void)L.model->forward({1, 2}, 0);
    auto a = L.model->forward({4}, 2);

    L.model->reset_state();
    (void)L.model->forward({1, 2}, 0);
    auto b = L.model->forward({4}, 2);

    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) EXPECT_EQ(a[i], b[i]);
}
// 后端契约：Gemma4 只有 host 内核（无设备执行器）。设备驻留后端
// （CUDA）必须显式失败——不允许「-device cuda 实际悄悄跑 CPU」。
TEST(Gemma4, DeclaresDeviceExecutor) {
    LmfReader lmf;
    lmf.open(kFixture);
    auto model = ModelRegistry::instance().create(parse_arch(lmf));
    ASSERT_TRUE(model);
    // Gemma4 提供设备执行器（CUDA 设备驻留路径）；CUDA 不可用的构建上
    // 显式 -device cuda 仍按能力探测失败，不静默降级。
    EXPECT_TRUE(model->has_device_executor());
    const ModelConfig cfg = model->parse_config(lmf);
    if (duma::cuda::gemv_supported())
        EXPECT_TRUE(model->init(cfg, "cuda"));
    else
        EXPECT_FALSE(model->init(cfg, "cuda"));
}

// 投机能力由「图就绪 + 图算子 snapshot_safe」推导，而不是硬编码 true。
TEST(Gemma4, SupportsSpeculativeDerivedFromGraph) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    EXPECT_TRUE(L.model->supports_speculative())
        << "图就绪且算子都声明 snapshot_safe，应支持投机（无损逐 token verify）";
}

// ---------------------------------------------------------------------------
// Gemma4 26B-A4B 形态（MoE + attention_k_eq_v + full 层更少 KV heads）
// ---------------------------------------------------------------------------
namespace {
const char* kMoeFixture = LHM_TEST_FIXTURE_DIR "/tiny_gemma4_moe.lmf";
}

TEST(Gemma4Moe, ParseConfigAndLoad) {
    Loaded L(kMoeFixture);
    ASSERT_TRUE(L.ok) << "tiny_gemma4_moe.lmf 加载失败";
    const ModelConfig cfg = L.model->parse_config(L.lmf);
    EXPECT_EQ(cfg.arch, "gemma4");
    EXPECT_EQ(cfg.n_layers, 2);
    EXPECT_EQ(cfg.n_experts, 4);
    EXPECT_EQ(cfg.n_experts_per_tok, 2);
    EXPECT_EQ(cfg.moe_intermediate_size, 16);
    EXPECT_EQ(cfg.attention_k_eq_v, 1);
    EXPECT_EQ(cfg.enable_moe_block, 1);
    EXPECT_GT(cfg.num_global_key_value_heads, 0);
}

TEST(Gemma4Moe, ComputeGraphEmitted) {
    Loaded L(kMoeFixture);
    ASSERT_TRUE(L.ok);
    const std::string dump = L.model->dump_compute_graph();
    ASSERT_FALSE(dump.empty());
    EXPECT_NE(dump.find("|MoeFfn|"), std::string::npos);
    EXPECT_NE(dump.find("|GeGLU|"), std::string::npos);
    EXPECT_NE(dump.find("|AttentionDecode|"), std::string::npos);
    EXPECT_NE(dump.find("|LMHead|"), std::string::npos);
}

TEST(Gemma4Moe, ForwardProducesFiniteLogitsAndMatchesStep) {
    Loaded L(kMoeFixture);
    ASSERT_TRUE(L.ok);
    const int V = L.model->vocab_size();
    const std::vector<int> toks = {3, 5, 2, 6};

    L.model->reset_state();
    auto pre = L.model->forward(toks, 0);
    ASSERT_EQ((int)pre.size(), V);
    for (float x : pre) {
        ASSERT_TRUE(std::isfinite(x));
        EXPECT_LE(std::fabs(x), 30.f + 1e-3f);
    }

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
    EXPECT_LT(max_rel, 2e-5) << "MoE 路径 prefill 与逐 token 不一致";
}
