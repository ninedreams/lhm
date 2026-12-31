// Qwen3.8 端到端模型测试：加载 tests/tiny_e2e/tiny_qwen38*.lmf（由
// tests/make_tiny_qwen38.py 生成），覆盖 Qwen3.8-27B 相对 Qwen3.5 的
// 新增配置分支：
//   - model.output_gate_type（swish/silu -> zs=0；sigmoid -> zs=1）；
//   - partial_rotary_factor 0.25（partial RoPE 维度）；
//   - 内嵌 chat_template.jinja 带 reasoning_effort 时，thinking 开启需
//     在 user 段前追加 reasoning effort 系统段；无该 asset 时保持
//     Qwen3.5 原提示词逐字节不变。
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

const char* kFixture =
    LHM_TEST_FIXTURE_DIR "/tiny_qwen38.lmf";
const char* kSigmoidFixture =
    LHM_TEST_FIXTURE_DIR "/tiny_qwen38_sigmoid.lmf";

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

TEST(Qwen38, RegistryHasQwen38) {
    EXPECT_TRUE(ModelRegistry::instance().has("qwen3.8"));
    EXPECT_TRUE(ModelRegistry::instance().has("qwen3_8"));
    EXPECT_TRUE(ModelRegistry::instance().has("qwen38"));
    EXPECT_TRUE(ModelRegistry::instance().has("qwen38_vl"));
    EXPECT_TRUE(ModelRegistry::instance().has("qwen3.8-vl"));
}

TEST(Qwen38, ParseConfigSwish) {
    Loaded L;
    ASSERT_TRUE(L.ok) << "tiny_qwen38.lmf 加载失败";
    const ModelConfig cfg = L.model->parse_config(L.lmf);
    EXPECT_EQ(cfg.arch, "qwen3.8");
    EXPECT_EQ(cfg.n_layers, 2);
    EXPECT_EQ(cfg.lin_attn_interval, 2);
    EXPECT_FALSE(cfg.lin_gate_sigmoid);   // swish = silu
    EXPECT_DOUBLE_EQ(cfg.rot_factor, 0.25);
    EXPECT_EQ((int)L.model->vocab_size(), cfg.vocab_size);
}

TEST(Qwen38, ParseConfigSigmoid) {
    Loaded L(kSigmoidFixture);
    ASSERT_TRUE(L.ok) << "tiny_qwen38_sigmoid.lmf 加载失败";
    const ModelConfig cfg = L.model->parse_config(L.lmf);
    EXPECT_TRUE(cfg.lin_gate_sigmoid);
}

// 图 IR 断言：output_gate_type 必须传递到 DeltaNetStep 的 z_sigmoid
TEST(Qwen38, OutputGateTypeInGraph) {
    {
        Loaded L;
        ASSERT_TRUE(L.ok);
        const std::string dump = L.model->dump_compute_graph();
        ASSERT_FALSE(dump.empty());
        EXPECT_NE(dump.find("DeltaNetStep"), std::string::npos);
        EXPECT_NE(dump.find("a=zs=0,"), std::string::npos)
            << "swish 应落为 zs=0（silu）";
        EXPECT_NE(dump.find("|LMHead|"), std::string::npos);
    }
    {
        Loaded L(kSigmoidFixture);
        ASSERT_TRUE(L.ok);
        const std::string dump = L.model->dump_compute_graph();
        ASSERT_FALSE(dump.empty());
        EXPECT_NE(dump.find("a=zs=1,"), std::string::npos)
            << "sigmoid 应落为 zs=1";
    }
}

TEST(Qwen38, ForwardProducesFiniteLogits) {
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

TEST(Qwen38, PrefillMatchesTokenByToken) {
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
    EXPECT_LT(max_rel, 2e-5);
}

// 批量 prefill 一致性：长度 > kBatchMinPrefix(8) 的 prompt 走批量层栈图
//（Qwen3.8 共用 Qwen35 实现：Gemm 批量投影 + Attention/DeltaNet n 批量）。
TEST(Qwen38, BatchPrefillMatchesTokenByToken) {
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

// Qwen3.8 模板带 reasoning_effort：thinking 开启时追加 system 段；
// 关闭时不追加；无 chat_template.jinja asset（Qwen3.5 旧 lmf）时保持原样。
TEST(Qwen38, ReasoningEffortPrompt) {
    const std::string sys_prefix =
        "<|im_start|>system\nReasoning effort is set to xhigh.";
    const std::string user_seg =
        "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n";

    {
        Loaded L;
        ASSERT_TRUE(L.ok);
        L.model->set_think_enabled(true);
        const std::string p = L.model->build_chat_prompt("hello");
        EXPECT_EQ(p.rfind(sys_prefix, 0), 0u)
            << "thinking 开启时应带 reasoning effort system 段，实得: " << p;
        EXPECT_NE(p.find(user_seg), std::string::npos);
        EXPECT_NE(p.find("<think>\n"), std::string::npos);
    }
    {
        Loaded L;
        ASSERT_TRUE(L.ok);
        L.model->set_think_enabled(false);
        const std::string p = L.model->build_chat_prompt("hello");
        EXPECT_EQ(p.find("<|im_start|>system"), std::string::npos)
            << "thinking 关闭时不应追加 system 段";
        EXPECT_EQ(p.rfind(user_seg, 0), 0u);
        EXPECT_NE(p.find("<think>\n\n</think>\n\n"), std::string::npos);
    }
    {
        Loaded L(kSigmoidFixture);   // 无 chat_template.jinja asset
        ASSERT_TRUE(L.ok);
        L.model->set_think_enabled(true);
        const std::string p = L.model->build_chat_prompt("hello");
        EXPECT_EQ(p.find("<|im_start|>system"), std::string::npos)
            << "旧 lmf 无模板 asset 时提示词应与 Qwen3.5 一致";
        EXPECT_EQ(p.rfind(user_seg, 0), 0u);
    }
}
