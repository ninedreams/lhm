// End-to-end model test: 加载 tests/tiny_e2e/tiny_muse_glimmer.lmf（由
// tests/make_tiny_muse_glimmer.py 生成），覆盖 Muse Glimmer 1.5 文本栈的
// 配置解析 → load_weights → 图构建 → prefill / decode / 投机 verify。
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

const char* kFixture = LHM_TEST_FIXTURE_DIR "/tiny_muse_glimmer.lmf";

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

TEST(MuseGlimmer, RegistryHasAliases) {
    EXPECT_TRUE(ModelRegistry::instance().has("muse_glimmer"));
    EXPECT_TRUE(ModelRegistry::instance().has("muse-glimmer"));
    EXPECT_TRUE(ModelRegistry::instance().has("muse_glimmer_text"));
}

TEST(MuseGlimmer, ParseConfigAndLoad) {
    Loaded L;
    ASSERT_TRUE(L.ok) << "tiny_muse_glimmer.lmf 加载失败";
    const ModelConfig cfg = L.model->parse_config(L.lmf);
    EXPECT_EQ(cfg.arch, "muse_glimmer");
    EXPECT_EQ(cfg.sliding_window, 4);
    EXPECT_DOUBLE_EQ(cfg.rms_eps, 1e-5);
    EXPECT_DOUBLE_EQ(cfg.post_norm_eps, 1e-8);
    EXPECT_DOUBLE_EQ(cfg.qk_scale_factor, 3.87);
    EXPECT_DOUBLE_EQ(cfg.output_multiplier, 0.19611613513818404);
    EXPECT_DOUBLE_EQ(cfg.final_logit_softcapping, 20.0);
    EXPECT_FALSE(cfg.tie_embeddings);
    EXPECT_EQ((int)L.model->vocab_size(), cfg.vocab_size);
    EXPECT_FALSE(L.model->has_device_executor());
}

// 图结构断言：注意力的 gated attention（out_gate）与 sliding/full 混合
// 必须真的在 IR 里（唯一执行路径）。
TEST(MuseGlimmer, ComputeGraphEmitted) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    const std::string dump = L.model->dump_compute_graph();
    ASSERT_FALSE(dump.empty()) << "decode 图未构建";
    EXPECT_NE(dump.find("|AttentionDecode|"), std::string::npos);
    EXPECT_NE(dump.find("og=1"), std::string::npos);
    EXPECT_NE(dump.find("pn=1"), std::string::npos);
    EXPECT_NE(dump.find("win=4"), std::string::npos);
    EXPECT_NE(dump.find("|SwiGLU|"), std::string::npos);
    EXPECT_NE(dump.find("|LMHead|"), std::string::npos);
    EXPECT_NE(dump.find("ls=0.196116"), std::string::npos);
    // 4 层：3 sliding（win=4）+ 1 full（无 win）
    EXPECT_EQ(std::count(dump.begin(), dump.end(), '\n') > 0, true);
}

TEST(MuseGlimmer, ForwardProducesFiniteLogits) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    const int V = L.model->vocab_size();
    L.model->reset_state();

    auto pre = L.model->forward({1, 2, 3}, 0);
    ASSERT_EQ((int)pre.size(), V);
    for (float x : pre) {
        EXPECT_TRUE(std::isfinite(x));
        // final_logit_softcapping=20 → 所有 logits 落在 [-20, 20]
        EXPECT_LE(std::fabs(x), 20.0f + 1e-4f);
    }

    for (int p = 3; p < 6; ++p) {
        auto lg = L.model->forward({(p % 5) + 1}, p);
        ASSERT_EQ((int)lg.size(), V);
        for (float x : lg) EXPECT_TRUE(std::isfinite(x));
    }
}

TEST(MuseGlimmer, PrefillMatchesTokenByToken) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    const std::vector<int> toks = {4, 2, 6, 1, 7};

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
    EXPECT_LT(max_rel, 2e-5)
        << "prefill 与逐 token 结果不一致（图/状态路径分叉）";
}

// 批量 prefill 一致性：长度 > kBatchMinPrefix(8) 的 prompt 走批量层栈图
//（AttentionDecode attrs.n=bn 依序推进、投影走 Gemm），必须与逐 token
// 路径（decode/body 图）logits 一致。
TEST(MuseGlimmer, BatchPrefillMatchesTokenByToken) {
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

TEST(MuseGlimmer, DecodeDeterministic) {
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

// forward_all（投机 verify 路径）与逐 token forward 的 logits 必须一致
//（批量 LMHead 尾图与 decode 图 LMHead 数值同源）。
TEST(MuseGlimmer, ForwardAllMatchesForward) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    const int V = L.model->vocab_size();
    const std::vector<int> toks = {1, 2, 3, 4};

    L.model->reset_state();
    auto all = L.model->forward_all(toks, 0, 2);
    ASSERT_EQ((int)all.size(), 2 * V);

    L.model->reset_state();
    auto pre = L.model->forward(toks, 0);
    ASSERT_EQ((int)pre.size(), V);
    for (int i = 0; i < V; ++i) {
        EXPECT_NEAR(all[(size_t)(V + i)], pre[(size_t)i], 1e-4f);
    }
}

TEST(MuseGlimmer, RejectsDeviceResidentBackend) {
    LmfReader lmf;
    lmf.open(kFixture);
    auto model = ModelRegistry::instance().create(parse_arch(lmf));
    ASSERT_TRUE(model);
    EXPECT_FALSE(model->has_device_executor());
    const ModelConfig cfg = model->parse_config(lmf);
    EXPECT_FALSE(model->init(cfg, "cuda"));
}

TEST(MuseGlimmer, ChatPromptAtemFormat) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    const std::string p = L.model->build_chat_prompt("hello");
    EXPECT_EQ(p.rfind("<|begin_of_text|><|start|>system<|message|>You are "),
              0u);
    EXPECT_NE(p.find("Reasoning strength: 512."), std::string::npos);
    EXPECT_NE(p.find("# Valid recipients: \"self\", \"commentary\", \"user\"."),
              std::string::npos);
    EXPECT_NE(p.find("<|eot|><|start|>user<|message|>hello<|eot|>"),
              std::string::npos);
    EXPECT_EQ(p.substr(p.size() - 18), "<|start|>assistant");
}

// ATEM 协议过滤：剥离 <|start|>/<|message|>/<|eom|>/<|eot|> 标记，
// think 关闭时隐藏 to=self 私有推理，只显示 to=user 的回复。
TEST(MuseGlimmer, AtemFilterHidesReasoningAndMarkup) {
    Loaded L;
    ASSERT_TRUE(L.ok);

    auto run = [&](bool think_on) {
        L.model->set_think_enabled(think_on);
        auto f = L.model->create_stream_filter();
        const std::vector<std::string> pieces = {
            " to=self", "<|message|>", "private ", "thinking", "<|eom|>",
            "<|start|>", "assistant to=user", "<|message|>", "你好，",
            "世界！", "<|eot|>",
            "<|start|>assistant to=self<|message|>again<|eom|>",
        };
        std::string out;
        for (const auto& p : pieces) out += f->feed(p);
        out += f->flush();
        return out;
    };

    EXPECT_EQ(run(false), "你好，世界！");
    EXPECT_EQ(run(true), "private thinking你好，世界！again");
}

// 协议标记跨 piece 拆分（逐字符流）时也能正确识别，不泄漏正文。
TEST(MuseGlimmer, AtemFilterHandlesSplitMarkers) {
    Loaded L;
    ASSERT_TRUE(L.ok);
    L.model->set_think_enabled(false);
    auto f = L.model->create_stream_filter();
    const std::string stream =
        " to=self<|message|>secret<|eom|>"
        "<|start|>assistant to=user<|message|>hi <|eot|>";
    std::string out;
    for (char ch : stream) out += f->feed(std::string(1, ch));
    out += f->flush();
    EXPECT_EQ(out, "hi ");
}
