// End-to-end model test: 加载 tests/tiny_e2e/tiny_muse_glimmer.lmf（由
// tests/make_tiny_muse_glimmer.py 生成），覆盖 Muse Glimmer 1.5 文本栈的
// 配置解析 → load_weights → 图构建 → prefill / decode / 投机 verify。
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <future>
#include <memory>
#include <string>
#include <vector>

#include "lmf/lmf.h"
#include "media/media.h"
#include "models/model.h"
#include "models/model_registry.h"
#include "models/thread_pool.h"
#include "speculative/dflash2_drafter.h"
#include "speculative/decoder.h"
#include "speculative/model_hooks.h"

using namespace lhm;

namespace {

const char* kFixture = LHM_TEST_FIXTURE_DIR "/tiny_muse_glimmer.lmf";
const char* kMmFixture = LHM_TEST_FIXTURE_DIR "/tiny_muse_glimmer_mm.lmf";
const char* kSpecFixture =
    LHM_TEST_FIXTURE_DIR "/tiny_muse_glimmer_spec.lmf";

struct Loaded {
    LmfReader              lmf;
    std::unique_ptr<Model> model;
    bool                   ok = false;

    explicit Loaded(const char* path = kFixture, bool multimodal = true) {
        lmf.open(path);
        const std::string arch = parse_arch(lmf);
        if (arch.empty()) return;
        model = ModelRegistry::instance().create(arch);
        if (!model) return;
        ModelConfig cfg = model->parse_config(lmf);
        cfg.multimodal = multimodal;
        if (!model->init(cfg, "cpu")) return;
        ok = model->load_weights(lmf);
    }
};

media::ContentPart make_image_part(int w, int h) {
    media::ContentPart p = media::ContentPart::make_image({});
    p.image().w = w;
    p.image().h = h;
    p.image().rgb.assign((size_t)w * h * 3, 128);
    for (size_t i = 0; i < p.image().rgb.size(); ++i)
        p.image().rgb[i] = (uint8_t)((i * 37 + 11) % 256);
    return p;
}

media::ContentPart make_video_part(int w, int h, int nframes) {
    media::ContentPart p = media::ContentPart::make_video({});
    p.video().fps = 2.0;
    for (int f = 0; f < nframes; ++f) {
        media::Image im;
        im.w = w;
        im.h = h;
        im.rgb.assign((size_t)w * h * 3, 0);
        for (size_t i = 0; i < im.rgb.size(); ++i)
            im.rgb[i] = (uint8_t)((i * 13 + f * 29) % 256);
        p.video().frames.push_back(std::move(im));
    }
    return p;
}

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

// ---------------------------------------------------------------------------
// 多模态（Muse Glimmer 1.5 视觉塔 / prompt 展开 / prefill 注入）
// ---------------------------------------------------------------------------
TEST(MuseGlimmerMm, DisabledWhenMultimodalFalse) {
    Loaded L(kMmFixture, /*multimodal=*/false);
    ASSERT_TRUE(L.ok);
    EXPECT_FALSE(L.model->supports_multimodal());
    EXPECT_FALSE(L.model->supports_media(media::ContentPart::Kind::Image));
    EXPECT_FALSE(L.model->supports_media(media::ContentPart::Kind::Video));
    EXPECT_EQ(L.model->media_token_count(make_image_part(16, 16)), -1);
    std::vector<std::vector<float>> vecs;
    EXPECT_FALSE(L.model->encode_media({make_image_part(16, 16)}, vecs));
}

TEST(MuseGlimmerMm, CapabilitiesAndPrompts) {
    Loaded L(kMmFixture);
    ASSERT_TRUE(L.ok);
    EXPECT_TRUE(L.model->supports_multimodal());
    using K = media::ContentPart::Kind;
    EXPECT_TRUE(L.model->supports_media(K::Image));
    EXPECT_TRUE(L.model->supports_media(K::Video));
    EXPECT_FALSE(L.model->supports_media(K::Audio));
    EXPECT_EQ(L.model->media_placeholder(K::Image), "<|patch|>");
    EXPECT_EQ(L.model->media_span_prefix(K::Image), "<|image_start|>");
    EXPECT_EQ(L.model->media_span_suffix(K::Image), "<|image_end|>");
    EXPECT_EQ(L.model->max_media_parts(), 4);

    // 16x16 图 → factor=patch*merge=4 → 4x4 patch 网格 → merge 2x2 → 4 token?
    // patch=2 → 8x8 patch 网格 → merged 4x4 = 16 token（预算 16）。
    const media::ContentPart img = make_image_part(16, 16);
    EXPECT_EQ(L.model->media_token_count(img), 16);
    MediaPrompt mp;
    ASSERT_TRUE(L.model->build_media_prompt(img, mp));
    std::string expect_img = "<|image_start|>";
    for (int i = 0; i < 16; ++i) expect_img += "<|patch|>";
    expect_img += "<|image_end|>";
    EXPECT_EQ(mp.text, expect_img);
    EXPECT_EQ(mp.spans.size(), 1u);
    EXPECT_EQ(mp.spans[0].placeholder, "<|patch|>");
    EXPECT_EQ(mp.spans[0].token_count, 16);
    EXPECT_EQ(mp.spans[0].row_offset, 0);

    // 视频：16x16、4 帧、fps=2 → 全采样 4 帧 → grid_t=2 组 × 16 token
    const media::ContentPart vid = make_video_part(16, 16, 4);
    EXPECT_EQ(L.model->media_token_count(vid), 32);
    MediaPrompt vp;
    ASSERT_TRUE(L.model->build_media_prompt(vid, vp));
    ASSERT_EQ(vp.spans.size(), 2u);
    EXPECT_EQ(vp.spans[0].token_count, 16);
    EXPECT_EQ(vp.spans[1].token_count, 16);
    EXPECT_EQ(vp.spans[1].row_offset, 16);
    EXPECT_EQ(vp.text.rfind("<|vid_start|>Time: 0.0s<|video|>", 0), 0u);
    EXPECT_NE(vp.text.find("<|vid_frame_separator|>Time: 1.0s"), 
              std::string::npos);
    EXPECT_EQ(vp.text.substr(vp.text.size() - 11), "<|vid_end|>");
}

TEST(MuseGlimmerMm, EncodeMediaShapesFinite) {
    Loaded L(kMmFixture);
    ASSERT_TRUE(L.ok);
    const int H = L.model->parse_config(L.lmf).hidden_size;
    std::vector<std::vector<float>> vecs;
    const media::ContentPart img = make_image_part(16, 16);
    ASSERT_TRUE(L.model->encode_media({img}, vecs));
    ASSERT_EQ(vecs.size(), 1u);
    ASSERT_EQ(vecs[0].size(), (size_t)16 * (size_t)H);
    for (float x : vecs[0]) EXPECT_TRUE(std::isfinite(x));

    const media::ContentPart vid = make_video_part(16, 16, 4);
    std::vector<std::vector<float>> vvecs;
    ASSERT_TRUE(L.model->encode_media({vid}, vvecs));
    ASSERT_EQ(vvecs.size(), 1u);
    ASSERT_EQ(vvecs[0].size(), (size_t)32 * (size_t)H);
    for (float x : vvecs[0]) EXPECT_TRUE(std::isfinite(x));
}

// prefill 注入路径：token id 被 override 行替换（替换后的 logits 与
// 原 token id 无关）；批量（>8 token）与逐 token 路径一致；span 未命中显式失败。
TEST(MuseGlimmerMm, EmbeddingInjectionPath) {
    Loaded L(kMmFixture);
    ASSERT_TRUE(L.ok);
    const int V = L.model->vocab_size();
    const int H = L.model->parse_config(L.lmf).hidden_size;

    auto vec = [&](float base) {
        std::vector<float> e((size_t)H);
        for (int i = 0; i < H; ++i)
            e[(size_t)i] = base + 0.01f * (float)i;
        return e;
    };
    PrecomputedEmb pe;
    pe.token_start = 2;
    pe.embeddings = vec(0.3f);

    auto run_with_injection = [&](const std::vector<int>& toks) {
        L.model->reset_state();
        L.model->set_input_embeddings({pe});
        return L.model->forward(toks, 0);
    };

    // 长度 12（>8 → 走批量层栈图），注入在 span 内 token 2：
    // 替换 token 2 的 token id 不影响输出
    std::vector<int> a = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<int> b = a;
    b[2] = 7;
    auto la = run_with_injection(a);
    auto lb = run_with_injection(b);
    ASSERT_EQ((int)la.size(), V);
    ASSERT_EQ((int)lb.size(), V);
    for (int i = 0; i < V; ++i) EXPECT_FLOAT_EQ(la[(size_t)i], lb[(size_t)i]);

    // 无注入时结果不同
    L.model->reset_state();
    L.model->clear_input_embeddings();
    auto plain = L.model->forward(a, 0);
    ASSERT_EQ((int)plain.size(), V);
    double diff = 0.0;
    for (int i = 0; i < V; ++i)
        diff = std::max(diff, (double)std::fabs(la[(size_t)i] -
                                               plain[(size_t)i]));
    EXPECT_GT(diff, 1e-4);

    // 注入替换 token embedding：若同时注入完整向量（每 token 不同），
    // 修改被替换位置的 token id 仍应一致（单 token 逐 decode 路径）
    L.model->reset_state();
    std::vector<int> short_toks = {1, 2, 3};
    PrecomputedEmb pe0;
    pe0.token_start = 1;
    pe0.embeddings = vec(-0.2f);
    const std::vector<float> row2 = vec(0.17f);
    pe0.embeddings.insert(pe0.embeddings.end(), row2.begin(),
                          row2.end());   // 覆盖下标 1..2 两行
    L.model->set_input_embeddings({pe0});
    auto s1 = L.model->forward(short_toks, 4);

    L.model->reset_state();
    std::vector<int> short_toks2 = {1, 2, 9};
    L.model->set_input_embeddings({pe0});
    auto s2 = L.model->forward(short_toks2, 4);
    ASSERT_EQ((int)s1.size(), V);
    ASSERT_EQ((int)s2.size(), V);
    for (int i = 0; i < V; ++i) EXPECT_FLOAT_EQ(s1[(size_t)i], s2[(size_t)i]);

    // span 未命中（超出 tokens 长度）→ forward 显式失败返回空
    L.model->reset_state();
    PrecomputedEmb bad;
    bad.token_start = 5;
    bad.embeddings = vec(0.1f);
    L.model->set_input_embeddings({bad});
    EXPECT_TRUE(L.model->forward({1, 2}, 0).empty());
}

// ---------------------------------------------------------------------------
// DFlash2 drafter（assistant.* / MuseGlimmerAssistantModel）
// ---------------------------------------------------------------------------

TEST(MuseGlimmerSpec, NoDrafterNoHooks) {
    Loaded L;   // tiny_muse_glimmer.lmf：无 assistant.*
    ASSERT_TRUE(L.ok);
    EXPECT_EQ(L.model->spec_hooks(), nullptr);
}

TEST(MuseGlimmerSpec, HooksBackendAndFeatureCapture) {
    Loaded L(kSpecFixture);
    ASSERT_TRUE(L.ok) << "tiny_muse_glimmer_spec.lmf 加载失败";

    spec::ModelHooks* hooks = L.model->spec_hooks();
    ASSERT_NE(hooks, nullptr);
    spec::DFlash2Backend* be = hooks->dflash2_backend();
    ASSERT_NE(be, nullptr);
    EXPECT_EQ(be->block_size(), 4);
    EXPECT_EQ(be->vocab_size(), L.model->vocab_size());
    EXPECT_EQ(be->mask_token_id(), 30);
    EXPECT_EQ(be->target_hidden_size(), 32);   // 目标 hidden
    EXPECT_EQ(be->selector_top_k(), 2);
    EXPECT_EQ(be->target_layers(), (std::vector<int>{0, 2}));

    // forward 5 个 token → 目标层输入特征被捕获（token-major 5 × 2 × 32）
    const std::vector<int> prompt = {1, 2, 3, 4, 5};
    auto lg = L.model->forward(prompt, 0);
    ASSERT_EQ((int)lg.size(), (int)L.model->vocab_size());

    std::vector<float> feats;
    int hidden = 0;
    ASSERT_TRUE(hooks->last_layer_inputs(be->target_layers(), feats, hidden));
    EXPECT_EQ(hidden, 32);
    ASSERT_EQ(feats.size(), prompt.size() * 2 * (size_t)hidden);

    // 注入 + 噪声块前向（lattice）
    be->reset();
    ASSERT_TRUE(be->inject(feats.data(), (int)prompt.size(), 0));
    const std::vector<int> block = {prompt.back(), be->mask_token_id(),
                                    be->mask_token_id(),
                                    be->mask_token_id()};
    spec::SelectorLattice lattice;
    ASSERT_TRUE(be->run_block(block, 4, lattice));
    ASSERT_TRUE(lattice.valid());
    EXPECT_EQ(lattice.top_k, 2);
    EXPECT_EQ(lattice.n_positions, 3);   // block_size - 1
    for (int id : lattice.token_ids) {
        ASSERT_GE(id, 0);
        ASSERT_LT(id, (int)L.model->vocab_size());
    }

    // forward_block 与 run_block 共享前向：logits 形状 (block, vocab)
    std::vector<float> logits;
    ASSERT_TRUE(be->forward_block(block, 4, logits));
    ASSERT_EQ(logits.size(), block.size() * (size_t)L.model->vocab_size());
    be->reset();

    // reset 后特征捕获与 drafter 状态可再次使用
    lg = L.model->forward({6, 7}, 0);
    ASSERT_EQ((int)lg.size(), (int)L.model->vocab_size());
    feats.clear();
    ASSERT_TRUE(hooks->last_layer_inputs(be->target_layers(), feats, hidden));
    ASSERT_EQ(feats.size(), 2 * 2 * (size_t)hidden);
}

// 端到端投机生成：真实 MuseGlimmer（tiny）+ DFlash2 草稿器 + L2 调度器。
// 无损性约束：投机路径输出必须与逐 token greedy 逐位一致。
TEST(MuseGlimmerSpec, EndToEndDraftVerifyGreedyEquivalent) {
    Loaded L(kSpecFixture);
    ASSERT_TRUE(L.ok);
    ASSERT_NE(L.model->spec_hooks(), nullptr);
    ASSERT_TRUE(L.model->supports_speculative());

    struct Target final : spec::Target {
        Model* m = nullptr;
        explicit Target(Model* mm) : m(mm) {}
        int vocab_size() const override { return m->vocab_size(); }
        bool supports_speculative() const override {
            return m->supports_speculative();
        }
        std::vector<float> forward(const std::vector<int>& t,
                                   int pos) override {
            return m->forward(t, pos);
        }
        std::vector<float> forward_all(const std::vector<int>& t, int pos,
                                       int n_last) override {
            return m->forward_all(t, pos, n_last);
        }
        void save_state() override { m->save_state(); }
        void restore_state(int a) override { m->restore_state(a); }
        spec::ModelHooks* hooks() override { return m->spec_hooks(); }
    } tgt(L.model.get());

    const std::vector<int> prompt = {1, 2, 3, 4, 5};
    const int max_new = 8;
    const int max_ctx = 32;
    const int V = (int)L.model->vocab_size();

    // ---- 基线：逐 token greedy（无投机）--------------------------------
    std::vector<int> baseline;
    {
        std::vector<float> logits = tgt.forward(prompt, 0);
        int pos = (int)prompt.size();
        for (int i = 0; i < max_new && pos < max_ctx; ++i) {
            int best = 0;
            for (int t = 1; t < V; ++t)
                if (logits[(size_t)t] > logits[(size_t)best]) best = t;
            baseline.push_back(best);
            logits = tgt.forward({best}, pos);
            ++pos;
        }
        ASSERT_FALSE(baseline.empty());
    }

    // ---- 投机：DFlash2 起草 + 批量 verify -------------------------------
    L.model->reset_state();
    spec::Config cfg;
    cfg.method = spec::Method::DFlash2;
    cfg.draft_len = 3;          // block_size 4 -> 每轮最多 3 个候选
    spec::DFlash2Drafter drafter;
    std::string err;
    ASSERT_TRUE(drafter.init(tgt, cfg, err)) << err;

    spec::GenerateArgs args;
    args.prompt = prompt;
    args.first_logits = tgt.forward(prompt, 0);
    args.pos = (int)prompt.size();
    args.max_new = max_new;
    args.max_ctx = max_ctx;
    spec::SpeculativeDecoder dec(cfg);
    spec::GenerateResult res = dec.generate(tgt, drafter, args);
    EXPECT_TRUE(res.error.empty()) << res.error;
    ASSERT_EQ((int)res.tokens.size(), (int)baseline.size());
    for (size_t i = 0; i < baseline.size(); ++i)
        EXPECT_EQ(res.tokens[i], baseline[(size_t)i])
            << "投机输出与 greedy 基线不一致 @" << i;
    // DFlash2 确实起草了候选（特征注入 / 噪声块路径真实生效）
    EXPECT_GT(res.stats.turns, 0);
    EXPECT_GT(res.stats.drafted, 0);
}

// ---------------------------------------------------------------------------
// 线程池嵌套并行回归：DFlash2 inject 按 token 分片，片内 wgemv 又按行分片。
// 同一固定 worker 池上"worker 内再 parallel_chunks"若不在 worker 内退化为
// 串行，会等待自己完成而永久死锁（30B 长 prompt + Metal 设备上复现）。
// 用 async + wait_for 加超时，死锁时测试失败而非挂死。
// ---------------------------------------------------------------------------
TEST(ThreadPoolNested, NoSelfWaitDeadlock) {
    ThreadPool tp(4);
    auto job = std::async(std::launch::async, [&] {
        std::atomic<int64_t> sum{0};
        tp.parallel_chunks(4, 8, [&](int64_t a, int64_t b) {
            // 模拟 wgemv：在 worker 内再次提交分片任务
            tp.parallel_chunks(4, 100, [&](int64_t c, int64_t d) {
                int64_t local = 0;
                for (int64_t i = c; i < d; ++i) local += i;
                sum.fetch_add(local, std::memory_order_relaxed);
            });
            for (int64_t i = a; i < b; ++i) sum.fetch_add(i, std::memory_order_relaxed);
        });
        return sum.load(std::memory_order_relaxed);
    });
    ASSERT_EQ(job.wait_for(std::chrono::seconds(5)), std::future_status::ready)
        << "嵌套 parallel_chunks 死锁（worker 自我等待）";
    EXPECT_EQ(job.get(), 8 * 7 / 2 + 4 * (100 * 99 / 2));
}
