// L2 speculative decoding 单元测试：n-gram / MTP / DFlash / DFlash2。
//
// 用确定性 MockTarget（周期 token 序列 + 与真实模型一致的状态快照回退
// 语义）验证：
//   1. 投机解码与逐 token greedy 逐位无损（停止符 / max_new / 上下文）；
//   2. 各草稿器的算法语义（n-gram 查找、MTP 链式头、DFlash 注入与分块、
//      DFlash2 selector lattice 走格）；
//   3. 能力校验（模型缺少钩子时显式失败）与工厂解析。
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "speculative/decoder.h"
#include "speculative/dflash2_drafter.h"
#include "speculative/dflash_drafter.h"
#include "speculative/drafter.h"
#include "speculative/mtp_drafter.h"
#include "speculative/ngram_drafter.h"

using namespace lhm::spec;

namespace {

int argmax_v(const std::vector<float>& v) {
    if (v.empty()) return -1;
    int best = 0;
    for (int i = 1; i < (int)v.size(); ++i)
        if (v[(size_t)i] > v[(size_t)best]) best = i;
    return best;
}

// 目标模型 mock：输出是确定性的 token 周期序列（cycle），支持与真实模型
// 一致的 forward_all 批量推进 + restore_state(accepted) 回退语义。
class MockTarget : public Target {
public:
    int V = 8;
    int stop_id = 6;
    std::vector<int> cycle{1, 2, 3, 4};

    std::vector<int> history;       // 当前已处理 token（状态）
    std::vector<int> saved_base;    // forward_all 基线
    std::vector<int> pending;       // forward_all 处理的 token
    bool has_snapshot = false;
    int last_rows = 0;              // 最近一次 forward/forward_all 的行数
    int hidden_dim = 2;
    bool enable_features = true;
    bool enable_hidden = true;
    ModelHooks* hooks_ptr = nullptr;

    int next_of(int tok) const {
        for (size_t i = 0; i < cycle.size(); ++i)
            if (cycle[i] == tok)
                return cycle[(i + 1) % cycle.size()];
        return cycle.empty() ? 0 : cycle[0];
    }

    std::vector<float> logits_after_history() const {
        std::vector<float> lg((size_t)V, 0.f);
        const int last = history.empty() ? 0 : history.back();
        const int nx = next_of(last);
        if (nx >= 0 && nx < V) lg[(size_t)nx] = 3.f;
        return lg;
    }

    int vocab_size() const override { return V; }
    bool supports_speculative() const override { return true; }

    std::vector<float> forward(const std::vector<int>& tokens,
                               int pos) override {
        (void)pos;
        history.insert(history.end(), tokens.begin(), tokens.end());
        last_rows = (int)tokens.size();
        return logits_after_history();
    }

    std::vector<float> forward_all(const std::vector<int>& tokens, int pos,
                                   int n_last) override {
        (void)pos;
        save_state();
        const int n = (int)tokens.size();
        std::vector<float> out;
        if (n <= 0 || n_last <= 0 || n_last > n) return out;
        pending = tokens;
        const int first = n - n_last;
        for (int i = 0; i < n; ++i) {
            history.push_back(tokens[(size_t)i]);
            if (i >= first) {
                auto lg = logits_after_history();
                out.insert(out.end(), lg.begin(), lg.end());
            }
        }
        last_rows = n;
        return out;
    }

    void save_state() override {
        saved_base = history;
        pending.clear();
        has_snapshot = true;
    }

    void restore_state(int accepted) override {
        if (!has_snapshot) return;
        history = saved_base;
        const int n = std::min(accepted, (int)pending.size());
        for (int i = 0; i < n; ++i) history.push_back(pending[(size_t)i]);
    }

    ModelHooks* hooks() override { return hooks_ptr; }

    bool last_hidden(std::vector<float>& out) override {
        if (!enable_hidden || history.empty()) return false;
        out.assign(1, (float)history.back());
        return true;
    }

    bool last_layer_inputs(const std::vector<int>& layer_ids,
                           std::vector<float>& out,
                           int& hidden_size) override {
        if (!enable_features || last_rows <= 0 || layer_ids.empty())
            return false;
        hidden_size = hidden_dim;
        out.resize((size_t)last_rows * layer_ids.size() *
                   (size_t)hidden_dim);
        for (int r = 0; r < last_rows; ++r)
            for (size_t k = 0; k < layer_ids.size(); ++k)
                for (int d = 0; d < hidden_dim; ++d)
                    out[((size_t)r * layer_ids.size() + k) *
                            (size_t)hidden_dim +
                        (size_t)d] = (float)(r * 100 + (int)k * 10 + d);
        return true;
    }
};

class MockHooks final : public ModelHooks {
public:
    int n_heads = 0;
    std::vector<MtpHead*> heads;
    DFlashBackend* df = nullptr;
    DFlash2Backend* df2 = nullptr;

    int mtp_n_heads() const override { return n_heads; }
    MtpHead* mtp_head(int index) override {
        if (index < 0 || index >= (int)heads.size()) return nullptr;
        return heads[(size_t)index];
    }
    DFlashBackend* dflash_backend() override { return df; }
    DFlash2Backend* dflash2_backend() override { return df2; }
};

// 逐 token greedy 基线（与投机解码对比无损性）。
std::vector<int> greedy_baseline(MockTarget& t,
                                 const std::vector<int>& prompt,
                                 int max_new, int max_ctx) {
    std::vector<int> out;
    std::vector<float> logits = t.forward(prompt, 0);
    int pos = (int)prompt.size();
    while ((int)out.size() < max_new && pos < max_ctx) {
        const int next = argmax_v(logits);
        if (next == t.stop_id) break;
        out.push_back(next);
        logits = t.forward({next}, pos);
        ++pos;
    }
    return out;
}

struct RoundResult {
    GenerateResult res;
    std::vector<int> baseline;
};

RoundResult run_spec(MockTarget& target, Drafter& drafter, const Config& cfg,
                     const std::vector<int>& prompt, int max_new,
                     int max_ctx = 64) {
    std::string err;
    EXPECT_TRUE(drafter.init(target, cfg, err)) << err;
    GenerateResult res;
    GenerateArgs args;
    args.prompt = prompt;
    args.first_logits = target.forward(prompt, 0);
    args.pos = (int)prompt.size();
    args.max_new = max_new;
    args.max_ctx = max_ctx;
    args.stop_ids = {target.stop_id};
    SpeculativeDecoder dec(cfg);
    res = dec.generate(target, drafter, args);

    MockTarget base;
    base.V = target.V;
    base.stop_id = target.stop_id;
    base.cycle = target.cycle;
    base.hidden_dim = target.hidden_dim;
    base.enable_features = target.enable_features;
    base.enable_hidden = target.enable_hidden;
    auto baseline = greedy_baseline(base, prompt, max_new, max_ctx);
    return {std::move(res), std::move(baseline)};
}

// ---------------------------------------------------------------------------
// N-gram
// ---------------------------------------------------------------------------

TEST(SpecNgram, LookupLongestSuffixAndContinuation) {
    std::vector<int> ctx{9, 9, 1, 2, 3, 4, 1, 2, 3, 4};
    std::vector<int> cands;
    EXPECT_EQ(NgramDrafter::lookup(ctx, 3, 3, 8, 8, cands), 3);
    EXPECT_EQ(cands, (std::vector<int>{1, 2, 3}));

    // max_cand 截断
    cands.clear();
    EXPECT_EQ(NgramDrafter::lookup(ctx, 2, 3, 8, 8, cands), 2);
    EXPECT_EQ(cands, (std::vector<int>{1, 2}));

    // 无重复 -> 0
    std::vector<int> unique{1, 2, 3, 4, 5, 6, 7, 8, 1, 2};
    cands.clear();
    EXPECT_EQ(NgramDrafter::lookup(unique, 3, 3, 8, 8, cands), 0);
    EXPECT_TRUE(cands.empty());

    // 上下文不足 min_ctx -> 0
    std::vector<int> short_ctx{1, 1, 1, 1, 1};
    EXPECT_EQ(NgramDrafter::lookup(short_ctx, 3, 3, 8, 8, cands), 0);
}

TEST(SpecNgram, InitRejectsInvalidRange) {
    MockTarget t;
    NgramDrafter d;
    Config cfg;
    cfg.ngram_min = 5;
    cfg.ngram_max = 3;
    std::string err;
    EXPECT_FALSE(d.init(t, cfg, err));
    EXPECT_FALSE(err.empty());
}

TEST(SpecNgram, DecoderLosslessAndActuallyAccepts) {
    MockTarget target;
    const std::vector<int> prompt{1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4};
    Config cfg;
    cfg.method = Method::Ngram;
    cfg.draft_len = 3;
    NgramDrafter drafter;
    auto rr = run_spec(target, drafter, cfg, prompt, 12);
    EXPECT_TRUE(rr.res.error.empty()) << rr.res.error;
    EXPECT_EQ(rr.res.tokens, rr.baseline);
    EXPECT_GT(rr.res.stats.turns, 0);
    EXPECT_GT(rr.res.stats.accepted, 0);
    // 至少有一轮真正接受了候选（否则只是碰巧命中 verify）
    EXPECT_GE(rr.res.stats.accepted, rr.res.stats.turns);
}

TEST(SpecNgram, DecoderLosslessWithStopToken) {
    MockTarget target;
    target.cycle = {1, 2, 6, 3, 4};   // 6 == stop_id，会在序列中出现
    const std::vector<int> prompt{1, 2, 6, 3, 4, 1, 2, 6, 3, 4};
    Config cfg;
    cfg.method = Method::Ngram;
    cfg.draft_len = 3;
    NgramDrafter drafter;
    auto rr = run_spec(target, drafter, cfg, prompt, 10);
    EXPECT_TRUE(rr.res.error.empty()) << rr.res.error;
    EXPECT_EQ(rr.res.tokens, rr.baseline);
    EXPECT_EQ(std::find(rr.res.tokens.begin(), rr.res.tokens.end(),
                        target.stop_id),
              rr.res.tokens.end());
}

// ---------------------------------------------------------------------------
// SpeculativeDecoder 核心
// ---------------------------------------------------------------------------

TEST(SpecDecoder, VerifyAcceptsPrefixAndBonus) {
    const int V = 8;
    std::vector<float> cur((size_t)V, 0.f);
    cur[1] = 5.f;
    std::vector<int> cands{1, 2, 3};
    std::vector<float> la(3 * V, 0.f);
    la[0 * V + 2] = 5.f;
    la[1 * V + 3] = 5.f;
    la[2 * V + 5] = 5.f;
    int bonus = -1;
    EXPECT_EQ(SpeculativeDecoder::verify(cands, cur, la, V, &bonus), 3);
    EXPECT_EQ(bonus, 5);

    // 第二个候选失配：接受 1 个，纠正分布 = la[1] 的 argmax
    std::vector<float> la2 = la;
    std::fill(la2.begin() + (1 * V), la2.begin() + (2 * V), 0.f);
    la2[1 * V + 7] = 5.f;
    EXPECT_EQ(SpeculativeDecoder::verify(cands, cur, la2, V, &bonus), 2);
    EXPECT_EQ(bonus, 7);

    // 第一个候选失配：接受 0 个，bonus = cur 的 argmax
    std::vector<float> cur2((size_t)V, 0.f);
    cur2[4] = 5.f;
    EXPECT_EQ(SpeculativeDecoder::verify(cands, cur2, la, V, &bonus), 0);
    EXPECT_EQ(bonus, 4);
}

TEST(SpecDecoder, RespectsMaxNewAndMaxCtx) {
    MockTarget target;
    const std::vector<int> prompt{1, 2, 3, 4, 1, 2, 3, 4};
    Config cfg;
    cfg.method = Method::Ngram;
    cfg.draft_len = 4;

    for (int max_new : {1, 2, 3, 5}) {
        MockTarget t;
        NgramDrafter d;
        auto rr = run_spec(t, d, cfg, prompt, max_new);
        EXPECT_EQ(rr.res.tokens, rr.baseline);
        EXPECT_LE((int)rr.res.tokens.size(), max_new);
        EXPECT_EQ(rr.res.length_limited, (int)rr.res.tokens.size() == max_new);
    }

    // 上下文上限：prompt 8 + max_new 20，但 ctx 只能到 12
    MockTarget t;
    NgramDrafter d;
    auto rr = run_spec(t, d, cfg, prompt, 20, /*max_ctx=*/12);
    EXPECT_EQ(rr.res.tokens, rr.baseline);
    EXPECT_LE(rr.res.pos, 12);
    EXPECT_LE((int)rr.res.tokens.size(), 4);
    EXPECT_TRUE(rr.res.length_limited);
}

// 永远起草错误 token 的草稿器：验证零接受、bonus 纠正仍无损、冷却生效。
class BadDrafter final : public Drafter {
public:
    int calls = 0;
    const char* name() const override { return "bad"; }
    bool init(Target&, const Config&, std::string&) override { return true; }
    void begin(const std::vector<int>&, Target&) override {}
    void observe(const std::vector<int>&, int, Target&) override {}
    int draft(const Context&, int max_draft, Target&,
              std::vector<int>& out) override {
        ++calls;
        out.assign((size_t)std::max(1, max_draft), 7);   // 7 永远不会是正确 next
        return (int)out.size();
    }
    void accept(int, Target&) override {}
};

TEST(SpecDecoder, ZeroAcceptCooldownAndLossless) {
    MockTarget target;
    const std::vector<int> prompt{1, 2, 3, 4, 1, 2, 3, 4};
    Config cfg;
    cfg.draft_len = 2;
    cfg.fail_streak_limit = 2;
    cfg.cooldown_turns = 5;
    BadDrafter d;
    auto rr = run_spec(target, d, cfg, prompt, 12);
    EXPECT_TRUE(rr.res.error.empty()) << rr.res.error;
    EXPECT_EQ(rr.res.tokens, rr.baseline);
    EXPECT_EQ(rr.res.stats.accepted, 0);
    EXPECT_EQ(rr.res.stats.turns, d.calls);
    // 冷却应显著减少 draft 调用：12 token 不会调用 >= 12 次
    EXPECT_LT(d.calls, 12);
}

TEST(SpecDecoder, ForwardAllFailureRollsBackAndContinues) {
    // 目标模型：第一次 forward_all 返回空（模拟失败），之后正常。
    class FailOnceTarget final : public MockTarget {
    public:
        int fail_left = 1;
        std::vector<float> forward_all(const std::vector<int>& tokens,
                                       int pos, int n_last) override {
            if (fail_left > 0) {
                --fail_left;
                save_state();   // 模拟已推进状态后失败，需要 restore_state(0)
                history.push_back(99);
                return {};
            }
            return MockTarget::forward_all(tokens, pos, n_last);
        }
    };
    FailOnceTarget target;
    const std::vector<int> prompt{1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4};
    Config cfg;
    cfg.draft_len = 3;
    NgramDrafter d;
    std::string err;
    ASSERT_TRUE(d.init(target, cfg, err)) << err;
    GenerateArgs args;
    args.prompt = prompt;
    args.first_logits = target.forward(prompt, 0);
    args.pos = (int)prompt.size();
    args.max_new = 8;
    args.max_ctx = 64;
    args.stop_ids = {target.stop_id};
    SpeculativeDecoder dec(cfg);
    auto res = dec.generate(target, d, args);
    EXPECT_TRUE(res.error.empty()) << res.error;
    MockTarget base;
    base.cycle = target.cycle;
    EXPECT_EQ(res.tokens, greedy_baseline(base, prompt, 8, 64));
    EXPECT_GE(res.stats.turns, 1);
}

// ---------------------------------------------------------------------------
// MTP
// ---------------------------------------------------------------------------

class MockMtpHead final : public MtpHead {
public:
    int V = 8;
    int delta = 1;
    int calls = 0;
    std::vector<int> seen_tokens;
    std::vector<float> seen_hidden;
    int reset_calls = 0;

    int vocab_size() const override { return V; }
    bool step(int pos, const float* hidden, int token_id,
              std::vector<float>& logits,
              std::vector<float>& next_hidden) override {
        (void)pos;
        ++calls;
        seen_tokens.push_back(token_id);
        if (hidden) seen_hidden.push_back(hidden[0]);
        logits.assign((size_t)V, 0.f);
        const int out = (token_id + delta) % V;
        logits[(size_t)out] = 5.f;
        next_hidden = {hidden ? hidden[0] + 1.f : 0.f};
        return true;
    }
    void reset() override { ++reset_calls; }
};

TEST(SpecMtp, MissingHooksFailsExplicitly) {
    MockTarget t;
    t.hooks_ptr = nullptr;
    MtpDrafter d;
    Config cfg;
    std::string err;
    EXPECT_FALSE(d.init(t, cfg, err));
    EXPECT_NE(err.find("MTP"), std::string::npos);
}

TEST(SpecMtp, ChainedHeadsDraftSequentially) {
    MockMtpHead h0, h1;
    h0.delta = 1;
    h1.delta = 2;
    MockHooks hooks;
    hooks.n_heads = 2;
    hooks.heads = {&h0, &h1};

    MockTarget t;
    t.hooks_ptr = &hooks;
    t.history = {1};
    t.last_rows = 1;

    MtpDrafter d;
    Config cfg;
    cfg.draft_len = 4;
    std::string err;
    ASSERT_TRUE(d.init(t, cfg, err)) << err;
    EXPECT_EQ(d.n_heads(), 2);

    d.begin({1}, t);
    EXPECT_EQ(h0.reset_calls, 1);
    EXPECT_EQ(h1.reset_calls, 1);

    std::vector<int> ctx_tokens{5, 1};
    Context ctx;
    ctx.tokens = &ctx_tokens;
    ctx.last_token = 1;
    ctx.pos = 2;
    std::vector<int> out;
    const int k = d.draft(ctx, 4, t, out);
    // seed token=1 -> h0: (1+1)=2；token=2 -> h1: (2+2)=4
    EXPECT_EQ(k, 2);
    EXPECT_EQ(out, (std::vector<int>{2, 4}));
    EXPECT_EQ(h0.seen_tokens, (std::vector<int>{1}));
    EXPECT_EQ(h1.seen_tokens, (std::vector<int>{2}));
    ASSERT_EQ(h0.seen_hidden.size(), 1u);
    EXPECT_FLOAT_EQ(h0.seen_hidden[0], 1.f);   // 目标 last_hidden
    ASSERT_EQ(h1.seen_hidden.size(), 1u);
    EXPECT_FLOAT_EQ(h1.seen_hidden[0], 2.f);   // h0 next_hidden
}

TEST(SpecMtp, SingleHeadReusedForAllSteps) {
    MockMtpHead h;
    h.delta = 1;
    MockHooks hooks;
    hooks.n_heads = 1;
    hooks.heads = {&h};
    MockTarget t;
    t.hooks_ptr = &hooks;
    t.history = {1};

    MtpDrafter d;
    Config cfg;
    cfg.draft_len = 3;
    std::string err;
    ASSERT_TRUE(d.init(t, cfg, err)) << err;
    std::vector<int> ctx_tokens{1};
    Context ctx;
    ctx.tokens = &ctx_tokens;
    ctx.last_token = 1;
    ctx.pos = 5;
    std::vector<int> out;
    EXPECT_EQ(d.draft(ctx, 3, t, out), 3);
    EXPECT_EQ(out, (std::vector<int>{2, 3, 4}));
    EXPECT_EQ(h.calls, 3);
    EXPECT_EQ(h.seen_hidden, (std::vector<float>{1.f, 2.f, 3.f}));
}

TEST(SpecMtp, DecoderLosslessWithMtpDrafter) {
    // MTP 头单调 +1，与 MockTarget 的 next_of 周期一致时接受全部候选。
    class CycleHead final : public MtpHead {
    public:
        int V = 8;
        int vocab_size() const override { return V; }
        bool step(int, const float* hidden, int token_id,
                  std::vector<float>& logits,
                  std::vector<float>& next_hidden) override {
            logits.assign((size_t)V, 0.f);
            // 与 MockTarget cycle{1,2,3,4} 相同：1->2->3->4->1
            int out = token_id;
            if (token_id >= 1 && token_id <= 4) out = token_id % 4 + 1;
            logits[(size_t)out] = 5.f;
            next_hidden = {hidden ? hidden[0] + 1.f : 0.f};
            return true;
        }
    };
    CycleHead h0, h1;
    MockHooks hooks;
    hooks.n_heads = 2;
    hooks.heads = {&h0, &h1};
    MockTarget target;
    target.hooks_ptr = &hooks;
    const std::vector<int> prompt{1, 2, 3, 6, 1, 2, 3, 6, 1, 2, 3, 6};
    Config cfg;
    cfg.method = Method::Mtp;
    cfg.draft_len = 2;
    MtpDrafter drafter;
    auto rr = run_spec(target, drafter, cfg, prompt, 10);
    EXPECT_TRUE(rr.res.error.empty()) << rr.res.error;
    EXPECT_EQ(rr.res.tokens, rr.baseline);
    EXPECT_GT(rr.res.stats.turns, 0);
    EXPECT_GT(rr.res.stats.accepted, 0);
}

// ---------------------------------------------------------------------------
// DFlash
// ---------------------------------------------------------------------------

class MockDFlashBackend final : public DFlashBackend {
public:
    int block = 4;
    int V = 8;
    int mask = 7;
    int hidden = 2;
    std::vector<int> layers{1, 3};
    std::vector<int> cycle{1, 2, 3, 4};

    struct Inject {
        int pos;
        int n;
        float first;
    };
    std::vector<Inject> injects;
    int resets = 0;
    int block_calls = 0;
    std::vector<int> last_block;
    int last_pos = -1;
    bool low_conf = false;
    bool inject_fail = false;

    int next_of(int tok) const {
        for (size_t i = 0; i < cycle.size(); ++i)
            if (cycle[i] == tok) return cycle[(i + 1) % cycle.size()];
        return cycle.empty() ? 0 : cycle[0];
    }
    int block_size() const override { return block; }
    int vocab_size() const override { return V; }
    int mask_token_id() const override { return mask; }
    int target_hidden_size() const override { return hidden; }
    const std::vector<int>& target_layers() const override { return layers; }
    void reset() override { ++resets; }

    bool inject(const float* features, int n_tokens, int pos) override {
        if (inject_fail) return false;
        injects.push_back({pos, n_tokens, features ? features[0] : -1.f});
        return true;
    }

    bool forward_block(const std::vector<int>& block_tokens, int pos,
                       std::vector<float>& logits) override {
        ++block_calls;
        last_block = block_tokens;
        last_pos = pos;
        const int n = (int)block_tokens.size();
        if (n <= 0) return false;
        logits.assign((size_t)n * (size_t)V, 0.f);
        int cur = block_tokens[0];
        // 第 0 行锚点行（L2 不读取）；第 r 行预测锚点之后第 r 个 token。
        for (int r = 0; r < n; ++r) {
            if (r > 0) cur = next_of(cur);
            float* row = logits.data() + (size_t)r * (size_t)V;
            if (low_conf) {
                for (int v = 0; v < V; ++v) row[v] = 1.f;   // 均匀分布
            } else {
                row[r == 0 ? next_of(cur) : cur] = 4.f;
            }
        }
        return true;
    }
};

TEST(SpecDFlash, InitRequiresBackend) {
    MockTarget t;
    t.hooks_ptr = nullptr;
    DFlashDrafter d;
    Config cfg;
    std::string err;
    EXPECT_FALSE(d.init(t, cfg, err));
    EXPECT_NE(err.find("DFlash"), std::string::npos);

    MockHooks hooks;
    MockDFlashBackend backend;
    hooks.df = &backend;
    t.hooks_ptr = &hooks;
    EXPECT_TRUE(d.init(t, cfg, err)) << err;
}

TEST(SpecDFlash, ObserveInjectsTargetFeaturesByPosition) {
    MockHooks hooks;
    MockDFlashBackend backend;
    hooks.df = &backend;
    MockTarget t;
    t.hooks_ptr = &hooks;
    t.forward({1, 2, 3}, 0);   // prefill 3 tokens：last_rows=3

    DFlashDrafter d;
    Config cfg;
    std::string err;
    ASSERT_TRUE(d.init(t, cfg, err)) << err;
    d.begin({1, 2, 3}, t);
    EXPECT_EQ(backend.resets, 1);

    d.observe({1, 2, 3}, 0, t);
    ASSERT_EQ(backend.injects.size(), 1u);
    EXPECT_EQ(backend.injects[0].pos, 0);
    EXPECT_EQ(backend.injects[0].n, 3);
    EXPECT_FLOAT_EQ(backend.injects[0].first, 0.f);   // 第 0 行第 0 层第 0 维
    EXPECT_EQ(d.next_pos(), 3);

    // 单 token 提交
    t.forward({4}, 3);
    d.observe({4}, 3, t);
    ASSERT_EQ(backend.injects.size(), 2u);
    EXPECT_EQ(backend.injects[1].pos, 3);
    EXPECT_EQ(backend.injects[1].n, 1);
    EXPECT_EQ(d.next_pos(), 4);

    // 重复 observe（旧位置）不重复注入
    d.observe({3}, 2, t);
    EXPECT_EQ(backend.injects.size(), 2u);

    // 特征缺失时不注入、不崩溃
    t.enable_features = false;
    d.observe({5}, 4, t);
    EXPECT_EQ(backend.injects.size(), 2u);
}

TEST(SpecDFlash, DraftBuildsMaskBlockAndReadsRows1ToN) {
    MockHooks hooks;
    MockDFlashBackend backend;
    hooks.df = &backend;
    MockTarget t;
    t.hooks_ptr = &hooks;
    DFlashDrafter d;
    Config cfg;
    cfg.draft_len = 5;
    std::string err;
    ASSERT_TRUE(d.init(t, cfg, err)) << err;
    d.begin({}, t);

    std::vector<int> ctx_tokens{1, 2, 3, 4};
    Context ctx;
    ctx.tokens = &ctx_tokens;
    ctx.last_token = 1;
    ctx.pos = 10;
    std::vector<int> out;
    // block_size=4 -> 最多 3 个候选；请求 5 被夹到 3
    EXPECT_EQ(d.draft(ctx, 5, t, out), 3);
    EXPECT_EQ(out, (std::vector<int>{2, 3, 4}));
    EXPECT_EQ(backend.block_calls, 1);
    EXPECT_EQ(backend.last_block, (std::vector<int>{1, 7, 7, 7}));
    EXPECT_EQ(backend.last_pos, 9);

    // 请求 2 个候选：块长度 3（[last, MASK, MASK]），只读行 1..2
    out.clear();
    EXPECT_EQ(d.draft(ctx, 2, t, out), 2);
    EXPECT_EQ(out, (std::vector<int>{2, 3}));
    EXPECT_EQ(backend.last_block, (std::vector<int>{1, 7, 7}));

    // 置信度阈值：均匀分布 max prob = 1/8 < 0.5 -> 0 个候选
    backend.low_conf = true;
    cfg.dflash_min_prob = 0.5f;
    ASSERT_TRUE(d.init(t, cfg, err)) << err;
    d.begin({}, t);
    out.clear();
    EXPECT_EQ(d.draft(ctx, 3, t, out), 0);
    EXPECT_TRUE(out.empty());
}

TEST(SpecDFlash, DecoderLosslessWithBlockDrafter) {
    MockHooks hooks;
    MockDFlashBackend backend;
    hooks.df = &backend;
    MockTarget target;
    target.hooks_ptr = &hooks;
    const std::vector<int> prompt{1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4};
    Config cfg;
    cfg.method = Method::DFlash;
    cfg.draft_len = 3;
    DFlashDrafter drafter;
    auto rr = run_spec(target, drafter, cfg, prompt, 10);
    EXPECT_TRUE(rr.res.error.empty()) << rr.res.error;
    EXPECT_EQ(rr.res.tokens, rr.baseline);
    EXPECT_GT(rr.res.stats.turns, 0);
    EXPECT_GT(rr.res.stats.accepted, 0);
    // 注入游标随提交 token 前进：每条提交路径都注入过
    EXPECT_GT(backend.block_calls, 0);
    EXPECT_EQ(drafter.next_pos(), rr.res.pos);
}

// ---------------------------------------------------------------------------
// DFlash2
// ---------------------------------------------------------------------------

class MockDFlash2Backend final : public DFlash2Backend {
public:
    int block = 4;
    int V = 8;
    int mask = 7;
    int hidden = 2;
    int topk = 2;
    std::vector<int> layers{2};
    std::vector<int> cycle{1, 2, 3, 4};

    SelectorLattice lattice;
    bool use_lattice = true;
    std::vector<int> last_block;
    int last_pos = -1;
    bool injected = false;

    int next_of(int tok) const {
        for (size_t i = 0; i < cycle.size(); ++i)
            if (cycle[i] == tok) return cycle[(i + 1) % cycle.size()];
        return cycle.empty() ? 0 : cycle[0];
    }
    int block_size() const override { return block; }
    int vocab_size() const override { return V; }
    int mask_token_id() const override { return mask; }
    int target_hidden_size() const override { return hidden; }
    const std::vector<int>& target_layers() const override { return layers; }
    int selector_top_k() const override { return topk; }
    void reset() override { injected = false; }

    bool inject(const float*, int, int) override {
        injected = true;
        return true;
    }

    bool forward_block(const std::vector<int>& block_tokens, int pos,
                       std::vector<float>& logits) override {
        last_pos = pos;
        last_block = block_tokens;
        const int n = (int)block_tokens.size();
        logits.assign((size_t)n * (size_t)V, 0.f);
        int cur = block_tokens.empty() ? 0 : block_tokens[0];
        for (int r = 0; r < n; ++r) {
            if (r > 0) cur = next_of(cur);
            const int pred = (r == 0) ? next_of(cur) : cur;
            logits[(size_t)r * (size_t)V + (size_t)pred] = 4.f;
        }
        return true;
    }

    bool run_block(const std::vector<int>& block_tokens, int pos,
                   SelectorLattice& out) override {
        last_pos = pos;
        last_block = block_tokens;
        if (!use_lattice) return false;
        out = lattice;
        return true;
    }
};

SelectorLattice make_test_lattice() {
    SelectorLattice l;
    l.top_k = 2;
    l.n_positions = 3;
    l.token_ids = {10, 11, 20, 21, 30, 31};
    l.token_scores.assign(6, 0.f);
    l.transitions.assign(3 * 2 * 2, 0.f);
    // p=0, prev=0 -> 选候选 1（token 11）
    l.transitions[0 * 4 + 0 * 2 + 0] = 0.1f;
    l.transitions[0 * 4 + 0 * 2 + 1] = 3.0f;
    // p=1, prev=1 -> 选候选 1（token 21）
    l.transitions[1 * 4 + 1 * 2 + 0] = 0.2f;
    l.transitions[1 * 4 + 1 * 2 + 1] = 2.0f;
    // p=2, prev=1 -> 选候选 0（token 30）
    l.transitions[2 * 4 + 1 * 2 + 0] = 5.0f;
    l.transitions[2 * 4 + 1 * 2 + 1] = 1.0f;
    return l;
}

TEST(SpecDFlash2, WalkLatticeFollowsTransitions) {
    const SelectorLattice l = make_test_lattice();
    std::vector<int> out;
    EXPECT_EQ(DFlash2Drafter::walk_lattice(l, 3, 0.0f, out), 3);
    EXPECT_EQ(out, (std::vector<int>{11, 21, 30}));

    out.clear();
    EXPECT_EQ(DFlash2Drafter::walk_lattice(l, 2, 0.0f, out), 2);
    EXPECT_EQ(out, (std::vector<int>{11, 21}));

    // 置信度阈值：首位置 softmax 最大概率 ~0.947 < 0.99 -> 立即截断
    out.clear();
    EXPECT_EQ(DFlash2Drafter::walk_lattice(l, 3, 0.99f, out), 0);
    EXPECT_TRUE(out.empty());

    // 非法 lattice -> 0
    SelectorLattice bad;
    bad.top_k = 2;
    bad.n_positions = 3;
    out.clear();
    EXPECT_EQ(DFlash2Drafter::walk_lattice(bad, 3, 0.0f, out), 0);
}

TEST(SpecDFlash2, InitRequiresBackend) {
    MockTarget t;
    DFlash2Drafter d;
    Config cfg;
    std::string err;
    EXPECT_FALSE(d.init(t, cfg, err));
    EXPECT_NE(err.find("DFlash2"), std::string::npos);

    MockHooks hooks;
    MockDFlash2Backend backend;
    hooks.df2 = &backend;
    t.hooks_ptr = &hooks;
    EXPECT_TRUE(d.init(t, cfg, err)) << err;
}

TEST(SpecDFlash2, DraftUsesSelectorLatticeAndFallsBackToBlockLogits) {
    MockHooks hooks;
    MockDFlash2Backend backend;
    backend.lattice = make_test_lattice();
    hooks.df2 = &backend;
    MockTarget t;
    t.hooks_ptr = &hooks;

    DFlash2Drafter d;
    Config cfg;
    cfg.draft_len = 3;
    std::string err;
    ASSERT_TRUE(d.init(t, cfg, err)) << err;
    d.begin({}, t);

    std::vector<int> ctx_tokens{1, 2, 3};
    Context ctx;
    ctx.tokens = &ctx_tokens;
    ctx.last_token = 1;
    ctx.pos = 8;
    std::vector<int> out;
    EXPECT_EQ(d.draft(ctx, 3, t, out), 3);
    EXPECT_EQ(out, (std::vector<int>{11, 21, 30}));
    EXPECT_EQ(backend.last_block, (std::vector<int>{1, 7, 7, 7}));
    EXPECT_EQ(backend.last_pos, 7);

    // lattice 不可用 -> 回退 forward_block 贪心（1->2,2->3,3->4）
    backend.use_lattice = false;
    out.clear();
    EXPECT_EQ(d.draft(ctx, 3, t, out), 3);
    EXPECT_EQ(out, (std::vector<int>{2, 3, 4}));

    // 置信度阈值在 lattice 上生效：截断为 0
    backend.use_lattice = true;
    cfg.dflash_min_prob = 0.99f;
    ASSERT_TRUE(d.init(t, cfg, err)) << err;
    d.begin({}, t);
    out.clear();
    EXPECT_EQ(d.draft(ctx, 3, t, out), 0);
}

TEST(SpecDFlash2, DecoderLosslessWithLatticeMatchesTarget) {
    // lattice 的候选与目标 MockTarget 的周期一致，才能被 verify 接受。
    MockHooks hooks;
    MockDFlash2Backend backend;
    backend.lattice.top_k = 2;
    backend.lattice.n_positions = 3;
    // 对于 target cycle{1,2,3,4}，draft 会接在 last token 后：
    // canonical candidates 由后端动态生成更直观，这里测试 fallback 贪心
    // 路径（backend.use_lattice=false）已经由上一用例覆盖，这里验证
    // 带 hooks 的完整 decoder 仍无损（lattice 不被接受时 bonus 纠正）。
    backend.lattice = make_test_lattice();
    hooks.df2 = &backend;
    MockTarget target;
    target.hooks_ptr = &hooks;
    const std::vector<int> prompt{1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4};
    Config cfg;
    cfg.method = Method::DFlash2;
    cfg.draft_len = 3;
    DFlash2Drafter drafter;
    auto rr = run_spec(target, drafter, cfg, prompt, 10);
    EXPECT_TRUE(rr.res.error.empty()) << rr.res.error;
    EXPECT_EQ(rr.res.tokens, rr.baseline);
    EXPECT_GT(rr.res.stats.turns, 0);
}

// ---------------------------------------------------------------------------
// 工厂与配置
// ---------------------------------------------------------------------------

TEST(SpecFactory, CreatesAllMethodsAndParsesNames) {
    for (Method m : {Method::Ngram, Method::Mtp, Method::DFlash,
                     Method::DFlash2}) {
        auto d = create_drafter(m);
        ASSERT_NE(d, nullptr);
        EXPECT_STREQ(d->name(), method_name(m));
    }
    Method m;
    EXPECT_TRUE(parse_method("ngram", m));
    EXPECT_EQ(m, Method::Ngram);
    EXPECT_TRUE(parse_method("mtp", m));
    EXPECT_EQ(m, Method::Mtp);
    EXPECT_TRUE(parse_method("dflash", m));
    EXPECT_EQ(m, Method::DFlash);
    EXPECT_TRUE(parse_method("dflash2", m));
    EXPECT_EQ(m, Method::DFlash2);
    EXPECT_FALSE(parse_method("auto", m));
    EXPECT_FALSE(parse_method("bogus", m));
}

} // namespace
