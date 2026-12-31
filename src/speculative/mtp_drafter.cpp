#include "speculative/mtp_drafter.h"

#include <algorithm>

#include "common/log.h"

namespace lhm::spec {

namespace {
int argmax_of(const std::vector<float>& v, int n) {
    if (n <= 0) return -1;
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (v[(size_t)i] > v[(size_t)best]) best = i;
    return best;
}
} // namespace

bool MtpDrafter::init(Target& target, const Config& cfg, std::string& err) {
    cfg_ = cfg;
    heads_.clear();
    n_heads_ = 0;
    inited_ = false;

    ModelHooks* hooks = target.hooks();
    if (!hooks) {
        err = "mtp: model provides no speculative hooks (MTP unavailable)";
        return false;
    }
    const int n = hooks->mtp_n_heads();
    if (n <= 0) {
        err = "mtp: model provides no MTP heads";
        return false;
    }
    heads_.resize((size_t)n, nullptr);
    for (int i = 0; i < n; ++i) {
        MtpHead* h = hooks->mtp_head(i);
        if (!h) {
            err = "mtp: mtp_head(" + std::to_string(i) + ") is null";
            heads_.clear();
            return false;
        }
        if (h->vocab_size() <= 0) {
            err = "mtp: mtp_head(" + std::to_string(i) +
                  ") has invalid vocab_size";
            heads_.clear();
            return false;
        }
        heads_[(size_t)i] = h;
    }
    n_heads_ = n;
    inited_ = true;
    return true;
}

void MtpDrafter::begin(const std::vector<int>& prompt, Target& target) {
    (void)prompt;
    (void)target;
    for (MtpHead* h : heads_)
        if (h) h->reset();
}

void MtpDrafter::reset(Target& target) {
    (void)target;
    for (MtpHead* h : heads_)
        if (h) h->reset();
}

int MtpDrafter::draft(const Context& ctx, int max_draft, Target& target,
                      std::vector<int>& out) {
    out.clear();
    if (!inited_ || max_draft <= 0 || ctx.last_token < 0) return 0;

    std::vector<float> hidden;
    if (!target.last_hidden(hidden) || hidden.empty()) return 0;

    int steps = max_draft;
    if (cfg_.mtp_max_steps > 0) steps = std::min(steps, cfg_.mtp_max_steps);
    // 多级训练头：每个头只对应一级（最多 n_heads 步）；单头：逐级复用。
    if (n_heads_ > 1) steps = std::min(steps, n_heads_);

    const int seed_token = ctx.last_token;
    int token = seed_token;
    for (int s = 0; s < steps; ++s) {
        MtpHead* head = heads_[(size_t)std::min(s, n_heads_ - 1)];
        if (!head) break;

        std::vector<float> logits;
        std::vector<float> next_hidden;
        if (!head->step(ctx.pos + s, hidden.data(), token, logits,
                        next_hidden)) {
            break;
        }
        const int V = head->vocab_size();
        if ((int)logits.size() != V) break;
        const int best = argmax_of(logits, V);
        if (best < 0 || best >= V) break;
        out.push_back(best);
        token = best;
        if (next_hidden.empty()) {
            // 没有下一级 hidden：不能再链（单步候选仍有效）
            break;
        }
        hidden.swap(next_hidden);
    }
    if (out.empty())
        LHM_TRACE("mtp: draft produced no candidate at pos {}", ctx.pos);
    return (int)out.size();
}

} // namespace lhm::spec
