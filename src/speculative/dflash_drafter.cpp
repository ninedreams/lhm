#include "speculative/dflash_drafter.h"

#include <algorithm>
#include <cmath>

#include "common/log.h"

namespace lhm::spec {

namespace {

int argmax_row(const float* row, int V) {
    if (!row || V <= 0) return -1;
    int best = 0;
    for (int i = 1; i < V; ++i)
        if (row[i] > row[best]) best = i;
    return best;
}

// 最大 softmax 概率 = 1 / sum_j exp(logit_j - max_logit)。用于置信度截断。
float max_prob_of_row(const float* row, int V, int best) {
    if (!row || V <= 0 || best < 0 || best >= V) return 0.f;
    const float m = row[best];
    double sum = 0.0;
    for (int i = 0; i < V; ++i) sum += std::exp((double)row[i] - (double)m);
    if (!(sum > 0.0)) return 0.f;
    return (float)(1.0 / sum);
}

} // namespace

bool DFlashDrafter::init(Target& target, const Config& cfg, std::string& err) {
    cfg_ = cfg;
    backend_ = nullptr;
    layers_.clear();
    inited_ = false;
    next_pos_ = -1;
    inject_warned_ = false;

    ModelHooks* hooks = target.hooks();
    if (!hooks || !(backend_ = hooks->dflash_backend())) {
        err = "dflash: model provides no DFlash draft backend";
        return false;
    }
    if (backend_->block_size() <= 1) {
        err = "dflash: invalid block_size " +
              std::to_string(backend_->block_size());
        backend_ = nullptr;
        return false;
    }
    if (backend_->vocab_size() <= 0) {
        err = "dflash: invalid vocab_size";
        backend_ = nullptr;
        return false;
    }
    if (backend_->mask_token_id() < 0) {
        err = "dflash: invalid mask_token_id";
        backend_ = nullptr;
        return false;
    }
    layers_ = backend_->target_layers();
    if (layers_.empty()) {
        err = "dflash: backend has no target_layers";
        backend_ = nullptr;
        return false;
    }
    if (backend_->target_hidden_size() <= 0) {
        err = "dflash: invalid target_hidden_size";
        backend_ = nullptr;
        return false;
    }
    inited_ = true;
    return true;
}

void DFlashDrafter::begin(const std::vector<int>& prompt, Target& target) {
    (void)prompt;
    (void)target;
    if (backend_) backend_->reset();
    next_pos_ = -1;
    inject_warned_ = false;
}

void DFlashDrafter::reset(Target& target) {
    (void)target;
    if (backend_) backend_->reset();
    next_pos_ = -1;
}

bool DFlashDrafter::inject_committed(const std::vector<int>& tokens, int pos,
                                     Target& target) {
    if (!backend_ || tokens.empty()) return false;
    if (pos < 0) return false;

    std::vector<float> feats;
    int hidden = 0;
    if (!target.last_layer_inputs(layers_, feats, hidden)) return false;
    if (hidden <= 0) return false;
    if (hidden != backend_->target_hidden_size()) {
        if (!inject_warned_) {
            LHM_WARN("dflash: target feature hidden {} != backend hidden {}",
                     hidden, backend_->target_hidden_size());
            inject_warned_ = true;
        }
        return false;
    }
    const size_t per_tok = layers_.size() * (size_t)hidden;
    const size_t need = tokens.size() * per_tok;
    if (per_tok == 0 || feats.size() < need) {
        if (!inject_warned_) {
            LHM_WARN("dflash: target features too short ({} < {} floats) at "
                     "pos {}", feats.size(), need, pos);
            inject_warned_ = true;
        }
        return false;
    }
    // 已注入过的重复 observe（例如同一位置重放）直接跳过；跳跃则按实际
    // 位置注入并更新游标（缺失位置由草稿模型自行容忍，不影响正确性）。
    if (next_pos_ >= 0 && pos < next_pos_) return true;
    if (next_pos_ >= 0 && pos != next_pos_ && !inject_warned_) {
        LHM_WARN("dflash: context gap (expect pos {}, got {})", next_pos_, pos);
        inject_warned_ = true;
    }
    if (!backend_->inject(feats.data(), (int)tokens.size(), pos)) {
        if (!inject_warned_) {
            LHM_WARN("dflash: backend inject failed at pos {} ({} tokens)",
                     pos, tokens.size());
            inject_warned_ = true;
        }
        return false;
    }
    next_pos_ = pos + (int)tokens.size();
    return true;
}

void DFlashDrafter::observe(const std::vector<int>& tokens, int pos,
                            Target& target) {
    if (!inited_ || tokens.empty()) return;
    (void)inject_committed(tokens, pos, target);
}

int DFlashDrafter::draft(const Context& ctx, int max_draft, Target& target,
                         std::vector<int>& out) {
    (void)target;
    out.clear();
    if (!inited_ || !backend_ || max_draft <= 0 || ctx.last_token < 0) return 0;

    const int B = backend_->block_size();
    const int n = std::min(max_draft, B - 1);   // 候选数（<= block_size-1）
    if (n <= 0) return 0;
    const int n_block = n + 1;
    const int V = backend_->vocab_size();
    const int mask = backend_->mask_token_id();

    std::vector<int> block((size_t)n_block, mask);
    block[0] = ctx.last_token;
    const int block_pos = ctx.pos - 1;   // 锚点 token 的绝对位置
    if (block_pos < 0) return 0;

    std::vector<float> logits;
    if (!backend_->forward_block(block, block_pos, logits)) return 0;
    if (logits.size() < (size_t)n_block * (size_t)V) {
        LHM_WARN("dflash: block logits size {} < expected {}",
                 logits.size(), (size_t)n_block * (size_t)V);
        return 0;
    }

    for (int r = 1; r < n_block; ++r) {
        const float* row = logits.data() + (size_t)r * (size_t)V;
        const int tok = argmax_row(row, V);
        if (tok < 0 || tok >= V) break;
        if (cfg_.dflash_min_prob > 0.f &&
            max_prob_of_row(row, V, tok) < cfg_.dflash_min_prob) {
            break;
        }
        out.push_back(tok);
    }
    return (int)out.size();
}

} // namespace lhm::spec
