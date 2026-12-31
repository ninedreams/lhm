#include "speculative/dflash2_drafter.h"

#include <algorithm>
#include <cmath>

#include "common/log.h"

namespace lhm::spec {

bool DFlash2Drafter::init(Target& target, const Config& cfg, std::string& err) {
    cfg_ = cfg;
    backend_ = nullptr;
    layers_.clear();
    inited_ = false;
    next_pos_ = -1;
    inject_warned_ = false;

    ModelHooks* hooks = target.hooks();
    if (!hooks || !(backend_ = hooks->dflash2_backend())) {
        err = "dflash2: model provides no DFlash2 draft backend";
        return false;
    }
    if (backend_->block_size() <= 1) {
        err = "dflash2: invalid block_size " +
              std::to_string(backend_->block_size());
        backend_ = nullptr;
        return false;
    }
    if (backend_->vocab_size() <= 0) {
        err = "dflash2: invalid vocab_size";
        backend_ = nullptr;
        return false;
    }
    if (backend_->mask_token_id() < 0) {
        err = "dflash2: invalid mask_token_id";
        backend_ = nullptr;
        return false;
    }
    if (backend_->selector_top_k() <= 0) {
        err = "dflash2: invalid selector_top_k";
        backend_ = nullptr;
        return false;
    }
    layers_ = backend_->target_layers();
    if (layers_.empty()) {
        err = "dflash2: backend has no target_layers";
        backend_ = nullptr;
        return false;
    }
    if (backend_->target_hidden_size() <= 0) {
        err = "dflash2: invalid target_hidden_size";
        backend_ = nullptr;
        return false;
    }
    inited_ = true;
    return true;
}

void DFlash2Drafter::begin(const std::vector<int>& prompt, Target& target) {
    (void)prompt;
    (void)target;
    if (backend_) backend_->reset();
    next_pos_ = -1;
    inject_warned_ = false;
}

void DFlash2Drafter::reset(Target& target) {
    (void)target;
    if (backend_) backend_->reset();
    next_pos_ = -1;
}

bool DFlash2Drafter::inject_committed(const std::vector<int>& tokens, int pos,
                                      Target& target) {
    if (!backend_ || tokens.empty() || pos < 0) return false;
    std::vector<float> feats;
    int hidden = 0;
    if (!target.last_layer_inputs(layers_, feats, hidden)) return false;
    if (hidden <= 0 || hidden != backend_->target_hidden_size()) {
        if (!inject_warned_) {
            LHM_WARN("dflash2: target feature hidden {} != backend hidden {}",
                     hidden, backend_->target_hidden_size());
            inject_warned_ = true;
        }
        return false;
    }
    const size_t per_tok = layers_.size() * (size_t)hidden;
    const size_t need = tokens.size() * per_tok;
    if (per_tok == 0 || feats.size() < need) {
        if (!inject_warned_) {
            LHM_WARN("dflash2: target features too short ({} < {} floats) at "
                     "pos {}", feats.size(), need, pos);
            inject_warned_ = true;
        }
        return false;
    }
    if (next_pos_ >= 0 && pos < next_pos_) return true;
    if (next_pos_ >= 0 && pos != next_pos_ && !inject_warned_) {
        LHM_WARN("dflash2: context gap (expect pos {}, got {})",
                 next_pos_, pos);
        inject_warned_ = true;
    }
    if (!backend_->inject(feats.data(), (int)tokens.size(), pos)) {
        if (!inject_warned_) {
            LHM_WARN("dflash2: backend inject failed at pos {} ({} tokens)",
                     pos, tokens.size());
            inject_warned_ = true;
        }
        return false;
    }
    next_pos_ = pos + (int)tokens.size();
    return true;
}

void DFlash2Drafter::observe(const std::vector<int>& tokens, int pos,
                             Target& target) {
    if (!inited_ || tokens.empty()) return;
    (void)inject_committed(tokens, pos, target);
}

int DFlash2Drafter::walk_lattice(const SelectorLattice& lattice, int max_draft,
                                 float min_prob, std::vector<int>& out) {
    out.clear();
    if (!lattice.valid() || max_draft <= 0) return 0;
    const int k = lattice.top_k;
    const int n_pos = std::min(lattice.n_positions, max_draft);
    int predecessor = 0;   // 锚点
    for (int p = 0; p < n_pos; ++p) {
        const float* scores =
            lattice.transitions.data() +
            ((size_t)p * (size_t)k + (size_t)predecessor) * (size_t)k;
        int best = 0;
        for (int c = 1; c < k; ++c)
            if (scores[c] > scores[best]) best = c;
        if (min_prob > 0.f) {
            const float m = scores[best];
            double sum = 0.0;
            for (int c = 0; c < k; ++c)
                sum += std::exp((double)scores[c] - (double)m);
            const float prob = sum > 0.0 ? (float)(1.0 / sum) : 0.f;
            if (prob < min_prob) break;
        }
        const int tok = lattice.token_ids[(size_t)p * (size_t)k +
                                          (size_t)best];
        if (tok < 0) break;
        out.push_back(tok);
        predecessor = best;
    }
    return (int)out.size();
}

int DFlash2Drafter::draft(const Context& ctx, int max_draft, Target& target,
                          std::vector<int>& out) {
    out.clear();
    if (!inited_ || !backend_ || max_draft <= 0 || ctx.last_token < 0) return 0;

    const int B = backend_->block_size();
    const int n = std::min(max_draft, B - 1);
    if (n <= 0) return 0;
    const int n_block = n + 1;
    const int block_pos = ctx.pos - 1;
    if (block_pos < 0) return 0;

    std::vector<int> block((size_t)n_block, backend_->mask_token_id());
    block[0] = ctx.last_token;

    // 首选 selector lattice。
    SelectorLattice lattice;
    if (backend_->run_block(block, block_pos, lattice) && lattice.valid()) {
        const int k = walk_lattice(lattice, n, cfg_.dflash_min_prob, out);
        if (k > 0) return k;
        // 置信度截断返回 0 是合法结果（本轮不投机），不回退贪心。
        return 0;
    }

    // 回退：后端未提供合法 lattice 时按 DFlash 贪心读块 logits。
    const int V = backend_->vocab_size();
    std::vector<float> logits;
    if (!backend_->forward_block(block, block_pos, logits)) return 0;
    if (logits.size() < (size_t)n_block * (size_t)V) return 0;
    for (int r = 1; r < n_block; ++r) {
        const float* row = logits.data() + (size_t)r * (size_t)V;
        int best = 0;
        for (int i = 1; i < V; ++i)
            if (row[i] > row[best]) best = i;
        if (best < 0 || best >= V) break;
        if (cfg_.dflash_min_prob > 0.f) {
            double sum = 0.0;
            for (int i = 0; i < V; ++i)
                sum += std::exp((double)row[i] - (double)row[best]);
            const float prob = sum > 0.0 ? (float)(1.0 / sum) : 0.f;
            if (prob < cfg_.dflash_min_prob) break;
        }
        out.push_back(best);
    }
    return (int)out.size();
}

} // namespace lhm::spec
