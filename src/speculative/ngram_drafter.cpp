#include "speculative/ngram_drafter.h"

#include <algorithm>

#include "common/log.h"

namespace lhm::spec {

bool NgramDrafter::init(Target& target, const Config& cfg, std::string& err) {
    (void)target;
    cfg_ = cfg;
    if (cfg_.ngram_min <= 0 || cfg_.ngram_max < cfg_.ngram_min) {
        err = "ngram: invalid ngram range [" + std::to_string(cfg_.ngram_min) +
              ", " + std::to_string(cfg_.ngram_max) + "]";
        return false;
    }
    if (cfg_.ngram_min_ctx < 2) cfg_.ngram_min_ctx = 2;
    return true;
}

int NgramDrafter::lookup(const std::vector<int>& ctx, int max_cand,
                         int min_gram, int max_gram, int min_ctx,
                         std::vector<int>& cands) {
    cands.clear();
    const int n = (int)ctx.size();
    if (max_cand <= 0 || n < std::max(min_ctx, min_gram + 1)) return 0;
    const int max_g = std::min(max_gram, n - 1);
    for (int gram = max_g; gram >= min_gram; --gram) {
        // 更早出现（排除尾部自身）：i <= n - gram - 1
        for (int i = n - gram - 1; i >= 0; --i) {
            bool ok = true;
            for (int g = 0; g < gram && ok; ++g)
                ok = (ctx[(size_t)(i + g)] == ctx[(size_t)(n - gram + g)]);
            if (!ok) continue;
            for (int j = 0; j < max_cand && i + gram + j < n; ++j)
                cands.push_back(ctx[(size_t)(i + gram + j)]);
            return (int)cands.size();
        }
    }
    return 0;
}

int NgramDrafter::draft(const Context& ctx, int max_draft, Target& target,
                        std::vector<int>& out) {
    (void)target;
    out.clear();
    if (!ctx.tokens || max_draft <= 0) return 0;
    return lookup(*ctx.tokens, max_draft, cfg_.ngram_min, cfg_.ngram_max,
                  cfg_.ngram_min_ctx, out);
}

} // namespace lhm::spec
