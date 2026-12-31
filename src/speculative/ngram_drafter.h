// N-gram prompt-lookup 草稿器（从 Engine::lookup_draft 抽离的 L2 实现）。
//
// 算法（与既有实现逐位一致）：仅当上下文长度足够时，从最长到最短尝试
// [ngram_min, ngram_max] 的 gram，在历史中从尾部向前找“以当前尾部 gram
// 结尾”的更早出现（排除尾部自身）；命中后取其历史续写作为候选，最多
// max_draft 个。未命中返回 0（零 forward 代价）。
//
// 不依赖任何模型权重/钩子，是所有架构都可用的基线投机算法。
#pragma once

#include <string>
#include <vector>

#include "speculative/drafter.h"

namespace lhm::spec {

class NgramDrafter final : public Drafter {
public:
    const char* name() const override { return "ngram"; }

    bool init(Target& target, const Config& cfg, std::string& err) override;

    void begin(const std::vector<int>& prompt, Target& target) override {
        (void)prompt;
        (void)target;
    }
    void observe(const std::vector<int>& tokens, int pos,
                 Target& target) override {
        (void)tokens;
        (void)pos;
        (void)target;
    }

    int draft(const Context& ctx, int max_draft, Target& target,
              std::vector<int>& out) override;

    void accept(int accepted, Target& target) override {
        (void)accepted;
        (void)target;
    }

    // 纯函数暴露核心查找逻辑（便于单测与其它调用方复用）。
    static int lookup(const std::vector<int>& ctx, int max_cand,
                      int min_gram, int max_gram, int min_ctx,
                      std::vector<int>& cands);

private:
    Config cfg_;
};

} // namespace lhm::spec
