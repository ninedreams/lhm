// DFlash2 草稿器：DFlash block-diffusion + selector lattice 游走。
//
// 与 DFlash 相同的上下文注入与噪声块构造，区别在候选选择：
// 后端输出 selector lattice（每个草稿位置 top-k 候选 + 相邻位置的
// 转移打分）。L2 按 llama.cpp DFlash2 的贪心走格：
//   predecessor = 0（锚点）
//   对每个草稿位置 p：
//       在 transitions[p][predecessor][*] 上取 argmax 得候选下标 cur；
//       可选用 softmax 置信度（最大概率 < min_prob 则截断）；
//       输出 token_ids[p][cur]；predecessor = cur。
//
// 后端不提供合法 lattice 时回退到 DFlash 贪心（forward_block logits
// 第 1..n-1 行 argmax）。
#pragma once

#include <string>
#include <vector>

#include "speculative/dflash_drafter.h"

namespace lhm::spec {

class DFlash2Drafter final : public Drafter {
public:
    const char* name() const override { return "dflash2"; }

    bool init(Target& target, const Config& cfg, std::string& err) override;

    void begin(const std::vector<int>& prompt, Target& target) override;

    void observe(const std::vector<int>& tokens, int pos,
                 Target& target) override;

    int draft(const Context& ctx, int max_draft, Target& target,
              std::vector<int>& out) override;

    void accept(int accepted, Target& target) override {
        (void)accepted;
        (void)target;
    }

    void reset(Target& target) override;

    // 纯函数：按 lattice 贪心走格产出候选（供单测/复用）。
    static int walk_lattice(const SelectorLattice& lattice, int max_draft,
                            float min_prob, std::vector<int>& out);

private:
    bool inject_committed(const std::vector<int>& tokens, int pos,
                          Target& target);

    Config               cfg_;
    DFlash2Backend*      backend_ = nullptr;
    std::vector<int>     layers_;
    int                  next_pos_ = -1;
    bool                 inject_warned_ = false;
    bool                 inited_ = false;
};

} // namespace lhm::spec
