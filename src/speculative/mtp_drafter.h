// MTP（Multi-Token Prediction）草稿器：L2 侧链式起草算法。
//
// 模型侧（L3）通过 ModelHooks 提供：
//   - mtp_n_heads() / mtp_head(i)：MTP 计算头（链式多级或单头复用）
//   - last_hidden(out)：目标模型最近一次 forward 的 hidden
//
// L2 算法（每轮最多 max_draft 步）：
//   h = 目标 last_hidden；token = 最后一个已提交 token
//   对 step = 0..max_draft-1：
//       head = 头[step >= 深度 ? 深度-1 : step]（单头则复用）
//       logits, h' = head.step(pos+step, h, token)
//       token = argmax(logits)；把 token 记为候选；h = h'
//
// 模型不提供 MTP 头时 init 显式失败（不回退、不静默降级）。
#pragma once

#include <string>
#include <vector>

#include "speculative/drafter.h"

namespace lhm::spec {

class MtpDrafter final : public Drafter {
public:
    const char* name() const override { return "mtp"; }

    bool init(Target& target, const Config& cfg, std::string& err) override;

    void begin(const std::vector<int>& prompt, Target& target) override;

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

    void reset(Target& target) override;

    int n_heads() const { return n_heads_; }

private:
    Config               cfg_;
    int                  n_heads_ = 0;
    std::vector<MtpHead*> heads_;
    bool                 inited_ = false;
};

} // namespace lhm::spec
