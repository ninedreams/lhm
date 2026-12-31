// DFlash 草稿器：L2 侧 block-diffusion 投机算法。
//
// 模型侧（L3）通过 ModelHooks 提供：
//   - dflash_backend()：DFlash 草稿模型后端（权重 + 注入/块前向计算）
//   - last_layer_inputs(layer_ids, ...)：目标模型选定层的输入特征
//
// L2 算法：
//   observe tokens：把目标特征注入草稿 KV（上下文上下文对齐绝对位置）；
//   draft：构造噪声块 [last_token, MASK × (n-1)]（n = min(block_size,
//          max_draft+1)），一次非因果块前向得到每个位置 logits，读取
//          第 1..n-1 行 argmax 作为候选（可配置置信度阈值截断）。
//
// 块覆盖绝对位置 [pos-1, pos-1+n)：第 0 行是已提交的锚点 token，第
// r 行预测位置 pos-1+r 的 token；因此候选从 pos 开始，与 verify 对齐。
#pragma once

#include <string>
#include <vector>

#include "speculative/drafter.h"

namespace lhm::spec {

class DFlashDrafter final : public Drafter {
public:
    const char* name() const override { return "dflash"; }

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

    int next_pos() const { return next_pos_; }
    const std::vector<int>& target_layers() const { return layers_; }

protected:
    // 注入一段已提交 token 的目标特征（observe 共用；返回是否成功）。
    bool inject_committed(const std::vector<int>& tokens, int pos,
                          Target& target);

    Config               cfg_;
    DFlashBackend*       backend_ = nullptr;
    std::vector<int>     layers_;
    int                  next_pos_ = -1;  // 下一个待注入草稿 KV 的绝对位置
    bool                 inject_warned_ = false;
    bool                 inited_ = false;
};

} // namespace lhm::spec
