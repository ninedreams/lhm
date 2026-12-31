// 目标模型抽象（L2 投机模块依赖的唯一模型接口）。
//
// Engine 用 ModelTarget 适配器把 L3 的 Model 接到该接口上；单元测试可以
// 直接实现一个确定性的 mock Target，不需要加载真实模型。
//
// 契约（与既有 Model::forward_all / save_state / restore_state 一致）：
//   - forward(tokens, pos) 处理 tokens 并推进状态，返回最后一个位置的 logits；
//   - forward_all(tokens, pos, n_last) 逐 token 推进，必须先在内部记录
//     基线快照，返回最后 n_last 个输入位置的 (n_last, vocab) 行主序 logits；
//     失败返回空时调用方会 restore_state(0)；
//   - restore_state(accepted) 回退到 forward_all 之前的基线再前进 accepted 步；
//   - save_state/restore_state 对无递推状态的模型可为空操作。
#pragma once

#include <vector>

#include "speculative/model_hooks.h"

namespace lhm::spec {

class Target {
public:
    virtual ~Target() = default;

    virtual int vocab_size() const = 0;
    virtual bool supports_speculative() const = 0;

    virtual std::vector<float> forward(const std::vector<int>& tokens,
                                       int pos) = 0;
    virtual std::vector<float> forward_all(const std::vector<int>& tokens,
                                           int pos, int n_last) = 0;
    virtual void save_state() = 0;
    virtual void restore_state(int accepted) = 0;

    // 模型可选钩子（MTP 头 / DFlash 后端 / 特征提取）；默认 nullptr。
    virtual ModelHooks* hooks() { return nullptr; }

    // 最近一次 forward / forward_all 的特征出口。默认委托 ModelHooks；
    // Target 实现（或测试 mock）可以直接覆盖。
    virtual bool last_hidden(std::vector<float>& out) {
        ModelHooks* h = hooks();
        return h && h->last_hidden(out);
    }
    virtual bool last_layer_inputs(const std::vector<int>& layer_ids,
                                   std::vector<float>& out,
                                   int& hidden_size) {
        ModelHooks* h = hooks();
        return h && h->last_layer_inputs(layer_ids, out, hidden_size);
    }
};

} // namespace lhm::spec
