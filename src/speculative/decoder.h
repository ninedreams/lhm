// L2 投机解码调度器：draft -> verify -> accept/reject -> bonus。
//
// 从 Engine 中原样抽离的 prompt-lookup 循环泛化为与草稿算法无关的
// 通用实现：
//   1. 目标模型 prefill 后的首个分布 first_logits 开始；
//   2. greedy 采样下一个 token 并送目标 forward；
//   3. 让 Drafter 起草 k 个候选（零候选则继续逐 token）；
//   4. 用 Target::forward_all 一次批量验证候选（带回退快照），
//      从前往后比较 argmax，接受连续匹配的候选；
//   5. 输出已接受候选（遇停止符/上限即收敛），必要时输出 bonus/纠正
//      token 并 forward 推进；
//   6. 失败轮次累计，连续零接受进入冷却（暂停投机若干轮）。
//
// 无损性：整个流程与“逐 token greedy”逐位等价；候选只是加速手段。
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "speculative/drafter.h"

namespace lhm::spec {

struct Stats {
    int64_t turns = 0;     // verify 轮数（成功 forward_all 的次数）
    int64_t accepted = 0;  // 被接受的草稿 token 总数
    int64_t drafted = 0;   // 起草的候选总数（含被拒）
};

struct GenerateArgs {
    std::vector<int>   prompt;        // 本轮 prompt（已 prefill）
    std::vector<float> first_logits;  // prefill 最后位置的 logits
    int                pos = 0;       // prefill 后的绝对上下文长度
    int                max_new = 0;   // 最多生成 token 数
    int                max_ctx = 0;   // 上下文上限
    std::vector<int>   stop_ids;      // 停止 token（EOT / im_end）
    std::function<void(int)> on_token; // 每生成一个 token 回调（可空）
};

struct GenerateResult {
    std::vector<int> tokens;      // 生成的 token（不含 prompt）
    int              pos = 0;     // 结束时的绝对位置
    Stats            stats;
    bool             length_limited = false; // 因 max_new / max_ctx 停止
    std::string      error;       // 非空 = 生成中模型 forward 失败
};

class SpeculativeDecoder {
public:
    explicit SpeculativeDecoder(Config cfg = {}) : cfg_(cfg) {}

    void set_config(const Config& cfg) { cfg_ = cfg; }
    const Config& config() const { return cfg_; }

    SpeculativeDecoder(const SpeculativeDecoder&) = delete;
    SpeculativeDecoder& operator=(const SpeculativeDecoder&) = delete;

    // 从 prefill 之后一直运行到停止/上限。返回生成结果与统计。
    // 冷却/零接受计数跨 generate 调用保留（与改造前 Engine 行为一致），
    // 统计每次调用重新计数。
    GenerateResult generate(Target& target, Drafter& drafter,
                            const GenerateArgs& args);

    // 只做候选验证：la 为 forward_all 返回的 (k, V) 行主序 logits，
    // cur_logits 为当前已见前缀（last_token）的分布。返回接受数，
    // bonus 写入 bonus_out（= 接受后下一个位置应生成的 token）。
    static int verify(const std::vector<int>& cands,
                      const std::vector<float>& cur_logits,
                      const std::vector<float>& la, int V, int* bonus_out);

private:
    Config cfg_;
    Stats  stats_;
    int    fail_streak_ = 0;
    int    cooldown_    = 0;
};

} // namespace lhm::spec
