#include "speculative/decoder.h"

#include <algorithm>

#include "common/log.h"

namespace lhm::spec {

namespace {

int argmax_ptr(const float* p, int n) {
    if (!p || n <= 0) return -1;
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (p[i] > p[best]) best = i;
    return best;
}

} // namespace

int SpeculativeDecoder::verify(const std::vector<int>& cands,
                               const std::vector<float>& cur_logits,
                               const std::vector<float>& la, int V,
                               int* bonus_out) {
    const int k = (int)cands.size();
    if (k <= 0 || V <= 0) {
        if (bonus_out) *bonus_out = -1;
        return 0;
    }
    if ((int)cur_logits.size() != V || (int)la.size() != k * V) {
        if (bonus_out) *bonus_out = -1;
        return 0;
    }

    int acc = 0;
    while (acc < k) {
        // cands[acc] 的验证分布：acc==0 用 cur_logits（已见 last_token），
        // 其余用 la[acc-1]（已见 last_token + cands[0..acc-1]）。
        const float* d = (acc == 0) ? cur_logits.data()
                                    : la.data() + (size_t)(acc - 1) * V;
        if (argmax_ptr(d, V) != cands[(size_t)acc]) break;
        ++acc;
    }

    if (bonus_out) {
        // bonus：acc==k 顺延 la[k-1]；否则为拒绝处的纠正分布。
        const float* d_bonus =
            (acc == k) ? la.data() + (size_t)(k - 1) * V
                       : ((acc == 0) ? cur_logits.data()
                                     : la.data() + (size_t)(acc - 1) * V);
        *bonus_out = argmax_ptr(d_bonus, V);
    }
    return acc;
}

GenerateResult SpeculativeDecoder::generate(Target& target, Drafter& drafter,
                                            const GenerateArgs& args) {
    GenerateResult res;
    res.pos = args.pos;
    stats_ = Stats{};
    res.tokens.reserve((size_t)std::max(0, args.max_new));

    const int V = target.vocab_size();
    if (V <= 0 || (int)args.first_logits.size() != V) {
        res.error = "speculative: invalid first logits (vocab " +
                    std::to_string(V) + ", got " +
                    std::to_string(args.first_logits.size()) + ")";
        res.stats = stats_;
        return res;
    }

    std::vector<float> logits = args.first_logits;
    std::vector<int>   ctx_ids = args.prompt;
    int                pos = args.pos;

    auto is_stop = [&](int t) {
        for (int s : args.stop_ids)
            if (t == s) return true;
        return false;
    };
    auto emit = [&](int t) {
        res.tokens.push_back(t);
        ctx_ids.push_back(t);
        if (args.on_token) args.on_token(t);
    };
    auto finish = [&]() {
        res.pos = pos;
        res.stats = stats_;
        res.length_limited = (int)res.tokens.size() >= args.max_new ||
                             pos >= args.max_ctx;
    };

    // 请求级草稿器初始化 + 目标特征同步（prompt 已由 Engine prefill）。
    drafter.begin(args.prompt, target);
    drafter.observe(args.prompt, args.pos - (int)args.prompt.size(), target);

    while ((int)res.tokens.size() < args.max_new && pos < args.max_ctx) {
        const int next = argmax_ptr(logits.data(), V);
        if (next < 0) {
            res.error = "speculative: invalid logits at pos " +
                        std::to_string(pos);
            break;
        }
        LHM_TRACE("decode: i={} pos={} next={} (out={})",
                  (int)res.tokens.size(), pos, next, res.tokens.size() + 1);
        if (is_stop(next)) break;
        emit(next);

        // next 无条件入模型：位置/KV/state 语义与非投机完全一致。
        const int next_pos = pos;
        logits = target.forward({next}, next_pos);
        ++pos;
        if ((int)logits.size() != V) {
            res.error = "model forward failed at pos " + std::to_string(pos);
            break;
        }
        drafter.observe({next}, next_pos, target);

        // ---- 起草（draft）----
        int k = 0;
        std::vector<int> cands;
        if (cooldown_ > 0) {
            --cooldown_;
        } else if (cfg_.draft_len > 0) {
            int room = std::min(cfg_.draft_len, args.max_ctx - pos);
            room = std::min(room, args.max_new - (int)res.tokens.size());
            if (room > 0) {
                Context c;
                c.tokens = &ctx_ids;
                c.last_token = next;
                c.pos = pos;
                k = drafter.draft(c, room, target, cands);
                if (k < 0) k = 0;
                if (k > room) {
                    cands.resize((size_t)room);
                    k = room;
                }
                stats_.drafted += k;
            }
        }
        LHM_TRACE("spec: draft k={} (cooldown={})", k, cooldown_);
        if (k == 0) continue;

        // ---- 验证（verify）：候选一次 forward_all 批量过 ----
        std::vector<float> la = target.forward_all(cands, pos, k);
        if ((int)la.size() != k * V) {
            // forward_all 可能已推进递推状态/KV：失败必须回退到基线。
            target.restore_state(0);
            continue;
        }
        ++stats_.turns;

        int bonus = -1;
        const int acc = verify(cands, logits, la, V, &bonus);
        stats_.accepted += acc;
        LHM_TRACE("spec: verify k={} accepted={}", k, acc);
        if (acc == 0) {
            const int limit = std::max(1, cfg_.fail_streak_limit);
            if (++fail_streak_ >= limit) {
                fail_streak_ = 0;
                cooldown_ = cfg_.cooldown_turns;
                LHM_DEBUG("spec: 连续零接受进入冷却（{} 轮）", cooldown_);
            }
        } else {
            fail_streak_ = 0;
        }

        // 接受的候选 token（cands[0..acc-1]）：只有真正写入 out 的才消费
        // KV/递推状态（停止符或达到 max_new 时立刻收敛）。
        int  emitted = 0;
        bool terminal = false;
        std::vector<int> accepted_tokens;
        for (int t = 0; t < acc; ++t) {
            const int ct = cands[(size_t)t];
            if (is_stop(ct) || (int)res.tokens.size() >= args.max_new) {
                terminal = true;
                break;
            }
            emit(ct);
            accepted_tokens.push_back(ct);
            ++emitted;
        }
        target.restore_state(emitted);
        const int accepted_pos = pos;
        pos += emitted;
        if (emitted > 0)
            drafter.observe(accepted_tokens, accepted_pos, target);
        drafter.accept(emitted, target);
        if (terminal) break;

        // bonus：acc==k 顺延 la[k-1] 的 argmax；否则为拒绝处的纠正。
        if (bonus < 0) break;
        if (is_stop(bonus)) break;
        if ((int)res.tokens.size() >= args.max_new || pos >= args.max_ctx)
            break;
        emit(bonus);
        const int bonus_pos = pos;
        logits = target.forward({bonus}, bonus_pos);
        ++pos;
        if ((int)logits.size() != V) {
            res.error = "model forward failed at pos " + std::to_string(pos);
            break;
        }
        drafter.observe({bonus}, bonus_pos, target);
    }

    finish();
    const double acc_rate =
        100.0 * (double)stats_.accepted /
        (double)std::max<int64_t>(1, stats_.drafted);
    if (log::should_trace() && stats_.turns > 0) {
        LHM_TRACE("spec: finished turns={} accepted={} drafted={} ({:.0f}%)",
                  stats_.turns, stats_.accepted, stats_.drafted, acc_rate);
    }
    if (stats_.turns > 0) {
        LHM_INFO("speculative: {} turns, {} / {} drafted accepted ({:.0f}%)",
                 stats_.turns, stats_.accepted, stats_.drafted, acc_rate);
    }
    return res;
}

} // namespace lhm::spec
