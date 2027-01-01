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

int verify_ptrs(const int* cands, int k, const float* cur_logits,
                const float* la, int V, int* bonus_out) {
    if (k <= 0 || V <= 0 || !cands || !cur_logits || !la) {
        if (bonus_out) *bonus_out = -1;
        return 0;
    }
    int acc = 0;
    while (acc < k) {
        const float* d = (acc == 0) ? cur_logits
                                    : la + (size_t)(acc - 1) * V;
        if (argmax_ptr(d, V) != cands[acc]) break;
        ++acc;
    }
    if (bonus_out) {
        const float* d_bonus =
            (acc == k) ? la + (size_t)(k - 1) * V
                       : ((acc == 0) ? cur_logits
                                     : la + (size_t)(acc - 1) * V);
        *bonus_out = argmax_ptr(d_bonus, V);
    }
    return acc;
}

} // namespace

int SpeculativeDecoder::verify(const std::vector<int>& cands,
                               const std::vector<float>& cur_logits,
                               const std::vector<float>& la, int V,
                               int* bonus_out) {
    const int k = (int)cands.size();
    if (k <= 0 || V <= 0 || (int)cur_logits.size() != V ||
        (int)la.size() != k * V) {
        if (bonus_out) *bonus_out = -1;
        return 0;
    }
    return verify_ptrs(cands.data(), k, cur_logits.data(), la.data(), V,
                       bonus_out);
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

    auto is_stop = [&](int t) {
        for (int s : args.stop_ids)
            if (t == s) return true;
        return false;
    };
    std::vector<int> ctx_ids = args.prompt;
    auto emit = [&](int t) {
        res.tokens.push_back(t);
        ctx_ids.push_back(t);
        if (args.on_token) args.on_token(t);
    };

    // 融合 pending-bonus 循环（仅纯位置索引 KV 模型，如 Muse-Glimmer）：
    // 上一轮的 bonus 不单独跑 forward，而是作为下一轮 forward_all 的第 0
    // 行与草稿一起批量过；它的分布 la[0] 同时用于验证第 1 个草稿。
    // 不变量（每次进入 while 时成立）：
    //   1. pend 是最后已 emit 的 token，位于绝对位置 pend_pos；
    //   2. 目标 KV 在 [0, pend_pos) 有效（pend 本身尚未写入目标 KV，
    //      后续脏 KV 槽位会被覆盖且因果掩码不会读到）；
    //   3. drafter 已连续 observe 完 [0, pend_pos)，即 ctx_end_ == pend_pos。
    ModelHooks* hooks = target.hooks();
    if (hooks && hooks->kv_cache_positional_only()) {
        int last_pos = args.pos - 1;
        auto finish_kv = [&]() {
            res.pos = last_pos + 1;
            res.stats = stats_;
            res.length_limited = (int)res.tokens.size() >= args.max_new ||
                                 res.pos >= args.max_ctx;
        };

        int pend = argmax_ptr(args.first_logits.data(), V);
        int pend_pos = args.pos;
        if (pend < 0 || is_stop(pend)) {
            finish_kv();
            return res;
        }
        emit(pend);
        last_pos = pend_pos;

        drafter.begin(args.prompt, target);
        drafter.observe(args.prompt, args.pos - (int)args.prompt.size(), target);

        while ((int)res.tokens.size() < args.max_new &&
               pend_pos + 1 < args.max_ctx) {
            int k = 0;
            std::vector<int> cands;
            if (cooldown_ > 0) {
                --cooldown_;
            } else if (cfg_.draft_len > 0) {
                int room = std::min(std::min(cfg_.draft_len,
                                             args.max_ctx - 1 - pend_pos),
                                    args.max_new - (int)res.tokens.size());
                if (room > 0) {
                    Context c;
                    c.tokens = &ctx_ids;
                    c.last_token = pend;
                    c.pos = pend_pos + 1;  // drafter block_pos = pend_pos
                    k = drafter.draft(c, room, target, cands);
                    if (k < 0) k = 0;
                    if (k > room) {
                        cands.resize((size_t)room);
                        k = room;
                    }
                    stats_.drafted += k;
                }
            }

            if (k == 0) {
                // 冷却/截断且无现成 logits：补跑 pend 的单 token 前向，
                // 同时把 pend 的特征注入 drafter（drafter 推进到 pend_pos+1）。
                std::vector<float> lg = target.forward({pend}, pend_pos);
                if ((int)lg.size() != V) {
                    res.error = "model forward failed at pos " +
                                std::to_string(pend_pos);
                    break;
                }
                drafter.observe({pend}, pend_pos, target);
                const int t0 = argmax_ptr(lg.data(), V);
                if (t0 < 0 || is_stop(t0)) break;
                const int p = pend_pos + 1;
                emit(t0);
                last_pos = p;
                // t0 位于新 pend_pos，尚未写入目标 KV；drafter ctx_end_ ==
                // 旧 pend_pos + 1 == 新 pend_pos，不变量保持。
                pend = t0;
                pend_pos = p;
                continue;
            }

            // 输入行 S = [pend, c0..c_{k-1}]（位置 pend_pos .. pend_pos+k）。
            std::vector<int> s;
            s.reserve((size_t)k + 1);
            s.push_back(pend);
            s.insert(s.end(), cands.begin(), cands.begin() + k);
            std::vector<float> la = target.forward_all(s, pend_pos, k + 1);
            if ((int)la.size() != (k + 1) * V) {
                res.error = "speculative verify forward_all failed at pos " +
                            std::to_string(pend_pos);
                break;
            }
            ++stats_.turns;

            int bonus = -1;
            // la 第 0 行是 pend 之后的分布（cur），第 1..k 行依次对应
            // c0..c_{k-1} 之后的分布（la_sub）。第 acc 行 argmax 即 bonus。
            const int acc = verify_ptrs(cands.data(), k, la.data(),
                                        la.data() + (size_t)V, V, &bonus);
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

            int emitted = 0;
            bool terminal = false;
            for (int t = 0; t < acc; ++t) {
                const int ct = cands[(size_t)t];
                const int p = pend_pos + 1 + emitted;
                if (is_stop(ct) || (int)res.tokens.size() >= args.max_new ||
                    p >= args.max_ctx) {
                    terminal = true;
                    break;
                }
                emit(ct);
                last_pos = p;
                ++emitted;
            }
            if (terminal) break;

            const int bonus_pos = pend_pos + emitted + 1;
            if (bonus < 0 || is_stop(bonus)) break;
            if ((int)res.tokens.size() >= args.max_new ||
                bonus_pos >= args.max_ctx) break;
            emit(bonus);
            last_pos = bonus_pos;

            // drafter 观察已提交且特征仍在 layer_inputs_ 前 emitted+1 行的
            // [旧 pend, c0..c_{emitted-1}]（位置 pend_pos 起连续），观察后
            // drafter ctx_end_ = pend_pos + emitted + 1 = bonus_pos = 新 pend_pos。
            {
                std::vector<int> obs(s.begin(), s.begin() + emitted + 1);
                drafter.observe(obs, pend_pos, target);
            }
            drafter.accept(emitted, target);


            pend = bonus;
            pend_pos = bonus_pos;
        }
        finish_kv();
        if (stats_.turns > 0) {
            LHM_INFO("speculative: {} turns, {} / {} drafted accepted ({:.0f}%)",
                     stats_.turns, stats_.accepted, stats_.drafted,
                     100.0 * (double)stats_.accepted /
                         (double)std::max<int64_t>(1, stats_.drafted));
        }
        return res;
    }

    // 标准投机循环：每轮以“最后一个已提交 token 的分布 logits”为基准起草 k
    // 个候选，候选只跑一次 forward_all 批量验证；接受的草稿 + bonus（目标
    // 模型在该位置的贪心 token）即为本轮输出。目标模型每轮只做 1 次批量
    // forward_all + 1 次 bonus 单 token 前向（推进 bonus 的 KV 与下一轮分布），
    // 比旧实现（next 与 bonus 各一次单 token 前向）少一整趟权重读取。
    //
    // 循环不变量（每轮进入 while 时成立）：
    //   1. pos == args.pos + res.tokens.size()，logits 是位置 pos-1 处已提交
    //      token 之后的目标 logits（预测位置 pos 的 token）；
    //   2. 目标 KV 在 [0, pos) 内均为已提交 token 的真实 K/V，[pos, ...) 的
    //      脏槽位因果注意力读不到且会在写入时被覆盖；
    //   3. drafter 已按连续位置 observe 完 [0, pos) 的目标特征。
    std::vector<float> logits = args.first_logits;
    int                pos = args.pos;

    auto finish = [&]() {
        res.pos = pos;
        res.stats = stats_;
        res.length_limited = (int)res.tokens.size() >= args.max_new ||
                             pos >= args.max_ctx;
    };

    drafter.begin(args.prompt, target);
    drafter.observe(args.prompt, args.pos - (int)args.prompt.size(), target);

    while ((int)res.tokens.size() < args.max_new && pos < args.max_ctx) {
        // ---- 起草（draft）：以最后已提交 token（位置 pos-1）为锚点 ----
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
                c.last_token = ctx_ids.empty() ? -1 : ctx_ids.back();
                c.pos = pos;
                if (c.last_token >= 0) {
                    k = drafter.draft(c, room, target, cands);
                    if (k < 0) k = 0;
                    if (k > room) {
                        cands.resize((size_t)room);
                        k = room;
                    }
                    stats_.drafted += k;
                }
            }
        }

        if (k == 0) {
            // 无草稿（冷却或置信度截断）：直接按当前贪心分布输出并推进。
            const int t0 = argmax_ptr(logits.data(), V);
            if (t0 < 0 || is_stop(t0)) break;
            emit(t0);
            logits = target.forward({t0}, pos);
            if ((int)logits.size() != V) {
                res.error = "model forward failed at pos " + std::to_string(pos);
                break;
            }
            drafter.observe({t0}, pos, target);
            ++pos;
            continue;
        }
        LHM_TRACE("spec: draft k={} (cooldown={})", k, cooldown_);

        // ---- 验证（verify）：k 个候选一次 forward_all 批量过 ----
        std::vector<float> la = target.forward_all(cands, pos, k);
        if ((int)la.size() != k * V) {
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

        // 接受的草稿 token 在目标 KV 与 layer_inputs_ 中位于前 emitted 行
        // （候选位置 pos..pos+emitted-1 连续），先同步给 drafter 再跑 bonus
        // 前向（后者会覆盖 layer_inputs_）。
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

        if (bonus < 0 || is_stop(bonus)) break;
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
