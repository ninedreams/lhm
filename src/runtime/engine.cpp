#include "runtime/engine.h"

#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <thread>
#include <unordered_set>

#include "common/log.h"
#include "common/sysinfo.h"
#include "duma/kernel_table.h"
#include "models/model_registry.h"

namespace lhm {

namespace {
// 文件名（去目录）：日志显示用
std::string basename_of(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

// 对最近 repeat_last_n 个已生成 token 施加重复惩罚（
// logit>0 除以 p、logit<=0 乘以 p；同一 token 只惩罚一次）。抑制小模型/
// 量化模型长文生成的重复退化，使其能正常产出 im_end 停止符而非复读到
// max。原地修改 logits。
//
// ctx 的 [prompt_n, size) 段是已生成 token：repeat 惩罚只作用于这一段，
// 不含 prompt 本身。prompt 里的词（如用户输入“你好”，或 chat 模板里的
// '<' / '</think>' 等标签 token）不是模型“重复生成”的结果，惩罚它们会
// 把首 token 的概率从正文答案推到格式标签 token 上（实测 prompt 含“你好”
// 时其 logit 17.3/1.1=15.7 被压到与 '<'（16.3）同档，默认采样下命中
// '<' 后接出 <function_call></function_call> 这类空壳输出）。
void apply_repeat_penalty(std::vector<float>& logits,
                          const std::vector<int>& ctx, size_t prompt_n,
                          const SampleParams& p) {
    if (p.repeat_penalty <= 1.0f || p.repeat_last_n <= 0) return;
    const int n = (int)ctx.size();
    const int start =
        std::max((int)prompt_n, n - p.repeat_last_n);
    if (start >= n) return;
    std::unordered_set<int> seen;
    seen.reserve((size_t)(n - start) * 2);
    for (int i = start; i < n; ++i) {
        const int t = ctx[(size_t)i];
        if (t < 0 || t >= (int)logits.size()) continue;
        if (!seen.insert(t).second) continue;  // 同一 token 只惩罚一次
        float& l = logits[(size_t)t];
        l = (l > 0.f) ? l / p.repeat_penalty : l * p.repeat_penalty;
    }
}
} // namespace

bool Engine::load(const Params& p) {
    model_path_ = p.model_path;
    try {
        lmf_.open(p.model_path);
    } catch (const std::exception& e) {
        LHM_ERROR("engine: {}", e.what());
        return false;
    }

    // Tokenizer: lmf 内嵌的 tokenizer.json asset
    //（safetensors2lmf 转换的 lmf 文件自带）
    std::string tok_json;
    bool tok_ok = lmf_.read_asset("tokenizer.json", tok_json)
                  && tok_.load_from_memory(tok_json);
    if (!tok_ok) {
        LHM_ERROR("engine: no embedded tokenizer.json in {}", p.model_path);
        return false;
    }

    // 配置解析下沉到各模型（Model::parse_config）：先按 lmf 的 arch
    // 键创建模型实例，再由模型解析自己认识的键（架构特有超参与推导
    // 均在模型内部，见 model.h / qwen35.cpp）
    model_ = ModelRegistry::instance().create(parse_arch(lmf_));
    if (!model_) {
        LHM_ERROR("engine: no model registered for arch '{}'",
                  parse_arch(lmf_));
        return false;
    }
    cfg_ = model_->parse_config(lmf_);
    if (cfg_.head_dim <= 0) {
        LHM_ERROR("engine: bad config (hidden/n_heads)");
        return false;
    }
    // ---- 设备解析：-device auto 按优先级选可用后端 ----------------------
    // cuda（模型全部驻 GPU 显存计算）> metal（Apple GPU）> cpu。
    // 显式指定 cpu/metal/cuda 时原样使用。
    // 设备驻留后端（cuda）只有实现了设备执行器的架构能用：其余架构的
    // host 内核读不到显存权重，auto 时跳过（不是静默降级——下面会打日志
    // 说明原因），显式指定时在下面直接失败。
    backend_ = p.backend;
    if (backend_ == "auto") {
        const auto  av = duma::available_backends();
        for (const char* cand : {"cuda", "metal"}) {
            if (std::find(av.begin(), av.end(), cand) == av.end()) continue;
            if (std::string(cand) == "cuda" && !model_->has_device_executor()) {
                LHM_INFO("engine: device auto skip cuda (arch '{}' 无设备执行器，"
                         "只能用 host 内核)", cfg_.arch);
                continue;
            }
            backend_ = cand;
            break;
        }
        if (backend_ == "auto") backend_ = "cpu";
        LHM_INFO("engine: device auto -> {}", backend_);
    }
    // CUDA 显存预留：权重上传前设置（必须在 register_weights 之前）
    if (backend_ == "cuda")
        duma::KernelTable::instance().set_vram_reserve(
            (size_t)p.vram_reserve_mb << 20);
    // cpu/metal：权重常驻主机内存（metal 为统一内存），需要内存预算
    // 检查与 CPU 预算；cuda：权重全部驻 GPU 显存，跳过两者。
    const bool host_device = backend_ == "cpu" || backend_ == "metal";

    // ---- 上下文长度：显式固定 > fit_ctx 自适应 > 模型原生 ----
    // 模型 config 的 max_position_embeddings 可能极大（Qwen3.5 为 262144），
    // 直接按原生值分配 KV cache 会超内存预算。
    {
        const int native_ctx = cfg_.max_ctx;
        if (p.ctx_len > 0) {
            // 显式设定 = 固定值（不超过模型原生上限）
            if (native_ctx > p.ctx_len) cfg_.max_ctx = p.ctx_len;
            LHM_INFO("engine: ctx fixed at {} (model native {})",
                     cfg_.max_ctx, native_ctx);
        } else if (p.fit_ctx) {
            const int64_t per_tok = model_->ctx_kv_bytes_per_token(cfg_);
            if (per_tok > 0 && p.max_extra_mem > 0) {
                // 预留非 KV 运行时内存（norm / 图槽 / scratch）：取预算 1/4
                // 与 256 MB 中较小者，剩余预算全部分给 KV cache。
                const int64_t reserve = std::min<int64_t>(
                    (int64_t)p.max_extra_mem / 4, 256ll << 20);
                const int64_t budget = (int64_t)p.max_extra_mem - reserve;
                int64_t fit = budget > 0 ? budget / per_tok : 0;
                const int64_t kMinFitCtx = 1024;
                if (fit < kMinFitCtx) fit = kMinFitCtx;
                fit = (fit / 256) * 256;   // 对齐到 256 token
                if (fit < 1) fit = 1;
                if (fit < native_ctx) {
                    cfg_.max_ctx = (int)fit;
                    LHM_INFO("engine: fit_ctx: ctx {} -> {} "
                             "(kv {} KB/token, budget {} MB, native {})",
                             native_ctx, cfg_.max_ctx,
                             (long long)(per_tok >> 10), budget >> 20,
                             native_ctx);
                } else {
                    LHM_INFO("engine: fit_ctx: keep native ctx {} "
                             "(kv {} KB/token, budget {} MB)",
                             native_ctx, (long long)(per_tok >> 10),
                             budget >> 20);
                }
            } else if (per_tok == 0) {
                LHM_INFO("engine: fit_ctx: no KV estimate for arch '{}', "
                         "keep native ctx {}", cfg_.arch, native_ctx);
            }
        }
        // ctx_len == 0 且 fit_ctx == false：保留模型原生 max_ctx
    }
    // CPU 预算：预留 reserve_cpus 给本地/系统，模型计算只用剩余核
    //（仅 cpu/metal 设备）
    cfg_.reserve_cpus = p.reserve_cpus;
    // 多模态开关：false 时不加载视觉塔（-multimodal，默认关闭省内存）
    cfg_.multimodal = p.multimodal;
    if (!p.multimodal)
        LHM_INFO("engine: multimodal disabled (-multimodal=false), "
                 "vision tower will not be loaded");
    if (host_device) {
        const int hw = (int)std::thread::hardware_concurrency();
        const int compute_threads = std::max(1, hw - cfg_.reserve_cpus);
        LHM_INFO("engine: {} hw cpus, reserve {} for local -> {} compute threads",
                 hw, cfg_.reserve_cpus, compute_threads);
    }

    // ---- 内存检查（条件 1）：总物理内存 >= 模型文件大小 * 系数 ----
    // cpu/metal 后端权重 mmap 常驻，机器内存必须能覆盖模型本体并留出
    // 运行时余量；不满足时除非 -force_run 强制运行。
    //（cuda 权重驻显存，跳过主机内存检查）
    struct stat st = {};
    if (host_device && ::stat(p.model_path.c_str(), &st) == 0) {
        const int64_t model_size  = (int64_t)st.st_size;
        const int64_t total_mem   = sysinfo::total_physical_memory();
        const int64_t required    = (int64_t)((double)model_size *
                                              p.mem_size_factor);
        LHM_INFO("engine: model {} MB, total mem {} GB, need {} MB (x{})",
                 model_size >> 20, total_mem >> 30, required >> 20,
                 p.mem_size_factor);
        if (total_mem > 0 && total_mem < required) {
            if (p.force_run) {
                LHM_WARN("engine: low memory ({} GB < {} MB x{}), "
                         "force_run: continue at your own risk",
                         total_mem >> 30, model_size >> 20,
                         p.mem_size_factor);
            } else {
                LHM_ERROR("engine: not enough memory: total {} GB < "
                          "model {} MB x {} (use -force_run to override)",
                          total_mem >> 30, model_size >> 20,
                          p.mem_size_factor);
                return false;
            }
        }
    }

    // 后端可用性校验：注册表在静态初始化期只登记「本机确实可用」的
    // 后端（metal/cuda 的工厂在建设备失败时不登记），因此查名字即可，
    // 不需要为拿名字去构造后端对象。显式 -device 指定不可用后端时
    // 在这里失败，不穿透到 main 直接终止进程。
    {
        const auto av = duma::available_backends();
        if (std::find(av.begin(), av.end(), backend_) == av.end()) {
            std::string avail;
            for (const auto& n : av) avail += (avail.empty() ? "" : " ") + n;
            LHM_ERROR("engine: backend '{}' unavailable (available: {})",
                      backend_, avail);
            return false;
        }
        // 设备驻留后端需要设备执行器：架构没实现时显式失败（用户显式
        // 指定的 -device 是契约，不允许悄悄改成 CPU 跑）。
        if (backend_ == "cuda" && !model_->has_device_executor()) {
            LHM_ERROR("engine: arch '{}' has no device executor; "
                      "-device cuda unsupported (use cpu or metal)",
                      cfg_.arch);
            return false;
        }
    }
    if (!model_->init(cfg_, backend_)) {
        LHM_ERROR("engine: model init failed");
        return false;
    }
    if (!model_->load_weights(lmf_)) {
        LHM_ERROR("engine: weight load failed");
        return false;
    }

    // ---- 内存检查（条件 2）：加载后运行时额外内存 <= max_extra_mem ----
    // （KV cache / recurrent state / f32 反量化缓冲 / scratch；不含
    // mmap 权重本体。超出时除非 -force_run 强制运行；cuda 跳过）
    if (host_device) {
        const int64_t extra = model_->runtime_memory();
        if (extra > (int64_t)p.max_extra_mem) {
            if (p.force_run) {
                LHM_WARN("engine: extra runtime mem {} MB > limit {} MB, "
                         "force_run: continue at your own risk",
                         extra >> 20, p.max_extra_mem >> 20);
            } else {
                LHM_ERROR("engine: extra runtime mem {} MB exceeds limit "
                          "{} MB (use -force_run to override)",
                          extra >> 20, p.max_extra_mem >> 20);
                return false;
            }
        } else {
            LHM_INFO("engine: extra runtime mem {} MB (limit {} MB)",
                     extra >> 20, p.max_extra_mem >> 20);
        }
    }

    sampler_ = Sampler(p.sample);
    speculative_   = p.speculative;
    spec_draft_len_ = std::max(1, p.spec_draft_len);
    pos_ = 0;
    apply_think_();
    return true;
}

void Engine::log_model_info(bool detailed) const {
    struct stat st = {};
    const int64_t size = model_path_.empty() ? 0
        : ((::stat(model_path_.c_str(), &st) == 0) ? (int64_t)st.st_size : 0);
    const auto& c = cfg_;
    // 核心信息（cli / server 通用）
    LHM_INFO("model: {} ({:.2f} GiB) device={} arch={}",
             basename_of(model_path_), (double)size / (1 << 30),
             backend_, c.arch);
    if (!detailed) {
        LHM_INFO("model: hidden={} layers={} heads={} vocab={} ctx={}",
                 c.hidden_size, c.n_layers, c.n_heads, c.vocab_size,
                 c.max_ctx);
        return;
    }
    // 详细信息（server）：通用超参 + hybrid linear-attn
    LHM_INFO("model: hidden={} layers={} heads={} kv_heads={} head_dim={} "
             "intermediate={} vocab={} ctx={}",
             c.hidden_size, c.n_layers, c.n_heads, c.n_kv_heads, c.head_dim,
             c.intermediate_size, c.vocab_size, c.max_ctx);
    LHM_INFO("model: rope_theta={} rot_factor={} rms_eps={} tie_embeddings={}",
             c.rope_theta, c.rot_factor, c.rms_eps, c.tie_embeddings);
    LHM_INFO("model: lin_attn_interval={} v_heads={} k_heads={} key_dim={} "
             "value_dim={} conv_kernel={}",
             c.lin_attn_interval, c.lin_num_v_heads, c.lin_num_k_heads,
             c.lin_key_dim, c.lin_value_dim, c.lin_conv_kernel);
}

void Engine::apply_think_() {
    if (!model_) return;
    if (think_enabled_ && !model_->supports_think()) {
        LHM_WARN("engine: arch '{}' does not support think mode, "
                 "-think ignored", cfg_.arch);
        model_->set_think_enabled(false);
    } else {
        model_->set_think_enabled(think_enabled_);
    }
}

void Engine::reset() {
    LHM_DEBUG("engine: reset (pos {} -> 0)", pos_);
    pos_ = 0;
    // 递推状态（deltanet 等）不按位置寻址，必须显式清零；否则上一轮
    // 残留 state 污染下一轮（server 多轮请求输出逐轮劣化的根因）。
    if (model_) model_->reset_state();
}

// 深 n-gram prompt-lookup：仅当历史中存在以 ctx 尾部 gram 个 token
// 结尾的更早出现（gram >= 3，重复性内容才会命中）时才起草，取其
// 历史续写作候选。未命中返回 0（零 forward 代价，与普通解码等价）。
static int lookup_draft(const std::vector<int>& ctx, int max_cand,
                        std::vector<int>& cands) {
    cands.clear();
    const int n = (int)ctx.size();
    if (n < 8 || max_cand <= 0) return 0;
    const int max_gram = std::min(8, n - 1);
    for (int gram = max_gram; gram >= 3; --gram) {
        for (int i = n - gram - 1; i >= 0; --i) {  // 更早出现（排除尾部自身）
            bool ok = true;
            for (int g = 0; g < gram && ok; ++g)
                ok = (ctx[i + g] == ctx[n - gram + g]);
            if (!ok) continue;
            for (int j = 0; j < max_cand && i + gram + j < n; ++j)
                cands.push_back(ctx[i + gram + j]);
            return (int)cands.size();
        }
    }
    return 0;
}

std::vector<int> Engine::generate(
    const std::vector<int>& prompt, int max_new,
    const std::function<void(int)>& on_token,
    std::vector<PrecomputedEmb> media_emb) {
    std::vector<int> out;
    last_error_.clear();
    if (!model_) {
        last_error_ = "model not loaded";
        return out;
    }
    if (prompt.empty()) {
        last_error_ = "empty prompt";
        return out;
    }
    // 上下文越界必须显式失败：继续 forward 会让 attention 写到 KV 之外，
    // 或者只写半截就被模型层拒绝，最后返回一个"200 + 空 content"。
    // 必须额外为首个解码 token 留 1 个槽位：否则 prompt 恰好顶满 max_ctx
    // 时 prefill 成功、pos_ 顶到上限，decode 循环（pos_ < max_ctx）一次
    // 都不进，静默返回空串且 last_error_ 为空（CLI 不经 precheck 直暴露）。
    // 与 fits_context()/server precheck 的 "n_tok + 1" 口径保持一致。
    if (pos_ + (int64_t)prompt.size() + 1 > (int64_t)cfg_.max_ctx) {
        last_error_ = "prompt too long: " + std::to_string(prompt.size()) +
                      " tokens, context is " + std::to_string(cfg_.max_ctx) +
                      " (pos " + std::to_string(pos_) +
                      ", need 1 slot for decode)";
        LHM_ERROR("generate: {}", last_error_);
        return out;
    }

    LHM_DEBUG("generate: prompt={} tokens max_new={} pos={}",
              prompt.size(), max_new, pos_);
    const bool has_media = !media_emb.empty();
    // 注入自检：模型必须有 input embedding 注入实现，否则编码结果会被
    // 静默丢弃（生成出与媒体无关的回答）。宁可显式失败。
    if (has_media && !model_->supports_embedding_injection()) {
        last_error_ = "arch '" + cfg_.arch +
                      "' has no input embedding injection (media cannot "
                      "be injected into prefill)";
        LHM_ERROR("generate: {}", last_error_);
        return out;
    }
    if (has_media) model_->set_input_embeddings(std::move(media_emb));
    const auto prompt_t0 = std::chrono::steady_clock::now();
    std::vector<float> logits = model_->forward(prompt, pos_);
    const auto prompt_t1 = std::chrono::steady_clock::now();
    // 注入只作用于这一次 prefill；此后 decode / 投机 verify 与
    // 无多模态路径逐位一致。
    if (has_media) model_->clear_input_embeddings();
    pos_ += (int)prompt.size();
    if (logits.empty()) {
        last_error_ = "model forward failed during prefill (arch '" +
                      cfg_.arch + "', " + std::to_string(prompt.size()) +
                      " tokens at pos " + std::to_string(pos_) + ")";
        LHM_ERROR("generate: {}", last_error_);
        return out;   // invalid tokens etc.
    }
    last_stats_ = GenStats{};
    last_stats_.prompt_tokens = (int)prompt.size();
    last_stats_.prompt_ms     = std::chrono::duration<double, std::milli>(
                                prompt_t1 - prompt_t0).count();
    LHM_DEBUG("generate: prefill done in {:.1f} ms ({:.0f} tok/s)",
              last_stats_.prompt_ms, last_stats_.prompt_tps());
    if (log::should_debug()) {
        std::string ids;
        for (int id : prompt) ids += " " + std::to_string(id);
        LHM_DEBUG("prompt ({}):{}", prompt.size(), ids);
    }

    const int  V      = (int)logits.size();
    const SampleParams& sp = sampler_.params();
    const bool greedy = sp.temperature <= 0.f;
    // 重复惩罚启用时，greedy 不再是模型原始 logits 的 argmax，投机解码
    // 的 argmax 验证前提被破坏，故此时关闭投机，走普通逐 token 解码。
    const bool rep_on = sp.repeat_penalty > 1.0f && sp.repeat_last_n > 0;
    // 投机解码仅 greedy 生效（argmax 验证无损），且要求模型声明支持
    // forward_all 批量验证 + 状态快照回退（位置/状态语义正确）
    const bool spec_on = speculative_ && greedy && spec_draft_len_ >= 1
                         && !rep_on && model_->supports_speculative();
    // spec 生效标记进分统计（/health 透传；CI/回归据此断言投机真实跑过）
    last_stats_.spec_active = spec_on;
    LHM_TRACE("spec: active={} (greedy={} rep_on={} supported={} "
              "draft_len={})",
              spec_on, greedy, rep_on, model_->supports_speculative(),
              spec_draft_len_);
    auto argmax_of = [&](const float* lg) {
        int best = 0;
        for (int v = 1; v < V; ++v)
            if (lg[v] > lg[best]) best = v;
        return best;
    };
    auto is_stop = [&](int t) {
        return t == tok_.eot_id() || t == tok_.im_end_id();
    };

    std::vector<int> ctx_ids(prompt);   // lookup 源：prompt + 已生成
    // prompt 段长度：repeat 惩罚只作用于其后追加的已生成 token
    const size_t     prompt_n = ctx_ids.size();
    std::vector<int> cands;
    last_stats_.spec_turns    = 0;
    last_stats_.spec_accepted = 0;
    const auto gen_t0 = std::chrono::steady_clock::now();
    const auto finish_stats = [&]() {
        last_stats_.gen_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - gen_t0)
                                 .count();
        last_stats_.gen_tokens = (int)out.size();
    };

    for (int i = 0; i < max_new && pos_ < cfg_.max_ctx;) {
        int next;
        if (rep_on) {
            // 在副本上施加重复惩罚后再采样（greedy/采样统一生效）
            std::vector<float> lg(logits);
            apply_repeat_penalty(lg, ctx_ids, prompt_n, sp);
            next = sampler_.sample(lg);
        } else {
            next = sampler_.sample(logits);
        }
        LHM_TRACE("decode: i={} pos={} next={} (out={})",
                  i, pos_, next, out.size() + 1);
        if (is_stop(next)) break;
        out.push_back(next);
        if (on_token) on_token(next);
        ctx_ids.push_back(next);

        // next 无条件入模型：位置/KV/state 语义与非投机完全一致
        logits = model_->forward({next}, pos_);
        ++pos_;
        ++i;
        if (logits.empty()) {   // 防御（越界等）
            last_error_ = "model forward failed at pos " +
                          std::to_string(pos_);
            LHM_ERROR("generate: {}", last_error_);
            break;
        }

        // ---- 起草（draft）：深 n-gram prompt-lookup ----
        int k = 0;
        if (spec_on && spec_cooldown_ <= 0) {
            const int room = std::min(spec_draft_len_, cfg_.max_ctx - pos_);
            if (room > 0) k = lookup_draft(ctx_ids, room, cands);
        } else if (spec_cooldown_ > 0) {
            --spec_cooldown_;
        }
        LHM_TRACE("spec: draft k={} (cooldown={})", k, spec_cooldown_);
        if (k == 0) continue;

        // ---- 验证（verify）：候选一次 forward_all 批量过 ----
        // la[t] = 已见 [.., next, cands[0..t]] 的分布（(k, V) 行主序）
        std::vector<float> la = model_->forward_all(cands, pos_, k);
        if ((int)la.size() != k * V) {
            // 防御：forward_all 已在这些候选 token 上推进递推状态 /
            // KV（有状态模型如 Qwen35 的 DeltaNet 一进函数就推进），
            // 失败返回空时必须回退到 verify 前的基线，否则下一轮
            // forward 用旧 pos_ 配上已前进的脏状态 → 静默错乱。
            // 基线由模型侧保证在所有 return 路径前已 snapshot。
            // pos_ / logits / ctx_ids 在此分支均未前进，无需回退。
            model_->restore_state(0);
            continue;
        }

        ++last_stats_.spec_turns;
        int acc = 0;   // 接受的 draft 数
        while (acc < k) {
            // cands[acc] 的验证分布：acc==0 用 logits（已见 next），
            // 其余用 la[acc-1]（已见 next + cands[0..acc-1]）
            const float* d = (acc == 0) ? logits.data()
                                        : la.data() + (size_t)(acc - 1) * V;
            if (argmax_of(d) != cands[acc]) break;
            ++acc;
        }

        last_stats_.spec_accepted += acc;
        LHM_TRACE("spec: verify k={} accepted={}", k, acc);
        if (acc == 0) {
            if (++spec_fail_streak_ >= 4) {
                spec_fail_streak_ = 0;
                spec_cooldown_    = 64;   // 深匹配连续失败：长冷却
                LHM_DEBUG("spec: 深匹配连续失败进入冷却（{} 轮）",
                          spec_cooldown_);
            }
        } else {
            spec_fail_streak_ = 0;
        }

        // 接受的候选 token（cands[0..acc-1]）。
        // 只有真正写入 out 的才消费 KV/递推状态：停止符或达到 max_new
        // 时立刻整轮收敛 —— 不能先 pos_ += acc 再 break（旧实现会把停机
        // 符吞掉、越过它继续生成，产生"该停不停"的续写）。
        int  emitted  = 0;
        bool terminal = false;
        for (int t = 0; t < acc; ++t) {
            const int ct = cands[t];
            if (is_stop(ct) || (int)out.size() >= max_new) {
                terminal = true;
                break;
            }
            out.push_back(ct);
            if (on_token) on_token(ct);
            ctx_ids.push_back(ct);
            ++i;
            ++emitted;
        }
        // deltanet 递推状态回退到实际消费的步数（快照 step 0 已含 next；
        // full-attn KV cache 按位置覆写无需回退）
        model_->restore_state(emitted);
        pos_ += emitted;
        if (terminal) break;   // 停止符 / length：结束本轮，不再生成 bonus
        // bonus：acc==k 顺延 la[k-1] 的 argmax；否则为拒绝处的纠正
        const float* d_bonus =
            (acc == k) ? la.data() + (size_t)(k - 1) * V
                       : ((acc == 0) ? logits.data()
                                     : la.data() + (size_t)(acc - 1) * V);
        const int bonus = argmax_of(d_bonus);
        if (is_stop(bonus) || (int)out.size() >= max_new
            || pos_ >= cfg_.max_ctx) {
            continue;
        }
        out.push_back(bonus);
        if (on_token) on_token(bonus);
        ctx_ids.push_back(bonus);
        logits = model_->forward({bonus}, pos_);
        ++pos_;
        ++i;
    }
    finish_stats();
    // 停止原因：打满 max_new 或撞到上下文上限 = length，否则是命中
    // 停止符（EOT/im_end）= stop。HTTP 层直接透传，调用方无需再用
    // "token 数是否等于上限 + 结尾是否标点" 之类启发式猜测。
    last_stats_.length_limited =
        (int)out.size() >= max_new || pos_ >= cfg_.max_ctx;
    // 投机摘要（补回上一轮重写时遗漏的统计日志）
    if (log::should_trace() && last_stats_.spec_active) {
        LHM_TRACE("spec: finished turns={} accepted={} ({:.0f}%)",
                  last_stats_.spec_turns, last_stats_.spec_accepted,
                  100.0 * (double)last_stats_.spec_accepted
                      / std::max<int64_t>(1, last_stats_.spec_turns));
    }
    if (last_stats_.spec_turns > 0)
        LHM_INFO("speculative: {} turns, {} drafted accepted ({:.0f}%)",
                 last_stats_.spec_turns, last_stats_.spec_accepted,
                 100.0 * (double)last_stats_.spec_accepted
                     / std::max<int64_t>(1, last_stats_.spec_turns));
    return out;
}

std::string Engine::chat(
    const std::string& user_text, int max_new,
    const std::function<void(const std::string&)>& on_text) {
    // chat 每次都是独立的单轮请求（build_chat_prompt 只吃本轮 user_text，
    // 不含历史）。必须从干净状态开始：否则上一轮的 pos_ / KV / DeltaNet
    // 递推状态会残留，导致新一轮复读上一轮内容、提前命中停止符而截断。
    // 在此集中保证无状态，调用方（CLI/Server）无需各自 reset。
    reset();
    // chat 模板与 think 特殊处理均在模型内部（Model::build_chat_prompt /
    // create_stream_filter）：Engine 只负责转发与流式回传。
    LHM_DEBUG("chat: max_new={} think_active={}", max_new, think_active());
    auto flt   = model_->create_stream_filter();
    auto ids   = tok_.encode(model_->build_chat_prompt(user_text));
    std::string text;
    auto emit = [&](const std::string& piece) {
        if (piece.empty()) return;
        text += piece;
        if (on_text) on_text(piece);
    };
    auto gen = generate(ids, max_new, [&](int id) {
        emit(flt->feed(tok_.decode({id}, true)));
    });
    (void)gen;
    emit(flt->flush());
    return text;
}

// 多模态对话：媒体段占位展开 -> 定位 token span -> encode_media ->
// prefill 注入。不支持显式报错（返回空串，错误进日志）。
bool Engine::build_parts_prompt(const std::vector<media::ContentPart>& parts,
                                std::string& user_text,
                                std::vector<MediaSpan>& spans) {
    auto kind_name = [](media::ContentPart::Kind k) {
        switch (k) {
        case media::ContentPart::Kind::Image: return "image";
        case media::ContentPart::Kind::Audio: return "audio";
        case media::ContentPart::Kind::Video: return "video";
        default: return "text";
        }
    };
    user_text.clear();
    spans.clear();
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto& p = parts[i];
        if (p.kind == media::ContentPart::Kind::Text) {
            user_text += p.text();
            continue;
        }
        const int n = model_->media_token_count(p);
        if (n <= 0) {
            last_error_ = std::string("arch '") + cfg_.arch +
                          "' does not support " + kind_name(p.kind) + " input";
            LHM_ERROR("chat: {}", last_error_);
            return false;
        }
        std::string ph = model_->media_placeholder(p.kind);
        if (ph.empty()) {
            last_error_ = std::string("arch '") + cfg_.arch +
                          "' has no placeholder token for " +
                          kind_name(p.kind);
            LHM_ERROR("chat: {}", last_error_);
            return false;
        }
        MediaPrompt mp;
        if (!model_->build_media_prompt(p, mp) || mp.spans.empty()) {
            last_error_ = std::string("arch '") + cfg_.arch +
                          "' failed to expand " + kind_name(p.kind) +
                          " prompt";
            LHM_ERROR("chat: {}", last_error_);
            return false;
        }
        user_text += mp.text;
        for (const auto& sp : mp.spans)
            spans.push_back({sp.token_count, sp.placeholder, (int)i,
                             sp.row_offset});
    }
    return true;
}

bool Engine::fits_context(size_t n_tok, std::string& err) const {
    // 至少留 1 个槽给首步解码，否则 prefill 成功也会立刻撞上上限。
    if (n_tok + 1 > (size_t)cfg_.max_ctx) {
        err = "prompt too long: " + std::to_string(n_tok) +
              " tokens > context " + std::to_string(cfg_.max_ctx);
        return false;
    }
    return true;
}

bool Engine::precheck(const std::string& user_text, std::string& err) {
    if (!model_) {
        err = "model not loaded";
        return false;
    }
    return fits_context(tok_.encode(model_->build_chat_prompt(user_text)).size(),
                        err);
}

int Engine::placeholder_token_id(const std::string& ph) const {
    if (ph.empty()) return -1;
    const auto it = ph_token_cache_.find(ph);
    if (it != ph_token_cache_.end()) return it->second;
    const auto one = tok_.encode(ph);
    const int  id  = one.size() == 1 ? one[0] : -1;
    ph_token_cache_.emplace(ph, id);
    return id;
}

bool Engine::precheck(const std::vector<media::ContentPart>& parts,
                      std::string& err) {
    if (!model_) {
        err = "model not loaded";
        return false;
    }
    std::string            user_text;
    std::vector<MediaSpan> spans;
    if (!build_parts_prompt(parts, user_text, spans)) {
        err = last_error_;
        return false;
    }
    if (spans.empty()) {   // 纯文本：与 chat(string) 路径一致
        std::string joined;
        for (const auto& p : parts) joined += p.text();
        return precheck(joined, err);
    }
    return fits_context(tok_.encode(model_->build_chat_prompt(user_text)).size(),
                        err);
}

std::string Engine::chat(const std::vector<media::ContentPart>& parts,
                         int max_new,
                         const std::function<void(const std::string&)>& on_text) {
    std::string text;
    last_error_.clear();
    if (!model_) {
        last_error_ = "model not loaded";
        return text;
    }
    reset();

    // ---- 1) parts -> user 文本（媒体展开为占位符）+ 能力校验 ----
    std::string            user_text;
    std::vector<MediaSpan> media_spans;
    if (!build_parts_prompt(parts, user_text, media_spans)) return text;
    // 纯文本：与 chat(string) 路径一致
    if (media_spans.empty()) {
        std::string joined;
        for (const auto& p : parts) joined += p.text();
        return chat(joined, max_new, on_text);
    }

    // 注入能力自检：模型实现了 encode_media 但未实现 embedding 注入时
    // 显式失败，避免编码结果被静默丢弃（回答与媒体无关）。
    if (!model_->supports_embedding_injection()) {
        last_error_ = "arch '" + cfg_.arch +
                      "' has no input embedding injection (media cannot "
                      "be injected into prefill)";
        LHM_ERROR("chat: {}", last_error_);
        return text;
    }

    // ---- 2) encode 整个 prompt（模板 + 占位展开后的 user 文本）------
    auto        flt = model_->create_stream_filter();
    const auto  ids = tok_.encode(model_->build_chat_prompt(user_text));

    // ---- 3) 定位各媒体段 token span（顺序查找连续 n 个占位 id）----
    std::vector<int>         ph_id(media_spans.size(), -1);
    std::vector<PrecomputedEmb> spans;
    size_t                   cursor = 0;
    for (size_t m = 0; m < media_spans.size(); ++m) {
        const int one = placeholder_token_id(media_spans[m].placeholder);
        if (one < 0) {
            last_error_ = "placeholder '" + media_spans[m].placeholder +
                          "' is not a single token";
            LHM_ERROR("chat: {}", last_error_);
            return text;
        }
        ph_id[m] = one;
        const int n = media_spans[m].n_tok;
        int start = -1;
        for (size_t i = cursor; i + (size_t)n <= ids.size(); ++i) {
            bool ok = true;
            for (int k = 0; k < n && ok; ++k)
                ok = ids[i + (size_t)k] == ph_id[m];
            if (ok) { start = (int)i; break; }
        }
        if (start < 0) {
            last_error_ = "cannot locate " + std::to_string(n) +
                          " placeholder tokens for " +
                          media_spans[m].placeholder;
            LHM_ERROR("chat: {}", last_error_);
            return text;
        }
        cursor = (size_t)start + (size_t)n;
        PrecomputedEmb pe;
        pe.token_start = start;
        spans.push_back(std::move(pe));
    }

    // ---- 4) 媒体 -> embedding（L3 编码器）--------------------------
    // 同一媒体段可能拆成多个占位子 span（如视频每帧组一段），编码只做
    // 一次，再按 row_offset 切片注入。
    std::vector<int> part_slot(parts.size(), -1);
    std::vector<media::ContentPart> media_parts;
    for (const auto& ms : media_spans) {
        const size_t pi = (size_t)ms.part_index;
        if (part_slot[pi] < 0) {
            part_slot[pi] = (int)media_parts.size();
            media_parts.push_back(parts[pi]);
        }
    }
    std::vector<std::vector<float>> vecs;
    if (!model_->encode_media(media_parts, vecs) ||
        vecs.size() != media_parts.size()) {
        last_error_ = "media encoding failed (arch '" + cfg_.arch + "')";
        LHM_ERROR("chat: {}", last_error_);
        return text;
    }
    const int hidden = cfg_.hidden_size;
    for (size_t m = 0; m < media_spans.size(); ++m) {
        const int u = part_slot[(size_t)media_spans[m].part_index];
        const int total_rows =
            vecs[(size_t)u].size() / (size_t)std::max(1, hidden);
        const int r0 = media_spans[m].row_offset;
        const int rn = media_spans[m].n_tok;
        if (r0 < 0 || rn <= 0 || r0 + rn > total_rows) {
            last_error_ = "media embedding slice out of range (" +
                          std::to_string(r0) + "+" +
                          std::to_string(rn) + " > " +
                          std::to_string(total_rows) + ")";
            LHM_ERROR("chat: {}", last_error_);
            return text;
        }
        const float* src = vecs[(size_t)u].data() +
                           (size_t)r0 * (size_t)hidden;
        spans[m].embeddings.assign(src, src + (size_t)rn * (size_t)hidden);
    }
    LHM_INFO("chat: multimodal prompt {} tokens, {} media part(s) / {} "
             "span(s)", ids.size(), media_parts.size(), media_spans.size());

    // ---- 5) 生成（generate 内 prefill 注入后即清）-------------------
    auto emit = [&](const std::string& piece) {
        if (piece.empty()) return;
        text += piece;
        if (on_text) on_text(piece);
    };
    auto gen = generate(
        ids, max_new, [&](int id) { emit(flt->feed(tok_.decode({id}, true))); },
        std::move(spans));
    (void)gen;
    emit(flt->flush());
    return text;
}

} // namespace lhm
