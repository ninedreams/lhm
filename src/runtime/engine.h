// Inference engine: model + tokenizer + sampler + decode loop.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "duma/duma.h"
#include "lmf/lmf.h"
#include "models/model.h"
#include "sampling/sampler.h"
#include "tokenizer/tokenizer.h"

namespace lhm {

class Engine {
public:
    struct Params {
        std::string model_path;     // .lmf
        // 默认 auto：按本地环境自动适配（cuda > metal > cpu，见
        // Engine::load 的设备解析）
        std::string backend = "auto";
        int ctx_len = 4096;         // 实际分配的 KV cache 长度上限
        int reserve_cpus = 4;       // 预留给本地/系统的 CPU 数（计算用其余核）

        // ---- 内存预算（cpu/metal 后端加载前检查）----
        // 条件 1：总物理内存 >= 模型文件大小 * mem_size_factor
        double mem_size_factor = 1.2;
        // 条件 2：加载后运行时额外内存 <= max_extra_mem（字节）
        uint64_t max_extra_mem = 2ull * 1024 * 1024 * 1024;  // 2 GiB
        // 检查不过时强制运行（风险自负：可能触发系统 swap / OOM）
        bool force_run = false;

        // ---- CUDA 显存预留（cuda 后端）----
        // 权重上传前检查：free VRAM >= 模型权重 + vram_reserve。
        // 预留给 scratch / KV cache / 驱动开销，默认 1 GiB。
        uint64_t vram_reserve_mb = 1024;

        // ---- 投机解码（speculative decoding）----
        // 开启时：prompt-lookup 起草候选（从上下文 n-gram 续写），
        // forward_all 逐 token 图执行验证（含状态快照回退），
        // greedy（temperature <= 0）才生效，采样路径不受影响。
        bool speculative   = true;
        int  spec_draft_len = 5;   // 每轮 draft 候选上限

        SampleParams sample;
    };

    // Load model + tokenizer. Error message goes to stderr; false on error.
    bool load(const Params& p);

    // True after successful load().
    bool loaded() const { return model_ != nullptr; }

    // 实际使用的后端（load 时解析 "auto" 后的值：cpu/metal/cuda）
    const std::string& backend() const { return backend_; }

    // 已加载模型的配置（arch / hidden / layers / heads / vocab 等）。
    // load 成功前为默认值。
    const ModelConfig& config() const { return cfg_; }

    // 打印已加载模型的信息（LHM_INFO 日志）：
    //   detailed=false：核心信息（文件/大小/设备/arch/hidden/layers/
    //                   heads/vocab/ctx），cli 启动用；
    //   detailed=true ：全部详细信息（另含 kv_heads/head_dim/
    //                   intermediate/rope/rms_eps/tie_embeddings/
    //                   hybrid linear-attn 超参），server 启动用。
    // 应在 load 成功后调用。
    void log_model_info(bool detailed) const;

    // 加载的模型文件路径（load 时记录，log_model_info 用）
    const std::string& model_path() const { return model_path_; }

    // Number of tokens currently in the KV cache (context usage).
    int  context_used() const { return pos_; }

    // Reset KV cache (start a fresh conversation turn).
    void reset();

    // 上一次 generate 的性能统计（chat 也经 generate，同样有效）：
    // prompt 阶段 = prompt forward（prefill），gen 阶段 = 逐 token 解码。
    struct GenStats {
        // ---- prefill / decode 分统计 -----------------------------------
        int    prompt_tokens = 0;   // prefill token 数
        int    gen_tokens    = 0;   // 生成 token 数
        double prompt_ms     = 0;   // prefill 耗时（毫秒）
        double gen_ms        = 0;   // 解码耗时（毫秒，含投机验证）
        double prompt_tps() const {  // prefill token/s
            return prompt_ms > 0 ? prompt_tokens / (prompt_ms / 1000.0) : 0;
        }
        double gen_tps() const {    // 生成 token/s
            return gen_ms > 0 ? gen_tokens / (gen_ms / 1000.0) : 0;
        }
        // ---- 投机解码分统计 ---------------------------------------------
        // spec_active：本次 generate 投机路径是否真正生效（greedy 且
        // repeat_penalty 关闭且模型声明支持）；spec_turns/accepted：
        // verify 轮数与被接受的 draft token 总数。/health 透传。
        bool    spec_active  = false;
        int64_t spec_turns   = 0;
        int64_t spec_accepted = 0;
        // 停止原因：命中 max_new 或上下文上限（而非 EOT/im_end）。
        // HTTP 层据此填 finish_reason："length" / "stop"（OpenAI 语义）。
        bool length_limited = false;
        const char* finish_reason() const {
            return length_limited ? "length" : "stop";
        }
    };
    const GenStats& last_stats() const { return last_stats_; }

    // Generate up to max_new tokens after `prompt`. `on_token` is called
    // with each generated token id (may be nullptr). Generation stops at
    // EOT / im_end. Returns generated ids (prompt excluded).
    std::vector<int> generate(const std::vector<int>& prompt, int max_new,
                              const std::function<void(int)>& on_token);

    // Convenience: text in, text out (callback receives partial text).
    std::string chat(const std::string& user_text, int max_new,
                     const std::function<void(const std::string&)>& on_text);

    const Tokenizer& tokenizer() const { return tok_; }
    Tokenizer&       tokenizer()       { return tok_; }

    // think 模式开关（默认关闭，公共参数）：是否支持由模型声明
    // （Model::supports_think）。支持的模型在内部实现特殊处理
    // （chat 模板预填 / think 段流式过滤）；不支持的模型上开启
    // 会被忽略并告警。实际生效状态见 think_active()。
    void set_think_enabled(bool on) {
        think_enabled_ = on;
        apply_think_();
    }
    bool think_enabled() const { return think_enabled_; }   // 用户请求值
    bool think_supported() const {
        return model_ && model_->supports_think();
    }
    // 实际生效：模型支持且用户开启
    bool think_active() const {
        return think_enabled_ && think_supported();
    }

private:
    duma::Context           ctx_;
    LmfReader               lmf_;
    std::string             backend_;   // load 时解析 auto 后的实际后端
    std::string             model_path_;  // 加载的模型文件路径
    std::unique_ptr<Model>  model_;
    Tokenizer               tok_;
    Sampler                 sampler_{SampleParams{}};
    ModelConfig             cfg_{};
    int                     pos_ = 0;
    bool                    think_enabled_ = false;

    // think 开关下发到模型（load 后 / set_think_enabled 时调用）：
    // 不支持的模型忽略并告警
    void apply_think_();

    // 投机解码运行态（分统计进 GenStats：spec_active / spec_turns /
    // spec_accepted，随 last_stats_ 暴露给 CLI/Server/CI）
    GenStats last_stats_;
    bool speculative_  = true;
    int  spec_draft_len_ = 5;
    int  spec_fail_streak_ = 0;   // 连续零接受轮数（自适应冷却）
    int  spec_cooldown_    = 0;   // 冷却剩余轮数（连续失败后暂停投机）
};

} // namespace lhm
