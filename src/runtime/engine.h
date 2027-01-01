// Inference engine: model + tokenizer + sampler + decode loop.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "duma/duma.h"
#include "lmf/lmf.h"
#include "models/model.h"
#include "sampling/sampler.h"
#include "speculative/decoder.h"
#include "tokenizer/tokenizer.h"

namespace lhm {

class Engine {
public:
    struct Params {
        std::string model_path;     // .lmf
        // 默认 auto：按本地环境自动适配（cuda > metal > cpu，见
        // Engine::load 的设备解析）
        std::string backend = "auto";
        // KV cache 长度上限（token）：
        //   0（默认）= 未指定，按 fit_ctx 决定（自适应内存 / 模型原生上限）；
        //   >0 = 固定值（与模型原生 max_position_embeddings 取小），
        //       此时 fit_ctx 不生效
        int ctx_len = 0;
        // 是否按内存预算自适应 ctx 长度（仅 ctx_len == 0 时生效）：
        // 用模型给出的每 token KV 字节数反推可容纳长度，上限为模型原生 ctx
        bool fit_ctx = true;
        int reserve_cpus = 4;       // 预留给本地/系统的 CPU 数（计算用其余核）

        // ---- 内存预算（cpu/metal 后端加载前检查）----
        // 条件 1：总物理内存 >= 模型文件大小 * mem_size_factor
        double mem_size_factor = 1.2;
        // 条件 2：加载后运行时额外内存 <= max_extra_mem（字节）
        // 4 GiB：4B 级模型 + 32K ctx 的 f32 KV cache 已接近 2 GiB，
        uint64_t max_extra_mem = 4ull * 1024 * 1024 * 1024;  // 4 GiB
        // 检查不过时强制运行（风险自负：可能触发系统 swap / OOM）
        bool force_run = false;

        // ---- CUDA 显存预留（cuda 后端）----
        // 权重上传前检查：free VRAM >= 模型权重 + vram_reserve。
        // 预留给 scratch / KV cache / 驱动开销，默认 1 GiB。
        uint64_t vram_reserve_mb = 1024;

        // ---- 多模态（视觉塔）加载开关 ----
        // true：加载视觉超参与 visual.* 权重，开放媒体输入；
        // false：只加载文本栈（省视觉权重内存，supports_multimodal
        // 返回 false，媒体请求显式报错）。
        bool multimodal = false;

        // ---- 投机解码（speculative decoding，L2 src/speculative）----
        // 默认关闭。开启时强制走投机解码：由模型钩子与 spec_type 选择草稿
        // 算法（见 spec::Method），验证走 forward_all 批量图 + 状态快照
        // 回退；解码强制 greedy，采样参数（temperature/top_k/top_p/seed/
        // repeat_penalty）全部失效。模型不支持或显式算法不可用时加载失败。
        bool speculative   = false;
        int  spec_draft_len = -1;  // 每轮 draft 候选上限（-1 = 模型推荐，回退 5）
        // 草稿算法：auto（默认：按模型钩子自动选择，当前无钩子时 ngram）/
        // ngram / mtp / dflash / dflash2。显式指定但模型未提供对应钩子
        // 时加载失败（不静默降级）。
        std::string spec_type = "auto";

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

    // 已加载模型是否声明任何媒体编码路径（Model::
    // supports_multimodal）。加载前 false。CLI/server 据此决定
    // 是否开放 /image 等媒体入口；真正的媒体种类支持由
    // chat(parts) 在运行时按 media_token_count < 0 显式报错。
    bool multimodal() const {
        return model_ && model_->supports_multimodal();
    }

    // 某类媒体输入是否可用（透传 Model::supports_media）。调用方
    // 据此在加载/编码前显式拒绝不支持的媒体种类（如图片/视频/音频
    // 按模型实际编码器判定），并提示对应错误。
    bool supports_media(media::ContentPart::Kind kind) const {
        return model_ && model_->supports_media(kind);
    }

    // 模型侧单请求媒体段数上限（透传 Model::max_media_parts）。
    // <=0 表示模型未声明，调用方按自己的上限（如 server flag）决定；
    // server 取 min(flag, 本值)。
    int max_media_parts() const {
        return model_ ? model_->max_media_parts() : 0;
    }

    // Reset KV cache (start a fresh conversation turn).
    void reset();

    // 上一次 generate/chat 的错误原因（空串 = 成功）。与返回值配合使用：
    // 返回值可能因为错误而"看起来正常"（空文本），调用方必须查这个字段
    // 才能区分"模型没话说"与"请求根本没跑起来"（prompt 超上下文 /
    // prefill 失败等）。generate/chat 入口会清空。
    const std::string& last_error() const { return last_error_; }

    // 预检（不分配 KV、不改状态）：本轮请求套完 chat 模板后是否放得下。
    // HTTP 层在写响应头之前调用，放不下才能返回 400 而不是"200 + 空
    // content"（流式响应一旦开始写头就无法改状态码）。
    bool precheck(const std::string& user_text, std::string& err);
    bool precheck(const std::vector<media::ContentPart>& parts,
                  std::string& err);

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
        // spec_active：本次 generate 投机路径是否真正生效（开启且模型
        // 支持、drafter/decoder 就绪）；spec_turns/accepted：verify 轮数与
        // 被接受的 draft token 总数。/health 透传。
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
    // `media_emb`：多模态 prefill 注入（span 相对 prompt 下标）——
    // prefill 前下发给模型、prefill 后立即清空（decode/投机不变）。
    std::vector<int> generate(const std::vector<int>& prompt, int max_new,
                              const std::function<void(int)>& on_token,
                              std::vector<PrecomputedEmb> media_emb = {});

    // Convenience: text in, text out (callback receives partial text).
    std::string chat(const std::string& user_text, int max_new,
                     const std::function<void(const std::string&)>& on_text);

    // 多模态对话：parts 为文本段与已解码媒体段（图片/语音/视频）的
    // 有序列表。媒体段展开为模型声明的占位 token（media_placeholder
    // × media_token_count），模型经 encode_media 产出 embedding 后在
    // prefill 期注入。模型不支持某类媒体时显式报错并返回空串。
    std::string chat(const std::vector<media::ContentPart>& parts, int max_new,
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
    bool think_supported() const {
        return model_ && model_->supports_think();
    }
    // 实际生效：模型支持且用户开启
    bool think_active() const {
        return think_enabled_ && think_supported();
    }

private:
    LmfReader               lmf_;
    std::string             backend_;   // load 时解析 auto 后的实际后端
    std::string             model_path_;  // 加载的模型文件路径
    std::unique_ptr<Model>  model_;
    Tokenizer               tok_;
    Sampler                 sampler_{SampleParams{}};
    ModelConfig             cfg_{};
    int                     pos_ = 0;
    bool                    think_enabled_ = false;
    std::string             last_error_;   // 见 last_error()

    // 一个媒体段在 token 序列里的位置（chat(parts) / precheck(parts) 共用）
    struct MediaSpan {
        int         n_tok;
        std::string placeholder;
        int         part_index;
        int         row_offset = 0;   // 在 encode_media(part) 输出中的起始行
    };
    // parts -> user 文本（媒体展开为 占位符 × media_token_count）。
    // 失败时写 last_error_ 并返回 false（不支持的类型 / 缺占位符）。
    bool build_parts_prompt(const std::vector<media::ContentPart>& parts,
                            std::string& user_text,
                            std::vector<MediaSpan>& spans);
    // token 数是否放得下（留 1 个槽给首步解码）；放不下时写 err。
    bool fits_context(size_t n_tok, std::string& err) const;

    // 占位符 -> 单 token id（非单 token 记 -1）。结果缓存，避免每个
    // 请求重复 tokenize 同一占位符（缓存仅在 Engine 单线程调用约定下
    // 使用）。
    int placeholder_token_id(const std::string& ph) const;
    mutable std::unordered_map<std::string, int> ph_token_cache_;

    // think 开关下发到模型（load 后 / set_think_enabled 时调用）：
    // 不支持的模型忽略并告警
    void apply_think_();

    // 创建/校验 L2 草稿器（load 末尾调用，选中算法由 Params::spec_type
    // 决定；显式指定但模型钩子不可用时返回 false）。
    bool init_speculative_();

    // 投机解码运行态（分统计进 GenStats：spec_active / spec_turns /
    // spec_accepted，随 last_stats_ 暴露给 CLI/Server/CI）。算法与循环
    // 全部在 L2 `src/speculative/`，Engine 只持 config / drafter / decoder。
    GenStats last_stats_;
    bool speculative_  = false;
    int  spec_draft_len_ = -1;
    std::string spec_type_ = "auto";
    spec::Config                       spec_cfg_;
    std::unique_ptr<spec::Drafter>     drafter_;
    std::unique_ptr<spec::SpeculativeDecoder> spec_decoder_;
};

} // namespace lhm
