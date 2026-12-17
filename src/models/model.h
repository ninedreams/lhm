// Model abstraction: lmf weights -> forward pass over duma tensors.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "lmf/lmf.h"

namespace duma {
class Context;
class Tensor;
using TensorPtr = std::shared_ptr<Tensor>;
} // namespace duma

namespace lhm {

// Per-layer KV cache slot (lives in the runtime, model fills it).
struct ModelConfig {
    // architecture (must match a registered builder)
    std::string arch;
    int hidden_size       = 0;
    int n_layers          = 0;
    int n_heads           = 0;   // query heads
    int n_kv_heads        = 0;   // GQA group size
    int head_dim          = 0;   // explicit config head_dim (Qwen3.5: 256)
    int intermediate_size = 0;
    double rot_factor     = 1.0; // partial RoPE: rotate head_dim*factor dims
    int vocab_size        = 0;
    int max_ctx           = 4096;
    int eos_token_id_hint = -1;   // config.json eos_token_id（PLE 哈希截断用）
    double rope_theta     = 10000.0;
    double rms_eps        = 1e-6;
    bool tie_embeddings   = false;

    // ---- hybrid linear-attention config (Qwen3.5 / Qwen3-Next style) ----
    // Every `lin_attn_interval` layers, one full-attention layer; the
    // rest are linear (Gated DeltaNet) layers.
    int lin_attn_interval = 4;
    int lin_num_v_heads   = 0;  // value heads of the delta-net layers
    int lin_num_k_heads   = 0;  // key heads (defaults to v heads)
    int lin_key_dim       = 0;  // key head dim
    int lin_value_dim     = 0;  // value head dim
    int lin_conv_kernel   = 4;  // short causal conv kernel

    // ---- Gemma4 配置（键名同 HF Gemma4 text_config）---------------------
    // 混合注意力层：sliding_window 层只 attend 最近 sliding_window 个
    // 位置并用本地 RoPE 频率；full_attention 层全局因果 + partial RoPE。
    // 每层类型由 lmf 的 model.layer_types（ARRAY_STRING）给出。
    int    sliding_window          = 512;
    double rope_local_theta        = 10000.0;  // sliding 层 rope_theta
    double partial_rotary_factor   = 1.0;      // full 层部分旋转比例
    // full_attention 层的 head_dim（0 = 与 head_dim 相同）：
    // 新版 Gemma4 checkpoint 混合层异构——sliding 层 head_dim、
    // full 层 global_head_dim（如 256 / 512）。
    int    global_head_dim         = 0;
    // KV-shared 块（YOCO 后段）MLP 加宽一倍（use_double_wide_mlp）：
    // intermediate_size 对 has_kv=false 的层翻倍。
    int    use_double_wide_mlp     = 0;
    // KV 跨层共享（YOCO）：最后 num_kv_shared_layers 层不自建 KV，
    // 读同类型最近一个非共享层的 cache。
    int    num_kv_shared_layers    = 0;
    // PLE（per-layer embedding）：
    //   hidden_size_per_layer_input  每层输入向量维度（0 = 无 PLE）
    //   vocab_size_per_layer_input   PLE 词表（embed_tokens_per_layer 行数）
    int    hidden_size_per_layer_input = 0;
    int    vocab_size_per_layer_input  = 0;
    // softcapping（tanh 截断；<= 0 关闭）：
    //   attn_logit_softcapping  作用在注意力打分上
    //   final_logit_softcapping 作用在输出 logits 上
    double attn_logit_softcapping  = 0.0;
    double final_logit_softcapping = 0.0;

    // ---- Qwen4（Qwen3.8-Flash-Next / llama.cpp "qwen4exp"）-------------
    // 超连接（hyper-connections）：hc_mult 个并行残差流取代层 norm 与
    // final norm；每模块低秩 down/up 投影 + 块输出 scatter 权重。
    int hc_mult     = 0;   // 并行残差流数（dsv4_hc_mult，须 > 1）
    int hc_low_rank = 0;   // 低秩维度（hc_low_rank）
    // QSA 稀疏注意力（full-attn 层的 lightning indexer top-k 选块）：
    int indexer_n_heads  = 0;  // indexer 头数（0 = 无 QSA，走稠密注意力）
    int indexer_head_dim = 0;  // indexer head dim
    int indexer_top_k    = 0;  // 每层保留的 KV cell 预算
    // MoE（0 = dense SwiGLU）：
    int n_experts            = 0;
    int n_experts_per_tok    = 0;  // 每 token 激活专家数
    int moe_intermediate_size     = 0;
    int shared_expert_intermediate_size = 0;
    // PLE（per-layer n-gram 哈希嵌入，层索引由权重存在性决定）：
    int ple_ngram_size        = 0;  // 0 = 无 PLE
    int ple_heads_per_ngram   = 0;
    int ple_conv_kernel       = 0;

    // ---- CPU 预算 --------------------------------------------------------
    // 预留给系统/本地进程的 CPU 数（cpu/metal 后端均适用）。模型计算只能
    // 使用剩余核：compute_threads = max(1, hw_concurrency - reserve_cpus)。
    int reserve_cpus = 4;
};

class Model {
public:
    virtual ~Model() = default;

    // ---- lifecycle ------------------------------------------------------
    // 从 lmf KV 元数据解析本架构的 ModelConfig（键名同 safetensors2lmf
    // 写入的 "model.<config.json key>"）。默认实现只解析各架构通用的
    // 键（hidden/layers/heads/vocab/rope/rms_eps/arch 等）；架构特有
    // 的键与推导（如 Qwen3.5 的 hybrid linear-attention 超参）由各
    // 模型覆盖 parse_config 自行读取。
    virtual ModelConfig parse_config(const LmfReader& lmf) const;

    // Parse architecture-specific KV from the lmf file. Returns false on
    // metadata mismatch (wrong arch etc.).
    virtual bool init(const ModelConfig& cfg, duma::Context& ctx) = 0;

    // Copy weights from the (mmap'd) lmf reader into device tensors.
    // `tensors` holds the tensor table to look up by name.
    virtual bool load_weights(const LmfReader& lmf) = 0;

    // ---- inference -------------------------------------------------------
    // One forward step: `tokens` are the input token ids for positions
    // [pos, pos+tokens.size()). Returns the logits for the LAST position
    // (vocab_size floats).
    virtual std::vector<float> forward(const std::vector<int>& tokens,
                                       int pos) = 0;

    virtual int vocab_size() const = 0;

    // 加载后模型占用的运行时额外内存（字节）：KV cache / recurrent
    // state / f32 反量化缓冲 / scratch 等不计权重 mmap 的部分。
    // 供引擎加载后的额外内存预算检查（Engine::Params::max_extra_mem）。
    // 默认 0（未跟踪的模型按 0 上报）。
    virtual int64_t runtime_memory() const { return 0; }

    // ---- 投机解码（speculative decoding）支持 -----------------------------
    // 多 token 批量 forward（层外/批内复用反量化），返回最后 n_last 个
    // 输入位置各自的 logits，(n_last, vocab_size) 行主序展平。
    // 未实现的模型退化为 forward（仅最后一个位置的 logits）。
    virtual std::vector<float> forward_all(const std::vector<int>& tokens,
                                           int pos, int n_last) {
        (void)n_last;
        return forward(tokens, pos);
    }

    // 递推状态快照/回退（有状态模型如 Gated DeltaNet 必须实现，
    // 否则投机解码验证失败后状态无法回退会导致生成错误）：
    //   save_state()     在投机 forward_all 之前调用
    //   restore_state(n) 回退到推进 n 个 token 后的状态快照
    virtual void save_state() {}
    virtual void restore_state(int accepted) { (void)accepted; }

    // 清零递推状态（Engine::reset 每次会话轮/请求前调用）：有状态
    // 模型（Gated DeltaNet 等不按位置寻址的递推层）必须实现，否则上
    // 一轮生成的残留状态会污染下一轮（输出逐轮劣化）。按位置覆写的
    // KV cache 无需处理。
    virtual void reset_state() {}

    // 是否支持投机解码：要求 forward_all 批量验证与状态快照回退
    // 语义完整（位置错位/状态污染会静默毁掉生成），未实现者返回
    // false，引擎将完全不进入投机路径。
    virtual bool supports_speculative() const { return false; }

    // ---- think 模式（能力检测 + 模型内特殊处理）-----------------------
    // think 是公共参数，但只有部分模型支持。Engine 统一下发开关：
    // 不支持 think 的模型保持默认实现即可（supports_think 返回
    // false 时 Engine 忽略 -think 并告警）。
    virtual bool supports_think() const { return false; }
    // think 开关下发（Engine 在 load 后 / set_think_enabled 时调用），
    // 支持的模型覆盖保存；默认忽略。
    virtual void set_think_enabled(bool on) { (void)on; }

    // ---- chat 对话模板（模型各自的 prompt 格式）-----------------------
    // Engine::chat 用它构建完整 prompt（含 think 预填充等模型特有
    // 语义）。默认原样返回（无对话模板的模型）。
    virtual std::string build_chat_prompt(
        const std::string& user_text) const {
        return user_text;
    }

    // ---- 流式输出过滤器（think 段等模型特有过滤）-----------------------
    // 每轮 chat 创建一次（持有跨 piece 匹配状态，避免污染模型本体）：
    //   feed(piece) -> 本批应展示的文本（可为空）
    //   flush()     -> 收尾残余
    // 默认直通过滤器。
    struct StreamFilter {
        virtual ~StreamFilter() = default;
        virtual std::string feed(const std::string& piece) = 0;
        virtual std::string flush() { return {}; }
    };
    virtual std::unique_ptr<StreamFilter> create_stream_filter() const {
        struct Passthrough final : StreamFilter {
            std::string feed(const std::string& piece) override {
                return piece;
            }
        };
        return std::make_unique<Passthrough>();
    }
};

} // namespace lhm
