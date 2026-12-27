// Muse Glimmer 1.5 文本模型（HF MuseGlimmerForConditionalGeneration /
// model_type=muse_glimmer），语义对齐 llama.cpp src/models/muse-glimmer.cpp
// 与 vLLM / HF transformers 实现；按 lhm 项目结构重写（ModelBase 零拷贝
// 权重 + 图 IR 唯一执行路径）。
//
// 单 token 数值流水：
//   1. emb = embed_tokens[tok] → RMSNorm（无权重，eps = rms_norm_eps）
//   2. 每层（layer_types：3 sliding + 1 full 循环，[Local,Local,Local,Global]）：
//      h = RMSNorm_(1+w)(x, input_layernorm, eps=rms_eps)
//      q = RMSNorm_plain(q_proj h, q_norm[synth = qk_scale_factor])
//      k = RMSNorm_plain(k_proj h, k_norm[ones])
//      v = v_proj h
//      RoPE：仅 sliding 层（theta = rope_theta）；full 层 NoPE（恒等表）
//      attention：sliding 层只看最近 sliding_window 个位置，full 层全局因果；
//        scale = 1/sqrt(head_dim)
//      gate = sigmoid(self_attn.gate_proj @ h)；attn_out *= gate
//      o = o_proj attn_out
//      o = RMSNorm_(1+w)(o, post_attention_layernorm, eps=post_norm_eps)
//      x += o
//      h2 = RMSNorm_(1+w)(x, pre_feedforward_layernorm, eps=rms_eps)
//      mlp = down(silu(gate_proj h2) * (up_proj h2))
//      mlp = RMSNorm_(1+w)(mlp, post_feedforward_layernorm, eps=post_norm_eps)
//      x += mlp
//   3. h = RMSNorm_plain(x, model.norm.weight)
//      logits = lm_head h * output_multiplier → softcap(final_logit_softcapping)
//
// 权重约定（与转换器 lhm-safetensors2lmf 一致，tensor 名同 HF 展平后）：
//   - 四个层内 norm（input/post_attention/pre_feedforward/post_feedforward）
//     保留 HF 原始权重，图内以 plus_one=true 的 (1+w) 语义使用；
//   - final norm（model.norm.weight）为 plain w（plus_one=false）；
//   - q_norm / k_norm 由转换器按 qk_scale_factor 合成（权重 = 常数向量），
//     lmf 缺失时 load_weights 按 ModelConfig::qk_scale_factor 现场生成。
//
// KV cache 按位置覆写、无递推状态：投机解码快照/回退天然安全。
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "duma/kernel_table.h"
#include "graph/graph_ir.h"
#include "kernels/graph_exec.h"
#include "kernels/kernel_caps.h"
#include "kernels/kernel_host.h"
#include "models/model_base.h"

namespace lhm {

class MuseGlimmer final : public ModelBase, public kernels::Host {
public:
    MuseGlimmer() = default;
    ~MuseGlimmer() override = default;

    ModelConfig parse_config(const LmfReader& lmf) const override;
    bool init(const ModelConfig& cfg, const std::string& backend) override;
    bool load_weights(const LmfReader& lmf) override;

    std::vector<float> forward(const std::vector<int>& tokens,
                               int pos) override;
    std::vector<float> forward_all(const std::vector<int>& tokens,
                                   int pos, int n_last) override;
    int vocab_size() const override { return cfg_.vocab_size; }

    // 无设备执行器（与 Qwen4 同一档：cpu / metal，CUDA 显式失败 / auto 跳过）
    bool has_device_executor() const override { return false; }

    bool supports_speculative() const override;

    std::string dump_compute_graph() const override {
        return graph_ready_ ? decode_graph_.dump() : std::string();
    }

    // Muse Glimmer ATEM 对话模板（简化版，无 tools）：system 段固定指令
    // + Reasoning strength + user 段 + 生成提示 "<|start|>assistant"。
    std::string build_chat_prompt(
        const std::string& user_text) const override;

    // ---- think 模式（ATEM recipient 过滤）-------------------------------
    // 生成内容按 ATEM recipient 分条：to=self 为私有推理（默认隐藏，
    // 开启 think 时显示），to=user / commentary 为可见回复。流式输出统一
    // 经 AtemFilter 剥离协议标记（<|start|>/<|message|>/<|eom|>/<|eot|>）。
    bool supports_think() const override { return true; }
    void set_think_enabled(bool on) override { think_on_ = on; }
    std::unique_ptr<StreamFilter> create_stream_filter() const override;

    int64_t runtime_memory() const override;
    int64_t ctx_kv_bytes_per_token(const ModelConfig& c) const override;

private:
    struct Layer {
        bool full_attn = false;
        int  hd = 0, nh = 0, nk = 0, kv_dim = 0, inter = 0;
        WMat q_proj, k_proj, v_proj, o_proj;
        WMat attn_gate;              // self_attn.gate_proj（attention 输出门）
        WMat mlp_gate, mlp_up, mlp_down;
        std::vector<float> input_ln, post_attn_ln;
        std::vector<float> pre_ff_ln, post_ff_ln;
        std::vector<float> q_norm, k_norm;
        FBuf k_cache, v_cache;       // (max_ctx, nk*hd)
    };

    // ---- kernels::Host：注册式 kernel 的 host 侧能力 -------------------
    void host_gemv(const WMat& w, const float* x, float* y) const override;
    void host_gemv_perm(const WMat& w, const int32_t* perm, int64_t rows,
                        const float* x, float* y) const override;
    WMat host_wmat_rows(const WMat& w, int64_t off,
                        int64_t rows) const override;
    void host_gemv2(const WMat& w1, const WMat& w2, const float* x,
                    float* y1, float* y2) const override;
    void host_gemm(const WMat& w, const float* X, int n,
                   float* Y) const override;
    ThreadPool& host_pool() const override { return ModelBase::pool(); }

    void emit_stack(GraphBuilder& b, bool with_lmhead, int& x_slot,
                    int& fnorm_slot, int& logits_slot);
    void build_compute_graph();
    void build_gemm_tail(int n);
    bool graph_forward(int token, int pos, float* logits, float* fnorm_out);
    bool graph_lm_head_batch(const float* X, int n, float* Y);
    void ensure_rope(int pos);

    std::vector<Layer> layers_;
    WMat embed_;                   // (vocab, hidden)
    WMat lm_head_;                 // (vocab, hidden)，tie_word_embeddings=false
    std::vector<float> input_norm_;  // (H,) 全 1：embd 无权重 RMSNorm
    std::vector<float> final_norm_;  // (H,) plain w

    // layer_types（parse_config 暂存，init 消费）
    mutable std::vector<std::string> layer_types_;

    ComputeGraph decode_graph_;    // 单 token：层堆栈 + final norm + LMHead
    ComputeGraph body_graph_;      // 单 token：层堆栈 + final norm（无 LMHead）
    ComputeGraph tail_graph_;      // 批量 LMHead（n 行 Gemm + scale + softcap）
    std::unique_ptr<kernels::HostGraphExecutor> decode_exec_;
    std::unique_ptr<kernels::HostGraphExecutor> body_exec_;
    std::unique_ptr<kernels::HostGraphExecutor> tail_exec_;
    duma::BackendKind host_kind_ = duma::BackendKind::Cpu;
    bool graph_ready_ = false;
    bool graph_dev_failed_ = false;
    int  decode_x_slot_ = -1, decode_logits_slot_ = -1;
    int  body_x_slot_ = -1, body_fnorm_slot_ = -1;
    int  tail_x_slot_ = -1, tail_out_slot_ = -1, tail_n_ = 0;

    // RoPE 表：sliding 层按位置刷新；full 层 NoPE 恒等表（cos=1, sin=0）
    int                rope_pos_ = -1;
    std::vector<float> rope_cos_, rope_sin_;
    std::vector<float> rope_cos_none_, rope_sin_none_;

    // think 开关（-think）：开启时流式输出包含 to=self 私有推理
    bool think_on_ = false;
};

} // namespace lhm
