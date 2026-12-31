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

class MuseGlimmer final : public ModelBase {
public:
    // 构造/析构在 .cpp 中定义（MM 为不完整类型）
    MuseGlimmer();
    ~MuseGlimmer() override;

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

    const ComputeGraph* main_decode_graph() const override {
        return graph_ready_ ? &decode_graph_ : nullptr;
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
    std::unique_ptr<StreamFilter> create_stream_filter() const override;

    int64_t runtime_memory() const override;
    int64_t ctx_kv_bytes_per_token(const ModelConfig& c) const override;

    // ---- 多模态（Muse Glimmer 1.5 视觉塔：图片 / 视频）----------------
    // 视觉塔权重在 lmf 中以 vision_tower. / vision_adapter. /
    // vision_projection. 命名保存；-multimodal（cfg.multimodal）为真且
    // lmf 含视觉塔时加载，否则整体关闭（文本栈不受影响）。能力声明表与
    // prefill 注入状态机由 ModelBase 统一提供，本类实现编码钩子与视频
    // prompt 展开（时间戳 + 每帧组占位符）。
    int media_token_count(const media::ContentPart& part) const override;
    bool build_media_prompt(const media::ContentPart& part,
                            MediaPrompt& out) const override;

    // 多模态实现（视觉塔 / 预处理 / 视频 prompt），定义在 muse_glimmer_mm.h/.cpp
    struct MM;

private:
    void configure_media_caps();
    bool encode_media_part(const media::ContentPart& part,
                           std::vector<float>& out) override;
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

    // bn：一次推进的 token 数（批量 prefill 图）。bn==1 走单 token 语义
    //（Gemv/Gemv2）；bn>1 时槽位按 token 行连续、投影改用 Gemm、
    // AttentionDecode attrs.n=bn 依序推进。rope_batch / rope_none_batch：
    // bn>1 时每 token 连续的 cos|sin 表（stride 2*half；sliding 用旋转表、
    // full 层 NoPE 用恒等表），由模型在每次执行前按 pos..pos+bn-1 填充；
    // fast_batch：Gemm 允许后端批量快速路径（Metal half-MMA，数值近似）。
    void emit_stack(GraphBuilder& b, bool with_lmhead, int& x_slot,
                    int& fnorm_slot, int& logits_slot, int bn = 1,
                    const float* rope_batch = nullptr,
                    const float* rope_none_batch = nullptr,
                    bool fast_batch = false);
    void build_compute_graph();
    bool graph_forward(int token, int pos, float* logits, float* fnorm_out,
                       const float* emb_override = nullptr);
    void ensure_rope(int pos);
    // ---- 批量 prefill 图（图 IR 驱动的多 token 层栈）-------------------
    // 与 decode/body 图共用 emit_stack：按实际组大小 m 懒构建并冻结
    // kernel 计划（m 变化时重建）；host 执行器执行。
    static constexpr int kBatchMax = 32;   // 每组 token 上限（= GEMM BN tile）
    bool build_batch_graph(int m);
    // 处理 tokens[t0, t0+m)（m ≤ kBatchMax）的层栈推进（不含末 token logits）。
    bool graph_forward_batch(const std::vector<int>& tokens, int t0, int m,
                             int pos, const float* const* emb_overrides);
    bool batch_ready_ = false;
    int  batch_m_ = -1;
    int  batch_x_slot_ = -1;
    int  batch_fnorm_slot_ = -1;
    ComputeGraph batch_graph_;            // 批量层栈图（无 LMHead）
    std::vector<float> batch_rope_;       // 批量滑动层 RoPE：[m][cos|sin]
    std::vector<float> batch_rope_none_;  // 批量 full 层 NoPE 恒等表
    std::unique_ptr<kernels::HostGraphExecutor> batch_exec_;

    std::vector<Layer> layers_;
    WMat embed_;                   // (vocab, hidden)
    WMat lm_head_;                 // (vocab, hidden)，tie_word_embeddings=false
    std::vector<float> input_norm_;  // (H,) 全 1：embd 无权重 RMSNorm
    std::vector<float> final_norm_;  // (H,) plain w

    // layer_types（parse_config 暂存，init 消费）
    mutable std::vector<std::string> layer_types_;

    ComputeGraph decode_graph_;    // 单 token：层堆栈 + final norm + LMHead
    ComputeGraph body_graph_;      // 单 token：层堆栈 + final norm（无 LMHead）
    GemmTailHelper tail_;          // 批量 LMHead（n 行 Gemm + scale + softcap）
    std::unique_ptr<kernels::HostGraphExecutor> decode_exec_;
    std::unique_ptr<kernels::HostGraphExecutor> body_exec_;
    int  decode_x_slot_ = -1, decode_logits_slot_ = -1;
    int  body_x_slot_ = -1, body_fnorm_slot_ = -1;

    // RoPE 表：sliding 层按位置刷新；full 层 NoPE 恒等表（cos=1, sin=0）
    RopeCache          rope_;
    std::vector<float> rope_cos_none_, rope_sin_none_;

    // ---- 多模态（视觉塔）----------------------------------------------
    // parse_config（const）中构建，故为 mutable；开关与注入状态在
    // ModelBase（media_enabled_ / pending_emb_）。
    mutable std::unique_ptr<MM> mm_;
};

} // namespace lhm
