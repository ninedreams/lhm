// Gemma4 模型（对齐 HF transformers / vLLM / llama.cpp 的 Gemma4 实现，
// 数值语义见 gemma4.cpp 头注释）。
//
// 架构要点（Gemma4-E2B 已验证）：
//   - embedding 乘 sqrt(hidden_size)（normalizer）；
//   - plain RMSNorm（out = x*rsqrt(mean(x²)+eps)*w，Gemma4 不再用
//     Gemma1-3 的 (1+w) 约定）；
//   - 混合注意力层（layer_types）：sliding_attention（window 512 +
//     rope_local_theta）与 full_attention（全局因果 + rope_theta +
//     partial_rotary_factor 部分 RoPE）；
//   - attention scale = 1.0（Q/K/V norm 隐式处理缩放）：
//     Q/K 过带权 per-head RMSNorm，V 过无权 RMSNorm；
//   - KV 跨层共享（YOCO）：最后 num_kv_shared_layers 层只有 q_proj，
//     注意力读同类型最近一个非共享层的 KV cache；
//   - GeGLU（gelu_pytorch_tanh）MLP；
//   - PLE（per-layer embedding）：每层输入向量由
//     per_layer_model_projection(hidden) 归一化后与
//     embed_tokens_per_layer[token] 相加、经 per-layer gate 调制后
//     投回 hidden；
//   - 每层输出乘 layer_scalar；
//   - tied lm_head + final_logit_softcapping（tanh 截断）。
//
// KV cache 按位置覆写、无递推状态：投机解码 save/restore 天然安全
//（supports_speculative = true）。
#pragma once

#include <string>
#include <vector>

#include "models/model_base.h"

namespace lhm {

class Gemma4 final : public ModelBase {
public:
    Gemma4() = default;

    // Gemma4 特有超参：layer_types（ARRAY_STRING，暂存到成员供 init
    // 用——parse_config 与 init 在同一实例上先后调用）、PLE / KV 共享 /
    // 双 RoPE 频率 / softcapping；通用键走基类默认。
    ModelConfig parse_config(const LmfReader& lmf) const override;
    bool init(const ModelConfig& cfg, duma::Context& ctx) override;
    bool load_weights(const LmfReader& lmf) override;

    std::vector<float> forward(const std::vector<int>& tokens,
                               int pos) override;
    // 投机解码 verify：逐 token 推进 KV cache，最后 n_last 个 token 的
    // final-norm 行攒成 (n_last, hidden) 后由 wgemm 一次投影成
    // (n_last, vocab) logits（行主序）。
    std::vector<float> forward_all(const std::vector<int>& tokens,
                                   int pos, int n_last) override;
    int vocab_size() const override { return cfg_.vocab_size; }

    bool supports_speculative() const override { return true; }

    // Gemma4 对话模板（canonical chat template 简化版，无工具/思考）：
    //   <bos><|turn>user\n{text}<turn|>\n<|turn>model\n
    std::string build_chat_prompt(
        const std::string& user_text) const override;

    int64_t runtime_memory() const override;

private:
    struct Layer {
        bool full_attn = false;   // layer_types[il] == "full_attention"
        bool has_kv    = false;   // 非共享层（自建 KV）
        int  kv_src    = -1;      // 共享层读的源层下标
        // 逐层异构维度（新版 Gemma4 混合层布局）：full 层
        // hd = global_head_dim，sliding 层 hd = head_dim；KV-shared 块
        // use_double_wide_mlp 时 inter 翻倍。
        int hd    = 0;   // 本层 head_dim
        int nh    = 0;   // query heads
        int nk    = 0;   // kv heads
        int kv_dim = 0;  // nk * hd
        int inter = 0;   // 本层 MLP intermediate_size
        // attention（共享层只有 q/o 投影）
        WMat q_proj;              // (nh*hd, H)
        WMat k_proj, v_proj;      // (nk*hd, H)，仅 has_kv
        WMat o_proj;              // (H, nh*hd)
        std::vector<float> q_norm;            // (hd,)
        std::vector<float> k_norm;            // (hd,)，仅 has_kv
        std::vector<float> k_cache, v_cache;  // (max_ctx, nk*hd)，仅 has_kv
        // GeGLU mlp
        WMat gate_proj, up_proj, down_proj;
        // 四个层内 norm（plain w RMSNorm）
        std::vector<float> input_ln, post_attn_ln;
        std::vector<float> pre_ff_ln, post_ff_ln;
        // PLE（per-layer embedding）
        WMat ple_gate;            // (ple_dim, H)
        WMat ple_proj;            // (H, ple_dim)
        std::vector<float> post_ple_norm;     // (H,)
        float layer_scalar = 1.f;
    };

    // 单 token 层堆栈（embedding → PLE 预计算 → N 层 → final norm）。
    // x (H,) 为 in/out 残差主向量；fnorm_out 非空时写入 final-norm 行
    //（forward_all 批量尾部 LMHead 用）。
    void step(int token, int pos, float* x, float* fnorm_out);

    // 尾部 LMHead：X (n,H) 行主序 → Y (n,vocab) 行主序，
    // 应用 final logit softcapping。
    void lm_head_batch(const float* X, int n, float* Y);

    // 按位置缓存两套 RoPE cos/sin 表（full / sliding）
    void ensure_rope(int pos);

    std::vector<Layer> layers_;
    WMat embed_;      // (vocab, hidden)，同时是 tied lm_head
    WMat ple_embed_;  // (ple_vocab, n_layers*ple_dim)，无 PLE 时 rows==0
    WMat ple_model_proj_;            // (n_layers*ple_dim, hidden)
    std::vector<float> ple_proj_norm_;  // (ple_dim,)
    std::vector<float> final_norm_;     // (H,)

    // layer_types（parse_config 暂存，init 消费）
    mutable std::vector<std::string> layer_types_;

    // 激活缓冲（FBuf：页对齐 + Metal 共享内存注册，gemv 输入/输出
    // 零拷贝）；init 时一次性分配。
    FBuf xb_;     // 残差主向量 (H,)
    FBuf hb_;     // norm 输出 / 投影输入 (H,)
    FBuf ob_;     // 块输出 (H,)
    FBuf qbuf_;   // (nh*hd,)
    FBuf kbuf_;   // (nk*hd,)
    FBuf vbuf_;   // (nk*hd,)
    FBuf abuf_;   // attention 输出 (nh*hd,)
    FBuf gu_;     // [gate | up] (2*I,)
    FBuf pleb_;   // PLE 投影输出 (n_layers*ple_dim,)
    FBuf peb_;    // PLE embedding 行 (n_layers*ple_dim,)
    FBuf pleg_;   // PLE gate 输出 (ple_dim,)
    FBuf ub_;     // 每层 PLE 输入 u (n_layers*ple_dim,)

    // RoPE cos/sin 按位置缓存（full 层用 rope_theta + partial rotary，
    // sliding 层用 rope_local_theta 全旋转）
    int                rope_pos_ = -1;
    std::vector<float> rope_cos_f_, rope_sin_f_;
    std::vector<float> rope_cos_s_, rope_sin_s_;

    float embed_scale_      = 1.f;  // sqrt(hidden)
    float ple_embed_scale_  = 1.f;  // sqrt(ple_dim)
    int   ple_dim_          = 0;    // hidden_size_per_layer_input
    int   hd_f_             = 0;    // full 层 head_dim（global_head_dim）
    int   hd_s_             = 0;    // sliding 层 head_dim
    int   I_max_            = 0;    // 逐层 inter 最大值（缓冲分配用）
};

} // namespace lhm
