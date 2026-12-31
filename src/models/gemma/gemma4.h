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
//（supports_speculative 由「图就绪 + 图算子 snapshot_safe」推导，见 .cpp）。
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "duma/kernel_table.h"
#include "duma/state_manager.h"
#include "graph/graph_ir.h"
#include "kernels/graph_exec.h"
#include "kernels/graph_exec_cuda.h"
#include "kernels/kernel_caps.h"
#include "kernels/kernel_host.h"
#include "kernels/kernel_view.h"
#include "models/model_base.h"

namespace lhm {

class Gemma4 final : public ModelBase {
public:
    // 构造/析构在 .cpp 中定义：执行器与 MM 成员为不完整类型。
    Gemma4();
    ~Gemma4() override;

    // Gemma4 特有超参：layer_types（ARRAY_STRING，暂存到成员供 init
    // 用——parse_config 与 init 在同一实例上先后调用）、PLE / KV 共享 /
    // 双 RoPE 频率 / softcapping；通用键走基类默认。
    ModelConfig parse_config(const LmfReader& lmf) const override;
    bool init(const ModelConfig& cfg, const std::string& backend) override;
    bool load_weights(const LmfReader& lmf) override;

    std::vector<float> forward(const std::vector<int>& tokens,
                               int pos) override;
    // 投机解码 verify：逐 token 推进 KV cache，最后 n_last 个 token 的
    // final-norm 行攒成 (n_last, hidden) 后由 wgemm 一次投影成
    // (n_last, vocab) logits（行主序）。
    std::vector<float> forward_all(const std::vector<int>& tokens,
                                   int pos, int n_last) override;
    int vocab_size() const override { return cfg_.vocab_size; }
    // Gemma4 提供设备执行器（CUDA 设备驻留路径），允许 Engine 在 auto
    // 下选择 cuda、显式 -device cuda 时正常加载执行。
    bool has_device_executor() const override { return true; }

    // 投机解码支持判定（与 Qwen3.5 同一套推导，不写死 true）：
    //   1. 持久状态必须在主机（设备态驻显存时主机侧快照无法回滚）；
    //   2. body 图（forward_all 逐 token 走它）+ 批量 LMHead 尾图的
    //      kernel 计划已冻结；
    //   3. body 图上每个算子在 host 后端都注册且声明 snapshot_safe。
    // Gemma4 无递推状态、KV cache 按位置覆写，因此通常成立；但一旦
    // 某个算子缺 kernel 或未声明快照语义，这里会自动变假而非误开。
    bool supports_speculative() const override;

    const ComputeGraph* main_decode_graph() const override {
        return graph_ready_ ? &decode_graph_ : nullptr;
    }

    // Gemma4 对话模板（canonical chat template 简化版，无工具/思考）：
    //   <bos><|turn>user\n{text}<turn|>\n<|turn>model\n
    std::string build_chat_prompt(
        const std::string& user_text) const override;

    int64_t runtime_memory() const override;
    // 每 token KV cache 字节数：非共享 KV 层按各自 head_dim 累加 K/V × f32
    int64_t ctx_kv_bytes_per_token(const ModelConfig& c) const override;

    // ---- 多模态能力（Gemma4 E2B/E4B：视觉塔 + 音频塔）-------------------
    // 视觉/音频塔权重在 lmf 中以 vision_tower./audio_tower./embed_vision./
    // embed_audio. 命名空间保存；-multimodal（cfg.multimodal）为真时加载，
    // 否则整体关闭（文本栈不受影响）。能力声明表（supports_media /
    // media_placeholder / span 包夹）与 prefill 注入状态机由 ModelBase
    // 统一提供，本类只声明能力并实现 encode_media_part。
    int media_token_count(const media::ContentPart& part) const override;

    // 多模态实现（视觉/音频塔 + 预处理），定义在 gemma4_mm.h/.cpp
    struct MM;

private:
    // 按 lmf 中实际存在的塔填充 ModelBase 的媒体能力声明表（init 与
    // load_weights 各调用一次）。
    void configure_media_caps();
    bool encode_media_part(const media::ContentPart& part,
                           std::vector<float>& out) override;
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
        // attention_k_eq_v：full 层无 v_proj，V 复用 K 投影（V 过无权重
        // RMSNorm，K 过带权 k_norm + RoPE）
        bool k_eq_v = false;
        WMat o_proj;              // (H, nh*hd)
        std::vector<float> q_norm;            // (hd,)
        std::vector<float> k_norm;            // (hd,)，仅 has_kv
        // FBuf：页对齐并注册共享内存，Metal 可零拷贝访问
        FBuf k_cache, v_cache;                // (max_ctx, nk*hd)，仅 has_kv
        // GeGLU mlp
        WMat gate_proj, up_proj, down_proj;
        // 四个层内 norm（plain w RMSNorm）
        std::vector<float> input_ln, post_attn_ln;
        std::vector<float> pre_ff_ln, post_ff_ln;
        // MoE 块（Gemma4 26B-A4B）：额外三个 norm +
        //   dense 分支 pre_ff_ln -> MLP -> post_ff_ln_1
        //   moe   分支 pre_ff_ln_2 -> experts -> post_ff_ln_2
        //   两支求和后 post_ff_ln -> 残差
        std::vector<float> pre_ff_ln_2, post_ff_ln_1, post_ff_ln_2;
        bool  has_moe  = false;
        int   moe_inter = 0;
        WMat  router_proj;                 // (E, H)
        std::vector<float> router_scale;   // (H,)
        std::vector<float> per_expert_scale; // (E,)
        WMat  ex_gate_up;                  // (E*2*Ie, H) 行主序展平
        WMat  ex_down;                     // (E*H, Ie)  行主序展平
        // PLE（per-layer embedding）
        WMat ple_gate;            // (ple_dim, H)
        WMat ple_proj;            // (H, ple_dim)
        std::vector<float> post_ple_norm;     // (H,)
        float layer_scalar = 1.f;
    };

    // ---- 计算图 --------------------------------------------------------
    // 图堆栈 emit：decode 图（含 final RMSNorm + LMHead）与 body 图
    //（止于 final RMSNorm，供 forward_all 攒批后走 Gemm 批量尾图）共用。
    // bn：一次推进的 token 数（批量 prefill 图）。bn==1 走单 token 语义
    //（Gemv/Gemv2，与 decode/body 图逐位一致）；bn>1 时槽位按 token 行
    // 连续、投影改用 Gemm、attention 节点 attrs.n=bn 依序推进，PLE 预计算
    // /MoE FFN/GeGLU 按 token 行批量（扩展算子 rows=bn）。rope_f_batch /
    // rope_s_batch：bn>1 时每 token 连续的 cos|sin 表（stride 2*half；full
    // /sliding 各一套，含 partial rotary 与 NoPE 语义）；fast_batch：Gemm
    // 允许后端批量快速路径（Metal half-MMA，数值近似）。
    void emit_stack(GraphBuilder& b, bool with_lmhead, int& x_slot,
                    int& u_slot, int& pe_slot, int& fnorm_slot,
                    int& logits_slot, bool record_dev,
                    std::vector<kernels::DeviceView>* views, int bn = 1,
                    const float* rope_f_batch = nullptr,
                    const float* rope_s_batch = nullptr,
                    bool fast_batch = false);
    void build_compute_graph();
    // ---- 批量 prefill 图（图 IR 驱动的多 token 层栈）-------------------
    // 与 body 图共用 emit_stack：按实际组大小 m 懒构建并冻结 kernel 计划
    // （m 变化时重建）；host 执行器执行（CUDA 设备驻留时不启用）。
    static constexpr int kBatchMax = 32;   // 每组 token 上限（= GEMM BN tile）
    bool build_batch_graph(int m);
    // 处理 tokens[t0, t0+m)（m ≤ kBatchMax）的层栈推进（不含末 token logits）。
    // emb_overrides 可为空；非空时 ov[t] 非 nullptr 表示该 token 用注入向量。
    bool graph_forward_batch(const std::vector<int>& tokens, int t0, int m,
                             int pos, const float* const* emb_overrides);
    bool batch_ready_ = false;
    int  batch_m_ = -1;
    int  batch_x_slot_ = -1;
    int  batch_pe_slot_ = -1;
    int  batch_fnorm_slot_ = -1;
    ComputeGraph batch_graph_;            // 批量层栈图（无 LMHead）
    std::vector<float> batch_rope_f_;     // 批量 full 层 RoPE：[m][cos|sin]
    std::vector<float> batch_rope_s_;     // 批量 sliding 层 RoPE：[m][cos|sin]
    std::unique_ptr<kernels::HostGraphExecutor> batch_exec_;
    // CUDA 设备驻留：持久状态初始化、设备图执行器装配、整图录制。
    bool init_device_state();
    bool capture_decode_graph();
    bool freeze_executor_plans();
    bool cuda_decode_active() const {
        return graph_cuda_ready_ && decode_cuda_exec_ != nullptr;
    }
    // 按图执行一次单 token 前向；logits 为空指针时只写到 fnorm 槽。
    // emb_override 非空时（多模态 prefill 注入）用它替换 embedding 行，
    // 且 PLE 词表行按 pad token（0）取（对齐 HF：媒体位 llm_input_ids=pad）。
    bool graph_forward(int token, int pos, float* logits, float* fnorm_out,
                       const float* emb_override = nullptr);
    // 设备驻留路径：embedding/PLE H2D → RoPE/pos 上传 → 设备图执行 → 回拷。
    bool graph_forward_cuda(int token, int pos, float* logits,
                            float* fnorm_out,
                            const float* emb_override = nullptr);

    // 多模态 prefill 注入：emb_row_for / reset_emb_cursor /
    // input_embeddings_consumed 由 ModelBase 统一提供。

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

    // ---- 图 / 执行器 ---------------------------------------------------
    ComputeGraph decode_graph_;   // 单 token：层堆栈 + final norm + LMHead
    ComputeGraph body_graph_;     // 单 token：层堆栈 + final norm（无 LMHead）
    GemmTailHelper tail_;         // 批量 LMHead（n 行 Gemm + softcap）
    std::unique_ptr<kernels::HostGraphExecutor> decode_exec_;
    std::unique_ptr<kernels::HostGraphExecutor> body_exec_;
    // CUDA 设备驻留状态与设备执行器（decode 录制整图；body 逐节点执行）
    duma::StateManager state_;
    std::vector<kernels::DeviceView> decode_dev_views_;
    std::vector<kernels::DeviceView> body_dev_views_;
    std::unique_ptr<kernels::DeviceGraphExecutor> decode_cuda_exec_;
    std::unique_ptr<kernels::DeviceGraphExecutor> body_cuda_exec_;
    bool graph_cuda_ready_ = false;
    int  decode_x_slot_ = -1, decode_pe_slot_ = -1, decode_logits_slot_ = -1;
    int  body_x_slot_ = -1, body_pe_slot_ = -1, body_fnorm_slot_ = -1;

    // RoPE cos/sin 按位置缓存（full 层用 rope_theta + partial rotary，
    // sliding 层用 rope_local_theta 全旋转）
    RopeCache rope_f_, rope_s_;

    float embed_scale_      = 1.f;  // sqrt(hidden)
    float ple_embed_scale_  = 1.f;  // sqrt(ple_dim)
    int   ple_dim_          = 0;    // hidden_size_per_layer_input
    int   hd_f_             = 0;    // full 层 head_dim（global_head_dim）
    int   hd_s_             = 0;    // sliding 层 head_dim
    int   I_max_            = 0;    // 逐层 inter 最大值（缓冲分配用）

    // ---- 多模态（视觉/音频塔）------------------------------------------
    // mm_ 在 parse_config（const）里构建，故为 mutable；
    // 开关与注入状态在 ModelBase（media_enabled_ / pending_emb_）。
    mutable std::unique_ptr<MM> mm_;          // 权重与配置（media_enabled_ 时）
};

} // namespace lhm
