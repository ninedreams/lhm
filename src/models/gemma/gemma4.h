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

class Gemma4 final : public ModelBase, public kernels::Host {
public:
    Gemma4() = default;
    // 析构在 .cpp 中定义：执行器成员为不完整类型。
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

    // 计算图稳定快照（tools/graph_dump + ci/check_graph.py golden）
    std::string dump_compute_graph() const override {
        return graph_ready_ ? decode_graph_.dump() : std::string();
    }

    // Gemma4 对话模板（canonical chat template 简化版，无工具/思考）：
    //   <bos><|turn>user\n{text}<turn|>\n<|turn>model\n
    std::string build_chat_prompt(
        const std::string& user_text) const override;

    int64_t runtime_memory() const override;
    // 每 token KV cache 字节数：非共享 KV 层按各自 head_dim 累加 K/V × f32
    int64_t ctx_kv_bytes_per_token(const ModelConfig& c) const override;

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

    // ---- 计算图 --------------------------------------------------------
    // 图堆栈 emit：decode 图（含 final RMSNorm + LMHead）与 body 图
    //（止于 final RMSNorm，供 forward_all 攒批后走 Gemm 批量尾图）共用。
    void emit_stack(GraphBuilder& b, bool with_lmhead, int& x_slot,
                    int& u_slot, int& pe_slot, int& fnorm_slot,
                    int& logits_slot, bool record_dev,
                    std::vector<kernels::DeviceView>* views);
    void build_compute_graph();
    // CUDA 设备驻留：持久状态初始化、设备图执行器装配、整图录制。
    bool init_device_state();
    bool capture_decode_graph();
    bool freeze_executor_plans();
    bool cuda_decode_active() const {
        return graph_cuda_ready_ && decode_cuda_exec_ != nullptr;
    }
    void build_gemm_tail(int n);
    // 按图执行一次单 token 前向；logits 为空指针时只写到 fnorm 槽
    bool graph_forward(int token, int pos, float* logits, float* fnorm_out);
    // 设备驻留路径：embedding/PLE H2D → RoPE/pos 上传 → 设备图执行 → 回拷。
    bool graph_forward_cuda(int token, int pos, float* logits, float* fnorm_out);
    // 批量 LMHead 尾图：X (n,H) 行主序 → Y (n,vocab)（含 softcap）
    bool graph_lm_head_batch(const float* X, int n, float* Y);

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
    ComputeGraph tail_graph_;     // 批量 LMHead（n 行 Gemm + softcap）
    std::unique_ptr<kernels::HostGraphExecutor> decode_exec_;
    std::unique_ptr<kernels::HostGraphExecutor> body_exec_;
    std::unique_ptr<kernels::HostGraphExecutor> tail_exec_;
    // CUDA 设备驻留状态与设备执行器（decode 录制整图；body 逐节点执行）
    duma::StateManager state_;
    std::vector<kernels::DeviceView> decode_dev_views_;
    std::vector<kernels::DeviceView> body_dev_views_;
    std::unique_ptr<kernels::DeviceGraphExecutor> decode_cuda_exec_;
    std::unique_ptr<kernels::DeviceGraphExecutor> body_cuda_exec_;
    duma::BackendKind host_kind_ = duma::BackendKind::Cpu;
    bool graph_ready_ = false;
    bool graph_cuda_ready_ = false;
    bool graph_dev_failed_ = false;
    int  decode_x_slot_ = -1, decode_pe_slot_ = -1, decode_logits_slot_ = -1;
    int  body_x_slot_ = -1, body_pe_slot_ = -1, body_fnorm_slot_ = -1;
    int  tail_x_slot_ = -1, tail_out_slot_ = -1, tail_n_ = 0;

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
