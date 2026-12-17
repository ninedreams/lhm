// Qwen4 模型（Qwen3.8-Flash-Next，llama.cpp arch "qwen4exp"）。
//
// 参考 llama.cpp 实现（src/models/qwen4exp.cpp + conversion/qwen4exp.py +
// gguf-py tensor_mapping）适配 lhm 架构：
//
//   - 超连接（hyper-connections）：hc_mult 个并行残差流取代所有层 norm
//     与 final norm。每模块 = grouped RMSNorm（(1+w) gamma，逐流）+
//     低秩 down/up 门控混合；块输出经 inject 权重（2*sigmoid）scatter
//     回各流。最终 head mixer 就是输出 norm。
//   - 层组织：linear-attention（Gated DeltaNet，Qwen3-Next 布局
//     in_proj_qkvz / in_proj_ba）与 full-attention（[q|gate] 交织的
//     q_proj + per-head q/k RMSNorm + partial RoPE + sigmoid 输出门），
//     按 layer_types / full_attention_interval 决定。
//   - QSA 稀疏注意力：full-attn 层带 lightning indexer（index_qk_proj +
//     q/k layernorm），按 compress_ratio 分块池化 indexer key，top_k
//     选块 + 保尾，只对选中 cell 做注意力（无 QSA 配置时退化为稠密）。
//   - PLE：单层 n-gram 哈希嵌入替换该层残差流（key/value 投影 + 逐流
//     门 + 膨胀深度可分离因果卷积）。
//   - MoE：softmax router + top-k 专家 + shared expert（sigmoid 门）；
//     n_experts == 0 时为 dense SwiGLU。
//
// 本实现为「盲写」阶段（本机无 Qwen4 权重，网络不可用）：CPU host
// 直算路径（ModelBase wgemv 家族），不走计算图/CUDA/Metal/投机解码，
// 数值语义按 llama.cpp 对齐，待权重到位后按
// docs/qwen4_verify_checklist.md 统一验证。
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "models/model_base.h"
#include "models/thread_pool.h"

namespace lhm {

class Qwen4 final : public ModelBase {
public:
    Qwen4() = default;
    ~Qwen4() override = default;

    // Qwen4 特有超参解析（hyper-connection / indexer / MoE / linear-attn
    // 的 Qwen3-Next 键）；通用键走基类默认。
    ModelConfig parse_config(const LmfReader& lmf) const override;
    bool init(const ModelConfig& cfg, duma::Context& ctx) override;
    bool load_weights(const LmfReader& lmf) override;
    std::vector<float> forward(const std::vector<int>& tokens,
                               int pos) override;
    int vocab_size() const override { return cfg_.vocab_size; }

    // 递推状态（deltanet state/conv 历史 + PLE 卷积历史）快照/回退/
    // 清零：KV cache 按位置覆写无需处理。投机解码暂不支持
    //（supports_speculative 默认 false），但 save/restore 保证语义
    // 完整，供未来启用。
    void save_state() override;
    void restore_state(int accepted) override;
    void reset_state() override;

    int64_t runtime_memory() const override;

private:
    // ---- hyper-connection 模块（attn / ffn / head mixer 共用）--------
    struct HyperConn {
        // grouped RMSNorm gamma：(hidden * hc_mult) 展平，流 s 的
        // hidden 段乘 (1 + w)。加载时保持原始 w（rmsnorm_eps 内置 +1）。
        std::vector<float> norm;          // (H*hc,)
        WMat down;         // (lr, H*hc) 低秩 down 投影
        WMat up;           // (H*hc, lr) 低秩 up 投影
        WMat inject;       // (hc, H*hc) 块输出 scatter 权重（可缺）
        bool has_inject = false;
    };

    struct FullAttn {
        WMat q_proj;   // (n_heads*2*hd, H)：每 head [q | gate] 交织
        WMat k_proj;   // (n_kv_heads*hd, H)
        WMat v_proj;   // (n_kv_heads*hd, H)
        WMat o_proj;   // (H, n_heads*hd)
        std::vector<float> q_norm, k_norm;  // (hd,) Gemma 式 (1+w)
        // KV cache（f32）：(ctx_len, n_kv_heads*hd)
        std::vector<float> k_cache, v_cache;

        // ---- QSA lightning indexer（可选）--------------------------
        int compress_ratio = 0;   // 0 = 稠密注意力
        WMat index_qk_proj;       // (H, n_idx_heads*idx_dim + idx_dim)
        std::vector<float> index_q_norm, index_k_norm;  // (idx_dim,) (1+w)
        // indexer key cache（f32，norm+rope 后）：(ctx_len, idx_dim)
        std::vector<float> idx_k_cache;
    };

    struct DeltaNet {
        // in_proj_qkvz（Qwen3-Next 交织布局）：每 k 组
        // [q(dk) | k(dk) | v(rep*dv) | z(rep*dv)]。perm 把输出通道
        // 映射到权重行；qkv 通道序 = [q_all | k_all | v_all]，z 单列。
        WMat qkvz;                 // (2*nk*dk + 2*nv*dv, H) 原始行序
        WMat qkv;                  // qwen3.5 风格备选：(C, H)
        WMat z;                    // (nv*dv, H)
        std::vector<int32_t> perm; // 输出通道 c → qkvz 权重行
        bool interleaved = false;  // true: qkvz 交织布局
        WMat ba;                   // (2*nv, H)：[beta(nv) | alpha(nv)]
        WMat b_sep, a_sep;         // 备选：beta / alpha 分离（各 (nv, H)）
        WMat out_proj;             // (H, nv*dv)
        std::vector<float> conv_w; // (C, kw) 通道序对齐 qkv 输出
        std::vector<float> gnorm;  // (dv,)
        std::vector<float> a_log;  // (nv,)
        std::vector<float> dt_bias;  // (nv,)
        // 运行状态
        std::vector<float> state;      // (nv, dk, dv)
        std::vector<float> conv_hist;  // (kw-1, C)
    };

    // ---- PLE（单层）---------------------------------------------------
    struct Ple {
        WMat key;         // (hc*H, ple_head_dim*n_heads)
        WMat value;       // (H, ple_head_dim*n_heads)
        std::vector<float> norm_key, norm_query, norm_conv; // (H*hc,) (1+w)
        std::vector<float> conv_w;  // (kw,) 每通道独立（hc*H 通道）
        // 运行状态：膨胀因果卷积历史 ((kw-1)*dilation, hc*H)
        std::vector<float> conv_hist;
    };

    // ---- MoE / dense FFN ----------------------------------------------
    struct Moe {
        WMat router;          // (n_experts, H)
        // 专家权重（3D 张量按专家切片）：fused gate_up（2*ffn 行）
        // 或独立 gate/up。行布局 [gate | up] 各半。
        WMat gate_up_exps;    // (n_experts*2*ffn, H)（fused 时）
        WMat gate_exps;       // (n_experts*ffn, H)（独立时）
        WMat up_exps;
        WMat down_exps;       // (n_experts*ffn, H)?? 见 load（转置注意）
        // shared expert
        WMat sh_gate_up;      // (2*ffn_sh, H)
        WMat sh_gate, sh_up, sh_down;
        std::vector<float> sh_gate_v;  // (H,) shared expert 门（1D 小张量）
    };
    struct DenseFfn {
        WMat gate, up, down;
    };

    struct Layer {
        bool full_attn = false;
        bool is_ple    = false;
        FullAttn fa;
        DeltaNet dn;
        Ple ple;
        bool moe = false;
        Moe moe_w;
        DenseFfn ffn;
        HyperConn hc_attn, hc_ffn;
    };

    // ---- 权重加载辅助 ---------------------------------------------------
    // 多候选名查找（HF 命名随版本漂移；盲写阶段宁可列表长一点）。
    WMat find_any(const LmfReader& lmf,
                  std::initializer_list<const char*> names) const;
    bool load_f32vec_any(const LmfReader& lmf,
                         std::initializer_list<const char*> names,
                         std::vector<float>& out) const;
    static bool load_i64vec(const LmfReader& lmf, const std::string& name,
                            std::vector<int64_t>& out);
    bool load_hc(const LmfReader& lmf, const std::string& p, HyperConn& h);
    bool load_full_attn(const LmfReader& lmf, const std::string& p, Layer& L);
    bool load_deltanet(const LmfReader& lmf, const std::string& p, Layer& L);
    bool load_ple(const LmfReader& lmf, const std::string& p, Layer& L);
    bool load_moe(const LmfReader& lmf, const std::string& p, Layer& L);
    bool load_dense_ffn(const LmfReader& lmf, const std::string& p, Layer& L);
    void load_ple_global(const LmfReader& lmf);
    // layer_types 数组一致性校验 + QSA compress ratios 赋值
    void apply_layer_types(const LmfReader& lmf);

    // ---- 前向步骤 -------------------------------------------------------
    // hyper-connection：norm+低秩混合。返回混合后的块输入 (H,) 与
    // scatter 权重 (hc,)。
    void hc_mix(const HyperConn& hc, const float* res_hc, float* mixed,
                float* inject_w) const;
    // res[s] += block_out * inject_w[s]（in-place 更新 res_hc）
    void hc_combine(float* res_hc, const float* block_out,
                    const float* inject_w) const;
    // full-attn 单 token 步（含 QSA 选 cell / 稠密两条路径）
    void full_attn_step(int li, const float* x, int pos, float* out);
    // QSA cell 选择（indexer 打分 → 块池化 top-k → 选中 cell 列表）。
    // 非_const：写 idx_k_cache。
    void qsa_select(FullAttn& A, const float* x, int pos, int ratio,
                    int n_cells, std::vector<int>& sel);
    // Gated DeltaNet 单 token 步（Qwen4：sigmoid z 门）
    void deltanet_step(int li, const float* x, float* out);
    // PLE 单 token 步：返回替换后的新残差流 (H*hc,)
    void ple_step(int li, int token, int pos, const float* res_hc,
                  float* out);
    // FFN（MoE 或 dense SwiGLU）单 token 步
    void ffn_step(int li, const float* x, float* out);
    void dense_ffn_step(const DenseFfn& F, const float* x, float* out);
    void moe_step(const Moe& M, const float* x, float* out);
    // 单 token 全层堆栈（无 LMHead），out = head mixer 输出 (H,)
    void stack_step(int token, int pos, float* out);
    // RoPE 表（按位置缓存）
    void ensure_rope(int p);
    void ensure_idx_rope(int p);

    // ---- 运行状态 -------------------------------------------------------
    std::vector<Layer> layers_;
    WMat embed_;                        // (vocab, H)
    WMat lm_head_;                      // (vocab, H)
    HyperConn hc_head_;                 // 最终 mixer（= 输出 norm）
    // PLE 全局表与哈希常量（lmf 内 int64 张量直读）
    WMat ple_embd_;                     // (ple_head_dim, n_rows)
    float ple_embd_scale_ = 1.f;
    std::vector<int64_t> ple_multipliers_, ple_head_offsets_,
        ple_head_vocab_sizes_;
    int ple_ngram_   = 0;
    int ple_per_gram_ = 0;

    // token 历史（PLE n-gram 哈希用；按位置记录，reset 清 -1）
    std::vector<int> tok_hist_;

    // RoPE 缓存
    int rope_p_ = -1;
    std::vector<float> rope_cos_, rope_sin_;
    int idx_p_ = -1;
    std::vector<float> idx_cos_, idx_sin_;   // indexer rope

    // 递推状态快照（save/restore；KV cache 按位置覆写无需快照）
    struct Snapshot {
        std::vector<float> dn_state, dn_conv, ple_conv;
    };
    std::vector<Snapshot> snap_;

    // scratch（避免每 token 分配；跨层/跨 token 复用，均在 init 一次
    // 分配或首次使用时按需 assign）
    mutable std::vector<float> buf_x_, buf_res_, buf_mixed_, buf_block_;
    mutable std::vector<float> buf_xn_, buf_gate_, buf_emb_;
    mutable std::vector<float> buf_lo_, buf_inject_;
    mutable std::vector<float> buf_attn_q2_, buf_attn_k_, buf_attn_v_,
        buf_attn_o_, buf_scores_;
    mutable std::vector<float> buf_idx_, buf_pool_, buf_pscore_;
    mutable std::vector<float> buf_dn_qkv_, buf_dn_z_, buf_dn_ba_,
        buf_dn_out_;
    mutable std::vector<float> buf_ple_gated_, buf_ple_kn_, buf_ple_qn_,
        buf_ple_norm_, buf_ple_key_, buf_ple_val_;
    mutable std::vector<float> buf_gu_, buf_probs_, buf_eout_, buf_sgu_,
        buf_sout_;
};

} // namespace lhm
