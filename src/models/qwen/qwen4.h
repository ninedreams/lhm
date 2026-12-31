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
// 执行路径：计算图（唯一执行路径，与 Qwen3.5/Gemma4 同一套 Host 执行
// 器与 kernel 表）。层内数值流水全部是图节点：HcMix / HcCombine /
// AttentionDecode|QsaAttn|DeltaNetStep / MoeFfn / PleStep / LMHead。
// 模型层只负责每 token 的外部输入（embedding 广播到 hc 流、PLE 的
// n-gram 哈希行 gather）与状态（KV cache / deltanet state / conv 历史）。
// 数值语义按 llama.cpp 对齐；本机无 Qwen4 权重，代码先落地、测试待
// 权重到位后按 docs/qwen4_verify_checklist.md 验证。
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "duma/kernel_table.h"
#include "graph/graph_ir.h"
#include "kernels/graph_exec.h"
#include "kernels/kernel_host.h"
#include "models/model_base.h"
#include "models/ops/ext_ops.h"
#include "models/thread_pool.h"

namespace lhm {

class Qwen4 final : public ModelBase {
public:
    Qwen4() = default;
    // 析构在 .cpp 中定义：执行器成员为不完整类型。
    ~Qwen4() override;

    // Qwen4 特有超参解析（hyper-connection / indexer / MoE / linear-attn
    // 的 Qwen3-Next 键）；通用键走基类默认。
    ModelConfig parse_config(const LmfReader& lmf) const override;
    bool init(const ModelConfig& cfg, const std::string& backend) override;
    bool load_weights(const LmfReader& lmf) override;
    std::vector<float> forward(const std::vector<int>& tokens,
                               int pos) override;
    int vocab_size() const override { return cfg_.vocab_size; }

    // chat 模板 / think（官方 Qwen4-35B-A3B 模板，含 Reasoning effort 系统段）
    bool supports_think() const override { return true; }
    std::string build_chat_prompt(const std::string& user_text) const override;
    // -think 关闭时过滤思考段，只输出最终答复
    std::unique_ptr<StreamFilter> create_stream_filter() const override;

    // 递推状态（deltanet state/conv 历史 + PLE 卷积历史）快照/回退/
    // 清零：KV cache 按位置覆写无需处理。投机解码暂不支持（无
    // forward_all 批量 verify，supports_speculative 保持基类默认 false），
    // 但 save/restore 保证语义完整，供未来启用。
    void save_state() override;
    void restore_state(int accepted) override;
    void reset_state() override;

    int64_t runtime_memory() const override;
    // 每 token KV cache 字节数：full-attn 层 K/V + 可选 indexer key cache
    int64_t ctx_kv_bytes_per_token(const ModelConfig& c) const override;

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
        Moe moe_w;
        DenseFfn ffn;
        HyperConn hc_attn, hc_ffn;
    };

    // ---- 权重加载辅助 ---------------------------------------------------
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

    // ---- 计算图（唯一执行路径）------------------------------------------
    // bn：一次推进的 token 数（批量 prefill 图）。bn==1 走单 token 语义
    //（Gemv/Gemv2，与 decode/body 图逐位一致）；bn>1 时槽位按 token 行
    // 连续（残差流块 [t][hc][H]）、投影改用 Gemm、AttentionDecode/
    // QsaAttn/DeltaNetStep attrs.n=bn、Hc/PLE/MoE 扩展算子 rows=bn。
    // rope_batch / idx_rope_batch：bn>1 时每 token 连续的 cos|sin 表
    //（stride 2*half / 2*(idm/2)），由模型每次执行前按 pos..pos+bn-1 填充。
    // fast_batch：Gemm 允许后端批量快速路径（Metal half-MMA，数值近似）。
    void emit_stack(GraphBuilder& b, bool with_lmhead, int& res_slot,
                    int& ple_emb_slot, int& out_slot, int& logits_slot,
                    int bn = 1, const float* rope_batch = nullptr,
                    const float* idx_rope_batch = nullptr,
                    bool fast_batch = false);
    void build_compute_graph();
    // 按图执行一次单 token 前向；logits 为空时只算到 head mixer 输出
    bool graph_forward(int token, int pos, float* logits, float* out);
    // ---- 批量 prefill 图（图 IR 驱动的多 token 层栈）-------------------
    // 与 body 图共用 emit_stack：按实际组大小 m 懒构建并冻结 kernel 计划
    //（m 变化时重建）；host 执行器执行。
    static constexpr int kBatchMax = 32;   // 每组 token 上限（= GEMM BN tile）
    bool build_batch_graph(int m);
    // 处理 tokens[t0, t0+m)（m ≤ kBatchMax）的层栈推进（不含末 token logits）。
    bool graph_forward_batch(const std::vector<int>& tokens, int t0, int m,
                             int pos);
    bool batch_ready_ = false;
    int  batch_m_ = -1;
    int  batch_res_slot_ = -1;
    int  batch_ple_slot_ = -1;
    int  batch_out_slot_ = -1;
    ComputeGraph batch_graph_;          // 批量层栈图（无 LMHead）
    std::vector<float> batch_rope_;      // 批量主 RoPE：[m][cos|sin]
    std::vector<float> batch_idx_rope_;  // 批量 indexer RoPE：[m][cos|sin]
    std::unique_ptr<kernels::HostGraphExecutor> batch_exec_;
    // PLE 的 n-gram 哈希行 gather（图外输入准备：按 token 历史算行号，
    // 从 per-layer embedding 表取行并乘 ple 缩放）
    void fill_ple_emb(int token, int pos, float* emb) const;
    // RoPE 表（按位置缓存）
    void ensure_rope(int p);
    void ensure_idx_rope(int p);

    // ---- 运行状态 -------------------------------------------------------
    std::vector<Layer> layers_;
    // 计算图 / 执行器（body 图止于 head mixer，decode 图多一个 LMHead）
    ComputeGraph body_graph_, decode_graph_;
    std::unique_ptr<kernels::HostGraphExecutor> body_exec_, decode_exec_;
    const ComputeGraph* main_decode_graph() const override {
        return graph_ready_ ? &decode_graph_ : nullptr;
    }
    int  body_res_slot_ = -1, body_emb_slot_ = -1, body_out_slot_ = -1;
    int  decode_res_slot_ = -1, decode_emb_slot_ = -1, decode_logits_slot_ = -1;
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

    // RoPE 缓存（主注意力 + indexer 各一套）
    RopeCache rope_, idx_rope_;
    ext::RopePair idx_rope_pair_{};  // 图内 QSA 节点每 token 读取的 indexer RoPE 表

    // 递推状态快照（save/restore；KV cache 按位置覆写无需快照）
    struct Snapshot {
        std::vector<float> dn_state, dn_conv, ple_conv;
    };
    std::vector<Snapshot> snap_;

};

} // namespace lhm
