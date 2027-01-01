// Muse Glimmer 1.5 DFlash2 drafter（DFlash2DraftModel）+ 目标特征捕获。
// 数值语义对齐参考实现 z-lab/dflash dflash/model.py：
//
//   inject()        目标模型选定层（target_layers）的输出特征（每 token
//                   L × H_target）逐 token 融合：fc(concat) → hidden_norm，
//                   然后每草稿层 k/v 投影 + per-head k_norm + 位置 RoPE
//                   写入草稿上下文 KV（窗口 cap = sliding_window）；
//   forward_block() 噪声块 [锚点 token, MASK × (n-1)]（绝对位置
//                   [pos, pos+n)）做一次分块前向：块输入 = 目标模型
//                   embed_tokens(block)*emb_scale（drafter 无自有词嵌入），
//                   层内 pre/post 动态分组因果卷积 + qwen3 风格 QK-norm
//                   双向（±window）注意力（上下文 KV 来自融合特征），
//                   返回每位置 vocab logits（目标 lm_head × output_multiplier
//                   → softcap；drafter 无自有输出头）；
//   run_block()     同一前向，另经双码本 selector 输出 SelectorLattice：
//                   每草稿位置 top-k 候选（logits top-k），转移打分
//                   score(c|pred) = unary(c) + Σ_r pred_cb[pred][r] ·
//                   h_proj[r] · succ_cb[c][r]（unary 已折入 transitions），
//                   L2 贪心游走等价于参考 select() 的 argmax 链。
//
// 权重名（转换器归一化后，lmf tensor 表）：
//   assistant.fc.weight                      (H, L * H_target)
//   assistant.hidden_norm.weight             (H,)  plain w
//   assistant.norm.weight                    (H,)  plain w
//   assistant.selector.hidden_projection     (rank, H)
//   assistant.selector.predecessor_codebook  (V, rank)
//   assistant.selector.successor_codebook    (V, rank)
//   assistant.layers.<i>.input_layernorm / post_attention_layernorm
//   assistant.layers.<i>.self_attn.{q,k,v,o}_proj / {q,k}_norm
//   assistant.layers.<i>.mlp.{gate,up,down}_proj
//   assistant.layers.<i>.attention_conv.base_kernel  (2*K*H f32)
//   assistant.layers.<i>.attention_conv.kernel_projection (2*K*groups, H)
//   assistant.layers.<i>.mlp_conv.{base_kernel, kernel_projection}
// 层内 norm 均为 qwen3 plain w RMSNorm（无 Gemma (1+w)）。
//
// 配置 KV（lmf，"assistant.*"，转换器从 drafter config.json 展平）：
//   assistant.arch = "dflash2"、hidden_size、num_hidden_layers、
//   num_attention_heads、num_key_value_heads、head_dim、intermediate_size、
//   vocab_size、block_size、mask_token_id、selector_top_k、selector_rank、
//   conv_kernel_size、conv_group_size、sliding_window、
//   input_embedding_scale、rms_norm_eps、rope_theta、target_layers。
// 约定：特征 = 目标层 target_layers[i] 的输出（捕获层 = target_layers[i]+1，
// size == num_hidden_layers，转换器已校验）。
#pragma once

#include <memory>
#include <vector>

#include "kernels/fused_backend.h"
#include "models/muse-glimmer/muse_glimmer15.h"
#include "speculative/model_hooks.h"

namespace lhm {

struct MuseGlimmer::Spec {
    ModelConfig::AssistantCfg cfg;   // parse_config 填充，init/load 消费

    // 动态分组因果卷积（GroupedDynamicCausalConv）
    struct DynConv {
        int K = 0, G = 0, groups = 0;      // kernel size / group size / 组数
        std::vector<float> base;           // (2, K, H) f32
        WMat proj;                         // (2*K*groups, H)
    };

    // ---- 草稿层权重（qwen3 风格）----
    struct DLayer {
        WMat q, k, v, o, gate, up, down;
        std::vector<float> ln1, ln2;       // plain w RMSNorm（H,）
        std::vector<float> q_norm, k_norm; // per-head plain w（HD,）
        DynConv attn_conv, mlp_conv;
        FBuf k_cache, v_cache;             // 上下文 KV（cap 环形 (cap, KVD)）
    };
    WMat fc, sel_proj, sel_pred_cb, sel_succ_cb;
    std::vector<float> hidden_norm_w, final_norm;   // plain w（H,）
    std::vector<DLayer> layers;

    int H = 0, NH = 0, NK = 0, HD = 0, I = 0, V = 0, KVD = 0, BK = 0;
    int KSEL = 0, RANK = 0, WIN = 0, CAP = 0;
    int H_TARGET = 0;                          // 目标 hidden（= 主模型 hidden）
    int64_t max_ctx = 0;

    RopeCache rope;                            // 草稿层 RoPE 表

    // 上下文 KV 环形缓存状态：覆盖绝对位置 [ctx_base_, ctx_end_)
    int64_t ctx_base_ = 0, ctx_end_ = 0;

    // ---- 设备投影路由 + 共享内存 scratch --------------------------------
    // L2 中性路由（不出现 metal/cuda 符号）：命中设备时 w/x/y 必须位于
    // 已注册共享内存；权重 mmap 由宿主 load_weights 注册，scratch 用 FBuf。
    duma::BackendKind bk_ = duma::BackendKind::Cpu;
    // 块前向 scratch（按最大 BK 行一次分配，跨调用复用，避免每轮注册开销）
    FBuf sx, sh, sc0, sdyn, sq, skv, svb, sattn, sscores, sgu, sob, sm;
    FBuf shid;                          // 批量 lm_head 输入 (BK, H)
    FBuf shout;                         // 批量 lm_head 输出 (BK, V)
    FBuf sfeat;                         // inject 批量特征 (nt, L*H_TARGET)
    FBuf sfused;                        // inject 批量融合特征 (nt, H)
    FBuf srope;                         // inject 批量 RoPE (nt, 2*half)
    FBuf skv_all, svb_all;              // inject 全层 k/v 投影暂存 (L*nt, KVD)
    FBuf sg, sup;                       // 块前向 gate/up gemm 暂存 (n, I)
    FBuf sproj;                         // selector hidden projection 暂存 (n, RANK)

    // 投影原语：先试设备路由，失败落回宿主 CPU（数值一致）。
    // fast_gemm 仅用于 draft logits 的批量 lm_head（近似可接受）。
    void gemv(const WMat& w, const float* x, float* y) const;
    void gemv2(const WMat& w1, const WMat& w2, const float* x,
               float* y1, float* y2) const;
    void gemm(const WMat& w, const float* X, int n, float* Y,
              bool fast = false) const;
    // 逐行精确投影：Y[r] = w @ X[r]，走设备 gemv（fp32 累加，与 verify
    // 的目标 logits 数值一致）。用于 draft lm_head，保证 top-1 不被近似
    // 批量内核改变。device batch 合并提交以摊薄 commit 开销。
    void gemv_rows(const WMat& w, const float* X, int n, float* Y) const;
    // 确保 scratch 容量（按行 / 元素数），容量足够时仅重填、不重新注册。
    static void ensure(FBuf& b, int64_t elems);

    // ---- hooks 适配（L2 只见契约）--------------------------------------
    // 完整类型必须在头文件给出：Spec 由 MuseGlimmer 经 make_unique 构造，
    // 异常清理需要完整成员析构。
    class Backend final : public spec::DFlash2Backend {
    public:
        explicit Backend(Spec* s) : s_(s) {}
        int block_size() const override { return s_->BK; }
        int vocab_size() const override { return s_->V; }
        int mask_token_id() const override {
            return s_->cfg.mask_token_id;
        }
        int target_hidden_size() const override { return s_->H_TARGET; }
        int selector_top_k() const override { return s_->KSEL; }
        const std::vector<int>& target_layers() const override {
            return s_->cfg.target_layers;
        }
        void reset() override { s_->reset_state(); }
        bool inject(const float* features, int n_tokens, int pos) override {
            return s_->inject(features, n_tokens, pos, *s_->host_);
        }
        bool forward_block(const std::vector<int>& block, int pos,
                           std::vector<float>& logits) override {
            return s_->forward_block(block, pos, logits, *s_->host_);
        }
        bool run_block(const std::vector<int>& block, int pos,
                       spec::SelectorLattice& out) override {
            return s_->run_block(block, pos, out, *s_->host_);
        }

    private:
        Spec* s_;
    };

    class Hooks final : public spec::ModelHooks {
    public:
        Hooks(MuseGlimmer* m, Spec* s) : m_(m), s_(s) {}
        spec::DFlash2Backend* dflash2_backend() override {
            return s_->backend.get();
        }
        bool kv_cache_positional_only() const override { return true; }
        int spec_recommended_draft_len() const override { return 3; }
        // 最近一次 forward/forward_all 的 token 在目标层（target_layers）
        // 的输出特征（token-major n × L × hidden；图内 Capture 节点累积，
        // 捕获层 = target_layers[i]+1）。
        bool last_layer_inputs(const std::vector<int>& layer_ids,
                               std::vector<float>& out,
                               int& hidden) const override {
            if (layer_ids != s_->cfg.target_layers) return false;
            const int J = (int)s_->cfg.target_layers.size();
            const int H = s_->H_TARGET;
            out = m_->layer_inputs_;
            hidden = H;
            return J > 0 && H > 0 && out.size() >= (size_t)J * (size_t)H &&
                   out.size() % ((size_t)J * (size_t)H) == 0;
        }

    private:
        MuseGlimmer* m_;
        Spec*        s_;
    };

    const MuseGlimmer* host_ = nullptr;   // 加载期绑定的宿主模型
    std::unique_ptr<Backend> backend;
    std::unique_ptr<Hooks>   hooks;

    void parse_config(const LmfReader& lmf, ModelConfig& c);
    bool init(const ModelConfig& c, const std::string& backend);
    bool load_weights(const LmfReader& lmf, const MuseGlimmer& host);

    // 草稿 KV 每 token 字节数（ctx 预算用，init 前可调）
    int64_t kv_bytes_per_token(const ModelConfig::AssistantCfg& c) const;
    // 运行时额外内存（上下文 KV 环形缓存 + 缓冲）
    int64_t runtime_memory() const;

    // DFlash2 计算原语（Backend 转发到这里；投影经 L2 路由走设备内核，
    // 宿主 CPU 回退复用其 wgemv / 线程池 / 反量化 / embed / lm_head）。
    void reset_state();
    bool inject(const float* features, int n_tokens, int pos,
                const MuseGlimmer& host);
    bool forward_block(const std::vector<int>& block, int pos,
                       std::vector<float>& logits, const MuseGlimmer& host);
    bool run_block(const std::vector<int>& block, int pos,
                   spec::SelectorLattice& out, const MuseGlimmer& host);
    // 块前向核心：输出 post-final-norm 隐状态（forward_block / run_block
    // 共用）。block[0] 为锚点（已提交 token），其余为 MASK。
    bool run_stack(const std::vector<int>& block, int pos,
                   std::vector<float>& hidden_out, const MuseGlimmer& host);
};

} // namespace lhm
