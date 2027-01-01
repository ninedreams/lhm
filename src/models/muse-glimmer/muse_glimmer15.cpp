// Muse Glimmer 1.5 文本模型实现（语义参考 llama.cpp
// src/models/muse-glimmer.cpp 与 conversion/muse_glimmer.py）。
//
// 执行路径与 Qwen3.5 / Gemma4 / Qwen4 同一套：load 期 emit 计算图 IR
// （decode / body / 批量 LMHead 尾图），HostGraphExecutor + 注册式 kernel
// 执行；无手写逐层 forward 后备。层内全部数值算子来自 lhm::ops / duma::ref。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>

#include "common/log.h"
#include "duma/reference_ops.h"
#include "graph/graph_ir.h"
#include "kernels/kernel_caps.h"
#include "kernels/fused_backend.h"
#include "kernels/kernel_call.h"
#include "models/ops/ops.h"
#include "models/ops/ext_ops.h"
#include "models/muse-glimmer/muse_glimmer15.h"
#include "models/muse-glimmer/muse_glimmer_mm.h"
#include "models/muse-glimmer/muse_glimmer_spec.h"

namespace lhm {

MuseGlimmer::MuseGlimmer() : mm_(std::make_unique<MM>()) {}
MuseGlimmer::~MuseGlimmer() = default;

// ---------------------------------------------------------------------------
// 配置解析（lmf KV 键 = "model.<config.json key>"，text_config 已展平）
// ---------------------------------------------------------------------------
ModelConfig MuseGlimmer::parse_config(const LmfReader& lmf) const {
    ModelConfig c = Model::parse_config(lmf);   // 通用键（hidden/layers/...）
    int64_t v = 0;
    double  d = 0;
    if (lmf.get_int("model.sliding_window", v)) c.sliding_window = (int)v;
    if (lmf.get_float("model.post_norm_eps", d)) c.post_norm_eps = d;
    if (lmf.get_float("model.qk_scale_factor", d)) c.qk_scale_factor = d;
    if (lmf.get_float("model.output_multiplier", d))
        c.output_multiplier = d;
    if (lmf.get_float("model.final_logit_softcapping", d))
        c.final_logit_softcapping = d;
    // layer_types（ARRAY_STRING）：[Local, Local, Local, Global] 循环。
    // parse_config 与 init 在同一实例上先后调用，暂存成员供 init 消费。
    layer_types_.clear();
    for (const auto& kv : lmf.kv()) {
        if (kv.key != "model.layer_types") continue;
        layer_types_ = kv.as;
        break;
    }
    // 多模态配置（vision.* / processor_config.json 资产）
    if (!mm_) mm_ = std::make_unique<MM>();
    mm_->parse_config(lmf, c.hidden_size);
    // DFlash2 drafter 配置（assistant.*；无 drafter 时 c.assistant.present
    // 保持 false，投机钩子不启用）
    if (!spec_) spec_ = std::make_unique<Spec>();
    spec_->parse_config(lmf, c);
    return c;
}

// ---------------------------------------------------------------------------
// init：配置校验 + 每层 KV cache + RoPE 表（sliding 旋转 / full 恒等）
// ---------------------------------------------------------------------------
bool MuseGlimmer::init(const ModelConfig& cfg, const std::string& backend) {
    cfg_ = cfg;
    const duma::BackendKind kind = probe_backend(backend, "muse_glimmer");
    const auto& cap = kernels::cap(kind);
    if (!cap.available) {
        LHM_ERROR("muse_glimmer::init: 后端 '{}' 不可用", backend);
        return false;
    }
    if (cap.device_resident) {
        LHM_ERROR("muse_glimmer::init: 后端 '{}' 是设备驻留路径，Muse Glimmer "
                  "尚未提供设备执行器（host 内核无法读显存权重）；请改用 "
                  "-device cpu 或 -device metal", backend);
        return false;
    }

    const ModelConfig& c = cfg_;
    const auto bad = [&](const std::string& why) {
        LHM_ERROR("muse_glimmer::init: 配置非法 -> {} "
                  "(hidden={} layers={} heads={} kv_heads={} head_dim={} "
                  "inter={} vocab={} window={} post_eps={})",
                  why, c.hidden_size, c.n_layers, c.n_heads, c.n_kv_heads,
                  c.head_dim, c.intermediate_size, c.vocab_size,
                  c.sliding_window, c.post_norm_eps);
        return false;
    };
    if (c.hidden_size <= 0 || c.n_layers <= 0 || c.n_heads <= 0 ||
        c.n_kv_heads <= 0 || c.head_dim <= 0 || c.intermediate_size <= 0 ||
        c.vocab_size <= 0)
        return bad("hidden/layers/heads/kv_heads/head_dim/inter/vocab "
                   "必须为正");
    if (c.n_heads % c.n_kv_heads != 0)
        return bad("n_heads 必须是 n_kv_heads 的整数倍（GQA 分组）");
    if (c.head_dim > ops::kMaxHeadDim)
        return bad("head_dim 超过 kernel 上限 " +
                   std::to_string(ops::kMaxHeadDim));
    if (c.head_dim % 2 != 0)
        return bad("head_dim 必须为偶数（rotate_half RoPE）");
    if (c.max_ctx <= 0) return bad("max_ctx 必须为正");
    if (c.sliding_window <= 0) return bad("sliding_window 必须为正");
    if (c.rope_theta <= 0.0) return bad("rope_theta 必须为正");
    if (c.post_norm_eps <= 0.0) return bad("post_norm_eps 必须为正");
    if (c.output_multiplier <= 0.0) return bad("output_multiplier 必须为正");
    if (c.rms_eps <= 0.0) return bad("rms_norm_eps 必须为正");

    const int H  = c.hidden_size;
    const int nh = c.n_heads;
    const int nk = c.n_kv_heads;
    const int hd = c.head_dim;
    const int nL = c.n_layers;
    const int64_t ctx_len = c.max_ctx;

    layers_.resize((size_t)nL);
    int n_full = 0;
    for (int li = 0; li < nL; ++li) {
        Layer& L = layers_[(size_t)li];
        // layer_types 显式给出优先；缺失按 [Local, Local, Local, Global]
        //（li % 4 == 3 为 full）推导。
        std::string lt;
        if ((int)layer_types_.size() == nL)
            lt = layer_types_[(size_t)li];
        else
            lt = ((li + 1) % 4 == 0) ? "full_attention"
                                     : "sliding_attention";
        L.full_attn = lt.rfind("full", 0) == 0;
        if (L.full_attn) ++n_full;
        L.hd     = hd;
        L.nh     = nh;
        L.nk     = nk;
        L.kv_dim = nk * hd;
        L.inter  = c.intermediate_size;
        // 所有层都有独立 KV cache（无跨层共享），按位置覆写。
        L.k_cache.assign((size_t)(ctx_len * L.kv_dim), 0.f);
        L.v_cache.assign((size_t)(ctx_len * L.kv_dim), 0.f);
    }

    // embd 无权重 RMSNorm：用全 1 权重 + plain 语义等价于无仿射
    input_norm_.assign((size_t)H, 1.f);

    // RoPE 表：sliding 层按位置刷新（theta = rope_theta，全 hd 旋转）；
    // full 层 NoPE → 恒等表（cos=1 / sin=0）。
    rope_.configure(hd / 2, hd, (float)c.rope_theta);
    rope_cos_none_.assign((size_t)(hd / 2), 1.f);
    rope_sin_none_.assign((size_t)(hd / 2), 0.f);

    LHM_INFO("muse_glimmer::init: {} layers ({} full / {} sliding), "
             "hidden={} heads={}/{} head_dim={} inter={} window={}",
             nL, n_full, nL - n_full, H, nh, nk, hd, c.intermediate_size,
             c.sliding_window);
    // DFlash2 drafter（lmf 带 assistant.* 时启用：草稿 KV + RoPE 表）
    if (c.assistant.present) {
        if (!spec_) spec_ = std::make_unique<Spec>();
        if (!spec_->init(c, backend)) return false;
    }
    // 多模态能力声明（-multimodal 且 lmf 带视觉塔时启用）
    configure_media_caps();
    return true;
}

// ---------------------------------------------------------------------------
// 权重加载（tensor 名 = HF 展平名：model.language_model.* → model.*）
// ---------------------------------------------------------------------------
bool MuseGlimmer::load_weights(const LmfReader& lmf) {
    const ModelConfig& c = cfg_;
    const int H  = c.hidden_size;
    const int nL = c.n_layers;
    const int nh = c.n_heads;
    const int nk = c.n_kv_heads;
    const int hd = c.head_dim;

    register_weight_mmap(lmf);

    embed_ = find_wmat(lmf, "model.embed_tokens.weight");
    if (embed_.rows < c.vocab_size || embed_.cols != H) {
        LHM_ERROR("muse_glimmer: embed_tokens 尺寸不符 ({}x{}, 期望 {}x{})",
                  embed_.rows, embed_.cols, c.vocab_size, H);
        return false;
    }
    embed_.rows = c.vocab_size;

    // tie_word_embeddings=false：独立 lm_head（(vocab, hidden)）
    lm_head_ = find_wmat(lmf, "lm_head.weight");
    if (lm_head_.rows == 0 && c.tie_embeddings) lm_head_ = embed_;
    if (lm_head_.rows != c.vocab_size || lm_head_.cols != H) {
        LHM_ERROR("muse_glimmer: lm_head 尺寸不符 ({}x{}, 期望 {}x{})",
                  lm_head_.rows, lm_head_.cols, c.vocab_size, H);
        return false;
    }

    if (!load_f32vec(lmf, "model.norm.weight", final_norm_) ||
        (int)final_norm_.size() != H) {
        LHM_ERROR("muse_glimmer: model.norm.weight 缺失或尺寸不符");
        return false;
    }

    for (int li = 0; li < nL; ++li) {
        Layer& L = layers_[(size_t)li];
        const std::string p = "model.layers." + std::to_string(li) + ".";

        // ---- 四个层内 norm（HF 原始权重，图内 plus_one=(1+w)）----------
        if (!load_f32vec(lmf, p + "input_layernorm.weight", L.input_ln) ||
            !load_f32vec(lmf, p + "post_attention_layernorm.weight",
                         L.post_attn_ln) ||
            !load_f32vec(lmf, p + "pre_feedforward_layernorm.weight",
                         L.pre_ff_ln) ||
            !load_f32vec(lmf, p + "post_feedforward_layernorm.weight",
                         L.post_ff_ln)) {
            LHM_ERROR("muse_glimmer: {} 层内 norm 缺失", p);
            return false;
        }
        if ((int)L.input_ln.size() != H || (int)L.post_attn_ln.size() != H ||
            (int)L.pre_ff_ln.size() != H || (int)L.post_ff_ln.size() != H) {
            LHM_ERROR("muse_glimmer: {} 层内 norm 尺寸不符", p);
            return false;
        }

        // ---- attention 投影 --------------------------------------------
        const std::string q = p + "self_attn.";
        L.q_proj    = find_wmat(lmf, q + "q_proj.weight");
        L.k_proj    = find_wmat(lmf, q + "k_proj.weight");
        L.v_proj    = find_wmat(lmf, q + "v_proj.weight");
        L.o_proj    = find_wmat(lmf, q + "o_proj.weight");
        L.attn_gate = find_wmat(lmf, q + "gate_proj.weight");
        if (L.q_proj.rows != (int64_t)nh * hd || L.q_proj.cols != H ||
            L.k_proj.rows != (int64_t)nk * hd || L.k_proj.cols != H ||
            L.v_proj.rows != (int64_t)nk * hd || L.v_proj.cols != H ||
            L.o_proj.rows != H || L.o_proj.cols != (int64_t)nh * hd ||
            L.attn_gate.rows != (int64_t)nh * hd || L.attn_gate.cols != H) {
            LHM_ERROR("muse_glimmer: {} attention 投影尺寸不符 "
                      "(q {}x{} k {}x{} v {}x{} o {}x{} gate {}x{})",
                      p, L.q_proj.rows, L.q_proj.cols, L.k_proj.rows,
                      L.k_proj.cols, L.v_proj.rows, L.v_proj.cols,
                      L.o_proj.rows, L.o_proj.cols, L.attn_gate.rows,
                      L.attn_gate.cols);
            return false;
        }

        // ---- QK-norm（转换器合成；缺失时按 qk_scale_factor 现场生成）----
        if (!load_f32vec(lmf, q + "q_norm.weight", L.q_norm) ||
            (int)L.q_norm.size() != hd) {
            const float qs = c.qk_scale_factor > 0.0
                                 ? (float)c.qk_scale_factor
                                 : 1.f;
            L.q_norm.assign((size_t)hd, qs);
        }
        if (!load_f32vec(lmf, q + "k_norm.weight", L.k_norm) ||
            (int)L.k_norm.size() != hd) {
            L.k_norm.assign((size_t)hd, 1.f);
        }

        // ---- SwiGLU MLP -------------------------------------------------
        L.mlp_gate = find_wmat(lmf, p + "mlp.gate_proj.weight");
        L.mlp_up   = find_wmat(lmf, p + "mlp.up_proj.weight");
        L.mlp_down = find_wmat(lmf, p + "mlp.down_proj.weight");
        if (L.mlp_gate.rows != L.inter || L.mlp_gate.cols != H ||
            L.mlp_up.rows != L.inter || L.mlp_up.cols != H ||
            L.mlp_down.rows != H || L.mlp_down.cols != L.inter) {
            LHM_ERROR("muse_glimmer: {} mlp 尺寸不符 (gate {}x{} up {}x{} "
                      "down {}x{}, 期望 inter={})",
                      p, L.mlp_gate.rows, L.mlp_gate.cols, L.mlp_up.rows,
                      L.mlp_up.cols, L.mlp_down.rows, L.mlp_down.cols,
                      L.inter);
            return false;
        }
    }

    // ---- 多模态视觉塔（-multimodal 且 lmf 带视觉塔时加载）--------------
    configure_media_caps();
    if (media_enabled_) {
        if (!mm_ || !mm_->load_weights(lmf, *this)) {
            LHM_ERROR("muse_glimmer: 多模态权重加载失败");
            return false;
        }
        LHM_INFO("muse_glimmer: 多模态已启用 (vision={})",
                 mm_->has_vision);
    }

    // ---- DFlash2 drafter 权重（assistant.*；带配置必须带权重）----------
    if (cfg_.assistant.present) {
        if (!spec_) spec_ = std::make_unique<Spec>();
        if (spec_->layers.empty() && !spec_->init(cfg_, "")) return false;
        if (!spec_->load_weights(lmf, *this)) {
            LHM_ERROR("muse_glimmer: drafter (assistant.*) 权重加载失败");
            return false;
        }
    }

    build_compute_graph();
    if (!graph_ready_) {
        LHM_ERROR("muse_glimmer::load_weights: 计算图构建失败");
        return false;
    }
    if (host_kind_ == duma::BackendKind::Metal && graph_ready_) {
        // 顺序预读填充页缓存 + warmup forward 编译 Metal pipeline
        (void)lmf.prefetch_page_cache();
        const auto t0 = std::chrono::steady_clock::now();
        (void)forward(std::vector<int>{1}, 0);
        LHM_INFO("muse_glimmer: metal warmup forward {:.1f} ms",
                 std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0).count());
    }
    return true;
}

// ---------------------------------------------------------------------------
// 计算图 emit：decode 图（含 LMHead）与 body 图（止于 final norm）
//
// 节点序列（每层）：
//   RMSNorm(in) → Gemv q/k/v + Gemv gate → AttentionDecode{q,k,v,gate}
//   → Gemv o → RMSNorm(post_attn) → ResidualAdd →
//   RMSNorm(pre_ff) → Gemv2(gate,up) → SwiGLU → Gemv down →
//   RMSNorm(post_ff) → ResidualAdd
// ---------------------------------------------------------------------------
void MuseGlimmer::emit_stack(GraphBuilder& b, bool with_lmhead, int& x_slot,
                             int& fnorm_slot, int& logits_slot, int bn,
                             const float* rope_batch,
                             const float* rope_none_batch, bool fast_batch,
                             std::vector<int>* cap_slots) {
    const ModelConfig& c = cfg_;
    const int H    = c.hidden_size;
    const int nL   = c.n_layers;
    const float eps      = (float)c.rms_eps;
    const float post_eps = (float)c.post_norm_eps;
    const float kq_scale = 1.f / std::sqrt((float)c.head_dim);
    // 一次推进的 token 数：nt==1 走单 token 语义（Gemv/Gemv2），nt>1 走
    // 批量（槽位按 token 行连续、投影走 Gemm）。
    const int nt = bn > 0 ? bn : 1;

    // 目标层特征捕获映射：层号 -> target_layers 条目序号
    std::vector<int> cap_of_layer;
    if (cap_slots) {
        cap_slots->assign(c.assistant.target_layers.size(), -1);
        cap_of_layer.assign((size_t)nL, -1);
        for (int j = 0; j < (int)c.assistant.target_layers.size(); ++j) {
            const int tl = c.assistant.target_layers[(size_t)j];
            // 参考语义（dflash extract_context_feature，offset=1）：特征 =
            // 目标层 tl 的输出 = 层 tl+1 的入口残差流。
            const int cl = tl + 1;
            if (cl >= 0 && cl < nL) cap_of_layer[(size_t)cl] = j;
        }
    }

    auto emit = [&](OpType op, std::vector<int> in, std::vector<int> out,
                    Attrs a, StateRef st = {}) {
        b.add_node(op, std::move(in), std::move(out), std::move(a), st);
    };
    auto mat = [](const WeightRef& w, const WeightRef* w2 = nullptr) {
        return MatAttrs{&w, w2, (uint32_t)w.rows, (uint32_t)w.cols, 0};
    };
    auto mat_batch = [&](const WeightRef& w) {
        MatAttrs m{&w, nullptr, (uint32_t)w.rows, (uint32_t)w.cols, nt};
        m.fast_batch = fast_batch;
        return m;
    };
    // 权重投影：单 token 走 Gemv（与 decode 图逐位一致），批量走 Gemm。
    auto emit_proj = [&](const WeightRef& w, int in_slot, int out_slot) {
        if (nt == 1)
            emit(OpType::Gemv, {in_slot}, {out_slot}, mat(w));
        else
            emit(OpType::Gemm, {in_slot}, {out_slot}, mat_batch(w));
    };
    auto norm_plus = [&](const std::vector<float>& w, int n, float e) {
        NormAttrs a;
        a.n = n; a.eps = e; a.weight = w.data(); a.plus_one = true;
        a.rows = nt;
        return a;
    };
    auto norm_plain = [&](const std::vector<float>& w, int n, float e) {
        NormAttrs a;
        a.n = n; a.eps = e; a.weight = w.data(); a.plus_one = false;
        a.rows = nt;
        return a;
    };

    // ---- 输入槽：embedding 行（外部输入，nt 行连续）→ 无权重 RMSNorm ----
    int emb = b.alloc((size_t)H * nt);
    b.mark_external_input(emb);
    x_slot = emb;
    int x = b.alloc((size_t)H * nt);
    emit(OpType::RMSNorm, {emb}, {x}, norm_plain(input_norm_, H, eps));

    for (int li = 0; li < nL; ++li) {
        Layer& L = layers_[(size_t)li];
        const int hd     = L.hd;
        const int nh     = L.nh;
        const int nk     = L.nk;
        const int kv_dim = L.kv_dim;
        const int I      = L.inter;
        const int lhalf  = hd / 2;

        // ---- 目标层输入特征捕获（DFlash2 出口）--------------------------
        // 在层入口（残差流进入本层前）拷贝 x 到持久槽位。
        if (!cap_of_layer.empty() && cap_of_layer[(size_t)li] >= 0) {
            const int j = cap_of_layer[(size_t)li];
            const int cs = b.alloc((size_t)H * nt);
            ext::CaptureParams cp;
            cp.rows = nt;
            cp.elems = H;
            b.add_extension(ext::kExtCapture, {x}, {cs}, &cp);
            (*cap_slots)[(size_t)j] = cs;
        }

        // ---- pre-attention norm（plus_one=(1+w)）----------------------
        int h = b.alloc((size_t)H * nt);
        emit(OpType::RMSNorm, {x}, {h}, norm_plus(L.input_ln, H, eps));

        // ---- attention 投影（gate 与 q 同宽，作用在 pre-attn hidden h）--
        int q = b.alloc((size_t)nh * hd * nt);
        emit_proj(L.q_proj, h, q);
        int k = b.alloc((size_t)kv_dim * nt);
        emit_proj(L.k_proj, h, k);
        int v = b.alloc((size_t)kv_dim * nt);
        emit_proj(L.v_proj, h, v);
        int gate = b.alloc((size_t)nh * hd * nt);
        emit_proj(L.attn_gate, h, gate);

        int attn_o = b.alloc((size_t)nh * hd * nt);
        {
            AttnAttrs ap;
            ap.NH = nh; ap.NK = nk; ap.HD = hd; ap.half = lhalf;
            ap.scale = kq_scale;          // 1/sqrt(head_dim)
            ap.eps   = eps;               // QK-norm eps = rms_norm_eps
            ap.q_norm_w = L.q_norm.data();
            ap.k_norm_w = L.k_norm.data();
            ap.k_cache  = L.k_cache.data();
            ap.v_cache  = L.v_cache.data();
            ap.n        = nt;
            // sliding 层：旋转 RoPE；full 层：NoPE 恒等表。
            // 批量（nt>1）：节点表按 token 连续（stride 2*half：cos|sin）。
            if (nt == 1) {
                ap.rope_cos = L.full_attn ? rope_cos_none_.data()
                                          : rope_.cos();
                ap.rope_sin = L.full_attn ? rope_sin_none_.data()
                                          : rope_.sin();
            } else {
                const float* base = L.full_attn ? rope_none_batch
                                                : rope_batch;
                ap.rope_cos = base;
                ap.rope_sin = base ? base + lhalf : nullptr;
            }
            ap.window   = L.full_attn ? 0 : c.sliding_window;
            ap.softcap  = 0.f;
            ap.q_gate   = false;    // 无 [q|gate] 交织投影
            ap.plain_norm = true;   // Q/K norm 为 plain w
            ap.v_norm   = false;    // V 无 norm
            ap.write_kv = true;
            ap.out_gate = true;     // sigmoid(gate) * attn_out
            StateRef st{(uint32_t)li, StateKind::KVCache,
                        (int64_t)c.max_ctx * kv_dim};
            emit(OpType::AttentionDecode, {q, k, v, gate}, {attn_o}, ap, st);
        }
        int ob = b.alloc((size_t)H * nt);
        emit_proj(L.o_proj, attn_o, ob);
        emit(OpType::RMSNorm, {ob}, {ob},
             norm_plus(L.post_attn_ln, H, post_eps));
        emit(OpType::ResidualAdd, {x, ob}, {x}, ElemAttrs{H * nt});

        // ---- SwiGLU FFN -------------------------------------------------
        int h2 = b.alloc((size_t)H * nt);
        emit(OpType::RMSNorm, {x}, {h2}, norm_plus(L.pre_ff_ln, H, eps));
        int ob2;
        if (nt == 1) {
            // 单 token：融合 Gemv2 + 单槽 SiLU 乘积（与旧图逐位一致）
            int gu = b.alloc((size_t)2 * I);
            emit(OpType::Gemv2, {h2}, {gu}, mat(L.mlp_gate, &L.mlp_up));
            emit(OpType::SwiGLU, {gu}, {gu}, ElemAttrs{I});
            ob2 = b.alloc((size_t)H);
            emit(OpType::Gemv, {gu}, {ob2}, mat(L.mlp_down));
        } else {
            // 批量：两个 Gemm（gate/up 分槽）+ 两输入 SwiGLU
            int g  = b.alloc((size_t)I * nt);
            int up = b.alloc((size_t)I * nt);
            emit(OpType::Gemm, {h2}, {g}, mat_batch(L.mlp_gate));
            emit(OpType::Gemm, {h2}, {up}, mat_batch(L.mlp_up));
            emit(OpType::SwiGLU, {g, up}, {g}, ElemAttrs{I * nt});
            ob2 = b.alloc((size_t)H * nt);
            emit(OpType::Gemm, {g}, {ob2}, mat_batch(L.mlp_down));
        }
        emit(OpType::RMSNorm, {ob2}, {ob2},
             norm_plus(L.post_ff_ln, H, post_eps));
        emit(OpType::ResidualAdd, {x, ob2}, {x}, ElemAttrs{H * nt});
    }

    // ---- final norm（plain w）+ LMHead（logit_scale → softcap）-------
    int fnorm = b.alloc((size_t)H * nt);
    emit(OpType::RMSNorm, {x}, {fnorm}, norm_plain(final_norm_, H, eps));
    fnorm_slot = fnorm;
    logits_slot = -1;
    if (with_lmhead) {
        MatAttrs m = mat(lm_head_);
        m.softcap = (float)c.final_logit_softcapping;
        m.logit_scale = (float)c.output_multiplier;
        const int logits = b.alloc((size_t)c.vocab_size);
        emit(OpType::LMHead, {fnorm}, {logits}, m);
        logits_slot = logits;
    }
}

} // namespace lhm

namespace lhm {

// ---------------------------------------------------------------------------
// 计算图构建（唯一执行路径）
// ---------------------------------------------------------------------------
void MuseGlimmer::build_compute_graph() {
    graph_ready_ = false;
    // drafter 就绪时三张图都带目标层特征捕获节点（DFlash2 出口）
    const bool want_cap = cfg_.assistant.present && spec_ &&
                          !spec_->layers.empty();

    // decode 图（层堆栈 + final norm + LMHead）
    {
        ComputeGraph& g = decode_graph_;
        g.clear();
        GraphBuilder b(g);
        int x = -1, fn = -1, lg = -1;
        emit_stack(b, /*with_lmhead=*/true, x, fn, lg, 1, nullptr, nullptr,
                   false, want_cap ? &decode_cap_slots_ : nullptr);
        if (!b.finalize(false)) {
            LHM_ERROR("muse_glimmer: decode 图 finalize 失败: {}", b.error());
            return;
        }
        decode_x_slot_      = x;
        decode_logits_slot_ = lg;
        LHM_INFO("muse_glimmer: decode 图 {} 节点 / {} 槽", g.num_nodes(),
                 g.pool().num_slots());
    }

    // body 图（无 LMHead，止于 final norm；forward_all 攒批走批量尾图）
    {
        ComputeGraph& g = body_graph_;
        g.clear();
        GraphBuilder b(g);
        int x = -1, fn = -1, lg = -1;
        emit_stack(b, /*with_lmhead=*/false, x, fn, lg, 1, nullptr, nullptr,
                   false, want_cap ? &body_cap_slots_ : nullptr);
        if (!b.finalize(false)) {
            LHM_ERROR("muse_glimmer: body 图 finalize 失败: {}", b.error());
            return;
        }
        body_x_slot_     = x;
        body_fnorm_slot_ = fn;
        LHM_INFO("muse_glimmer: body 图 {} 节点 / {} 槽", g.num_nodes(),
                 g.pool().num_slots());
    }

    host_kind_ = select_host_kind();
    decode_exec_ = std::make_unique<kernels::HostGraphExecutor>(
        *this, host_kind_, cfg_.max_ctx, &graph_dev_failed_);
    body_exec_ = std::make_unique<kernels::HostGraphExecutor>(
        *this, host_kind_, cfg_.max_ctx, &graph_dev_failed_);
    // 批量 prefill 图共用 host 执行器（按组大小懒建，见 build_batch_graph）
    batch_exec_ = std::make_unique<kernels::HostGraphExecutor>(
        *this, host_kind_, cfg_.max_ctx, &graph_dev_failed_);
    tail_.configure(lm_head_, cfg_.hidden_size, cfg_.vocab_size,
                    (float)cfg_.final_logit_softcapping,
                    (float)cfg_.output_multiplier,
                    std::make_unique<kernels::HostGraphExecutor>(
                        *this, host_kind_, cfg_.max_ctx, &graph_dev_failed_),
                    "muse_glimmer");
    if (!decode_exec_->freeze_plan(decode_graph_) ||
        !body_exec_->freeze_plan(body_graph_)) {
        LHM_ERROR("muse_glimmer: kernel 计划冻结失败（后端 {}）",
                  (int)host_kind_);
        return;
    }
    graph_ready_ = decode_graph_.num_nodes() > 0;
    LHM_INFO("muse_glimmer: 执行后端={}",
             host_kind_ == duma::BackendKind::Metal ? "metal" : "cpu");
}

// ---------------------------------------------------------------------------
// 批量 prefill 图（图 IR 驱动的多 token 层栈）
//
// 与 decode/body 图共用 emit_stack（bn=m）：槽位按 token 行连续、投影走
// Gemm（Metal 可走 half-MMA 快速路径）、AttentionDecode attrs.n=m 依序
// 推进并写 KV cache。host 执行器执行。
// ---------------------------------------------------------------------------
bool MuseGlimmer::build_batch_graph(int m) {
    if (m <= 0 || m > kBatchMax || !batch_exec_) return false;
    if (batch_ready_ && batch_m_ == m) return true;
    batch_ready_ = false;
    batch_x_slot_ = -1;
    batch_fnorm_slot_ = -1;
    batch_m_ = -1;
    const int hd = cfg_.head_dim;
    const int lhalf = hd / 2;
    if (lhalf <= 0) return false;
    // 批量 RoPE 表：sliding 层按 pos 逐 token 填充（执行前刷新内容，指针
    // 稳定）；full 层 NoPE 恒等表（cos=1, sin=0）。
    batch_rope_.assign((size_t)m * 2 * (size_t)lhalf, 0.f);
    batch_rope_none_.assign((size_t)m * 2 * (size_t)lhalf, 0.f);
    for (int t = 0; t < m; ++t) {
        float* base = batch_rope_none_.data() + (size_t)t * 2 * (size_t)lhalf;
        for (int j = 0; j < lhalf; ++j) {
            base[j] = 1.f;
            base[(size_t)lhalf + (size_t)j] = 0.f;
        }
    }
    ComputeGraph& g = batch_graph_;
    g.clear();
    GraphBuilder b(g);
    int x = -1, fn = -1, lg = -1;
    const bool want_cap = cfg_.assistant.present && spec_ &&
                          !spec_->layers.empty();
    emit_stack(b, /*with_lmhead=*/false, x, fn, lg, m, batch_rope_.data(),
               batch_rope_none_.data(), /*fast_batch=*/true,
               want_cap ? &batch_cap_slots_ : nullptr);
    if (!b.finalize(false)) {
        LHM_ERROR("muse_glimmer: batch_graph finalize 失败 (m={}): {}", m,
                  b.error());
        return false;
    }
    if (!batch_exec_->freeze_plan(g, nullptr)) {
        LHM_WARN("muse_glimmer: batch_graph kernel 计划冻结失败 (m={})，"
                 "批量 prefill 走逐 token 路径", m);
        return false;
    }
    batch_x_slot_ = x;
    batch_fnorm_slot_ = fn;
    batch_m_ = m;
    batch_ready_ = g.num_nodes() > 0;
    LHM_INFO("muse_glimmer: batch_graph 批量 prefill 图就绪 (m={}, {} 节点 / "
             "{} 槽)", m, g.num_nodes(), g.pool().num_slots());
    return batch_ready_;
}

// ---------------------------------------------------------------------------
// 目标层特征捕获（DFlash2 出口）：图执行后读 Capture 槽位，token-major
// [t][j][H] 追加到 layer_inputs_。forward/forward_all 入口清空累积。
// ---------------------------------------------------------------------------
void MuseGlimmer::add_capture_rows(ComputeGraph& g,
                                      const std::vector<int>& slots,
                                      int rows) {
    if (slots.empty() || rows <= 0) return;
    const int J = (int)slots.size();
    const int H = cfg_.hidden_size;
    for (int j = 0; j < J; ++j)
        if (slots[(size_t)j] < 0) return;   // 捕获图未就绪，跳过
    const size_t base = layer_inputs_.size();
    layer_inputs_.resize(base + (size_t)rows * (size_t)J * (size_t)H);
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < J; ++j) {
            const float* src =
                g.pool().ptr(slots[(size_t)j]) + (size_t)r * (size_t)H;
            float* dst = layer_inputs_.data() + base +
                         ((size_t)r * (size_t)J + (size_t)j) * (size_t)H;
            std::memcpy(dst, src, sizeof(float) * (size_t)H);
        }
    }
}

bool MuseGlimmer::graph_forward_batch(const std::vector<int>& tokens, int t0,
                                      int m, int pos,
                                      const float* const* emb_overrides) {
    if (!batch_exec_) return false;
    if (!build_batch_graph(m)) return false;
    const ModelConfig& c = cfg_;
    const int H = c.hidden_size;
    const int lhalf = c.head_dim / 2;
    float* xp = batch_graph_.pool().ptr(batch_x_slot_);
    if (!xp) return false;
    for (int t = 0; t < m; ++t) {
        float* dst = xp + (size_t)t * (size_t)H;
        const float* ov = emb_overrides ? emb_overrides[t] : nullptr;
        if (ov) {
            std::memcpy(dst, ov, sizeof(float) * (size_t)H);
        } else {
            dequant_row(embed_, tokens[(size_t)t0 + t], dst);
        }
    }
    // 每 token 的滑动层 RoPE 表（[t][cos(lhalf)|sin(lhalf)]）
    for (int t = 0; t < m; ++t) {
        ensure_rope(pos + t);
        float* base = batch_rope_.data() + (size_t)t * 2 * (size_t)lhalf;
        std::memcpy(base, rope_.cos(), sizeof(float) * (size_t)lhalf);
        std::memcpy(base + lhalf, rope_.sin(), sizeof(float) * (size_t)lhalf);
    }
    ExecContext ctx;
    ctx.pos = pos;
    graph_dev_failed_ = false;
    if (!batch_graph_.execute(*batch_exec_, ctx)) return false;
    if (graph_dev_failed_) {
        graph_dev_failed_ = false;
        LHM_ERROR("muse_glimmer: 批量图 kernel 执行失败（后端 {}）",
                  (int)host_kind_);
        return false;
    }
    add_capture_rows(batch_graph_, batch_cap_slots_, m);
    return true;
}

// ---------------------------------------------------------------------------
// forward
// ---------------------------------------------------------------------------
void MuseGlimmer::ensure_rope(int pos) {
    rope_.ensure(pos);
}

bool MuseGlimmer::graph_forward(int token, int pos, float* logits,
                                float* fnorm_out, const float* emb_override) {
    const ModelConfig& c = cfg_;
    if (!graph_ready_ || !decode_exec_ || !body_exec_) return false;
    if (token < 0 || token >= c.vocab_size || pos < 0 || pos >= c.max_ctx)
        return false;
    ComputeGraph& g = logits ? decode_graph_ : body_graph_;
    const int x_slot = logits ? decode_x_slot_ : body_x_slot_;
    auto& exec = logits ? decode_exec_ : body_exec_;
    if (x_slot < 0) return false;

    float* x_ptr = g.pool().ptr(x_slot);
    if (!x_ptr) return false;
    if (emb_override) {
        std::memcpy(x_ptr, emb_override,
                    sizeof(float) * (size_t)c.hidden_size);
    } else {
        dequant_row(embed_, token, x_ptr);
    }
    ensure_rope(pos);

    ExecContext ctx;
    ctx.token      = token;
    ctx.pos        = pos;
    ctx.rope_cos   = rope_.cos();
    ctx.rope_sin   = rope_.sin();
    ctx.logits     = logits;
    ctx.vocab_size = c.vocab_size;

    graph_dev_failed_ = false;
    if (!g.execute(*exec, ctx)) return false;
    if (graph_dev_failed_) {
        graph_dev_failed_ = false;
        LHM_ERROR("muse_glimmer: 图 kernel 执行失败（后端 {}）",
                  (int)host_kind_);
        return false;
    }
    add_capture_rows(g, logits ? decode_cap_slots_ : body_cap_slots_, 1);
    if (!logits && fnorm_out) {
        std::memcpy(fnorm_out, g.pool().ptr(body_fnorm_slot_),
                    sizeof(float) * (size_t)c.hidden_size);
    }
    return true;
}

std::vector<float> MuseGlimmer::forward(const std::vector<int>& tokens,
                                        int pos) {
    const ModelConfig& c = cfg_;
    LHM_TRACE("muse_glimmer::forward: {} tokens @ pos {} (backend={})",
              tokens.size(), pos,
              host_kind_ == duma::BackendKind::Metal ? "metal" : "cpu");
    // 多模态注入状态复位（span 相对本次 tokens 下标）
    reset_emb_cursor();
    // 目标层特征捕获复位：layer_inputs_ 只保留本次 forward 的 token
    layer_inputs_.clear();
    const bool has_emb = !pending_emb_.empty();
    // 批量 prefill：前缀 token 按组走批量层栈图（投影走 Gemm，Metal 可走
    // half-MMA 快速路径摊薄权重读取），末 token 仍走 decode 图算 logits。
    // 前缀 < 8 token 或位置越界时走原逐 token 路径；批量图建图失败整段
    // 回退逐 token，不推进任何状态。
    constexpr size_t kBatchMinPrefix = 8;
    if (batch_exec_ && tokens.size() > kBatchMinPrefix) {
        const int n = (int)tokens.size();
        bool in_range = true;
        for (int i = 0; i < n; ++i) {
            const int tok = tokens[(size_t)i];
            if (tok < 0 || tok >= c.vocab_size || pos + i >= c.max_ctx) {
                in_range = false;
                break;
            }
        }
        if (in_range) {
            const int prefix = n - 1;
            if (build_batch_graph(std::min(kBatchMax, prefix))) {
                for (int t0 = 0; t0 < prefix; t0 += kBatchMax) {
                    const int m = std::min(kBatchMax, prefix - t0);
                    const float* ovs[kBatchMax];
                    for (int i = 0; i < m; ++i)
                        ovs[i] = has_emb ? emb_row_for(t0 + i) : nullptr;
                    if (!graph_forward_batch(tokens, t0, m, pos + t0, ovs)) {
                        LHM_ERROR("muse_glimmer::forward: 批量 prefill 失败 "
                                  "@pos {}", pos + t0);
                        return {};
                    }
                }
                std::vector<float> out((size_t)c.vocab_size);
                const float* ov = has_emb ? emb_row_for(n - 1) : nullptr;
                if (!graph_forward(tokens.back(), pos + n - 1, out.data(),
                                   nullptr, ov)) {
                    LHM_ERROR("muse_glimmer::forward: token {} @pos {} "
                              "图执行失败", tokens.back(), pos + n - 1);
                    return {};
                }
                if (has_emb && !input_embeddings_consumed("muse_glimmer"))
                    return {};
                return out;
            }
        }
    }
    std::vector<float> logits = forward_tokens(
        tokens, pos, "muse_glimmer", [&](int tok, int p, float* out) {
            const float* ov =
                has_emb ? emb_row_for(p - pos) : nullptr;
            return graph_forward(tok, p, out, nullptr, ov);
        });
    if (logits.empty()) return logits;
    if (has_emb && !input_embeddings_consumed("muse_glimmer")) return {};
    return logits;
}

std::vector<float> MuseGlimmer::forward_all(const std::vector<int>& tokens,
                                            int pos, int n_last) {
    const ModelConfig& c = cfg_;
    const int n = (int)tokens.size();
    std::vector<float> logits;
    if (n <= 0 || n_last <= 0 || n_last > n) return logits;
    if (!graph_ready_) {
        LHM_ERROR("muse_glimmer::forward_all: 计算图未构建，无法执行");
        return logits;
    }
    LHM_DEBUG("muse_glimmer::forward_all: verify {} tokens @ pos {} "
              "(n_last={})", n, pos, n_last);
    // 目标层特征捕获复位：layer_inputs_ 只保留本次 forward_all 的 token
    layer_inputs_.clear();

    const int first = n - n_last;
    const int V = c.vocab_size, H = c.hidden_size;
    // 投机 verify 快速路径：层栈一次走批量图（n 行共享权重读取），
    // LMHead 在 Metal 上优先用多 token 内核一次投影（fp32 累加，4.2ms vs
    // 逐行 gemv 11ms），失败回退逐行精确 Metal gemv 一批提交。padding 到
    // 4 的倍数使 draft 长度微调时复用同一张批量图。
    // padding 行写入的尾部 KV 位置在未来会被 committed token 覆写，因果掩码
    // 屏蔽未提交位置；layer_inputs_ 前 n 行即本批候选的真实特征。
    const int m_pad = std::min(kBatchMax, ((n + 3) / 4) * 4);
    if (batch_exec_ && n <= kBatchMax && pos >= 0 &&
        pos + m_pad <= c.max_ctx &&
        build_batch_graph(m_pad)) {
        std::vector<int> toks(tokens.begin(), tokens.begin() + n);
        toks.resize((size_t)m_pad, tokens.back());
        if (!graph_forward_batch(toks, 0, m_pad, pos, nullptr)) {
            LHM_ERROR("muse_glimmer::forward_all: 批量 verify 层栈失败 @pos {}",
                      pos);
            return {};
        }
        const float* bfn = batch_graph_.pool().ptr(batch_fnorm_slot_);
        if (!bfn) return {};
        if (host_kind_ == duma::BackendKind::Metal) {
            if ((int64_t)verify_x_.size() < (int64_t)n_last * H)
                verify_x_.assign((size_t)n_last * H, 0.f);
            if ((int64_t)verify_y_.size() < (int64_t)n_last * V)
                verify_y_.assign((size_t)n_last * V, 0.f);
            std::memcpy(verify_x_.data(), bfn + (size_t)first * H,
                        sizeof(float) * (size_t)n_last * H);
            kernels::Call gc;
            gc.backend = host_kind_;
            gc.host = this;
            if (n_last >= 2 &&
                kernels::gemm_route(gc, lm_head_, verify_x_.data(), n_last,
                                    verify_y_.data(), /*fast=*/true)) {
                // 已走多 token 内核
            } else {
                kernels::begin_projection_batch();
                for (int r = 0; r < n_last; ++r)
                    kernels::gemv_route(
                        gc, lm_head_, verify_x_.data() + (size_t)r * H,
                        verify_y_.data() + (size_t)r * V);
                kernels::end_projection_batch();
            }
            logits.resize((size_t)n_last * V);
            const float mult = (float)c.output_multiplier;
            const float cap = (float)c.final_logit_softcapping;
            const float* yp = verify_y_.data();
            float* lg = logits.data();
            parallel_for((int64_t)n_last * V, 65536,
                         [&](int64_t i0, int64_t i1) {
                for (int64_t i = i0; i < i1; ++i)
                    lg[i] = duma::ref::softcap(yp[i] * mult, cap);
            });
            return logits;
        }
        std::vector<float> fnorms((size_t)n_last * H);
        std::memcpy(fnorms.data(), bfn + (size_t)first * H,
                    sizeof(float) * (size_t)n_last * H);
        logits.resize((size_t)n_last * V);
        ExecContext tctx;
        tctx.rope_cos = rope_.cos();
        tctx.rope_sin = rope_.sin();
        if (!tail_.run(fnorms.data(), n_last, logits.data(), tctx,
                       &graph_dev_failed_)) {
            LHM_ERROR("muse_glimmer::forward_all: 批量 LMHead 尾图失败");
            return {};
        }
        return logits;
    }

    // 回退路径：逐 token 走 body 图推进 KV cache；尾部 n_last 个 token 的
    // final-norm 行攒成 (n_last, H) 后由批量尾图一次投影。
    std::vector<float> fnorms((size_t)n_last * c.hidden_size);
    for (int t = 0; t < n; ++t) {
        const int rel = t - first;
        float* row = rel >= 0
                         ? fnorms.data() + (size_t)rel * c.hidden_size
                         : nullptr;
        if (!graph_forward(tokens[(size_t)t], pos + t, nullptr, row)) {
            LHM_ERROR("muse_glimmer::forward_all: token {} @pos {} 图执行失败",
                      tokens[(size_t)t], pos + t);
            return {};
        }
    }
    logits.resize((size_t)n_last * c.vocab_size);
    ExecContext tail_ctx;
    tail_ctx.rope_cos = rope_.cos();
    tail_ctx.rope_sin = rope_.sin();
    if (!tail_.run(fnorms.data(), n_last, logits.data(), tail_ctx,
                   &graph_dev_failed_)) {
        LHM_ERROR("muse_glimmer::forward_all: 批量 LMHead 尾图失败");
        return {};
    }
    return logits;
}

bool MuseGlimmer::supports_speculative() const {
    if (kernels::device_resident(kernels::selected())) return false;
    if (!graph_ready_ || !body_exec_ || !tail_.ready() ||
        !body_exec_->plan_ready())
        return false;
    return snapshot_safe_all(body_graph_, host_kind_);
}

// ---------------------------------------------------------------------------
// L2 投机钩子（DFlash2）：lmf 带 assistant.* 且权重加载成功时提供
// ---------------------------------------------------------------------------
spec::ModelHooks* MuseGlimmer::spec_hooks() {
    if (!spec_) return nullptr;
    return spec_->hooks.get();   // 未加载时为 nullptr（钩子不可用）
}

// ---------------------------------------------------------------------------
// 多模态能力与编码（能力声明表 + prefill 注入在 ModelBase；本类只声明
// Muse Glimmer 的媒体能力并把编码委托给 MM）-------------------------------
// ---------------------------------------------------------------------------
void MuseGlimmer::configure_media_caps() {
    // 能力开关：-multimodal 且 lmf 带视觉塔时启用
    media_enabled_ = cfg_.multimodal && mm_ && mm_->has_vision;
    if (!mm_) return;
    using K = media::ContentPart::Kind;
    declare_media(K::Image, mm_->has_vision, "<|patch|>",
                  "<|image_start|>", "<|image_end|>");
    // 视频 prompt 含逐组时间戳/分隔符，由 build_media_prompt 展开多 span；
    // placeholder/prefix/suffix 仅作能力声明占位。
    declare_media(K::Video, mm_->has_vision, "<|video|>",
                  "<|vid_start|>", "<|vid_end|>");
    declare_media(K::Audio, false, nullptr, nullptr, nullptr);
    declare_max_media_parts(4);
}

int MuseGlimmer::media_token_count(const media::ContentPart& part) const {
    if (!media_enabled_ || !mm_) return -1;
    using K = media::ContentPart::Kind;
    if (part.kind == K::Image)
        return mm_->image_token_count(part.image());
    if (part.kind == K::Video)
        return mm_->video_token_count(part.video());
    return -1;
}

bool MuseGlimmer::build_media_prompt(const media::ContentPart& part,
                                     MediaPrompt& out) const {
    if (!media_enabled_ || !mm_) return false;
    using K = media::ContentPart::Kind;
    if (part.kind == K::Video)
        return mm_->build_video_prompt(part.video(), out);
    // 图片：<|image_start|> + <|patch|>×N + <|image_end|>（单 span）
    return Model::build_media_prompt(part, out);
}

bool MuseGlimmer::encode_media_part(const media::ContentPart& p,
                                    std::vector<float>& out) {
    if (!media_enabled_ || !mm_) return false;
    using K = media::ContentPart::Kind;
    if (p.kind == K::Image)
        return mm_->encode_image(p.image(), out, *this);
    if (p.kind == K::Video)
        return mm_->encode_video(p.video(), out, *this);
    return false;
}

// ---------------------------------------------------------------------------
// runtime memory
// ---------------------------------------------------------------------------
int64_t MuseGlimmer::runtime_memory() const {
    const auto f32bytes = [](const auto& v) -> int64_t {
        return (int64_t)v.size() * (int64_t)sizeof(float);
    };
    int64_t bytes = f32bytes(final_norm_) + f32bytes(input_norm_);
    for (const auto& L : layers_) {
        bytes += f32bytes(L.input_ln) + f32bytes(L.post_attn_ln);
        bytes += f32bytes(L.pre_ff_ln) + f32bytes(L.post_ff_ln);
        bytes += f32bytes(L.q_norm) + f32bytes(L.k_norm);
        bytes += f32bytes(L.k_cache) + f32bytes(L.v_cache);
    }
    const auto graph_bytes = [](const ComputeGraph& g) -> int64_t {
        return (int64_t)g.pool().total_elems() * (int64_t)sizeof(float);
    };
    bytes += graph_bytes(decode_graph_) + graph_bytes(body_graph_) +
             graph_bytes(batch_graph_) + graph_bytes(tail_.graph());
    bytes += (int64_t)rope_.bytes() +
             f32bytes(rope_cos_none_) + f32bytes(rope_sin_none_) +
             f32bytes(batch_rope_) + f32bytes(batch_rope_none_);
    // DFlash2 drafter 运行时内存（草稿 KV / 缓冲）
    if (spec_) bytes += spec_->runtime_memory();
    return bytes;
}

int64_t MuseGlimmer::ctx_kv_bytes_per_token(const ModelConfig& c) const {
    if (c.n_layers <= 0 || c.n_kv_heads <= 0 || c.head_dim <= 0) return 0;
    // 所有层独立 KV cache（f32），每 token K + V 各一条
    int64_t bytes = (int64_t)c.n_layers * 2 * (int64_t)c.n_kv_heads *
                    (int64_t)c.head_dim * (int64_t)sizeof(float);
    // DFlash2 drafter 草稿 KV（按位置覆写，与主栈同规模核算）
    if (c.assistant.present) {
        bytes += (int64_t)c.assistant.layers * 2 *
                 (int64_t)c.assistant.kv_heads *
                 (int64_t)c.assistant.head_dim * (int64_t)sizeof(float);
    }
    return bytes;
}

} // namespace lhm

namespace lhm {

namespace {

// ATEM 协议流式过滤器。生成提示结束于 "<|start|>assistant"，模型后续输出
// 一条或多条消息：" to=<recipient><|message|>{content}<|eom|>"，回合最后
// 一条以 <|eot|> 结束。本过滤器剥离协议标记，并按 recipient 决定可见性：
//   - 默认（think 关闭）：to=self 的私有推理隐藏，to=user / commentary 显示；
//   - think 开启：所有 recipient 的正文都显示（仍剥离协议标记）。
// 无 to= 的头部（"<|start|>assistant<|message|>"）按 user 处理。
class AtemFilter final : public Model::StreamFilter {
public:
    explicit AtemFilter(bool show_reasoning)
        : show_reasoning_(show_reasoning) {}

    std::string feed(const std::string& piece) override {
        buf_ += piece;
        return drain(/*final_flush=*/false);
    }

    std::string flush() override {
        std::string out = drain(/*final_flush=*/true);
        // 残余缓冲：正文状态下按普通文本输出（截断在协议标记前缀上时
        // 也不丢正文），头部/不可见段丢弃。
        if (in_body_ && visible()) out += buf_;
        buf_.clear();
        header_.clear();
        return out;
    }

private:
    static constexpr int kNumMarkers = 4;

    static const char* marker(int k) {
        switch (k) {
        case 0: return "<|start|>";
        case 1: return "<|message|>";
        case 2: return "<|eom|>";
        default: return "<|eot|>";
        }
    }

    struct Hit {
        size_t pos;
        size_t len;
        int    kind;
    };

    static Hit find_next(const std::string& s) {
        Hit best{std::string::npos, 0, -1};
        for (int k = 0; k < kNumMarkers; ++k) {
            const std::string m(marker(k));
            const size_t p = s.find(m);
            if (p != std::string::npos &&
                (best.pos == std::string::npos || p < best.pos))
                best = {p, m.size(), k};
        }
        return best;
    }

    // 末尾可能是一个未收全的协议标记前缀：返回需要保留的字节数。
    static size_t partial_suffix_len(const std::string& s) {
        size_t keep = 0;
        for (int k = 0; k < kNumMarkers; ++k) {
            const std::string m(marker(k));
            const size_t n = std::min(m.size() - 1, s.size());
            for (size_t l = n; l > 0; --l) {
                if (s.compare(s.size() - l, l, m, 0, l) == 0) {
                    keep = std::max(keep, l);
                    break;
                }
            }
        }
        return keep;
    }

    static std::string parse_recipient(const std::string& header) {
        const size_t p = header.find("to=");
        if (p == std::string::npos) return "user";
        size_t b = p + 3;
        if (b < header.size() && (header[b] == '"' || header[b] == '\'')) ++b;
        size_t e = b;
        while (e < header.size()) {
            const char ch = header[e];
            if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' ||
                ch == ',' || ch == '"' || ch == '\'')
                break;
            ++e;
        }
        if (e == b) return "user";
        return header.substr(b, e - b);
    }

    bool visible() const {
        if (show_reasoning_) return true;
        return recipient_ != "self";
    }

    void emit_text(const std::string& t, std::string& out) {
        if (t.empty()) return;
        if (in_body_) {
            if (visible()) out += t;
        } else {
            header_ += t;   // 头部（"assistant to=self"）不输出
        }
    }

    void handle_marker(int kind) {
        if (kind == 0) {          // <|start|>
            in_body_ = false;
            header_.clear();
            recipient_ = "user";
        } else if (kind == 1) {   // <|message|>
            recipient_ = parse_recipient(header_);
            header_.clear();
            in_body_ = true;
        } else {                  // <|eom|> / <|eot|>
            in_body_ = false;
            header_.clear();
            recipient_ = "user";
        }
    }

    std::string drain(bool final_flush) {
        std::string out;
        for (;;) {
            const Hit h = find_next(buf_);
            if (h.pos == std::string::npos) {
                if (final_flush) break;
                const size_t keep = partial_suffix_len(buf_);
                const size_t n = buf_.size() - keep;
                emit_text(buf_.substr(0, n), out);
                buf_ = buf_.substr(n);
                break;
            }
            if (h.pos > 0) emit_text(buf_.substr(0, h.pos), out);
            buf_.erase(0, h.pos + h.len);
            handle_marker(h.kind);
        }
        return out;
    }

    bool        show_reasoning_ = false;
    std::string buf_;
    std::string header_;
    std::string recipient_ = "user";
    bool        in_body_ = false;
};

} // namespace

// ---------------------------------------------------------------------------
// chat 模板（Muse Glimmer 1.5 ATEM 协议的简化版：无 tools / response_format）
// ---------------------------------------------------------------------------
// 官方 chat_template.jinja 渲染结果（messages = [user]）：
//   <|begin_of_text|><|start|>system<|message|>
//   You are an open source large language model trained by Meta
//   Superintelligence Labs\n\n
//   Knowledge cutoff: 2026-02-28.\n\n
//   Current date: <YYYY-MM-DD>.\n\n
//   Reasoning strength: 512.\n\n
//   Use the appropriate recipient for each message: ...\n\n
//   # Valid recipients: "self", "commentary", "user".
//   <|eot|><|start|>user<|message|>{text}<|eot|><|start|>assistant
std::string MuseGlimmer::build_chat_prompt(
    const std::string& user_text) const {
    std::string date;
    {
        std::time_t t = std::time(nullptr);
        std::tm       tm{};
        if (localtime_r(&t, &tm) != nullptr) {
            char buf[32];
            if (std::strftime(buf, sizeof(buf), "%Y-%m-%d", &tm) > 0)
                date = buf;
        }
    }
    std::string sys =
        "You are an open source large language model trained by Meta "
        "Superintelligence Labs";
    sys += "\n\nKnowledge cutoff: 2026-02-28.";
    if (!date.empty()) sys += "\n\nCurrent date: " + date + ".";
    // reasoning_effort 缺省 xhigh → reasoning_effort_map['xhigh'] = 512
    sys += "\n\nReasoning strength: 512.";
    sys += "\n\nUse the appropriate recipient for each message:\n\n"
           "- \"self\": private reasoning and tool planning.\n"
           "- \"commentary\": user-visible intermediate updates while the "
           "assistant will continue working, including messages sent to the "
           "user before or between tool calls.\n"
           "- \"user\": messages that end the assistant turn, such as a "
           "completed response or clarification question that waits for the "
           "user's reply; do not use for pre-tool updates or partial "
           "responses.\n\n"
           "# Valid recipients: \"self\", \"commentary\", \"user\".";
    std::string p = "<|begin_of_text|><|start|>system<|message|>";
    p += sys;
    p += "<|eot|><|start|>user<|message|>";
    p += user_text;
    p += "<|eot|><|start|>assistant";
    return p;
}

std::unique_ptr<Model::StreamFilter>
MuseGlimmer::create_stream_filter() const {
    return std::make_unique<AtemFilter>(think_on_);
}

} // namespace lhm
