// Gemma4 —— 数值对齐 HF transformers / vLLM / llama.cpp 的实现
//（参考 llama.cpp src/models/gemma4.cpp 与 vLLM gemma4.py 交叉验证，
// 按 lhm 项目结构重写：ModelBase 零拷贝权重 + 多线程 gemv + lhm::ops）。
//
// 单 token 数值流水（Gemma4-E2B-it 已验证张量布局）：
//   1. emb = embed_tokens[tok] * sqrt(hidden)（normalizer）
//   2. PLE 预计算（hidden_size_per_layer_input = ple_dim，n 层拼接）：
//      ple = per_layer_model_projection @ emb * hidden^-0.5
//      ple[层切片] = RMSNorm_w(ple, per_layer_projection_norm)
//      u[层切片]   = (ple + embed_tokens_per_layer[tok]*sqrt(ple_dim))
//                    * 2^-0.5
//   3. 每层（layer_types 决定 full / sliding）：
//      h   = RMSNorm_w(x, input_layernorm)
//      q   = RMSNorm_w(q_proj h, q_norm) → RoPE
//      非共享层（前 n_layers - num_kv_shared_layers 层）：
//        k = RMSNorm_w(k_proj h, k_norm) → RoPE
//        v = RMSNorm(k_proj... v_proj h)（无权重）→ 写 KV cache
//      共享层：读同类型最近非共享层（kv_src）的 KV cache
//      attn：打分不缩放（scale = 1.0，Q/K norm 隐式处理），
//        sliding 层只 attend 最近 sliding_window 个位置；
//        full 层全局因果。softmax → 加权和 → o_proj
//      x += RMSNorm_w(o_proj out, post_attention_layernorm)
//      x += RMSNorm_w(down(gelu_tanh(gate)*up), post_feedforward_layernorm)
//        （pre/post feedforward norm 包住 MLP）
//      PLE：g = gelu_tanh(per_layer_input_gate x)；c = per_layer_projection
//        (g * u[本层])；c = RMSNorm_w(c, post_per_layer_input_norm)；x += c
//      x *= layer_scalar
//   4. x = RMSNorm_w(x, norm)；logits = embed_tokens^T x（tied）；
//      final_logit_softcapping：l = cap*tanh(l/cap)
//
// RoPE（rotate_half / neox 风格，配对 (x[d], x[d+hd/2])）：
//   sliding 层：theta = rope_local_theta（1e4），全 hd 维旋转；
//   full 层：theta = rope_theta（1e6），partial_rotary_factor 部分
//   旋转（proportional：频率分母为 hd，非旋转对 cos=1/sin=0 恒等）。
//
// KV cache 按位置覆写、无递推状态：投机解码 verify 拒绝后的位置在
// 重解码时被覆写，快照/回退语义天然成立。
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "common/log.h"
#include "duma/graph.h"
#include "kernels/kernel_caps.h"
#include "models/ops/ops.h"
#include "src/models/gemma/gemma4.h"

namespace lhm {

namespace {

// gelu_pytorch_tanh（HF hidden_activation；与 ggml_gelu 同式）
inline float gelu_tanh(float x) {
    const float k0 = 0.7978845608028654f;
    return 0.5f * x *
           (1.f + std::tanh(k0 * (x + 0.044715f * x * x * x)));
}

// 无权重 RMSNorm（Gemma4 v_norm：纯归一化，per head）
inline void rmsnorm_noweight(const float* x, int n, float eps, float* out) {
    float ss = 0.f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.f / std::sqrt(ss / (float)n + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv;
}

} // namespace

// ---------------------------------------------------------------------------
// config 解析（Gemma4 特有键；通用键见 Model::parse_config）
// ---------------------------------------------------------------------------
ModelConfig Gemma4::parse_config(const LmfReader& lmf) const {
    ModelConfig c = Model::parse_config(lmf);   // 通用键
    int64_t     v = 0;
    double      d = 0;
    // 混合注意力窗
    if (lmf.get_int("model.sliding_window", v)) c.sliding_window = (int)v;
    // 双 RoPE 频率（sliding 层本地频率；full 层走通用键 rope_theta）
    if (lmf.get_float("model.rope_local_theta", d))
        c.rope_local_theta = d;
    else if (lmf.get_float("model.rope_local_base_freq", d))
        c.rope_local_theta = d;   // HF 历史键名
    // full 层 partial RoPE 比例
    if (lmf.get_float("model.partial_rotary_factor", d))
        c.partial_rotary_factor = d;
    // 混合层异构 head_dim（full 层 global_head_dim；0 = 与 head_dim 同）
    if (lmf.get_int("model.global_head_dim", v) && v > 0)
        c.global_head_dim = (int)v;
    // KV-shared 块 double-wide MLP（布尔键，INT 0/1 落盘）
    if (lmf.get_int("model.use_double_wide_mlp", v))
        c.use_double_wide_mlp = (int)v;
    // KV 跨层共享（YOCO）
    if (lmf.get_int("model.num_kv_shared_layers", v))
        c.num_kv_shared_layers = (int)v;
    // PLE
    if (lmf.get_int("model.hidden_size_per_layer_input", v))
        c.hidden_size_per_layer_input = (int)v;
    if (lmf.get_int("model.vocab_size_per_layer_input", v))
        c.vocab_size_per_layer_input = (int)v;
    // softcapping（<= 0 关闭）
    if (lmf.get_float("model.attn_logit_softcapping", d))
        c.attn_logit_softcapping = d;
    if (lmf.get_float("model.final_logit_softcapping", d))
        c.final_logit_softcapping = d;
    // layer_types（ARRAY_STRING；缺失时 init 按 4 sliding + 1 full 模式
    // 推导）。暂存成员：parse_config 与 init 在同一实例上先后调用。
    layer_types_.clear();
    for (const auto& kv : lmf.kv()) {
        if (kv.key != "model.layer_types") continue;
        layer_types_ = kv.as;
        break;
    }
    return c;
}

// ---------------------------------------------------------------------------
// init / load
// ---------------------------------------------------------------------------
bool Gemma4::init(const ModelConfig& cfg, duma::Context& ctx) {
    cfg_ = cfg;
    // 后端能力探测统一走 KernelTable（同 Qwen3.5：init 期 probe 一次，
    // load 期 register_weights 一次；gemv 路由由 wgemv 内部完成）。
    const duma::BackendKind kind = kernels::probe(ctx.backend_name().c_str());
    const auto& cap = kernels::cap(kind);
    LHM_INFO("gemma4::init: backend={} kind={} available={} dtypes={:#x}",
             ctx.backend_name(), (int)kind, cap.available ? "true" : "false",
             cap.gemv_dtypes);

    // ---- 配置硬校验 ------------------------------------------------------
    {
        const auto bad = [&](const std::string& why) {
            LHM_ERROR("gemma4::init: 配置非法 -> {} "
                      "(hidden={} layers={} heads={} kv_heads={} head_dim={} "
                      "inter={} vocab={} window={} kv_shared={} ple_dim={})",
                      why, cfg_.hidden_size, cfg_.n_layers, cfg_.n_heads,
                      cfg_.n_kv_heads, cfg_.head_dim, cfg_.intermediate_size,
                      cfg_.vocab_size, cfg_.sliding_window,
                      cfg_.num_kv_shared_layers,
                      cfg_.hidden_size_per_layer_input);
            return false;
        };
        if (cfg_.hidden_size <= 0 || cfg_.n_layers <= 0 || cfg_.n_heads <= 0 ||
            cfg_.n_kv_heads <= 0 || cfg_.head_dim <= 0 ||
            cfg_.intermediate_size <= 0 || cfg_.vocab_size <= 0)
            return bad("hidden/layers/heads/kv_heads/head_dim/inter/vocab "
                       "必须为正");
        if (cfg_.n_heads % cfg_.n_kv_heads != 0)
            return bad("n_heads 必须是 n_kv_heads 的整数倍（GQA 分组）");
        if (cfg_.head_dim > ops::kMaxHeadDim)
            return bad("head_dim 超过 kernel 上限 " +
                       std::to_string(ops::kMaxHeadDim));
        if (cfg_.head_dim % 2 != 0)
            return bad("head_dim 必须为偶数（rotate_half RoPE）");
        if (cfg_.max_ctx <= 0) return bad("max_ctx 必须为正");
        if (cfg_.sliding_window <= 0)
            return bad("sliding_window 必须为正");
        if (cfg_.num_kv_shared_layers < 0 ||
            cfg_.num_kv_shared_layers >= cfg_.n_layers)
            return bad("num_kv_shared_layers 必须在 [0, n_layers) 内");
        if (cfg_.partial_rotary_factor <= 0.f ||
            cfg_.partial_rotary_factor > 1.f)
            return bad("partial_rotary_factor 必须在 (0, 1] 内");
    }

    const int H     = cfg_.hidden_size;
    const int nh    = cfg_.n_heads;
    const int nk    = cfg_.n_kv_heads;
    const int nL    = cfg_.n_layers;
    const int first_kv_shared = nL - cfg_.num_kv_shared_layers;
    const int64_t ctx_len = cfg_.max_ctx;

    // ---- 逐层异构维度（新版 Gemma4 混合层布局）--------------------------
    //   full_attention 层：head_dim = global_head_dim（缺省同 head_dim）
    //   sliding_attention 层：head_dim = head_dim
    //   KV-shared 块（li >= first_kv_shared）且 use_double_wide_mlp：
    //     intermediate_size 翻倍
    hd_f_ = cfg_.global_head_dim > 0 ? cfg_.global_head_dim : cfg_.head_dim;
    hd_s_ = cfg_.head_dim;
    I_max_ = cfg_.intermediate_size;
    if (cfg_.use_double_wide_mlp) I_max_ *= 2;
    if (hd_f_ % 2 != 0 || hd_s_ % 2 != 0) {
        LHM_ERROR("gemma4::init: head_dim 必须为偶数（rotate_half RoPE）");
        return false;
    }
    // 注：gemma4 不走 ops 的 fused attention kernel
    //（float[kMaxHeadDim] 定长栈约束只作用于该 kernel），
    // wgemv / rmsnorm / rope 均为无定长缓冲实现，hd 可超 kMaxHeadDim。

    ple_dim_ = cfg_.hidden_size_per_layer_input;
    embed_scale_     = std::sqrt((float)H);
    ple_embed_scale_ = std::sqrt((float)ple_dim_);

    layers_.assign((size_t)nL, Layer{});
    for (int li = 0; li < nL; ++li) {
        Layer& L = layers_[(size_t)li];
        // 层类型：layer_types 显式给出优先；缺失按 4 sliding + 1 full
        //（full 在 (li+1)%5==0）推导。
        std::string lt;
        if ((int)layer_types_.size() == nL) lt = layer_types_[(size_t)li];
        else lt = (((li + 1) % 5) == 0) ? "full_attention"
                                        : "sliding_attention";
        L.full_attn = lt.rfind("full", 0) == 0;
        L.has_kv    = li < first_kv_shared;
        // 逐层维度
        L.hd     = L.full_attn ? hd_f_ : hd_s_;
        L.nh     = nh;
        L.nk     = nk;
        L.kv_dim = nk * L.hd;
        L.inter  = cfg_.intermediate_size *
                   ((cfg_.use_double_wide_mlp && !L.has_kv) ? 2 : 1);
        if (L.has_kv) {
            L.k_cache.assign((size_t)(ctx_len * L.kv_dim), 0.f);
            L.v_cache.assign((size_t)(ctx_len * L.kv_dim), 0.f);
        } else {
            // KV 共享：读同类型最近一个非共享层的 cache
            for (int src = 0; src < first_kv_shared; ++src)
                if (layers_[(size_t)src].full_attn == L.full_attn)
                    L.kv_src = src;
            if (L.kv_src < 0) {
                LHM_ERROR("gemma4::init: 共享层 {} 找不到同类型源层", li);
                return false;
            }
        }
    }

    // 激活缓冲（FBuf：页对齐 + Metal 注册，gemv 输入/输出零拷贝）。
    // 逐层维度异构，按全局最大值分配。
    const int qdim_max = nh * std::max(hd_f_, hd_s_);
    const int kvdim_max = nk * std::max(hd_f_, hd_s_);
    xb_.assign(H);
    hb_.assign(H);
    ob_.assign(H);
    qbuf_.assign((size_t)qdim_max);
    kbuf_.assign((size_t)kvdim_max);
    vbuf_.assign((size_t)kvdim_max);
    abuf_.assign((size_t)qdim_max);
    gu_.assign((size_t)2 * I_max_);
    if (ple_dim_ > 0) {
        const size_t ple_total = (size_t)nL * ple_dim_;
        pleb_.assign(ple_total);
        peb_.assign(ple_total);
        ub_.assign(ple_total);
        pleg_.assign((size_t)ple_dim_);
    }

    // RoPE 表（首个 token 时按位置填充；full/sliding 各自 head_dim）
    rope_cos_f_.assign((size_t)(hd_f_ / 2), 0.f);
    rope_sin_f_.assign((size_t)(hd_f_ / 2), 0.f);
    rope_cos_s_.assign((size_t)(hd_s_ / 2), 0.f);
    rope_sin_s_.assign((size_t)(hd_s_ / 2), 0.f);
    rope_pos_ = -1;
    return true;
}

bool Gemma4::load_weights(const LmfReader& lmf) {
    const ModelConfig& c = cfg_;
    const int H  = c.hidden_size;
    const int nL = c.n_layers;
    // 逐层维度（nh/hd/kv_dim/inter 见 Layer；init 已按
    // global_head_dim / use_double_wide_mlp 推导）

    // 权重 mmap 注册/上传统一交给 KernelTable（同 Qwen3.5）：
    // Metal 注册为 GPU 可访问共享内存（零拷贝）；CUDA 整体上传显存。
    LHM_DEBUG("gemma4: register weights {} MB", lmf.mmap_size() >> 20);
    if (kernels::selected() != duma::BackendKind::Cpu)
        kernels::register_weights(lmf.mmap_base(), lmf.mmap_size());

    embed_ = find_wmat(lmf, "model.embed_tokens.weight");
    if (embed_.rows == 0) return false;
    if (embed_.rows < c.vocab_size) return false;
    embed_.rows = c.vocab_size;

    // Gemma4 恒为 tied embedding（无独立 lm_head 张量）

    if (!load_f32vec(lmf, "model.norm.weight", final_norm_)) return false;
    if ((int)final_norm_.size() != H) return false;

    // ---- PLE 全局张量 ----------------------------------------------------
    if (ple_dim_ > 0) {
        const int ple_total = nL * ple_dim_;
        ple_embed_ = find_wmat(lmf, "model.embed_tokens_per_layer.weight");
        if (ple_embed_.rows < (int64_t)c.vocab_size_per_layer_input ||
            ple_embed_.cols != ple_total) {
            LHM_ERROR("gemma4: embed_tokens_per_layer 尺寸不符 "
                      "({}x{}, 期望 {}x{})",
                      ple_embed_.rows, ple_embed_.cols,
                      c.vocab_size_per_layer_input, ple_total);
            return false;
        }
        ple_embed_.rows = c.vocab_size_per_layer_input;
        ple_model_proj_ = find_wmat(
            lmf, "model.per_layer_model_projection.weight");
        if (ple_model_proj_.rows != ple_total || ple_model_proj_.cols != H)
            return false;
        if (!load_f32vec(lmf, "model.per_layer_projection_norm.weight",
                         ple_proj_norm_))
            return false;
        if ((int)ple_proj_norm_.size() != ple_dim_) return false;
    }

    for (int li = 0; li < nL; ++li) {
        Layer& L = layers_[(size_t)li];
        const std::string p = "model.layers." + std::to_string(li) + ".";

        // ---- 四个层内 norm（plain w RMSNorm）---------------------------
        if (!load_f32vec(lmf, p + "input_layernorm.weight", L.input_ln) ||
            !load_f32vec(lmf, p + "post_attention_layernorm.weight",
                         L.post_attn_ln) ||
            !load_f32vec(lmf, p + "pre_feedforward_layernorm.weight",
                         L.pre_ff_ln) ||
            !load_f32vec(lmf, p + "post_feedforward_layernorm.weight",
                         L.post_ff_ln))
            return false;
        if ((int)L.input_ln.size() != H || (int)L.post_attn_ln.size() != H ||
            (int)L.pre_ff_ln.size() != H || (int)L.post_ff_ln.size() != H)
            return false;

        // ---- attention 投影 --------------------------------------------
        const std::string q = p + "self_attn.";
        L.q_proj = find_wmat(lmf, q + "q_proj.weight");
        L.o_proj = find_wmat(lmf, q + "o_proj.weight");
        if (L.q_proj.rows != (int64_t)L.nh * L.hd || L.q_proj.cols != H ||
            L.o_proj.rows != H || L.o_proj.cols != (int64_t)L.nh * L.hd) {
            LHM_ERROR("gemma4: {} q/o_proj 尺寸不符 ({}x{}/{}x{}, 期望 "
                      "{}x{}/{}x{})",
                      p, L.q_proj.rows, L.q_proj.cols, L.o_proj.rows,
                      L.o_proj.cols, (int64_t)L.nh * L.hd, H, H,
                      (int64_t)L.nh * L.hd);
            return false;
        }
        if (!load_f32vec(lmf, q + "q_norm.weight", L.q_norm) ||
            (int)L.q_norm.size() != L.hd)
            return false;
        if (L.has_kv) {
            L.k_proj = find_wmat(lmf, q + "k_proj.weight");
            L.v_proj = find_wmat(lmf, q + "v_proj.weight");
            if (L.k_proj.rows != L.kv_dim || L.k_proj.cols != H ||
                L.v_proj.rows != L.kv_dim || L.v_proj.cols != H) {
                LHM_ERROR("gemma4: {} k/v_proj 尺寸不符 ({}x{}/{}x{}, 期望 "
                          "{}x{})",
                          p, L.k_proj.rows, L.k_proj.cols, L.v_proj.rows,
                          L.v_proj.cols, L.kv_dim, H);
                return false;
            }
            if (!load_f32vec(lmf, q + "k_norm.weight", L.k_norm) ||
                (int)L.k_norm.size() != L.hd)
                return false;
        }

        // ---- GeGLU MLP --------------------------------------------------
        L.gate_proj = find_wmat(lmf, p + "mlp.gate_proj.weight");
        L.up_proj   = find_wmat(lmf, p + "mlp.up_proj.weight");
        L.down_proj = find_wmat(lmf, p + "mlp.down_proj.weight");
        if (L.gate_proj.rows != L.inter || L.gate_proj.cols != H ||
            L.up_proj.rows != L.inter || L.up_proj.cols != H ||
            L.down_proj.rows != H || L.down_proj.cols != L.inter) {
            LHM_ERROR("gemma4: {} mlp 尺寸不符 (gate {}x{} up {}x{} down "
                      "{}x{}, 期望 inter={})",
                      p, L.gate_proj.rows, L.gate_proj.cols, L.up_proj.rows,
                      L.up_proj.cols, L.down_proj.rows, L.down_proj.cols,
                      L.inter);
            return false;
        }

        // ---- PLE 每层张量 -------------------------------------------------
        if (ple_dim_ > 0) {
            L.ple_gate = find_wmat(lmf, p + "per_layer_input_gate.weight");
            L.ple_proj = find_wmat(lmf, p + "per_layer_projection.weight");
            if (L.ple_gate.rows != ple_dim_ || L.ple_gate.cols != H ||
                L.ple_proj.rows != H || L.ple_proj.cols != ple_dim_)
                return false;
            if (!load_f32vec(lmf, p + "post_per_layer_input_norm.weight",
                             L.post_ple_norm) ||
                (int)L.post_ple_norm.size() != H)
                return false;
        }

        // ---- layer scalar -------------------------------------------------
        {
            std::vector<float> sc;
            if (!load_f32vec(lmf, p + "layer_scalar", sc) || sc.empty())
                return false;
            L.layer_scalar = sc[0];
        }
    }

    int n_full = 0, n_swa = 0, n_shared = 0;
    for (const auto& L : layers_) {
        (L.full_attn ? ++n_full : ++n_swa);
        if (!L.has_kv) ++n_shared;
    }
    LHM_INFO("gemma4::load_weights: {} layers ({} full / {} sliding, "
             "{} KV-shared), ple_dim={}",
             layers_.size(), n_full, n_swa, n_shared, ple_dim_);
    return true;
}

// ---------------------------------------------------------------------------
// runtime memory
// ---------------------------------------------------------------------------
int64_t Gemma4::runtime_memory() const {
    const auto f32bytes = [](const auto& v) -> int64_t {
        return (int64_t)v.size() * (int64_t)sizeof(float);
    };
    const auto fbuf = [](const FBuf& b) -> int64_t {
        return (int64_t)b.size() * (int64_t)sizeof(float);
    };
    int64_t bytes = f32bytes(final_norm_) + f32bytes(ple_proj_norm_);
    for (const auto& L : layers_) {
        bytes += f32bytes(L.input_ln) + f32bytes(L.post_attn_ln);
        bytes += f32bytes(L.pre_ff_ln) + f32bytes(L.post_ff_ln);
        bytes += f32bytes(L.q_norm) + f32bytes(L.k_norm);
        bytes += f32bytes(L.post_ple_norm);
        bytes += f32bytes(L.k_cache) + f32bytes(L.v_cache);
    }
    bytes += fbuf(xb_) + fbuf(hb_) + fbuf(ob_);
    bytes += fbuf(qbuf_) + fbuf(kbuf_) + fbuf(vbuf_) + fbuf(abuf_);
    bytes += fbuf(gu_) + fbuf(pleb_) + fbuf(peb_) + fbuf(ub_) + fbuf(pleg_);
    bytes += f32bytes(rope_cos_f_) + f32bytes(rope_sin_f_);
    bytes += f32bytes(rope_cos_s_) + f32bytes(rope_sin_s_);
    return bytes;
}

// ---------------------------------------------------------------------------
// forward
// ---------------------------------------------------------------------------
void Gemma4::ensure_rope(int pos) {
    if (rope_pos_ == pos) return;
    // 逐层异构 head_dim：sliding 用 hd_s_（head_dim），
    // full 用 hd_f_（global_head_dim，缺省同 head_dim）。
    // sliding 层：标准 rope，theta = rope_local_theta，全维旋转
    ops::rope_tables(pos, hd_s_ / 2, hd_s_, (float)cfg_.rope_local_theta,
                     rope_cos_s_.data(), rope_sin_s_.data());
    // full 层：proportional partial rope，theta = rope_theta，
    // 频率分母为 hd_f_；非旋转对恒等（cos=1 / sin=0）
    {
        const int half_f = hd_f_ / 2;
        const int rot_pairs =
            (int)((float)half_f * (float)cfg_.partial_rotary_factor);
        const float theta = (float)cfg_.rope_theta;
        for (int j = 0; j < half_f; ++j) {
            if (j < rot_pairs) {
                const float ang =
                    (float)pos * std::pow(theta, -2.f * (float)j / (float)hd_f_);
                rope_cos_f_[(size_t)j] = std::cos(ang);
                rope_sin_f_[(size_t)j] = std::sin(ang);
            } else {
                rope_cos_f_[(size_t)j] = 1.f;
                rope_sin_f_[(size_t)j] = 0.f;
            }
        }
    }
    rope_pos_ = pos;
}

void Gemma4::step(int tok, int pos, float* x, float* fnorm_out) {
    const ModelConfig& c = cfg_;
    const int H   = c.hidden_size;
    const float eps = (float)c.rms_eps;
    // hd/nh/nk/kv_dim/inter 逐层异构，层内取 Layer 成员

    // embedding（Gemma normalizer：乘 sqrt(hidden)）
    dequant_row(embed_, tok, x);
    for (int i = 0; i < H; ++i) x[i] *= embed_scale_;

    // ---- PLE 预计算 ---------------------------------------------------
    if (ple_dim_ > 0) {
        const int nL = c.n_layers;
        const int ple_total = nL * ple_dim_;
        const float inv_sqrt2 = 1.f / std::sqrt(2.0f);
        // per-layer embedding 行（ple_vocab 需覆盖 token id；越界按 0 行）
        const int pe_tok = tok < c.vocab_size_per_layer_input ? tok : 0;
        dequant_row(ple_embed_, pe_tok, peb_.data());
        // hidden → nL*ple_dim 投影，乘 hidden^-0.5
        wgemv(ple_model_proj_, x, pleb_.data());
        const float inv_sqrt_h = 1.f / embed_scale_;
        for (int i = 0; i < ple_total; ++i) pleb_[(size_t)i] *= inv_sqrt_h;
        // 每层切片：RMSNorm_w 后与 per-layer embedding 相加，乘 2^-0.5
        for (int li = 0; li < nL; ++li) {
            const float* proj = pleb_.data() + (size_t)li * ple_dim_;
            const float* pe   = peb_.data() + (size_t)li * ple_dim_;
            float* u          = ub_.data() + (size_t)li * ple_dim_;
            ops::rmsnorm_gated(proj, ple_proj_norm_.data(), ple_dim_, eps,
                               pleg_.data());
            for (int d = 0; d < ple_dim_; ++d)
                u[d] = (pleg_[(size_t)d] +
                        ple_embed_scale_ * pe[d]) * inv_sqrt2;
        }
    }

    ensure_rope(pos);
    const float attn_cap = (float)c.attn_logit_softcapping;   // <=0 关闭

    for (int li = 0; li < c.n_layers; ++li) {
        Layer& L = layers_[(size_t)li];
        // 逐层异构维度（full 层 global_head_dim / sliding 层 head_dim；
        // KV-shared 块 double-wide MLP）
        const int hd  = L.hd;
        const int nh  = L.nh;
        const int nk  = L.nk;
        const int nq  = nh / nk;         // 每 kv-head 分到的 q-head 数
        const int kv_dim = L.kv_dim;
        const int half = hd / 2;
        const int I   = L.inter;
        // ---- attention block ------------------------------------------
        ops::rmsnorm_gated(x, L.input_ln.data(), H, eps, hb_.data());
        wgemv(L.q_proj, hb_.data(), qbuf_.data());
        const float* cos = L.full_attn ? rope_cos_f_.data()
                                       : rope_cos_s_.data();
        const float* sin = L.full_attn ? rope_sin_f_.data()
                                       : rope_sin_s_.data();
        for (int h = 0; h < nh; ++h) {
            float* qh = qbuf_.data() + (size_t)h * hd;
            // Q/K norm：带权 per-head RMSNorm（plain w）
            ops::rmsnorm_gated(qh, L.q_norm.data(), hd, eps, qh);
            ops::rope_apply(qh, hd, half, cos, sin);
        }

        const Layer& src = L.has_kv ? L : layers_[(size_t)L.kv_src];
        if (L.has_kv) {
            wgemv(L.k_proj, hb_.data(), kbuf_.data());
            wgemv(L.v_proj, hb_.data(), vbuf_.data());
            for (int h = 0; h < nk; ++h) {
                float* kh = kbuf_.data() + (size_t)h * hd;
                ops::rmsnorm_gated(kh, L.k_norm.data(), hd, eps, kh);
                ops::rope_apply(kh, hd, half, cos, sin);
            }
            // V：无权重 RMSNorm（纯归一化）
            for (int h = 0; h < nk; ++h)
                rmsnorm_noweight(vbuf_.data() + (size_t)h * hd, hd, eps,
                                 vbuf_.data() + (size_t)h * hd);
            // K/V 写入 cache（该位置整体覆写，投机解码拒绝后重解码安全）
            float* kc = L.k_cache.data() + (size_t)pos * kv_dim;
            float* vc = L.v_cache.data() + (size_t)pos * kv_dim;
            std::memcpy(kc, kbuf_.data(), (size_t)kv_dim * sizeof(float));
            std::memcpy(vc, vbuf_.data(), (size_t)kv_dim * sizeof(float));
        }

        // ---- 打分 + softmax + 加权和（逐 head 线程池分片）-------------
        // sliding 层只 attend 最近 sliding_window 个位置；full 层全局。
        const int win = L.full_attn ? c.max_ctx : c.sliding_window;
        const int lo  = std::max(0, pos + 1 - std::min(win, pos + 1));
        const int len = pos + 1 - lo;
        const float* kcache = src.k_cache.data();
        const float* vcache = src.v_cache.data();
        parallel_for(nh, 2, [&](int64_t r0, int64_t r1) {
            std::vector<float> sc((size_t)len);
            for (int64_t hi = r0; hi < r1; ++hi) {
                const int h = (int)hi;
                const float* q = qbuf_.data() + (size_t)h * hd;
                const int kvh = h / nq;
                const float* kb =
                    kcache + (size_t)lo * kv_dim + (size_t)kvh * hd;
                // Gemma4：打分不缩放（scale = 1.0）
                for (int t = 0; t < len; ++t) {
                    float s = dot_f32(q, kb + (size_t)t * kv_dim, hd);
                    if (attn_cap > 0.f) s = attn_cap * std::tanh(s / attn_cap);
                    sc[(size_t)t] = s;
                }
                float mx = sc[0];
                for (int t = 1; t < len; ++t)
                    mx = std::max(mx, sc[(size_t)t]);
                float sum = 0.f;
                for (int t = 0; t < len; ++t) {
                    sc[(size_t)t] = std::exp(sc[(size_t)t] - mx);
                    sum += sc[(size_t)t];
                }
                const float inv = 1.f / sum;
                float* o = abuf_.data() + (size_t)h * hd;
                for (int d = 0; d < hd; ++d) o[d] = 0.f;
                const float* vb =
                    vcache + (size_t)lo * kv_dim + (size_t)kvh * hd;
                for (int t = 0; t < len; ++t) {
                    const float w = sc[(size_t)t] * inv;
                    const float* v = vb + (size_t)t * kv_dim;
                    for (int d = 0; d < hd; ++d) o[d] += w * v[d];
                }
            }
        });

        // Gemma4 残差：x += post_attn_ln(o_proj(attn))
        wgemv(L.o_proj, abuf_.data(), ob_.data());
        ops::rmsnorm_gated(ob_.data(), L.post_attn_ln.data(), H, eps,
                           ob_.data());
        ops::residual_add(x, ob_.data(), H);

        // ---- mlp block（GeGLU：gelu_pytorch_tanh）----------------------
        ops::rmsnorm_gated(x, L.pre_ff_ln.data(), H, eps, hb_.data());
        wgemv2(L.gate_proj, L.up_proj, hb_.data(), gu_.data(),
               gu_.data() + I);
        parallel_for(I, 1024, [&](int64_t d0, int64_t d1) {
            for (int64_t d = d0; d < d1; ++d)
                gu_[(size_t)d] = gelu_tanh(gu_[(size_t)d]) *
                                 gu_[(size_t)(I + d)];
        });
        wgemv(L.down_proj, gu_.data(), ob_.data());
        ops::rmsnorm_gated(ob_.data(), L.post_ff_ln.data(), H, eps,
                           ob_.data());
        ops::residual_add(x, ob_.data(), H);

        // ---- PLE（per-layer embedding）---------------------------------
        if (ple_dim_ > 0) {
            wgemv(L.ple_gate, x, pleg_.data());
            const float* u = ub_.data() + (size_t)li * ple_dim_;
            for (int d = 0; d < ple_dim_; ++d)
                pleg_[(size_t)d] = gelu_tanh(pleg_[(size_t)d]) *
                                   u[(size_t)d];
            wgemv(L.ple_proj, pleg_.data(), ob_.data());
            ops::rmsnorm_gated(ob_.data(), L.post_ple_norm.data(), H, eps,
                               ob_.data());
            ops::residual_add(x, ob_.data(), H);
        }

        // ---- layer scalar -----------------------------------------------
        if (L.layer_scalar != 1.f)
            for (int i = 0; i < H; ++i) x[i] *= L.layer_scalar;
    }

    // final norm（in-place 安全：ref 实现先累计后写）
    ops::rmsnorm_gated(x, final_norm_.data(), H, eps, x);
    if (fnorm_out)
        std::memcpy(fnorm_out, x, (size_t)H * sizeof(float));
}

void Gemma4::lm_head_batch(const float* X, int n, float* Y) {
    wgemm(embed_, X, n, Y);   // tied lm_head = embed_tokens
    const float cap = (float)cfg_.final_logit_softcapping;
    if (cap > 0.f) {
        const int64_t total = (int64_t)n * cfg_.vocab_size;
        for (int64_t i = 0; i < total; ++i)
            Y[i] = cap * std::tanh(Y[i] / cap);
    }
}

std::vector<float> Gemma4::forward(const std::vector<int>& tokens, int pos) {
    const ModelConfig& c = cfg_;
    std::vector<float> logits;
    if (tokens.empty()) return logits;
    LHM_TRACE("gemma4::forward: {} tokens @ pos {} (path={})",
              tokens.size(), pos,
              kernels::gemv_active(duma::BackendKind::Metal) ? "metal"
                                                            : "cpu");

    // 逐 token 递推（prefill 与 decode 同构）；只有最后一个 token 需要
    // logits，前面的 token 只推进 KV cache。
    std::vector<float> fnorm((size_t)c.hidden_size);
    for (size_t ti = 0; ti < tokens.size(); ++ti) {
        const int tok = tokens[ti];
        const int p   = pos + (int)ti;
        if (p >= c.max_ctx || tok < 0 || tok >= c.vocab_size) {
            LHM_ERROR("gemma4::forward: token {} @pos {} 越界", tok, p);
            return {};
        }
        step(tok, p, xb_.data(),
             ti + 1 == tokens.size() ? fnorm.data() : nullptr);
    }
    logits.resize((size_t)c.vocab_size);
    lm_head_batch(fnorm.data(), 1, logits.data());
    return logits;
}

std::vector<float> Gemma4::forward_all(const std::vector<int>& tokens,
                                       int pos, int n_last) {
    const ModelConfig& c = cfg_;
    const int n = (int)tokens.size();
    std::vector<float> logits;
    if (n <= 0 || n_last <= 0 || n_last > n) return logits;
    LHM_DEBUG("gemma4::forward_all: verify {} tokens @ pos {} (n_last={})",
              n, pos, n_last);

    // 尾部 n_last 个 token 的 final-norm 行（行主序），一次批量 LMHead
    //（wgemm 每行反量化一次服务 n_last 个 token，摊薄反量化成本）。
    std::vector<float> fnorms((size_t)n_last * c.hidden_size);
    for (int t = 0; t < n; ++t) {
        const int tok = tokens[t];
        const int p   = pos + t;
        if (p >= c.max_ctx || tok < 0 || tok >= c.vocab_size) {
            LHM_ERROR("gemma4::forward_all: token {} @pos {} 越界", tok, p);
            return {};
        }
        const int rel = t - (n - n_last);
        step(tok, p, xb_.data(),
             rel >= 0 ? fnorms.data() + (size_t)rel * c.hidden_size
                      : nullptr);
    }
    logits.resize((size_t)n_last * c.vocab_size);
    lm_head_batch(fnorms.data(), n_last, logits.data());
    return logits;
}

// ---------------------------------------------------------------------------
// chat 模板
// ---------------------------------------------------------------------------
std::string Gemma4::build_chat_prompt(const std::string& user_text) const {
    // Gemma4 canonical chat template（简化：无 system/tools/thinking）：
    //   <bos><|turn>user\n{text}<turn|>\n<|turn>model\n
    //（<bos> 为特殊 token，由 tokenizer 特殊符号匹配转为 id 2）
    return "<bos><|turn>user\n" + user_text +
           "<turn|>\n<|turn>model\n";
}

} // namespace lhm
