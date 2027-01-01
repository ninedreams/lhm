// Muse Glimmer 1.5 DFlash2 drafter（DFlash2DraftModel）实现。
// 结构 / 数值语义对齐参考实现 z-lab/dflash dflash/model.py（见
// muse_glimmer_spec.h 头注释）；L2 契约见 src/speculative/model_hooks.h
//（DFlash2Backend）。
//
// 执行路径：drafter 块很小（<= block_size 个 token），不走图 IR，但所有
// 权重投影经 L2 中性路由（kernels::gemv_route/gemm_route）走设备内核：
// 中间缓冲用 FBuf（页对齐注册共享内存）。Metal 上块前向 run_stack 走单批
// 快速路径（rmsnorm/dyn_conv/qk_norm_rope/双向注意力/swiglu 与投影并入同一
// command buffer，任一不支持时清理批处理回退下方 CPU 参考路径）；非 Metal
// 或回退路径的逐元素数学仍走 duma::ref CPU。上下文 KV 经 inject() 由目标层
// 融合特征一次算好（窗口环形缓存），块前向只算块 token。
#include "models/muse-glimmer/muse_glimmer_spec.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>

#include "common/log.h"
#include "kernels/fused_backend.h"
#include "duma/reference_ops.h"
#include "models/ops/ops.h"

namespace lhm {

using spec::SelectorLattice;

namespace {

// qwen3 plain w RMSNorm：out = x * rsqrt(mean(x²)+eps) * w
inline void rms_plain(const float* x, const float* w, int n, float eps,
                      float* out) {
    duma::ref::rmsnorm_gated(x, w, n, eps, out);
}

inline float dot(const float* a, const float* b, int n) {
    float s = 0.f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

// logits 收尾：× output_multiplier → softcap（与 muse 主栈 tail 一致）
inline void finish_logits(float* lg, int n, float mult, float cap) {
    for (int i = 0; i < n; ++i)
        lg[i] = duma::ref::softcap(lg[i] * mult, cap);
}

// 小批量多 token GEMV（gemv_mt_dtype）可用条件：Q8_0 且 cols 32 对齐，
// 或 Q4_K/Q6_K/Q8_K 且 cols 256 对齐。n 行共享一次权重读取，避免逐行 gemv
// 重复读 n 遍权重；n 超出 gemv_mt 范围时 gemm_route 回退到批量 gemm_dtype。
inline bool can_fast_gemm(const WMat& w, duma::BackendKind bk) {
    if (bk != duma::BackendKind::Metal) return false;
    if (w.dtype == 8u) return (w.cols & 31) == 0;
    return (w.dtype == 12u || w.dtype == 14u || w.dtype == 15u) &&
           (w.cols & 255) == 0;
}

// 动态分组因果卷积（_grouped_dynamic_convolve）：
//   x: (n, H) 块内 hidden；dyn: (n, K, groups) 本 tap 的动态核；
//   base: (K, H) 静态核（逐通道）。out[t] = Σ_{o<K} (base[o][e] + dyn[t][o][g])
//         * x[t-o]（t-o<0 补零，块起点 causal pad）。
void dyn_conv(const float* x, int n, int H, const float* dyn,
              const float* base, int K, int groups, int G, float* out,
              int dyn_stride = 0) {
    if (dyn_stride <= 0) dyn_stride = K * groups;
    for (int t = 0; t < n; ++t) {
        float* o = out + (size_t)t * H;
        std::memset(o, 0, sizeof(float) * (size_t)H);
        for (int off = 0; off < K; ++off) {
            const int s = t - off;
            if (s < 0) continue;
            const float* xs = x + (size_t)s * H;
            const float* b = base + (size_t)off * H;
            const float* d = dyn + (size_t)t * dyn_stride +
                                      (size_t)off * groups;
            for (int g = 0; g < groups; ++g) {
                // base_kernel 形状 (K, H)：组内 G 个通道各有静态系数；
                // dynamic 每组共享一个系数（view 为 (..., K, groups, 1)）。
                const float dv = d[g];
                const float* bp = b + (size_t)g * G;
                const float* xg = xs + (size_t)g * G;
                float* og = o + (size_t)g * G;
                for (int e = 0; e < G; ++e) og[e] += (bp[e] + dv) * xg[e];
            }
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// 设备投影路由：仅用 Call.backend/host，其余字段留空。
// 权重 mmap 由宿主 load_weights 期注册；x/y 为 FBuf（页对齐注册），因此
// Metal 内核可直接访问。设备内核失败时路由内部落回宿主 CPU（数值一致）。
// ---------------------------------------------------------------------------
void MuseGlimmer::Spec::gemv(const WMat& w, const float* x, float* y) const {
    kernels::Call c;
    c.backend = bk_;
    c.host    = host_;
    kernels::gemv_route(c, w, x, y);
}

void MuseGlimmer::Spec::gemv2(const WMat& w1, const WMat& w2, const float* x,
                              float* y1, float* y2) const {
    kernels::Call c;
    c.backend = bk_;
    c.host    = host_;
    kernels::gemv2_route(c, w1, w2, x, y1, y2);
}

void MuseGlimmer::Spec::gemm(const WMat& w, const float* X, int n, float* Y,
                             bool fast) const {
    kernels::Call c;
    c.backend = bk_;
    c.host    = host_;
    kernels::gemm_route(c, w, X, n, Y, fast);
}

void MuseGlimmer::Spec::ensure(FBuf& b, int64_t elems) {
    if ((int64_t)b.size() < elems) b.assign((size_t)elems, 0.f);
}

void MuseGlimmer::Spec::gemv_rows(const WMat& w, const float* X, int n,
                                  float* Y) const {
    kernels::Call c;
    c.backend = bk_;
    c.host    = host_;
    // 连续 n 次精确 gemv 合并进一批：设备后端一次 commit+wait；CPU 后端
    // begin/end 为 no-op，逐行同步落回，数值不变。
    kernels::begin_projection_batch();
    for (int r = 0; r < n; ++r)
        kernels::gemv_route(c, w, X + (size_t)r * w.cols,
                            Y + (size_t)r * w.rows);
    kernels::end_projection_batch();
}

// ---------------------------------------------------------------------------
// 配置解析（lmf KV "assistant.*"）
// ---------------------------------------------------------------------------
void MuseGlimmer::Spec::parse_config(const LmfReader& lmf, ModelConfig& c) {
    cfg = ModelConfig::AssistantCfg{};
    std::string arch;
    if (!lmf.get_string("assistant.arch", arch)) return;   // 无 drafter
    if (arch != "dflash2") {
        LHM_WARN("muse_glimmer: assistant.arch '{}' 未知，忽略 drafter",
                 arch);
        return;
    }
    int64_t v = 0;
    double  d = 0;
    auto gi = [&](const char* key) -> int {
        return lmf.get_int(key, v) ? (int)v : 0;
    };
    cfg.hidden = gi("assistant.hidden_size");
    cfg.layers = gi("assistant.num_hidden_layers");
    cfg.heads  = gi("assistant.num_attention_heads");
    cfg.kv_heads  = gi("assistant.num_key_value_heads");
    cfg.head_dim  = gi("assistant.head_dim");
    cfg.inter     = gi("assistant.intermediate_size");
    cfg.vocab     = gi("assistant.vocab_size");
    cfg.block_size    = gi("assistant.block_size");
    cfg.mask_token_id = gi("assistant.mask_token_id");
    cfg.selector_top_k = gi("assistant.selector_top_k");
    cfg.selector_rank  = gi("assistant.selector_rank");
    cfg.conv_kernel    = gi("assistant.conv_kernel_size");
    cfg.conv_group     = gi("assistant.conv_group_size");
    cfg.sliding_window = gi("assistant.sliding_window");
    if (lmf.get_float("assistant.rms_norm_eps", d)) cfg.rms_eps = d;
    if (lmf.get_float("assistant.rope_theta", d)) cfg.rope_theta = d;
    if (lmf.get_float("assistant.input_embedding_scale", d))
        cfg.emb_scale = d;
    // target_layers（ARRAY_INT）
    for (const auto& kv : lmf.kv()) {
        if (kv.key != "assistant.target_layers") continue;
        for (int64_t t : kv.ai) cfg.target_layers.push_back((int)t);
        break;
    }
    if (cfg.kv_heads <= 0) cfg.kv_heads = cfg.heads;
    if (cfg.head_dim <= 0 && cfg.heads > 0)
        cfg.head_dim = cfg.hidden / cfg.heads;
    if (cfg.inter <= 0) cfg.inter = 4 * cfg.hidden;
    if (cfg.vocab <= 0) cfg.vocab = c.vocab_size;
    if (cfg.selector_rank <= 0) cfg.selector_rank = 64;
    if (cfg.conv_kernel <= 0) cfg.conv_kernel = 2;
    if (cfg.conv_group <= 0) cfg.conv_group = cfg.hidden;
    if (cfg.emb_scale <= 0.0) cfg.emb_scale = 1.0;
    // 基本合法性（字段缺失/非法时不启用 drafter，显式 -spec_type dflash2
    // 会在加载期报"无 DFlash2 draft backend"；带 drafter 的 lmf 字段由
    // 转换器保证完整）。
    if (cfg.hidden <= 0 || cfg.layers <= 0 || cfg.heads <= 0 ||
        cfg.kv_heads <= 0 || cfg.head_dim <= 0 || cfg.inter <= 0 ||
        cfg.vocab <= 0 || cfg.block_size <= 1 || cfg.mask_token_id < 0 ||
        cfg.selector_top_k <= 0 || cfg.target_layers.empty()) {
        LHM_WARN("muse_glimmer: assistant.* 配置不完整，drafter 未启用");
        cfg = ModelConfig::AssistantCfg{};
        return;
    }
    cfg.present = true;
    c.assistant = cfg;   // 写回 ModelConfig（init / load_weights 消费）
}

// ---------------------------------------------------------------------------
// init：配置校验 + 上下文 KV 环形缓存 + RoPE 表
// ---------------------------------------------------------------------------
bool MuseGlimmer::Spec::init(const ModelConfig& c,
                             const std::string& backend) {
    (void)backend;   // 后端由宿主 init 期 probe 到 host_kind_，此处只读
    cfg = c.assistant;
    const auto bad = [&](const std::string& why) {
        LHM_ERROR("muse_glimmer::drafter: 配置非法 -> {}", why);
        return false;
    };
    if (!cfg.present) return bad("assistant 配置缺失");
    if (cfg.hidden <= 0 || cfg.layers <= 0 || cfg.heads <= 0 ||
        cfg.kv_heads <= 0 || cfg.head_dim <= 0 || cfg.inter <= 0 ||
        cfg.vocab <= 0)
        return bad("hidden/layers/heads/kv_heads/head_dim/inter/vocab 必须为正");
    if (cfg.heads % cfg.kv_heads != 0)
        return bad("num_attention_heads 必须是 num_key_value_heads 的整数倍");
    if (cfg.block_size <= 1) return bad("block_size 必须 > 1");
    if (cfg.mask_token_id < 0 || cfg.mask_token_id >= cfg.vocab)
        return bad("mask_token_id 越界");
    if (cfg.selector_top_k <= 0) return bad("selector_top_k 必须为正");
    if (cfg.selector_rank <= 0) return bad("selector_rank 必须为正");
    if ((int)cfg.target_layers.size() != cfg.layers)
        return bad("target_layers.size() 必须 == num_hidden_layers");
    // 特征 = 目标层输出（= 层 tl+1 的输入），要求 tl+1 < 主模型层数
    for (int t : cfg.target_layers)
        if (t < 0 || t + 1 >= c.n_layers)
            return bad("target_layers 越界（要求 t+1 < 主模型层数）");
    if (c.max_ctx <= 0) return bad("max_ctx 必须为正");
    if (cfg.rms_eps <= 0.0) return bad("rms_norm_eps 必须为正");
    if (cfg.rope_theta <= 0.0) return bad("rope_theta 必须为正");
    if (cfg.conv_kernel <= 0 || cfg.conv_group <= 0 ||
        cfg.hidden % cfg.conv_group != 0)
        return bad("conv_group_size 必须整除 drafter hidden");
    if (cfg.head_dim > ops::kMaxHeadDim)
        return bad("head_dim 超过 kernel 上限 " +
                   std::to_string(ops::kMaxHeadDim));

    H  = cfg.hidden;
    NH = cfg.heads;
    NK = cfg.kv_heads;
    HD = cfg.head_dim;
    I  = cfg.inter;
    V  = cfg.vocab;
    BK = cfg.block_size;
    KSEL = cfg.selector_top_k;
    RANK = cfg.selector_rank;
    WIN  = cfg.sliding_window;
    KVD  = NK * HD;
    H_TARGET = c.hidden_size;
    max_ctx  = c.max_ctx;

    // 上下文 KV 环形缓存：窗口上限（±window 掩码使更早的 key 永远不可见，
    // 无需保留）。
    CAP = WIN > 0 ? (int)std::min<int64_t>(WIN, max_ctx) : (int)max_ctx;
    if (CAP < BK) CAP = (int)max_ctx;
    layers.resize((size_t)cfg.layers);
    const int64_t kv_rows = (int64_t)CAP * KVD;
    for (auto& L : layers) {
        L.k_cache.assign((size_t)kv_rows, 0.f);
        L.v_cache.assign((size_t)kv_rows, 0.f);
    }
    rope.configure(HD / 2, HD, (float)cfg.rope_theta);
    ctx_base_ = ctx_end_ = 0;

    // 投影路由后端：宿主 MuseGlimmer::init 已 probe（backend -> host_kind_）。
    // Metal 统一内存下权重 mmap 已注册共享内存，scratch 走 FBuf 亦可注册，
    // 因此 drafter 的逐层投影与 lm_head 可复用与主模型相同的设备内核。
    bk_ = kernels::selected();
    if (bk_ != duma::BackendKind::Cpu &&
        !kernels::gemv_active(bk_))
        bk_ = duma::BackendKind::Cpu;   // 该后端无 gemv 能力：退回宿主 CPU
    LHM_INFO("muse_glimmer::drafter: 投影后端={}",
             bk_ == duma::BackendKind::Metal ? "metal"
             : bk_ == duma::BackendKind::Cuda ? "cuda" : "cpu");

    LHM_INFO("muse_glimmer::drafter: {} layers, hidden={} heads={}/{} "
             "head_dim={} inter={} vocab={} block={} top_k={} rank={} "
             "conv={}/{} win={} cap={} target_layers=[{}]",
             cfg.layers, H, NH, NK, HD, I, V, BK, KSEL, RANK,
             cfg.conv_kernel, cfg.conv_group, WIN, CAP,
             [&] {
                 std::string s;
                 for (size_t i = 0; i < cfg.target_layers.size(); ++i) {
                     if (i) s += ',';
                     s += std::to_string(cfg.target_layers[i]);
                 }
                 return s;
             }());
    return true;
}

// ---------------------------------------------------------------------------
// 权重加载（lmf tensor 表，assistant.* 前缀）
// ---------------------------------------------------------------------------
bool MuseGlimmer::Spec::load_weights(const LmfReader& lmf,
                                     const MuseGlimmer& host) {
    const ModelConfig::AssistantCfg& a = cfg;
    if (!a.present) return true;
    auto wbad = [](const std::string& n) {
        LHM_ERROR("muse_glimmer::drafter: 权重缺失或尺寸不符: {}", n);
        return false;
    };
    const int groups = H / a.conv_group;

    if (!ModelBase::load_f32vec(lmf, "assistant.hidden_norm.weight",
                                hidden_norm_w) ||
        (int)hidden_norm_w.size() != H)
        return wbad("assistant.hidden_norm.weight");
    if (!ModelBase::load_f32vec(lmf, "assistant.norm.weight", final_norm) ||
        (int)final_norm.size() != H)
        return wbad("assistant.norm.weight");

    fc = host.find_wmat(lmf, "assistant.fc.weight");
    if (fc.rows != H || fc.cols != (int64_t)a.layers * H_TARGET) {
        LHM_ERROR("muse_glimmer::drafter: fc 尺寸不符 ({}x{}，期望 {}x{})",
                  fc.rows, fc.cols, H, (int64_t)a.layers * H_TARGET);
        return false;
    }
    sel_proj    = host.find_wmat(lmf, "assistant.selector.hidden_projection.weight");
    sel_pred_cb = host.find_wmat(lmf, "assistant.selector.predecessor_codebook.weight");
    sel_succ_cb = host.find_wmat(lmf, "assistant.selector.successor_codebook.weight");
    if (sel_proj.rows != RANK || sel_proj.cols != H ||
        sel_pred_cb.rows != V || sel_pred_cb.cols != RANK ||
        sel_succ_cb.rows != V || sel_succ_cb.cols != RANK) {
        LHM_ERROR("muse_glimmer::drafter: selector 权重尺寸不符 "
                  "(proj {}x{}, pred {}x{}, succ {}x{}，期望 ({},{}), "
                  "({},{}), ({},{}))",
                  sel_proj.rows, sel_proj.cols, sel_pred_cb.rows,
                  sel_pred_cb.cols, sel_succ_cb.rows, sel_succ_cb.cols,
                  RANK, H, V, RANK, V, RANK);
        return false;
    }

    for (int li = 0; li < a.layers; ++li) {
        DLayer& DL = layers[(size_t)li];
        const std::string p =
            "assistant.layers." + std::to_string(li) + ".";
        DL.q = host.find_wmat(lmf, p + "self_attn.q_proj.weight");
        DL.k = host.find_wmat(lmf, p + "self_attn.k_proj.weight");
        DL.v = host.find_wmat(lmf, p + "self_attn.v_proj.weight");
        DL.o = host.find_wmat(lmf, p + "self_attn.o_proj.weight");
        DL.gate = host.find_wmat(lmf, p + "mlp.gate_proj.weight");
        DL.up   = host.find_wmat(lmf, p + "mlp.up_proj.weight");
        DL.down = host.find_wmat(lmf, p + "mlp.down_proj.weight");
        if (!ModelBase::load_f32vec(lmf, p + "input_layernorm.weight",
                                    DL.ln1) ||
            !ModelBase::load_f32vec(lmf, p + "post_attention_layernorm.weight",
                                    DL.ln2) ||
            !ModelBase::load_f32vec(lmf, p + "self_attn.q_norm.weight",
                                    DL.q_norm) ||
            !ModelBase::load_f32vec(lmf, p + "self_attn.k_norm.weight",
                                    DL.k_norm) ||
            (int)DL.ln1.size() != H || (int)DL.ln2.size() != H ||
            (int)DL.q_norm.size() != HD || (int)DL.k_norm.size() != HD) {
            return wbad(p + "norm 权重");
        }
        const bool ok = DL.q.rows == (int64_t)NH * HD && DL.q.cols == H &&
                        DL.k.rows == (int64_t)NK * HD && DL.k.cols == H &&
                        DL.v.rows == (int64_t)NK * HD && DL.v.cols == H &&
                        DL.o.rows == H && DL.o.cols == (int64_t)NH * HD &&
                        DL.gate.rows == I && DL.gate.cols == H &&
                        DL.up.rows == I && DL.up.cols == H &&
                        DL.down.rows == H && DL.down.cols == I;
        if (!ok) {
            LHM_ERROR("muse_glimmer::drafter: {} 投影尺寸不符 "
                      "(q {}x{} k {}x{} v {}x{} o {}x{} gate {}x{} up {}x{} "
                      "down {}x{})",
                      p, DL.q.rows, DL.q.cols, DL.k.rows, DL.k.cols,
                      DL.v.rows, DL.v.cols, DL.o.rows, DL.o.cols,
                      DL.gate.rows, DL.gate.cols, DL.up.rows, DL.up.cols,
                      DL.down.rows, DL.down.cols);
            return false;
        }
        // 动态分组因果卷积 ×2（attention / mlp）
        for (DynConv* dc : {&DL.attn_conv, &DL.mlp_conv}) {
            const std::string cp = p +
                (dc == &DL.attn_conv ? "attention_conv." : "mlp_conv.");
            if (!ModelBase::load_f32vec(lmf, cp + "base_kernel", dc->base) ||
                (int)dc->base.size() != 2 * a.conv_kernel * H)
                return wbad(cp + "base_kernel");
            dc->proj = host.find_wmat(lmf, cp + "kernel_projection.weight");
            if (dc->proj.rows != 2 * a.conv_kernel * groups ||
                dc->proj.cols != H)
                return wbad(cp + "kernel_projection.weight");
            dc->K = a.conv_kernel;
            dc->G = a.conv_group;
            dc->groups = groups;
        }
    }

    host_ = &host;
    backend = std::make_unique<Backend>(this);
    hooks   = std::make_unique<Hooks>(
        const_cast<MuseGlimmer*>(&host), this);
    LHM_INFO("muse_glimmer::drafter: 权重就绪 ({} layers, 上下文 KV "
             "{:.1f} MB)",
             a.layers,
             (double)CAP * KVD * 2.0 * (double)a.layers * 4.0 /
                 (1024.0 * 1024.0));
    return true;
}

// ---------------------------------------------------------------------------
// 内存核算
// ---------------------------------------------------------------------------
int64_t MuseGlimmer::Spec::kv_bytes_per_token(
    const ModelConfig::AssistantCfg& c) const {
    if (c.layers <= 0 || c.kv_heads <= 0 || c.head_dim <= 0) return 0;
    return (int64_t)c.layers * 2 * (int64_t)c.kv_heads *
           (int64_t)c.head_dim * (int64_t)sizeof(float);
}

int64_t MuseGlimmer::Spec::runtime_memory() const {
    int64_t bytes = 0;
    for (const auto& DL : layers) {
        bytes += (int64_t)DL.k_cache.size() * (int64_t)sizeof(float);
        bytes += (int64_t)DL.v_cache.size() * (int64_t)sizeof(float);
        bytes += (int64_t)DL.attn_conv.base.size() * (int64_t)sizeof(float);
        bytes += (int64_t)DL.mlp_conv.base.size() * (int64_t)sizeof(float);
    }
    bytes += (int64_t)final_norm.size() * (int64_t)sizeof(float);
    bytes += (int64_t)hidden_norm_w.size() * (int64_t)sizeof(float);
    bytes += rope.bytes();
    // 共享内存 scratch（投影 x/y、批量 lm_head 输入/输出、注意力打分段）
    for (const FBuf* b : {&sx, &sh, &sc0, &sdyn, &sq, &skv, &svb,
                          &sattn, &sscores, &sgu, &sob, &sm,
                          &shid, &shout, &sfeat, &sfused, &srope,
                          &skv_all, &svb_all, &sg, &sup})
        bytes += (int64_t)b->size() * (int64_t)sizeof(float);
    return bytes;
}

// ---------------------------------------------------------------------------
// 状态复位（新请求 / 新轮次）
// ---------------------------------------------------------------------------
void MuseGlimmer::Spec::reset_state() {
    // 环形缓存按位置写入，只读已写行；复位仅需清游标。
    ctx_base_ = ctx_end_ = 0;
}

// ---------------------------------------------------------------------------
// inject：目标层输出特征 -> 融合特征 -> 草稿上下文 KV
//
// features token-major：n × L × H_TARGET（第 t 个 token 第 i 层特征位于
// (t*L + i)*H_TARGET）。每 token：fused = hidden_norm(fc(feat))；每草稿
// 层：k/v = 投影(fused) + per-head k_norm + 位置 RoPE，写入环形缓存的
// [pos, pos+n)（cap = sliding_window，更早位置被 ±window 掩码屏蔽）。
// ---------------------------------------------------------------------------
bool MuseGlimmer::Spec::inject(const float* features, int n_tokens, int pos,
                               const MuseGlimmer& host) {
    (void)host;   // 投影走成员路由（host_ 在 load_weights 期绑定）
    if (!features || n_tokens <= 0 || pos < 0 || pos + n_tokens > max_ctx)
        return false;
    const int L = (int)cfg.target_layers.size();
    const float eps = (float)cfg.rms_eps;
    const int half = HD / 2;
    // 位置不连续（重回退 / 跳变）：重置上下文缓存游标
    if (ctx_end_ > 0 && pos != ctx_end_) ctx_base_ = ctx_end_ = 0;
    if (ctx_end_ == 0 && pos != 0) ctx_base_ = pos;
    // RoPE 表按位置串行预生成（RopeCache 非线程安全），写入共享缓冲，布局
    // [t][cos(half) | sin(half)]。
    ensure(srope, (int64_t)n_tokens * 2 * half);
    float* ropes = srope.data();
    for (int t = 0; t < n_tokens; ++t) {
        rope.ensure(pos + t);
        float* b = ropes + (size_t)t * 2 * (size_t)half;
        std::memcpy(b, rope.cos(), sizeof(float) * (size_t)half);
        std::memcpy(b + half, rope.sin(), sizeof(float) * (size_t)half);
    }
    // 批量特征融合：fc(concat(目标层输出)) → hidden_norm。x/y 走 FBuf，
    // 设备内核在 prefill 的大 batch 上一次算完，省去逐 token 反复读权重。
    ensure(sfeat, (int64_t)n_tokens * L * H_TARGET);
    ensure(sfused, (int64_t)n_tokens * H);
    std::memcpy(sfeat.data(), features,
                sizeof(float) * (size_t)n_tokens * (size_t)L * H_TARGET);
    if (n_tokens > 1 && can_fast_gemm(fc, bk_)) {
        gemm(fc, sfeat.data(), n_tokens, sfused.data(), /*fast=*/true);
    } else {
        // 单行或 CPU 后端：逐行 gemv 一次提交（避免 CPU wgemm 触发全图 flush）
        gemv_rows(fc, sfeat.data(), n_tokens, sfused.data());
    }

    for (int t = 0; t < n_tokens; ++t)
        rms_plain(sfused.data() + (size_t)t * H, hidden_norm_w.data(), H,
                  eps, sfused.data() + (size_t)t * H);

    ensure(skv_all, (int64_t)cfg.layers * n_tokens * KVD);
    ensure(svb_all, (int64_t)cfg.layers * n_tokens * KVD);
    kernels::begin_projection_batch();
    for (int li = 0; li < cfg.layers; ++li) {
        DLayer& DL = layers[(size_t)li];
        float* kb = skv_all.data() + (size_t)li * n_tokens * KVD;
        float* vb = svb_all.data() + (size_t)li * n_tokens * KVD;
        for (int t = 0; t < n_tokens; ++t) {
            const float* fused = sfused.data() + (size_t)t * H;
            gemv(DL.k, fused, kb + (size_t)t * KVD);
            gemv(DL.v, fused, vb + (size_t)t * KVD);
        }
    }
    kernels::end_projection_batch();
    ensure(skv, KVD);
    for (int li = 0; li < cfg.layers; ++li) {
        DLayer& DL = layers[(size_t)li];
        const float* kb = skv_all.data() + (size_t)li * n_tokens * KVD;
        const float* vb = svb_all.data() + (size_t)li * n_tokens * KVD;
        for (int t = 0; t < n_tokens; ++t) {
            float* kv = skv.data();   // 复用单行 scratch 做 norm/rope
            std::memcpy(kv, kb + (size_t)t * KVD, sizeof(float) * (size_t)KVD);
            const float* rc = ropes + (size_t)t * 2 * (size_t)half;
            const float* rs = rc + half;
            for (int kh = 0; kh < NK; ++kh) {
                rms_plain(kv + (size_t)kh * HD, DL.k_norm.data(), HD, eps,
                          kv + (size_t)kh * HD);
                duma::ref::rope_apply(kv + (size_t)kh * HD, half, rc, rs);
            }
            const size_t row = (size_t)((pos + t) % CAP) * (size_t)KVD;
            std::memcpy(DL.k_cache.data() + row, kv,
                        sizeof(float) * (size_t)KVD);
            std::memcpy(DL.v_cache.data() + row, vb + (size_t)t * KVD,
                        sizeof(float) * (size_t)KVD);
        }
    }

    ctx_end_ = pos + n_tokens;
    ctx_base_ = std::max<int64_t>(0, ctx_end_ - CAP);
    return true;
}

// ---------------------------------------------------------------------------
// 块前向核心：块 token（绝对位置 [pos, pos+n)）走草稿层栈。
//
// x (n × H)：块输入 = 目标模型 embed(token) × emb_scale（drafter 无自有
// 词嵌入）。每层：pre-attn norm → 动态卷积 prepare → q/k/v 投影（k/v 来
// 自卷积输出）→ per-head QK-norm → RoPE（绝对位置）→ 双向（±window）注意
// 力（上下文环形 KV + 块 KV）→ o_proj → 动态卷积 finish → 残差 → pre-FFN
// norm → 动态卷积 prepare → SwiGLU → down → finish → 残差。输出
// post-final-norm 隐状态 hidden_out (n × H)。
// ---------------------------------------------------------------------------
bool MuseGlimmer::Spec::run_stack(const std::vector<int>& block, int pos,
                                  std::vector<float>& hidden_out,
                                  const MuseGlimmer& host) {
    const int n = (int)block.size();
    if (n <= 0 || pos < 0 || pos + n > max_ctx) return false;
    for (int t : block)
        if (t < 0 || t >= V) return false;
    const ModelConfig::AssistantCfg& a = cfg;
    const float eps = (float)a.rms_eps;
    const int half = HD / 2;
    const float scale = 1.f / std::sqrt((float)HD);
    const int gqa = NH / NK;
    const int D2G = 2 * a.conv_kernel * (H / a.conv_group);

    // 共享内存 scratch：投影 x/y 落在 FBuf（页对齐注册）供设备内核访问。
    // dynA（attn 前后）与 dynM（mlp 前后）生命周期不重叠，复用 sdyn。
    ensure(sx,   (int64_t)n * H);
    ensure(sh,   (int64_t)n * H);
    ensure(sc0,  (int64_t)n * H);
    ensure(sdyn, (int64_t)n * D2G);
    ensure(sq,   (int64_t)n * NH * HD);
    ensure(skv,  (int64_t)n * KVD);
    ensure(svb,  (int64_t)n * KVD);
    // o_proj / gate/up / down 按 n 行批量提交，attn/gu/ob 按 n 行布局。
    ensure(sattn, (int64_t)n * NH * HD);
    // 每 head 独立 scores 段：注意力打分按 head 并行，避免共享缓冲竞争。
    ensure(sscores, (int64_t)NH * ((int64_t)CAP + n));
    ensure(sgu,  (int64_t)n * 2 * I);
    ensure(sob,  (int64_t)n * H);
    ensure(sm,   H);
    float* x = sx.data(), *h = sh.data(), *c0 = sc0.data();
    float* dynA = sdyn.data(), *dynM = sdyn.data();
    float* q = sq.data(), *kb_all = skv.data(), *vb_all = svb.data();
    float* attn = sattn.data();
    float* gu = sgu.data(), *ob = sob.data();

    for (int r = 0; r < n; ++r) {
        float* xr = x + (size_t)r * H;
        host.dequant_row(host.embed_, block[(size_t)r], xr);
        if (a.emb_scale != 1.0)
            for (int e = 0; e < H; ++e) xr[e] *= (float)a.emb_scale;
    }

    // ---- Metal 单批快速路径：全层 norm/conv/注意力/swiglu 与投影编入同一
    // command buffer，消除逐算子 commit+wait 与 CPU 双向注意力开销。
    // run_stack 不修改 k_cache/v_cache 与 ctx_end_，任一步失败在 end_batch
    // 清理后落回下方 CPU 路径重算即可（CPU 路径会重新初始化 x）。
    if (bk_ == duma::BackendKind::Metal && n > 1 && n <= 16 &&
        (HD % 32) == 0 && HD <= 512 && (H % 16) == 0 &&
        KVD == NK * HD && CAP > 0 &&
        ctx_base_ >= 0 && ctx_end_ <= (int64_t)pos &&
        D2G == 2 * a.conv_kernel * (H / a.conv_group)) {
        bool weights_ok = true;
        for (int li = 0; li < a.layers && weights_ok; ++li) {
            const DLayer& DL = layers[(size_t)li];
            const WMat* ws[9] = {
                &DL.attn_conv.proj, &DL.mlp_conv.proj, &DL.q, &DL.k, &DL.v,
                &DL.o, &DL.gate, &DL.up, &DL.down};
            for (const WMat* w : ws)
                if (!can_fast_gemm(*w, bk_)) { weights_ok = false; break; }
            if ((int)DL.attn_conv.K * DL.attn_conv.groups * 2 != D2G ||
                (int)DL.mlp_conv.K * DL.mlp_conv.groups * 2 != D2G)
                weights_ok = false;
        }
        if (weights_ok) {
            ensure(sg, (int64_t)n * I);
            ensure(sup, (int64_t)n * I);
            ensure(shid, (int64_t)n * H);
            ensure(srope, (int64_t)n * 2 * half);
            for (int r = 0; r < n; ++r) {
                rope.ensure(pos + r);
                float* b = srope.data() + (size_t)r * 2 * half;
                std::memcpy(b, rope.cos(), sizeof(float) * (size_t)half);
                std::memcpy(b + half, rope.sin(), sizeof(float) * (size_t)half);
            }
            const int64_t hi_ctx = std::min<int64_t>(ctx_end_, (int64_t)pos);
            auto run_gpu = [&]() -> bool {
                for (int li = 0; li < a.layers; ++li) {
                    DLayer& DL = layers[(size_t)li];
                    const DynConv& AC = DL.attn_conv;
                    const DynConv& MC = DL.mlp_conv;
                    // pre-attn norm → prepare conv → q/k/v → QK-norm+RoPE → attn
                    if (!kernels::drafter_rmsnorm(bk_, x, DL.ln1.data(), h, n, H, eps, false)) return false;
                    gemm(AC.proj, h, n, dynA, /*fast=*/true);
                    if (!kernels::drafter_dyn_conv(bk_, h, dynA, AC.base.data(), c0,
                            n, H, AC.K, AC.groups, AC.G, D2G)) return false;
                    gemm(DL.q, c0, n, q, /*fast=*/true);
                    gemm(DL.k, c0, n, kb_all, /*fast=*/true);
                    gemm(DL.v, c0, n, vb_all, /*fast=*/true);
                    if (!kernels::drafter_qk_norm_rope(bk_, q, DL.q_norm.data(), srope.data(),
                            n, NH, NH * HD, HD, eps)) return false;
                    if (!kernels::drafter_qk_norm_rope(bk_, kb_all, DL.k_norm.data(), srope.data(),
                            n, NK, KVD, HD, eps)) return false;
                    if (!kernels::drafter_bidir_attn(bk_, q, kb_all, vb_all,
                            DL.k_cache.data(), DL.v_cache.data(), attn,
                            n, NH, NK, HD, CAP, KVD, ctx_base_, hi_ctx, pos, WIN, scale)) return false;
                    // o_proj → finish conv → 残差
                    gemm(DL.o, attn, n, ob, /*fast=*/true);
                    if (!kernels::drafter_dyn_conv(bk_, ob,
                            dynA + (size_t)AC.K * AC.groups,
                            AC.base.data() + (size_t)AC.K * H, h,
                            n, H, AC.K, AC.groups, AC.G, D2G)) return false;
                    if (!kernels::drafter_residual_add(bk_, x, h, (uint32_t)(n * H))) return false;
                    // MLP：norm → prepare conv → gate/up + SwiGLU → down → finish conv → 残差
                    if (!kernels::drafter_rmsnorm(bk_, x, DL.ln2.data(), h, n, H, eps, false)) return false;
                    gemm(MC.proj, h, n, dynM, /*fast=*/true);
                    if (!kernels::drafter_dyn_conv(bk_, h, dynM, MC.base.data(), c0,
                            n, H, MC.K, MC.groups, MC.G, D2G)) return false;
                    gemm(DL.gate, c0, n, sg.data(), /*fast=*/true);
                    gemm(DL.up, c0, n, sup.data(), /*fast=*/true);
                    if (!kernels::drafter_swiglu_gu(bk_, sg.data(), sup.data(), sg.data(), (uint32_t)(n * I))) return false;
                    gemm(DL.down, sg.data(), n, ob, /*fast=*/true);
                    if (!kernels::drafter_dyn_conv(bk_, ob,
                            dynM + (size_t)MC.K * MC.groups,
                            MC.base.data() + (size_t)MC.K * H, h,
                            n, H, MC.K, MC.groups, MC.G, D2G)) return false;
                    if (!kernels::drafter_residual_add(bk_, x, h, (uint32_t)(n * H))) return false;
                }
                return kernels::drafter_rmsnorm(bk_, x, final_norm.data(), shid.data(), n, H, eps, false);
            };
            kernels::drafter_begin_batch(bk_);
            const bool gpu_ok = run_gpu();
            kernels::drafter_end_batch(bk_);
            if (gpu_ok) {
                hidden_out.assign(shid.data(), shid.data() + (size_t)n * H);
                return true;
            }
        }
    }

    for (int li = 0; li < a.layers; ++li) {
        DLayer& DL = layers[(size_t)li];
        const DynConv& AC = DL.attn_conv;
        const DynConv& MC = DL.mlp_conv;
        // ---- pre-attention norm + 动态卷积 prepare ----------------------
        // norm 是 CPU，先把所有行的 h 算好；conv 投影集中成一个设备批次。
        for (int r = 0; r < n; ++r)
            rms_plain(x + (size_t)r * H, DL.ln1.data(), H, eps,
                      h + (size_t)r * H);
        if (n > 1 && can_fast_gemm(AC.proj, bk_)) {
            gemm(AC.proj, h, n, dynA, /*fast=*/true);
        } else {
            kernels::begin_projection_batch();
            for (int r = 0; r < n; ++r)
                gemv(AC.proj, h + (size_t)r * H,
                     dynA + (size_t)r * (size_t)D2G);
            kernels::end_projection_batch();
        }

        dyn_conv(h, n, H, dynA, AC.base.data(),
                 AC.K, AC.groups, AC.G, c0, D2G);
        // ---- q / k / v 投影（k/v 来自卷积输出，同参考）-----------------
        // 投影集中成一个设备批次，norm/rope 后处理在批结束后统一做，
        // 避免逐 token 提交；RoPE 表按位置逐个刷新（RopeCache 单例）。
        if (n > 1 && can_fast_gemm(DL.q, bk_) &&
            can_fast_gemm(DL.k, bk_) && can_fast_gemm(DL.v, bk_)) {
            kernels::begin_projection_batch();
            gemm(DL.q, c0, n, q, /*fast=*/true);
            gemm(DL.k, c0, n, kb_all, /*fast=*/true);
            gemm(DL.v, c0, n, vb_all, /*fast=*/true);
            kernels::end_projection_batch();
        } else {
            kernels::begin_projection_batch();
            for (int r = 0; r < n; ++r) {
                const float* c0r = c0 + (size_t)r * H;
                gemv(DL.q, c0r, q + (size_t)r * NH * HD);
                gemv(DL.k, c0r, kb_all + (size_t)r * KVD);
                gemv(DL.v, c0r, vb_all + (size_t)r * KVD);
            }
            kernels::end_projection_batch();
        }
        for (int r = 0; r < n; ++r) {
            rope.ensure(pos + r);
            const float* rc = rope.cos(), *rs = rope.sin();
            float* qr = q + (size_t)r * NH * HD;
            for (int hd2 = 0; hd2 < NH; ++hd2) {
                rms_plain(qr + (size_t)hd2 * HD, DL.q_norm.data(), HD, eps,
                          qr + (size_t)hd2 * HD);
                duma::ref::rope_apply(qr + (size_t)hd2 * HD, half, rc, rs);
            }
            float* kbr = kb_all + (size_t)r * KVD;
            for (int kh = 0; kh < NK; ++kh) {
                rms_plain(kbr + (size_t)kh * HD, DL.k_norm.data(), HD, eps,
                          kbr + (size_t)kh * HD);
                duma::ref::rope_apply(kbr + (size_t)kh * HD, half, rc, rs);
            }
        }

        // ---- 双向（±window）注意力：上下文环形 KV + 块 KV ---------------
        // 参考（dflash model.py）上下文 K 只覆盖 [start-ctx_len, start)，
        // 位置 start（= 本块行 0 的 anchor 位置 pos）由块内 K 提供。外部
        // observe 会把 anchor 位置的特征也注入缓存，因此这里必须截断到
        // hi_ctx = min(ctx_end_, pos)，避免位置 pos 出现两份 key。
        const int64_t hi_ctx = std::min<int64_t>(ctx_end_, (int64_t)pos);
        for (int r = 0; r < n; ++r) {
            const int64_t qp = pos + r;
            const float* qr = q + (size_t)r * NH * HD;
            // 可见的上下文 key 绝对位置：[lo, hi_ctx)
            int64_t lo = WIN > 0 ? std::max<int64_t>(ctx_base_, qp - WIN + 1)
                                 : ctx_base_;
            lo = std::min<int64_t>(lo, hi_ctx);
            // 每 head 一段独立 scores（容量 CAP+n），按 head 并行；
            // min_elems 取单 head 打分规模，避免退化为串行。
            host.parallel_for((int64_t)NH, (int64_t)(CAP + n),
                              [&](int64_t h0, int64_t h1) {
                for (int64_t idx = h0; idx < h1; ++idx) {
                    const int head = (int)idx;
                    const int kh = head / gqa;
                    const float* qh = qr + (size_t)head * HD;
                    const float* kc = DL.k_cache.data();
                    const float* vc = DL.v_cache.data();
                    float* scores = sscores.data() +
                        (size_t)head * ((size_t)CAP + (size_t)n);
                    int ns = 0;
                    for (int64_t p = lo; p < hi_ctx; ++p) {
                        const int64_t delta = qp - p;
                        if (WIN > 0 && (delta >= WIN || -delta >= WIN))
                            continue;
                        const size_t row =
                            (size_t)(p % CAP) * (size_t)KVD +
                            (size_t)kh * HD;
                        scores[(size_t)ns++] =
                            dot(qh, kc + row, HD) * scale;
                    }
                    for (int rr = 0; rr < n; ++rr) {
                        const int delta = r - rr;
                        if (WIN > 0 && (delta >= WIN || -delta >= WIN))
                            continue;
                        scores[(size_t)ns++] =
                            dot(qh, kb_all + (size_t)rr * KVD +
                                (size_t)kh * HD, HD) * scale;
                    }
                    duma::ref::softmax_row(scores, ns, scores);
                    float* oh = attn + (size_t)r * NH * HD +
                                (size_t)head * HD;
                    std::memset(oh, 0, sizeof(float) * (size_t)HD);
                    int s = 0;
                    for (int64_t p = lo; p < hi_ctx; ++p) {
                        const int64_t delta = qp - p;
                        if (WIN > 0 && (delta >= WIN || -delta >= WIN))
                            continue;
                        const float wgt = scores[(size_t)s++];
                        const float* vr = vc +
                            (size_t)(p % CAP) * (size_t)KVD +
                            (size_t)kh * HD;
                        for (int e = 0; e < HD; ++e)
                            oh[(size_t)e] += wgt * vr[(size_t)e];
                    }
                    for (int rr = 0; rr < n; ++rr) {
                        const int delta = r - rr;
                        if (WIN > 0 && (delta >= WIN || -delta >= WIN))
                            continue;
                        const float wgt = scores[(size_t)s++];
                        const float* vr = vb_all +
                            (size_t)rr * KVD + (size_t)kh * HD;
                        for (int e = 0; e < HD; ++e)
                            oh[(size_t)e] += wgt * vr[(size_t)e];
                    }
                }
            });
        }

        // ---- o_proj：全部位置一次设备批次 -------------------------------
        if (n > 1 && can_fast_gemm(DL.o, bk_)) {
            gemm(DL.o, attn, n, ob, /*fast=*/true);
        } else {
            kernels::begin_projection_batch();
            for (int r = 0; r < n; ++r)
                gemv(DL.o, attn + (size_t)r * NH * HD, ob + (size_t)r * H);
            kernels::end_projection_batch();
        }
        // 动态卷积 finish（动态核 = prepare 输出的后半）→ 残差。
        // 必须整块 n 行一起卷积：off>0 的因果 tap 要读前一行的 ob（若逐行
        // 以 n=1 调用会把每行当序列起点、丢掉跨位置项，导致位置 1+ 失真）。
        dyn_conv(ob, n, H, dynA + (size_t)AC.K * AC.groups,
                 AC.base.data() + (size_t)AC.K * H,
                 AC.K, AC.groups, AC.G, h, D2G);
        for (int r = 0; r < n; ++r)
            duma::ref::residual_add(x + (size_t)r * H, h + (size_t)r * H, H);

        // ---- MLP：pre-norm → 动态卷积 prepare → SwiGLU → down → finish --
        for (int r = 0; r < n; ++r)
            rms_plain(x + (size_t)r * H, DL.ln2.data(), H, eps,
                      h + (size_t)r * H);
        if (n > 1 && can_fast_gemm(MC.proj, bk_)) {
            gemm(MC.proj, h, n, dynM, /*fast=*/true);
        } else {
            kernels::begin_projection_batch();
            for (int r = 0; r < n; ++r)
                gemv(MC.proj, h + (size_t)r * H,
                     dynM + (size_t)r * (size_t)D2G);
            kernels::end_projection_batch();
        }
        dyn_conv(h, n, H, dynM, MC.base.data(),
                 MC.K, MC.groups, MC.G, c0, D2G);
        if (n > 1 && can_fast_gemm(DL.gate, bk_) &&
            can_fast_gemm(DL.up, bk_) && can_fast_gemm(DL.down, bk_)) {
            // 批量 gemm：n 行共享一次 gate/up 权重读取；swiglu 后压缩到
            // sg 的连续 (n, I) 布局供 down 的批量 gemm 读取。
            ensure(sg, (int64_t)n * I);
            ensure(sup, (int64_t)n * I);
            kernels::begin_projection_batch();
            gemm(DL.gate, c0, n, sg.data(), /*fast=*/true);
            gemm(DL.up, c0, n, sup.data(), /*fast=*/true);
            kernels::end_projection_batch();
            for (int r = 0; r < n; ++r) {
                float* row_gu = gu + (size_t)r * 2 * I;
                std::memcpy(row_gu, sg.data() + (size_t)r * I,
                            sizeof(float) * (size_t)I);
                std::memcpy(row_gu + I, sup.data() + (size_t)r * I,
                            sizeof(float) * (size_t)I);
                ops::swiglu(row_gu, I, host.pool());
                std::memcpy(sg.data() + (size_t)r * I, row_gu,
                            sizeof(float) * (size_t)I);
            }
            gemm(DL.down, sg.data(), n, ob, /*fast=*/true);
        } else {
            kernels::begin_projection_batch();
            for (int r = 0; r < n; ++r)
                gemv2(DL.gate, DL.up, c0 + (size_t)r * H,
                      gu + (size_t)r * 2 * I, gu + (size_t)r * 2 * I + I);
            kernels::end_projection_batch();
            for (int r = 0; r < n; ++r)
                ops::swiglu(gu + (size_t)r * 2 * I, I, host.pool());
            kernels::begin_projection_batch();
            for (int r = 0; r < n; ++r)
                gemv(DL.down, gu + (size_t)r * 2 * I, ob + (size_t)r * H);
            kernels::end_projection_batch();
        }
        // MLP finish 同理：整块 n 行卷积，保留跨位置因果 tap。
        dyn_conv(ob, n, H, dynM + (size_t)MC.K * MC.groups,
                 MC.base.data() + (size_t)MC.K * H,
                 MC.K, MC.groups, MC.G, h, D2G);
        for (int r = 0; r < n; ++r)
            duma::ref::residual_add(x + (size_t)r * H, h + (size_t)r * H, H);
    }
    hidden_out.resize((size_t)n * H);
    for (int r = 0; r < n; ++r)
        rms_plain(x + (size_t)r * H, final_norm.data(), H, eps,
                  hidden_out.data() + (size_t)r * H);
    return true;
}

// ---------------------------------------------------------------------------
// forward_block：块 logits（目标 lm_head × output_multiplier → softcap；
// drafter 无自有输出头）
// ---------------------------------------------------------------------------
bool MuseGlimmer::Spec::forward_block(const std::vector<int>& block, int pos,
                                      std::vector<float>& logits,
                                      const MuseGlimmer& host) {
    std::vector<float> hid;
    if (!run_stack(block, pos, hid, host)) return false;
    const int n = (int)block.size();
    const float mult = (float)host.cfg_.output_multiplier;
    const float cap  = (float)host.cfg_.final_logit_softcapping;
    // lm_head 逐行精确投影：必须用与 verify 目标 logits 数值一致的 fp32
    // 累加内核（不能用近似 half-MMA 批量 gemm —— 它会改变 top-1 使所有
    // 草稿被拒，实测接受率 0% vs 精确路径 23%）。n 行合并进一次设备提交。
    ensure(shid, (int64_t)n * H);
    ensure(shout, (int64_t)n * V);
    std::memcpy(shid.data(), hid.data(), sizeof(float) * (size_t)n * H);
    gemv_rows(host.lm_head_, shid.data(), n, shout.data());
    logits.resize((size_t)n * (size_t)V);
    std::memcpy(logits.data(), shout.data(), sizeof(float) * (size_t)n * V);
    for (int r = 0; r < n; ++r)
        finish_logits(logits.data() + (size_t)r * V, V, mult, cap);
    return true;
}

// ---------------------------------------------------------------------------
// run_block：块前向 + 双码本 selector lattice
//
// 每草稿位置（块行 1..n-1）：logits top-k 候选；转移打分（unary 折入，
// L2 贪心游走等价参考实现 CandidateSelector::select 的 argmax 链）：
//   score(c|prev) = unary(c) +
//       Σ_r pred_cb[prev][r] * hproj[r] * succ_cb[c][r]
// 其中 hproj = hidden_projection(hidden)（秩 RANK），prev 为锚点（p=0）
// 或上一位置候选。
// ---------------------------------------------------------------------------
bool MuseGlimmer::Spec::run_block(const std::vector<int>& block, int pos,
                                  SelectorLattice& out,
                                  const MuseGlimmer& host) {
    out = SelectorLattice{};

    const int n = (int)block.size();
    const int n_pos = n - 1;                 // 草稿位置 = 块行 1..n-1
    if (n_pos <= 0) return false;
    std::vector<float> hid;
    if (!run_stack(block, pos, hid, host)) return false;

    const float mult = (float)host.cfg_.output_multiplier;
    const float cap  = (float)host.cfg_.final_logit_softcapping;
    // lm_head 只算草稿位置（块行 1..n-1，锚点行 0 的 logits 不用）
    // gemv 一次设备提交：fp32 累加保证草稿 top-k 与 verify 数值一致。
    ensure(shid, (int64_t)n_pos * H);
    ensure(shout, (int64_t)n_pos * V);
    std::memcpy(shid.data(), hid.data() + (size_t)H,
                sizeof(float) * (size_t)n_pos * H);
    if (n_pos >= 2 && can_fast_gemm(host.lm_head_, bk_)) {
        gemm(host.lm_head_, shid.data(), n_pos, shout.data(), /*fast=*/true);
    } else {
        gemv_rows(host.lm_head_, shid.data(), n_pos, shout.data());
    }

    // selector hidden projection：hproj[p] = sel_proj @ hid[r=p+1]（shid 第 p 行）
    ensure(sproj, (int64_t)n_pos * RANK);
    gemv_rows(sel_proj, shid.data(), n_pos, sproj.data());

    const int k = std::min(KSEL, V);
    std::vector<float> pv(RANK), pvh(RANK), sv_rows((size_t)k * RANK);
    out = SelectorLattice{};
    out.top_k = KSEL;
    out.n_positions = n_pos;
    out.token_ids.assign((size_t)n_pos * (size_t)KSEL, -1);
    out.token_scores.assign((size_t)n_pos * (size_t)KSEL, 0.f);
    out.transitions.assign((size_t)n_pos * (size_t)KSEL * (size_t)KSEL, 0.f);
    std::vector<int> tidx((size_t)k);
    std::vector<float> tval((size_t)k);
    for (int p = 0; p < n_pos; ++p) {
        const float* row = shout.data() + (size_t)p * V;
        // finish_logits 严格单调（mult>0），先按原始 logit 线性求 top-k，
        // 再只对 k 个胜者算 softcap——避免对 20 万词表逐个 tanh 与全量排序。
        int cnt = 0, min_pos = 0;
        float min_val = 0.f;
        for (int i = 0; i < V; ++i) {
            const float v = row[i];
            if (cnt < k) {
                tidx[cnt] = i;
                tval[cnt] = v;
                ++cnt;
                if (cnt == k) {
                    min_pos = 0;
                    min_val = tval[0];
                    for (int j = 1; j < k; ++j)
                        if (tval[j] < min_val) {
                            min_val = tval[j];
                            min_pos = j;
                        }
                }
            } else if (v > min_val) {
                tidx[min_pos] = i;
                tval[min_pos] = v;
                min_pos = 0;
                min_val = tval[0];
                for (int j = 1; j < k; ++j)
                    if (tval[j] < min_val) {
                        min_val = tval[j];
                        min_pos = j;
                    }
            }
        }
        // k 个胜者按 logit 降序（插入排序）
        for (int a = 1; a < k; ++a) {
            const int ti = tidx[a];
            const float tv = tval[a];
            int b = a - 1;
            while (b >= 0 && tval[b] < tv) {
                tval[b + 1] = tval[b];
                tidx[b + 1] = tidx[b];
                --b;
            }
            tval[b + 1] = tv;
            tidx[b + 1] = ti;
        }
        for (int i = 0; i < k; ++i) {
            out.token_ids[(size_t)p * KSEL + i] = tidx[i];
            out.token_scores[(size_t)p * KSEL + i] =
                duma::ref::softcap(tval[i] * mult, cap);
            host.dequant_row(sel_succ_cb, tidx[i],
                             sv_rows.data() + (size_t)i * RANK);
        }
        // 转移打分（unary 折入）：succ_cb 每位置只反量化 k 次（而非 k*k 次）
        float* trans = out.transitions.data() +
            (size_t)p * (size_t)KSEL * (size_t)KSEL;
        const float* hp = sproj.data() + (size_t)p * RANK;
        for (int i = 0; i < k; ++i) {
            const int64_t prev = (p == 0)
                ? (int64_t)block[0]              // 锚点为前驱
                : (int64_t)out.token_ids[(size_t)(p - 1) * KSEL + i];
            host.dequant_row(sel_pred_cb, prev, pv.data());
            for (int r2 = 0; r2 < RANK; ++r2)
                pvh[(size_t)r2] = pv[(size_t)r2] * hp[(size_t)r2];
            for (int c = 0; c < k; ++c)
                trans[(size_t)i * KSEL + c] =
                    out.token_scores[(size_t)p * KSEL + c] +
                    dot(pvh.data(), sv_rows.data() + (size_t)c * RANK, RANK);
        }
    }
    return out.valid();
}

} // namespace lhm
