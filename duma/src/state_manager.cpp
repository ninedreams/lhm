// L0 设备持久状态管理器实现。
//
// 只有本文件接触 duma::cuda 的 alloc_dev / h2d / d2h / graph_* API；
// 上层（L2 执行器、L3 模型）经 duma/state_manager.h 的命名视图与语义化
// 操作使用。非 CUDA 构建下 cuda_gemv_stub.cpp 提供返回失败的桩，本类
// 因此保持「设备状态未就绪」的可链接语义。
#include "duma/state_manager.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "duma/cuda_gemv.h"

namespace duma {

struct StateManager::Impl {
    StateSpec spec{};
    bool   ready = false;
    int    n_full = 0, n_dn = 0;
    int    conv_dim = 0;         // C = 2*nk*dk + nv*dv
    size_t kv_row = 0;           // n_kv_heads * head_dim
    size_t kv_elems = 0;         // n_full * max_ctx * kv_row（K 或 V）
    size_t state_elems = 0;      // n_dn * nv*dk*dv
    size_t hist_elems = 0;       // n_dn * (kw-1)*C
    size_t bytes = 0;
    std::string error;

    // 设备端持久对象
    float* k_cache = nullptr;
    float* v_cache = nullptr;
    float* q_norm  = nullptr;
    float* k_norm  = nullptr;
    float* rope_cos = nullptr;
    float* rope_sin = nullptr;
    int*   pos_dev = nullptr;
    float* dn_state = nullptr;
    float* dn_conv_hist = nullptr;
    float* weights = nullptr;    // 小权重 blob 基址

    // blob 内分段基址（与 L2 设备视图偏移约定一致）
    float* w_input_ln = nullptr;
    float* w_post_ln  = nullptr;
    float* w_final    = nullptr;
    float* w_conv     = nullptr;
    float* w_a_log    = nullptr;
    float* w_dt_bias  = nullptr;
    float* w_gnorm    = nullptr;

    // ---- 异构分层布局（Gemma4）------------------------------------------
    bool   layered = false;
    int    l_layers = 0, l_h = 0, l_ple = 0, l_nkv = 0;
    int    l_half_f = 0, l_half_s = 0;
    size_t off_final = 0, off_ple_norm = 0;
    std::vector<size_t> l_off_in_ln, l_off_post_attn, l_off_pre_ff;
    std::vector<size_t> l_off_post_ff, l_off_post_ple;
    std::vector<size_t> l_off_q_norm, l_off_k_norm;
    std::vector<size_t> l_kv_off;
    std::vector<int>    l_kv_hd;
    float* rope_cos_f = nullptr;
    float* rope_sin_f = nullptr;
    float* rope_cos_s = nullptr;
    float* rope_sin_s = nullptr;

    void* exec = nullptr;        // 录制好的整图
    std::vector<void*> owned;    // 所有 alloc_dev 结果，release 时统一释放

    bool fail(const char* what) {
        error = what;
        return false;
    }

    bool alloc(size_t nbytes, void** out) {
        if (!duma::cuda::alloc_dev(nbytes, out)) {
            error = "alloc_dev failed";
            return false;
        }
        owned.push_back(*out);
        bytes += nbytes;
        return true;
    }

    template <class T>
    bool alloc_f32(size_t elems, T** out) {
        return alloc(elems * sizeof(T), (void**)out);
    }

    bool write(void* dst, const void* src, size_t nbytes) {
        if (!duma::cuda::h2d(dst, src, nbytes)) {
            error = "h2d failed";
            return false;
        }
        return true;
    }

    bool write_zeros(void* dst, size_t elems) {
        if (elems == 0) return true;
        // 分块清零：大 KV cache（GB 级）不能一次性在主机侧分配等量零缓冲。
        const size_t chunk = 1u << 20;   // 1M floats = 4MB
        std::vector<float> zeros(std::min(elems, chunk), 0.f);
        for (size_t off = 0; off < elems; off += zeros.size()) {
            const size_t n = std::min(zeros.size(), elems - off);
            if (!write(static_cast<float*>(dst) + off, zeros.data(),
                       n * sizeof(float)))
                return false;
        }
        return true;
    }
};

StateManager::StateManager() : impl_(new Impl) {}
StateManager::~StateManager() { release(); }

bool StateManager::ready() const { return impl_->ready; }
size_t StateManager::bytes() const { return impl_->bytes; }
const char* StateManager::error() const { return impl_->error.c_str(); }

bool StateManager::upload(void* dst, const void* src, size_t nbytes) {
    if (!impl_->ready || !dst || !src) return impl_->fail("upload: not ready");
    return impl_->write(dst, src, nbytes);
}

bool StateManager::download(void* dst, const void* src, size_t nbytes) {
    if (!impl_->ready || !dst || !src) return impl_->fail("download: not ready");
    if (!duma::cuda::d2h(dst, src, nbytes)) return impl_->fail("d2h failed");
    return true;
}

void StateManager::release() {
    if (impl_->exec) {
        duma::cuda::graph_destroy(impl_->exec);
        impl_->exec = nullptr;
    }
    for (void* p : impl_->owned) duma::cuda::free_dev(p);
    *impl_ = Impl{};
}

bool StateManager::init(const StateSpec& spec) {
    release();
    Impl& s = *impl_;
    s.spec = spec;
    const auto bad = [&](const char* why) { return s.fail(why); };
    if (spec.n_layers <= 0 || spec.hidden <= 0 || spec.n_kv_heads <= 0 ||
        spec.head_dim <= 0 || spec.rot_half <= 0 || spec.max_ctx <= 0 ||
        spec.nk <= 0 || spec.nv <= 0 || spec.dk <= 0 || spec.dv <= 0 ||
        spec.kw <= 0 || !spec.layers || !spec.final_norm)
        return bad("state spec: invalid shapes");
    for (int li = 0; li < spec.n_layers; ++li) {
        const auto& L = spec.layers[li];
        (L.full_attn ? s.n_full : s.n_dn)++;
        if (!L.input_ln || !L.post_ln) return bad("state spec: missing norm");
        if (L.full_attn) {
            if (!L.q_norm || !L.k_norm) return bad("state spec: missing qk norm");
        } else if (!L.conv_w || !L.a_log || !L.dt_bias || !L.gnorm) {
            return bad("state spec: missing deltanet weights");
        }
    }
    if (s.n_full == 0 || s.n_dn == 0) return bad("state spec: no mixed layers");
    s.conv_dim = 2 * spec.nk * spec.dk + spec.nv * spec.dv;
    s.kv_row = (size_t)spec.n_kv_heads * spec.head_dim;
    s.kv_elems = (size_t)s.n_full * spec.max_ctx * s.kv_row;
    s.state_elems = (size_t)s.n_dn * spec.nv * spec.dk * spec.dv;
    s.hist_elems = (size_t)s.n_dn * (spec.kw - 1) * s.conv_dim;

    // 上下文容量预检：scores 走每 block 共享内存，装不下 max_ctx 时
    // 拒绝启用设备状态（调用方整体回退 host），绝不静默截断历史。
    if (!duma::cuda::attention_prepare(spec.max_ctx))
        return bad("attention_prepare: shared memory cannot hold max_ctx");

    // ---- KV cache（每层连续，K/V 各一块）--------------------------------
    const size_t kv_bytes = s.kv_elems * sizeof(float);
    if (!s.alloc(kv_bytes, (void**)&s.k_cache) ||
        !s.alloc(kv_bytes, (void**)&s.v_cache) ||
        !s.write_zeros(s.k_cache, s.kv_elems) ||
        !s.write_zeros(s.v_cache, s.kv_elems))
        goto fail_cleanup;

    // ---- per-head QK norm 权重 / rope 缓冲 -------------------------------
    {
        const size_t norm_elems = (size_t)s.n_full * spec.head_dim;
        if (!s.alloc_f32(norm_elems, &s.q_norm) ||
            !s.alloc_f32(norm_elems, &s.k_norm) ||
            !s.alloc_f32((size_t)spec.rot_half, &s.rope_cos) ||
            !s.alloc_f32((size_t)spec.rot_half, &s.rope_sin))
            goto fail_cleanup;
        int fa = 0;
        for (int li = 0; li < spec.n_layers; ++li) {
            const auto& L = spec.layers[li];
            if (!L.full_attn) continue;
            if (!s.write(s.q_norm + (size_t)fa * spec.head_dim, L.q_norm,
                         (size_t)spec.head_dim * sizeof(float)) ||
                !s.write(s.k_norm + (size_t)fa * spec.head_dim, L.k_norm,
                         (size_t)spec.head_dim * sizeof(float)))
                goto fail_cleanup;
            ++fa;
        }
    }

    // ---- DeltaNet 递推状态 / conv 历史 / 设备端位置变量 ------------------
    if (!s.alloc_f32(s.state_elems, &s.dn_state) ||
        !s.alloc_f32(s.hist_elems, &s.dn_conv_hist) ||
        !s.write_zeros(s.dn_state, s.state_elems) ||
        !s.write_zeros(s.dn_conv_hist, s.hist_elems) ||
        !s.alloc_f32(1, &s.pos_dev))
        goto fail_cleanup;

    // ---- 设备端小权重 blob ----------------------------------------------
    // [input_ln(n_layers*H) | post_ln(n_layers*H) | final_norm(H) |
    //  conv_w(n_dn*C*kw) | a_log(n_dn*nv) | dt_bias(n_dn*nv) | gnorm(n_dn*dv)]
    {
        const size_t H = (size_t)spec.hidden;
        const size_t norm_elems = ((size_t)2 * spec.n_layers + 1) * H;
        const size_t conv_elems = (size_t)s.n_dn * s.conv_dim * spec.kw;
        const size_t a_log_elems = (size_t)s.n_dn * spec.nv;
        const size_t dt_bias_elems = (size_t)s.n_dn * spec.nv;
        const size_t gnorm_elems = (size_t)s.n_dn * spec.dv;
        const size_t total = norm_elems + conv_elems + a_log_elems +
                             dt_bias_elems + gnorm_elems;
        if (!s.alloc_f32(total, &s.weights)) goto fail_cleanup;
        float* w = s.weights;
        s.w_input_ln = w;
        for (int li = 0; li < spec.n_layers; ++li) {
            if (!s.write(w, spec.layers[li].input_ln, H * sizeof(float)))
                goto fail_cleanup;
            w += H;
        }
        s.w_post_ln = w;
        for (int li = 0; li < spec.n_layers; ++li) {
            if (!s.write(w, spec.layers[li].post_ln, H * sizeof(float)))
                goto fail_cleanup;
            w += H;
        }
        s.w_final = w;
        if (!s.write(w, spec.final_norm, H * sizeof(float))) goto fail_cleanup;
        w += H;
        s.w_conv = w;
        for (int li = 0; li < spec.n_layers; ++li) {
            const auto& L = spec.layers[li];
            if (L.full_attn) continue;
            if (!s.write(w, L.conv_w,
                         (size_t)s.conv_dim * spec.kw * sizeof(float)))
                goto fail_cleanup;
            w += (size_t)s.conv_dim * spec.kw;
        }
        s.w_a_log = w;
        for (int li = 0; li < spec.n_layers; ++li) {
            const auto& L = spec.layers[li];
            if (L.full_attn) continue;
            if (!s.write(w, L.a_log, (size_t)spec.nv * sizeof(float)))
                goto fail_cleanup;
            w += spec.nv;
        }
        s.w_dt_bias = w;
        for (int li = 0; li < spec.n_layers; ++li) {
            const auto& L = spec.layers[li];
            if (L.full_attn) continue;
            if (!s.write(w, L.dt_bias, (size_t)spec.nv * sizeof(float)))
                goto fail_cleanup;
            w += spec.nv;
        }
        s.w_gnorm = w;
        for (int li = 0; li < spec.n_layers; ++li) {
            const auto& L = spec.layers[li];
            if (L.full_attn) continue;
            if (!s.write(w, L.gnorm, (size_t)spec.dv * sizeof(float)))
                goto fail_cleanup;
            w += spec.dv;
        }
    }
    s.error.clear();
    s.ready = true;
    return true;

fail_cleanup: {
    const std::string reason = impl_->error;
    release();   // 释放半成品，绝不留下「部分状态在设备」的残局
    impl_->error = reason.empty() ? "state init failed" : reason;
    return false;
}
}

// ---------------------------------------------------------------------------
// 异构分层布局（Gemma4）
// ---------------------------------------------------------------------------
bool StateManager::init_layered(const LayeredStateSpec& spec) {
    release();
    const auto bail = [&](const std::string& why) -> bool {
        release();
        impl_->error = why;
        return false;
    };
    Impl& s = *impl_;
    if (spec.n_layers <= 0 || spec.hidden <= 0 || spec.max_ctx <= 0 ||
        spec.n_kv_heads <= 0 || spec.n_kv_layers <= 0 ||
        spec.half_full <= 0 || spec.half_slide <= 0 || !spec.layers ||
        !spec.final_norm)
        return bail("layered state spec: invalid shapes");
    if (spec.ple_dim < 0 || (spec.ple_dim > 0 && !spec.ple_proj_norm))
        return bail("layered state spec: invalid ple");
    if (!duma::cuda::attention_prepare(spec.max_ctx))
        return bail("attention_prepare: device unavailable");

    s.layered  = true;
    s.l_layers = spec.n_layers;
    s.l_h      = spec.hidden;
    s.l_ple    = spec.ple_dim;
    s.l_nkv    = spec.n_kv_heads;
    s.l_half_f = spec.half_full;
    s.l_half_s = spec.half_slide;

    const size_t nl = (size_t)spec.n_layers;
    const size_t H  = (size_t)spec.hidden;
    int prev_kv = 0;
    for (size_t li = 0; li < nl; ++li) {
        const auto& L = spec.layers[li];
        if (L.head_dim <= 0 || !L.input_ln || !L.post_attn_ln ||
            !L.pre_ff_ln || !L.post_ff_ln || !L.q_norm)
            return bail("layered state spec: missing layer weights");
        if (L.has_kv) {
            if (L.kv_index != prev_kv || !L.k_norm)
                return bail("layered state spec: bad kv layer/index");
            ++prev_kv;
        } else if (L.kv_src < 0 || L.kv_src >= (int)li ||
                   !spec.layers[L.kv_src].has_kv) {
            return bail("layered state spec: bad kv_src");
        }
        if (spec.ple_dim > 0 && !L.post_ple_norm)
            return bail("layered state spec: missing post_ple_norm");
    }
    if (prev_kv != spec.n_kv_layers)
        return bail("layered state spec: n_kv_layers mismatch");

    // ---- KV cache：逐 KV 层连续，块内按层偏移（异构 head_dim）----------
    s.l_kv_off.resize((size_t)spec.n_kv_layers);
    s.l_kv_hd.resize((size_t)spec.n_kv_layers);
    size_t kv_total = 0;
    for (size_t li = 0; li < nl; ++li) {
        const auto& L = spec.layers[li];
        if (!L.has_kv) continue;
        const size_t idx = (size_t)L.kv_index;
        s.l_kv_off[idx] = kv_total;
        s.l_kv_hd[idx]  = L.head_dim;
        kv_total += (size_t)spec.max_ctx * (size_t)spec.n_kv_heads *
                    (size_t)L.head_dim;
    }
    if (!s.alloc(kv_total * sizeof(float), (void**)&s.k_cache) ||
        !s.alloc(kv_total * sizeof(float), (void**)&s.v_cache) ||
        !s.write_zeros(s.k_cache, kv_total) ||
        !s.write_zeros(s.v_cache, kv_total))
        return bail("layered state: kv alloc failed");

    // ---- 设备端 norm 权重 blob（逐层偏移，异构 head_dim）---------------
    s.l_off_in_ln.resize(nl);
    s.l_off_post_attn.resize(nl);
    s.l_off_pre_ff.resize(nl);
    s.l_off_post_ff.resize(nl);
    s.l_off_post_ple.resize(nl);
    s.l_off_q_norm.resize(nl);
    s.l_off_k_norm.resize(nl);
    size_t off = 0;
    for (size_t li = 0; li < nl; ++li) { s.l_off_in_ln[li] = off; off += H; }
    for (size_t li = 0; li < nl; ++li) { s.l_off_post_attn[li] = off; off += H; }
    for (size_t li = 0; li < nl; ++li) { s.l_off_pre_ff[li] = off; off += H; }
    for (size_t li = 0; li < nl; ++li) { s.l_off_post_ff[li] = off; off += H; }
    if (spec.ple_dim > 0) {
        for (size_t li = 0; li < nl; ++li) { s.l_off_post_ple[li] = off; off += H; }
    }
    for (size_t li = 0; li < nl; ++li) {
        s.l_off_q_norm[li] = off;
        off += (size_t)spec.layers[li].head_dim;
    }
    for (size_t li = 0; li < nl; ++li) {
        const auto& L = spec.layers[li];
        s.l_off_k_norm[li] = off;
        if (L.has_kv) off += (size_t)L.head_dim;
    }
    s.off_final = off; off += H;
    s.off_ple_norm = off;
    if (spec.ple_dim > 0) off += (size_t)spec.ple_dim;
    if (!s.alloc(off * sizeof(float), (void**)&s.weights))
        return bail("layered state: norm alloc failed");

    auto wr = [&](size_t at, const float* src, size_t n) {
        return src && s.write(s.weights + at, src, n * sizeof(float));
    };
    for (size_t li = 0; li < nl; ++li) {
        const auto& L = spec.layers[li];
        if (!wr(s.l_off_in_ln[li], L.input_ln, H) ||
            !wr(s.l_off_post_attn[li], L.post_attn_ln, H) ||
            !wr(s.l_off_pre_ff[li], L.pre_ff_ln, H) ||
            !wr(s.l_off_post_ff[li], L.post_ff_ln, H) ||
            !wr(s.l_off_q_norm[li], L.q_norm, (size_t)L.head_dim))
            return bail("layered state: norm upload failed");
        if (L.has_kv && !wr(s.l_off_k_norm[li], L.k_norm, (size_t)L.head_dim))
            return bail("layered state: k_norm upload failed");
        if (spec.ple_dim > 0 &&
            !wr(s.l_off_post_ple[li], L.post_ple_norm, H))
            return bail("layered state: post_ple_norm upload failed");
    }
    if (!wr(s.off_final, spec.final_norm, H))
        return bail("layered state: final_norm upload failed");
    if (spec.ple_dim > 0 &&
        !wr(s.off_ple_norm, spec.ple_proj_norm, (size_t)spec.ple_dim))
        return bail("layered state: ple_proj_norm upload failed");

    // ---- 双 RoPE 表 + 位置变量 -----------------------------------------
    if (!s.alloc_f32((size_t)spec.half_full, &s.rope_cos_f) ||
        !s.alloc_f32((size_t)spec.half_full, &s.rope_sin_f) ||
        !s.alloc_f32((size_t)spec.half_slide, &s.rope_cos_s) ||
        !s.alloc_f32((size_t)spec.half_slide, &s.rope_sin_s) ||
        !s.write_zeros(s.rope_cos_f, (size_t)spec.half_full) ||
        !s.write_zeros(s.rope_sin_f, (size_t)spec.half_full) ||
        !s.write_zeros(s.rope_cos_s, (size_t)spec.half_slide) ||
        !s.write_zeros(s.rope_sin_s, (size_t)spec.half_slide) ||
        !s.alloc_f32(1, &s.pos_dev))
        return bail("layered state: rope/pos alloc failed");

    s.error.clear();
    s.ready = true;
    return true;
}

// ---------------------------------------------------------------------------
// 命名视图
// ---------------------------------------------------------------------------
#define LHM_STATE_PTR(field, idx, count, stride)                              \
    (impl_->ready && impl_->field && (idx) >= 0 && (idx) < (count)            \
         ? impl_->field + (size_t)(idx) * (stride) : nullptr)

float* StateManager::k_cache(int fa) const {
    return LHM_STATE_PTR(k_cache, fa, impl_->n_full,
                         (size_t)impl_->spec.max_ctx * impl_->kv_row);
}
float* StateManager::v_cache(int fa) const {
    return LHM_STATE_PTR(v_cache, fa, impl_->n_full,
                         (size_t)impl_->spec.max_ctx * impl_->kv_row);
}
float* StateManager::q_norm(int fa) const {
    return LHM_STATE_PTR(q_norm, fa, impl_->n_full, impl_->spec.head_dim);
}
float* StateManager::k_norm(int fa) const {
    return LHM_STATE_PTR(k_norm, fa, impl_->n_full, impl_->spec.head_dim);
}
float* StateManager::rope_cos() const {
    if (!impl_->ready) return nullptr;
    return impl_->rope_cos ? impl_->rope_cos : impl_->rope_cos_f;
}
float* StateManager::rope_sin() const {
    if (!impl_->ready) return nullptr;
    return impl_->rope_sin ? impl_->rope_sin : impl_->rope_sin_f;
}
int*   StateManager::position() const { return impl_->ready ? impl_->pos_dev : nullptr; }
float* StateManager::dn_state(int dn) const {
    return LHM_STATE_PTR(dn_state, dn, impl_->n_dn,
                         (size_t)impl_->spec.nv * impl_->spec.dk *
                             impl_->spec.dv);
}
float* StateManager::dn_conv_hist(int dn) const {
    return LHM_STATE_PTR(dn_conv_hist, dn, impl_->n_dn,
                         (size_t)(impl_->spec.kw - 1) * impl_->conv_dim);
}
float* StateManager::weight_input_ln(int li) const {
    return LHM_STATE_PTR(w_input_ln, li, impl_->spec.n_layers,
                         impl_->spec.hidden);
}
float* StateManager::weight_post_ln(int li) const {
    return LHM_STATE_PTR(w_post_ln, li, impl_->spec.n_layers,
                         impl_->spec.hidden);
}
float* StateManager::weight_final_norm() const {
    return impl_->ready ? impl_->w_final : nullptr;
}
float* StateManager::weight_conv(int dn) const {
    return LHM_STATE_PTR(w_conv, dn, impl_->n_dn,
                         (size_t)impl_->conv_dim * impl_->spec.kw);
}
float* StateManager::weight_a_log(int dn) const {
    return LHM_STATE_PTR(w_a_log, dn, impl_->n_dn, impl_->spec.nv);
}
float* StateManager::weight_dt_bias(int dn) const {
    return LHM_STATE_PTR(w_dt_bias, dn, impl_->n_dn, impl_->spec.nv);
}
float* StateManager::weight_gnorm(int dn) const {
    return LHM_STATE_PTR(w_gnorm, dn, impl_->n_dn, impl_->spec.dv);
}
#undef LHM_STATE_PTR

// ---- 异构分层视图 ---------------------------------------------------------
#define LHM_LAYERED_PTR(offvec, idx)                                          \
    (impl_->ready && impl_->layered && impl_->weights && (idx) >= 0 &&        \
             (idx) < impl_->l_layers && !impl_->offvec.empty()                 \
         ? impl_->weights + impl_->offvec[(size_t)(idx)]                      \
         : nullptr)

float* StateManager::l_input_ln(int li) const {
    return LHM_LAYERED_PTR(l_off_in_ln, li);
}
float* StateManager::l_post_attn_ln(int li) const {
    return LHM_LAYERED_PTR(l_off_post_attn, li);
}
float* StateManager::l_pre_ff_ln(int li) const {
    return LHM_LAYERED_PTR(l_off_pre_ff, li);
}
float* StateManager::l_post_ff_ln(int li) const {
    return LHM_LAYERED_PTR(l_off_post_ff, li);
}
float* StateManager::l_post_ple_norm(int li) const {
    return LHM_LAYERED_PTR(l_off_post_ple, li);
}
float* StateManager::l_q_norm(int li) const {
    return LHM_LAYERED_PTR(l_off_q_norm, li);
}
float* StateManager::l_k_norm(int li) const {
    return LHM_LAYERED_PTR(l_off_k_norm, li);
}
#undef LHM_LAYERED_PTR

float* StateManager::l_final_norm() const {
    if (!impl_->ready || !impl_->layered || !impl_->weights) return nullptr;
    return impl_->weights + impl_->off_final;
}
float* StateManager::l_ple_proj_norm() const {
    if (!impl_->ready || !impl_->layered || !impl_->weights ||
        impl_->l_ple <= 0)
        return nullptr;
    return impl_->weights + impl_->off_ple_norm;
}
float* StateManager::l_kv_k(int kv_idx) const {
    if (!impl_->ready || !impl_->layered || !impl_->k_cache || kv_idx < 0 ||
        kv_idx >= (int)impl_->l_kv_off.size())
        return nullptr;
    return impl_->k_cache + impl_->l_kv_off[(size_t)kv_idx];
}
float* StateManager::l_kv_v(int kv_idx) const {
    if (!impl_->ready || !impl_->layered || !impl_->v_cache || kv_idx < 0 ||
        kv_idx >= (int)impl_->l_kv_off.size())
        return nullptr;
    return impl_->v_cache + impl_->l_kv_off[(size_t)kv_idx];
}
float* StateManager::l_rope_cos_full() const {
    return impl_->ready && impl_->layered ? impl_->rope_cos_f : nullptr;
}
float* StateManager::l_rope_sin_full() const {
    return impl_->ready && impl_->layered ? impl_->rope_sin_f : nullptr;
}
float* StateManager::l_rope_cos_slide() const {
    return impl_->ready && impl_->layered ? impl_->rope_cos_s : nullptr;
}
float* StateManager::l_rope_sin_slide() const {
    return impl_->ready && impl_->layered ? impl_->rope_sin_s : nullptr;
}

// ---------------------------------------------------------------------------
// 语义化操作
// ---------------------------------------------------------------------------
bool StateManager::begin_step(int pos, const float* cos, const float* sin) {
    if (!impl_->ready || !cos || !sin) return impl_->fail("begin_step: not ready");
    const size_t rb = (size_t)impl_->spec.rot_half * sizeof(float);
    return impl_->write(impl_->rope_cos, cos, rb) &&
           impl_->write(impl_->rope_sin, sin, rb) &&
           impl_->write(impl_->pos_dev, &pos, sizeof(int));
}

bool StateManager::begin_step_layered(int pos, const float* cos_f,
                                     const float* sin_f, int half_f,
                                     const float* cos_s, const float* sin_s,
                                     int half_s) {
    if (!impl_->ready || !impl_->layered)
        return impl_->fail("begin_step_layered: not ready");
    if (!cos_f || !sin_f || !cos_s || !sin_s)
        return impl_->fail("begin_step_layered: null rope table");
    if (half_f != impl_->l_half_f || half_s != impl_->l_half_s)
        return impl_->fail("begin_step_layered: rope table size mismatch");
    return impl_->write(impl_->rope_cos_f, cos_f,
                        (size_t)half_f * sizeof(float)) &&
           impl_->write(impl_->rope_sin_f, sin_f,
                        (size_t)half_f * sizeof(float)) &&
           impl_->write(impl_->rope_cos_s, cos_s,
                        (size_t)half_s * sizeof(float)) &&
           impl_->write(impl_->rope_sin_s, sin_s,
                        (size_t)half_s * sizeof(float)) &&
           impl_->write(impl_->pos_dev, &pos, sizeof(int));
}

bool StateManager::prepare_trial(float* host_x, float* dev_x, size_t x_elems,
                                 float* host_pe, float* dev_pe,
                                 size_t pe_elems) {
    if (!impl_->ready || !host_x || !dev_x)
        return impl_->fail("prepare_trial: not ready");
    // capture 会真实执行一次 kernel：输入槽与 rope 表必须是确定值。
    std::memset(host_x, 0, x_elems * sizeof(float));
    if (!impl_->write_zeros(dev_x, x_elems)) return false;
    if (host_pe && dev_pe && pe_elems > 0) {
        std::memset(host_pe, 0, pe_elems * sizeof(float));
        if (!impl_->write_zeros(dev_pe, pe_elems)) return false;
    }
    if (impl_->layered) {
        std::vector<float> zf((size_t)impl_->l_half_f, 0.f);
        std::vector<float> zs((size_t)impl_->l_half_s, 0.f);
        if (!impl_->write(impl_->rope_cos_f, zf.data(),
                          zf.size() * sizeof(float)) ||
            !impl_->write(impl_->rope_sin_f, zf.data(),
                          zf.size() * sizeof(float)) ||
            !impl_->write(impl_->rope_cos_s, zs.data(),
                          zs.size() * sizeof(float)) ||
            !impl_->write(impl_->rope_sin_s, zs.data(),
                          zs.size() * sizeof(float)))
            return false;
        const int zero_pos = 0;
        return impl_->write(impl_->pos_dev, &zero_pos, sizeof(int));
    }
    const size_t half = (size_t)impl_->spec.rot_half;
    std::vector<float> zeros(half, 0.f);
    if (!impl_->write(impl_->rope_cos, zeros.data(), zeros.size() * sizeof(float)) ||
        !impl_->write(impl_->rope_sin, zeros.data(), zeros.size() * sizeof(float)))
        return false;
    const int zero_pos = 0;
    return impl_->write(impl_->pos_dev, &zero_pos, sizeof(int));
}

void StateManager::clear_state() {
    if (!impl_->ready) return;
    impl_->write_zeros(impl_->dn_state, impl_->state_elems);
    impl_->write_zeros(impl_->dn_conv_hist, impl_->hist_elems);
}

void StateManager::discard_trial() {
    if (!impl_->ready) return;
    if (impl_->layered) {
        // 试运行在 pos=0 写入了各 KV 层的第 0 行：只清该行（不触碰
        // 其余行，避免 GB 级全量清零）。
        for (size_t kv = 0; kv < impl_->l_kv_off.size(); ++kv) {
            const size_t row = (size_t)impl_->l_nkv * (size_t)impl_->l_kv_hd[kv];
            impl_->write_zeros(impl_->k_cache + impl_->l_kv_off[kv], row);
            impl_->write_zeros(impl_->v_cache + impl_->l_kv_off[kv], row);
        }
        return;
    }
    clear_state();
    // 录制在 pos=0 真实执行过一次 attention，KV 第 0 行留了试运行内容；
    // 首次真实 token 会覆写，但 pos>0 起步的调用可能读到残值。
    std::vector<float> zeros(impl_->kv_row, 0.f);
    const size_t rb = impl_->kv_row * sizeof(float);
    for (int fa = 0; fa < impl_->n_full; ++fa) {
        const size_t off = (size_t)fa * impl_->spec.max_ctx * impl_->kv_row;
        impl_->write(impl_->k_cache + off, zeros.data(), rb);
        impl_->write(impl_->v_cache + off, zeros.data(), rb);
    }
}

bool StateManager::begin_capture() {
    if (!impl_->ready) return false;
    return duma::cuda::graph_begin_capture();
}
void* StateManager::end_capture() {
    if (!impl_->ready) return nullptr;
    impl_->exec = duma::cuda::graph_end_capture();
    return impl_->exec;
}
void StateManager::launch() {
    if (impl_->exec) duma::cuda::graph_launch(impl_->exec);
}
bool StateManager::recorded() const { return impl_->exec != nullptr; }

} // namespace duma
