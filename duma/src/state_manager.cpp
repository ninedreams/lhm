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
        std::vector<float> zeros(elems, 0.f);
        return write(dst, zeros.data(), zeros.size() * sizeof(float));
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
float* StateManager::rope_cos() const { return impl_->ready ? impl_->rope_cos : nullptr; }
float* StateManager::rope_sin() const { return impl_->ready ? impl_->rope_sin : nullptr; }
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

bool StateManager::prepare_trial(float* host_x, float* dev_x, size_t x_elems) {
    if (!impl_->ready || !host_x || !dev_x)
        return impl_->fail("prepare_trial: not ready");
    // capture 会真实执行一次 kernel：输入槽与 rope 表必须是确定值。
    std::memset(host_x, 0, x_elems * sizeof(float));
    if (!impl_->write_zeros(dev_x, x_elems)) return false;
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
