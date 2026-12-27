// L0 host kernel 集合（原 Qwen35::exec_graph_node 的 9 个 case）。
//
// 注册式派发：每个 OpType 注册一次，Cpu / Metal 共用同一组 host kernel；
// 权重投影按 kernels::Call::backend + KernelTable 的 BackendCapability
// 决定是否走 Metal/CUDA，失败时显式落回 CPU（与旧 wgemv 语义一致）。
// 图 IR 使用 typed attrs；kernel 失败返回 false。
#include <cmath>
#include <cstdio>
#include <cstring>

#include <atomic>

#include "common/log.h"
#include "duma/cuda_gemv.h"
#include "duma/kernel_table.h"
#include "duma/metal_gemv.h"
#include "kernels/kernel_call.h"
#include "models/ops/ops.h"
#include "quant/quant.h"

namespace lhm {
namespace kernels {
namespace {

float* in(const Call& c, size_t i) {
    return c.graph->pool().ptr(c.node->inputs[i]);
}
float* out(const Call& c, size_t i) {
    return c.graph->pool().ptr(c.node->outputs[i]);
}
template <class T> const T& attrs(const Call& c) {
    return std::get<T>(c.node->attrs);
}

// ---- 后端 dtype 回退提示 ---------------------------------------------------
// 后端能力表（Metal 声明 f16 + 全部量化 dtype 1/8..15）或设备内核（CUDA
// 不含 f32）不覆盖某个权重 dtype 时，gemv 返回 false 并落回 CPU 参考路径：
// 数值一致，但 "-device metal" 的吞吐预期会落空，此前没有任何提示。这里按
// (backend, dtype) 各提示一次（热路径只多一次 relaxed atomic 读）。
const char* backend_name(duma::BackendKind bk) {
    switch (bk) {
        case duma::BackendKind::Metal: return "metal";
        case duma::BackendKind::Cuda:  return "cuda";
        default:                       return "cpu";
    }
}

std::string dtype_name(uint32_t dt) {
    if (dt == 0) return "f32";
    if (dt == 1) return "f16";
    if (dt == 5) return "bf16";
    if ((dt >= 8 && dt <= 15) || dt == 16)
        return lhm::quant::name(static_cast<lhm::quant::Type>(dt));
    return "dtype" + std::to_string(dt);
}

void warn_gemv_fallback(duma::BackendKind bk, uint32_t dtype,
                        const char* why) {
    static std::atomic<uint64_t> warned[4];
    const size_t i = static_cast<size_t>(bk);
    if (i >= 4 || dtype >= 64) return;
    const uint64_t bit = 1ull << dtype;
    if (warned[i].load(std::memory_order_relaxed) & bit) return;
    if (warned[i].fetch_or(bit, std::memory_order_relaxed) & bit) return;
    LHM_WARN("backend={} 无 {} 的 gemv 设备内核（{}）：该权重回退 CPU 参考"
             "路径，数值一致但吞吐下降",
             backend_name(bk), dtype_name(dtype), why);
}

// 派发前判定：设备后端是否真的会用 GPU 算这个 dtype。
void note_backend_dtype(duma::BackendKind bk, uint32_t dtype) {
    if (bk == duma::BackendKind::Cpu) return;
    const duma::KernelTable& t = duma::KernelTable::instance();
    if (!t.gemv_available(bk, dtype))
        warn_gemv_fallback(bk, dtype, "后端能力表 gemv_dtypes 未声明");
    else if (bk == duma::BackendKind::Cuda && !duma::cuda::dtype_ok(dtype))
        warn_gemv_fallback(bk, dtype, "CUDA 内核未实现该 dtype");
}

// 权重投影的后端路由：Capability 是唯一判据，不再有模型层布尔开关。
bool gemv_dispatch(const Call& c, const WMat& w, const float* x, float* y) {
    const duma::KernelTable& t = duma::KernelTable::instance();
    const duma::BackendKind bk = c.backend;
    note_backend_dtype(bk, w.dtype);
    if (bk == duma::BackendKind::Cuda &&
        t.gemv_available(bk, w.dtype) &&
        duma::cuda::gemv(w.dtype, w.data, x, y,
                         (uint32_t)w.rows, (uint32_t)w.cols))
        return true;
    if (bk == duma::BackendKind::Metal &&
        t.gemv_available(bk, w.dtype) &&
        w.rows <= 0xffffffff && w.cols <= 0xffffffff &&
        duma::metal::gemv_dtype(w.dtype, w.data, x, y,
                                (uint32_t)w.rows, (uint32_t)w.cols))
        return true;
    duma::metal::flush();         // CPU 读输入前先等挂起的 GPU 写完成
    c.host->host_gemv(w, x, y);   // CPU 参考路径
    return true;
}

bool gemv2_dispatch(const Call& c, const WMat& w1, const WMat& w2,
                    const float* x, float* y1, float* y2) {
    const duma::KernelTable& t = duma::KernelTable::instance();
    const duma::BackendKind bk = c.backend;
    const bool same = w1.dtype == w2.dtype && w1.cols == w2.cols &&
                      w1.rows == w2.rows;
    note_backend_dtype(bk, w1.dtype);
    if (w2.dtype != w1.dtype) note_backend_dtype(bk, w2.dtype);
    if (bk == duma::BackendKind::Cuda && same &&
        t.gemv_available(bk, w1.dtype) &&
        duma::cuda::gemv2(w1.dtype, w1.data, w2.data, x, y1, y2,
                          (uint32_t)w1.rows, (uint32_t)w1.cols))
        return true;
    if (bk == duma::BackendKind::Metal && same &&
        t.gemv_available(bk, w1.dtype) &&
        w1.rows <= 0xffffffff && w1.cols <= 0xffffffff &&
        duma::metal::gemv2_dtype(w1.dtype, w1.data, w2.data, x, y1, y2,
                                 (uint32_t)w1.rows, (uint32_t)w1.cols))
        return true;
    duma::metal::flush();
    c.host->host_gemv2(w1, w2, x, y1, y2);
    return true;
}

bool gemm_dispatch(const Call& c, const WMat& w, const float* X, int n,
                   float* Y) {
    const duma::KernelTable& t = duma::KernelTable::instance();
    note_backend_dtype(c.backend, w.dtype);
    if (c.backend == duma::BackendKind::Cuda &&
        t.gemv_available(c.backend, w.dtype) &&
        duma::cuda::gemm(w.dtype, w.data, X, n, Y,
                         (uint32_t)w.rows, (uint32_t)w.cols))
        return true;
    duma::metal::flush();
    c.host->host_gemm(w, X, n, Y);
    return true;
}

bool k_rmsnorm(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<NormAttrs>(c);
    // Metal：走同队列 GPU 内核，与相邻 gemv 并入同一 command buffer；
    // 小权重未注册时内部暂存。失败则回退 CPU 参考路径。
    if (c.backend == duma::BackendKind::Metal &&
        duma::metal::rmsnorm(in(c, 0), p.weight, out(c, 0), 1,
                             (uint32_t)p.n, p.eps, p.plus_one))
        return true;
    duma::metal::flush();   // CPU 回退路径：等挂起 GPU 写完输入再读
    if (p.plus_one)
        ops::rmsnorm_eps(in(c, 0), p.weight, p.n, p.eps, out(c, 0));
    else
        ops::rmsnorm_gated(in(c, 0), p.weight, p.n, p.eps, out(c, 0));
    return true;
}
bool k_residual_add(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const int n = attrs<ElemAttrs>(c).n;
    if (c.backend == duma::BackendKind::Metal &&
        duma::metal::residual_add(in(c, 0), in(c, 1), (uint32_t)n))
        return true;
    duma::metal::flush();
    ops::residual_add(in(c, 0), in(c, 1), n);
    return true;
}
bool k_gemv(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<MatAttrs>(c);
    if (p.row_perm) {
        // 行间接寻址（Qwen4 交织 qkvz）：设备端无对应 kernel，走 host。
        duma::metal::flush();   // host 读输入前等挂起 GPU 写完成
        c.host->host_gemv_perm(*p.weight, p.row_perm, (int64_t)p.rows,
                               in(c, 0), out(c, 0));
        return true;
    }
    return gemv_dispatch(c, *p.weight, in(c, 0), out(c, 0));
}
bool k_gemv2(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<MatAttrs>(c);
    // 融合双矩阵：[y1 | y2] 相邻布局在同一输出槽位内。
    float* y1 = out(c, 0);
    float* y2 = y1 + p.weight->rows;
    return gemv2_dispatch(c, *p.weight, *p.weight2, in(c, 0), y1, y2);
}
bool k_gemm(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<MatAttrs>(c);
    if (!gemm_dispatch(c, *p.weight, in(c, 0), p.n, out(c, 0))) return false;
    // 批量 LMHead：logit_scale（Muse Glimmer output_multiplier）+ softcap
    if (p.logit_scale != 1.f || p.softcap > 0.f) {
        float* Y = out(c, 0);
        const int64_t total = (int64_t)p.n * (int64_t)p.weight->rows;
        for (int64_t i = 0; i < total; ++i) {
            float v = p.logit_scale != 1.f ? Y[i] * p.logit_scale : Y[i];
            Y[i] = p.softcap > 0.f ? duma::ref::softcap(v, p.softcap) : v;
        }
    }
    return true;
}
bool k_attention_decode(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<AttnAttrs>(c);
    const float* rc = p.rope_cos ? p.rope_cos : c.ctx->rope_cos;
    const float* rs = p.rope_sin ? p.rope_sin : c.ctx->rope_sin;
    if (c.backend == duma::BackendKind::Metal) {
        duma::metal::AttnArgs a;
        a.qbuf = in(c, 0);
        a.kbuf = in(c, 1);
        a.vbuf = in(c, 2);
        a.out_gate = p.out_gate ? in(c, 3) : nullptr;
        a.out = out(c, 0);
        a.k_cache = p.k_cache;
        a.v_cache = p.v_cache;
        a.q_norm_w = p.q_norm_w;
        a.k_norm_w = p.k_norm_w;
        a.rope_cos = rc;
        a.rope_sin = rs;
        a.NH = p.NH;
        a.NK = p.NK;
        a.HD = p.HD;
        a.half = p.half;
        a.scale = p.scale;
        a.eps = p.eps;
        a.softcap = p.softcap;
        a.window = p.window;
        a.q_gate = p.q_gate ? 1 : 0;
        a.plain_norm = p.plain_norm ? 1 : 0;
        a.v_norm = p.v_norm ? 1 : 0;
        a.write_kv = p.write_kv ? 1 : 0;
        a.ctx_pos = c.ctx->pos;
        if (duma::metal::attention_decode(a)) return true;  // 并入 GPU 批处理
        duma::metal::flush();  // 回退 CPU 前先排空挂起 GPU 工作
    }
    ops::AttnDecodeParams ap;
    ap.NH = p.NH; ap.NK = p.NK; ap.HD = p.HD; ap.half = p.half;
    ap.scale = p.scale; ap.eps = p.eps;
    ap.q_norm_w = p.q_norm_w; ap.k_norm_w = p.k_norm_w;
    ap.k_cache = p.k_cache; ap.v_cache = p.v_cache;
    ap.window = p.window; ap.softcap = p.softcap; ap.q_gate = p.q_gate;
    ap.plain_norm = p.plain_norm; ap.v_norm = p.v_norm;
    ap.write_kv = p.write_kv;
    ap.out_gate = p.out_gate ? in(c, 3) : nullptr;
    ops::attention_decode(ap, in(c, 0), in(c, 1), in(c, 2), out(c, 0),
                          c.ctx->pos, rc, rs, c.host->host_pool());
    return true;
}
bool k_deltanet_step(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<DeltaAttrs>(c);
    if (c.backend == duma::BackendKind::Metal) {
        duma::metal::DeltaNetArgs a;
        a.qkv_in = in(c, 0);
        a.z = in(c, 1);
        a.a = in(c, 2);
        a.b = in(c, 3);
        a.out = out(c, 0);
        a.dn_state = p.dn_state;
        a.dn_conv_hist = p.dn_conv_hist;
        a.conv_w = p.conv_w;
        a.a_log = p.a_log;
        a.dt_bias = p.dt_bias;
        a.gnorm = p.gnorm;
        a.nk = p.nk;
        a.nv = p.nv;
        a.dk = p.dk;
        a.dv = p.dv;
        a.kw = p.kw;
        a.eps = p.eps;
        a.a_off = p.a_off;
        a.b_off = p.b_off;
        a.z_sigmoid = p.z_sigmoid ? 1 : 0;
        if (duma::metal::deltanet_step(a)) return true;   // 已并入 GPU 批处理
        duma::metal::flush();   // 回退 CPU 前先排空挂起 GPU 工作
    }
    ops::DeltaNetParams dp;
    dp.nk = p.nk; dp.nv = p.nv; dp.dk = p.dk; dp.dv = p.dv; dp.kw = p.kw;
    dp.eps = p.eps;
    dp.conv_w = p.conv_w; dp.a_log = p.a_log;
    dp.dt_bias = p.dt_bias; dp.gnorm = p.gnorm;
    dp.dn_state = p.dn_state; dp.dn_conv_hist = p.dn_conv_hist;
    dp.a_off = p.a_off; dp.b_off = p.b_off; dp.z_sigmoid = p.z_sigmoid;
    ops::deltanet_step(dp, in(c, 0), in(c, 1), in(c, 2), in(c, 3),
                       out(c, 0), c.host->host_pool());
    return true;
}
bool k_swiglu(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const int n = attrs<ElemAttrs>(c).n;
    if (c.backend == duma::BackendKind::Metal &&
        duma::metal::swiglu(out(c, 0), (uint32_t)n))
        return true;
    duma::metal::flush();
    ops::swiglu(out(c, 0), n, c.host->host_pool());
    return true;
}
bool k_lmhead(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    // 输出先落图内槽位（Metal gemv 需 GPU 可访问内存），再拷回调用方。
    const auto& p = attrs<MatAttrs>(c);
    if (!gemv_dispatch(c, *p.weight, in(c, 0), out(c, 0))) return false;
    // 后续 softcap / memcpy 在 CPU 读 GPU 输出，必须先等 gemv 完成。
    duma::metal::flush();
    if (p.logit_scale != 1.f || p.softcap > 0.f) {
        float* lg = out(c, 0);
        const int64_t n = p.weight->rows;
        for (int64_t i = 0; i < n; ++i) {
            float v = p.logit_scale != 1.f ? lg[i] * p.logit_scale : lg[i];
            lg[i] = p.softcap > 0.f ? duma::ref::softcap(v, p.softcap) : v;
        }
    }
    if (c.ctx->logits && c.ctx->vocab_size > 0)
        std::memcpy(c.ctx->logits, out(c, 0),
                    sizeof(float) * (size_t)c.ctx->vocab_size);
    return true;
}


bool k_geglu(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<GluAttrs>(c);
    if (c.backend == duma::BackendKind::Metal &&
        duma::metal::geglu(out(c, 0), in(c, 0), in(c, 1),
                           (uint32_t)p.n, (uint32_t)p.off_b))
        return true;
    duma::metal::flush();
    ops::geglu(out(c, 0), in(c, 0), in(c, 1), p.n, p.off_b,
               c.host->host_pool());
    return true;
}
bool k_scale(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<ScaleAttrs>(c);
    if (c.backend == duma::BackendKind::Metal &&
        duma::metal::scale(out(c, 0), (uint32_t)p.n, p.s))
        return true;
    duma::metal::flush();
    ops::scale(out(c, 0), p.n, p.s);
    return true;
}
bool k_ple_prepare(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<PlePrepAttrs>(c);
    ops::PlePrepParams pp;
    pp.hidden = p.hidden; pp.ple_dim = p.ple_dim;
    pp.n_layers = p.n_layers; pp.eps = p.eps;
    pp.pe_scale = p.pe_scale; pp.inv_sqrt_h = p.inv_sqrt_h;
    pp.norm_w = p.norm_w; pp.proj = p.proj;
    ops::ple_prepare(pp, in(c, 0), in(c, 1), out(c, 0), *c.host);
    return true;
}
bool k_hc_mix(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<HcAttrs>(c);
    ops::HcParams hp;
    hp.hidden = p.hidden; hp.hc = p.hc; hp.low_rank = p.low_rank;
    hp.eps = p.eps; hp.norm_w = p.norm_w;
    hp.down = p.down; hp.up = p.up; hp.inject = p.inject;
    ops::hc_mix(hp, in(c, 0), out(c, 0), out(c, 1), *c.host,
                c.host->host_pool());
    return true;
}
bool k_hc_combine(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<HcAttrs>(c);
    ops::HcParams hp;
    hp.hidden = p.hidden; hp.hc = p.hc; hp.low_rank = p.low_rank;
    hp.eps = p.eps;
    ops::hc_combine(hp, out(c, 0), in(c, 1), in(c, 2),
                    c.host->host_pool());
    return true;
}
// MoE 设备端激活：Gemma4 gelu_gate 用 in-place geglu（gu 布局
// [gate|up]），Qwen4 用 swiglu。仅 Metal 可用，未注册/无 GPU 返回 false。
bool moe_act_metal(const void*, float* gu, int inter, bool gelu) {
    if (gelu)
        return duma::metal::geglu(gu, gu, gu, (uint32_t)inter,
                                  (uint32_t)inter);
    return duma::metal::swiglu(gu, (uint32_t)inter);
}

// MoE 设备端加权累加：overwrite ? out = s*src : out += s*src。
bool moe_axpy_metal(const void*, float* dst, const float* src, int n,
                    float s, bool overwrite) {
    return duma::metal::axpy_scaled(dst, src, (uint32_t)n, s, overwrite);
}

// MoE 融合专家内核（Gemma4 q4_k gate_up + q4_0 down）：一次 gate_up+GEGLU
// dispatch + 一次 down+加权累加 dispatch；dtype/维度不满足返回 false。
bool moe_expert_metal(const void*, const WeightRef& gate_up,
                      const WeightRef& down, const float* x, int hidden,
                      int inter, int K, const int* ids, const float* weights,
                      float* out) {
    if (K < 1 || K > 16 || hidden <= 0 || inter <= 0) return false;
    if (gate_up.dtype != 12 || down.dtype != 9) return false;  // q4_k/q4_0
    if (gate_up.cols != hidden || down.cols != inter) return false;
    uint32_t offs_gu[16], offs_dn[16];
    for (int j = 0; j < K; ++j) {
        const int64_t e = ids[j];
        if (e < 0) return false;
        const int64_t og = e * 2 * (int64_t)inter;
        const int64_t od = e * (int64_t)hidden;
        if (og + 2 * (int64_t)inter > gate_up.rows) return false;
        if (od + (int64_t)hidden > down.rows) return false;
        if (og > 0xffffffffll || od > 0xffffffffll) return false;
        offs_gu[j] = (uint32_t)og;
        offs_dn[j] = (uint32_t)od;
    }
    static thread_local FBuf gu;
    gu.assign((size_t)K * (size_t)inter, 0.f);
    if (!duma::metal::moe_gate_up_geglu_q4k(
            gate_up.data, x, gu.data(), (uint32_t)inter,
            (uint32_t)gate_up.cols, offs_gu, (uint32_t)K))
        return false;
    if (!duma::metal::moe_down_mix_q4_0(
            down.data, gu.data(), out, (uint32_t)hidden,
            (uint32_t)down.cols, offs_dn, weights, (uint32_t)K))
        return false;
    return true;
}

// 全 GPU MoE 路径（Metal）：router norm+gemv+top-k、专家 norm、gate_up+GEGLU、
// down+加权累加全部编码进当前 GPU 批处理，无 flush。scratch 用 FBuf 注册
// 共享内存并 thread_local 复用。
bool moe_full_metal(const void*, const ops::MoeFullParams& p) {
    if (!p.gelu_gate || p.hidden <= 0 || p.inter <= 0) return false;
    if (p.n_experts <= 0 || p.n_experts > 1024 || p.top_k < 1 ||
        p.top_k > 16)
        return false;
    if (p.router->dtype != 12 || p.gate_up->dtype != 12 ||
        p.down->dtype != 9)
        return false;   // router/gate_up=q4_k, down=q4_0
    if (p.router->cols != p.hidden || p.router->rows != p.n_experts)
        return false;
    if (p.gate_up->cols != p.hidden || p.down->cols != p.inter) return false;
    if ((int64_t)p.n_experts * 2 * (int64_t)p.inter > p.gate_up->rows)
        return false;
    if ((int64_t)p.n_experts * (int64_t)p.hidden > p.down->rows) return false;
    static thread_local FBuf rtmp, logits, xin, gu, idx, wts;
    rtmp.assign((size_t)p.hidden, 0.f);
    logits.assign((size_t)p.n_experts, 0.f);
    xin.assign((size_t)p.hidden, 0.f);
    gu.assign((size_t)p.top_k * (size_t)p.inter, 0.f);
    idx.assign(16, 0.f);
    wts.assign(16, 0.f);
    duma::metal::MoeArgs a;
    a.router_w = p.router->data;
    a.router_dtype = p.router->dtype;
    a.router_scale = p.router_scale;
    a.pre_norm_w = p.pre_norm_w;
    a.per_expert_scale = p.per_expert_scale;
    a.gate_up_w = p.gate_up->data;
    a.down_w = p.down->data;
    a.x = p.x;
    a.out = p.out;
    a.rtmp = rtmp.data();
    a.logits = logits.data();
    a.xin = xin.data();
    a.gu = gu.data();
    a.topk_idx = idx.data();
    a.topk_w = wts.data();
    a.hidden = (uint32_t)p.hidden;
    a.inter = (uint32_t)p.inter;
    a.n_experts = (uint32_t)p.n_experts;
    a.top_k = (uint32_t)p.top_k;
    a.eps = p.eps;
    return duma::metal::moe_router_gate_up_down(a);
}

bool k_moe(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<MoeAttrs>(c);
    ops::MoeParams mp;
    mp.hidden = p.hidden; mp.inter = p.inter;
    mp.n_experts = p.n_experts; mp.top_k = p.top_k;
    mp.router = p.router; mp.gate_up = p.gate_up;
    mp.gate = p.gate; mp.up = p.up; mp.down = p.down;
    mp.sh_gate_up = p.sh_gate_up; mp.sh_gate = p.sh_gate;
    mp.sh_up = p.sh_up; mp.sh_down = p.sh_down;
    mp.sh_gate_v = p.sh_gate_v;
    mp.router_scale = p.router_scale;
    mp.router_inv_sqrt = p.router_inv_sqrt;
    mp.pre_norm_w = p.pre_norm_w;
    mp.eps = p.eps;
    mp.per_expert_scale = p.per_expert_scale;
    mp.gelu_gate = p.gelu_gate;
    // 专家投影走与 k_gemv 相同的后端派发（Metal/CUDA，失败回落 CPU），
    // 否则 MoE 权重（每 token 最大流量）全落 CPU 参考路径。
    mp.gemv_fn = [](const void* ctx, const WeightRef& w, const float* x,
                    float* y) {
        gemv_dispatch(*static_cast<const Call*>(ctx), w, x, y);
    };
    mp.gemv_ctx = &c;
    if (c.backend == duma::BackendKind::Metal) {
        mp.act_fn = moe_act_metal;
        mp.axpy_fn = moe_axpy_metal;
        mp.expert_fn = moe_expert_metal;
        mp.full_fn = moe_full_metal;
    }
    ops::moe_ffn(mp, in(c, 0), out(c, 0), *c.host, c.host->host_pool());
    return true;
}
bool k_ple_step(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<PleStepAttrs>(c);
    ops::PleStepParams pp;
    pp.hidden = p.hidden; pp.hc = p.hc; pp.kw = p.kw; pp.dil = p.dil;
    pp.head_dim = p.head_dim; pp.n_heads = p.n_heads; pp.eps = p.eps;
    pp.key = p.key; pp.value = p.value;
    pp.norm_key = p.norm_key; pp.norm_query = p.norm_query;
    pp.norm_conv = p.norm_conv; pp.conv_w = p.conv_w;
    pp.conv_hist = p.conv_hist; pp.hist_len = p.hist_len;
    ops::ple_step(pp, out(c, 0), in(c, 1), *c.host, c.host->host_pool());
    return true;
}
bool k_qsa(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<QsaAttrs>(c);
    ops::QsaParams qp;
    qp.NH = p.NH; qp.NK = p.NK; qp.HD = p.HD; qp.half = p.half;
    qp.scale = p.scale; qp.eps = p.eps;
    qp.q_norm_w = p.q_norm_w; qp.k_norm_w = p.k_norm_w;
    qp.k_cache = p.k_cache; qp.v_cache = p.v_cache;
    qp.index_qk_proj = p.index_qk_proj;
    qp.index_q_norm = p.index_q_norm; qp.index_k_norm = p.index_k_norm;
    qp.idx_k_cache = p.idx_k_cache;
    qp.nih = p.nih; qp.idm = p.idm; qp.top_k = p.top_k; qp.ratio = p.ratio;
    const float* rc = p.rope_cos ? p.rope_cos : c.ctx->rope_cos;
    const float* rs = p.rope_sin ? p.rope_sin : c.ctx->rope_sin;
    // 图构建期 rope 表还没生成，属性里的指针为空：回落到执行上下文
    const float* irc = p.idx_rope_cos ? p.idx_rope_cos : c.ctx->idx_rope_cos;
    const float* irs = p.idx_rope_sin ? p.idx_rope_sin : c.ctx->idx_rope_sin;
    ops::qsa_attn(qp, in(c, 0), in(c, 1), in(c, 2), in(c, 3), out(c, 0),
                  c.ctx->pos, rc, rs, irc, irs,
                  *c.host, c.host->host_pool());
    return true;
}

struct HostReg { OpType op; duma::KernelFn fn; };
const HostReg kHostKernels[] = {
    {OpType::RMSNorm,         &k_rmsnorm},
    {OpType::ResidualAdd,     &k_residual_add},
    {OpType::Gemv,            &k_gemv},
    {OpType::Gemv2,           &k_gemv2},
    {OpType::Gemm,            &k_gemm},
    {OpType::AttentionDecode, &k_attention_decode},
    {OpType::DeltaNetStep,    &k_deltanet_step},
    {OpType::SwiGLU,          &k_swiglu},
    {OpType::LMHead,          &k_lmhead},
    {OpType::GeGLU,           &k_geglu},
    {OpType::Scale,           &k_scale},
    {OpType::PlePrepare,      &k_ple_prepare},
    {OpType::HcMix,           &k_hc_mix},
    {OpType::HcCombine,       &k_hc_combine},
    {OpType::MoeFfn,          &k_moe},
    {OpType::PleStep,         &k_ple_step},
    {OpType::QsaAttn,         &k_qsa},
};

// 静态自注册：lhm_models 是 OBJECT 库，目标文件直接进最终二进制，
// 注册器符号不会被归档链接器丢弃。
struct HostRegistrar {
    HostRegistrar() {
        duma::KernelTable& t = duma::KernelTable::instance();
        // 显式声明每格 kernel 的 snapshot_safe（KernelCapability 默认 false，
        // 漏声明 = 该算子上的投机解码自动关闭）。host 全 17 个算子都满足：
        // 跨调用状态（KV cache / deltanet state / conv 历史 / PLE 历史）一律
        // 由 attrs 传入的裸指针持有，kernel 自身无静态可变态，被拒后按
        // 快照回退是安全的。新增算子若引入隐藏状态，不得在此置 true。
        duma::KernelCapability cap{};
        cap.snapshot_safe = true;
        bool ok = true;
        for (const auto& r : kHostKernels) {
            const uint32_t id = op_id(r.op);
            if (!t.reg(id, duma::BackendKind::Cpu, r.fn, cap)) ok = false;
            if (!t.reg(id, duma::BackendKind::Metal, r.fn, cap)) ok = false;
        }
        if (!ok) std::fprintf(stderr, "lhm: host kernel registration failed\n");
    }
};
const HostRegistrar g_host_registrar;

} // namespace
} // namespace kernels
} // namespace lhm
