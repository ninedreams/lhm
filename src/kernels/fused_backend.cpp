// L2 后端能力实现：权重投影路由 + 模型 fused 算子用到的设备加速实现。
//
// 本文件是「模型层不出现后端符号」的承压点：Metal / CUDA 的具体 API 只在
// 这里和 kernels_host.cpp / kernels_cuda.cpp 出现。L3 通过
// kernels/fused_backend.h 的中性接口使用，不感知后端名。
#include "kernels/fused_backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <string>
#include <vector>

#include "common/log.h"
#include "duma/cuda_gemv.h"
#include "duma/kernel_table.h"
#include "duma/memory_plane.h"
#include "duma/metal_gemv.h"
#include "duma/reference_ops.h"
#include "models/ops/ops.h"
#include "quant/quant.h"

namespace lhm {
namespace kernels {
namespace {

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

// ---- Metal MoE 融合实现 ---------------------------------------------------
// MoE 每 token 的最大流量在专家权重上，全部落 CPU 参考路径会毁掉吞吐；
// 这里把 gate_up+GEGLU、down+加权累加、router+top-k 编进同一 GPU 批处理。
bool moe_act_metal(const void*, float* gu, int inter, bool gelu) {
    if (gelu)
        return duma::metal::geglu(gu, gu, gu, (uint32_t)inter,
                                  (uint32_t)inter);
    return duma::metal::swiglu(gu, (uint32_t)inter);
}

bool moe_axpy_metal(const void*, float* dst, const float* src, int n,
                    float s, bool overwrite) {
    return duma::metal::axpy_scaled(dst, src, (uint32_t)n, s, overwrite);
}

// 融合专家内核（Gemma4 q4_k gate_up + q4_0 down）：一次 gate_up+GEGLU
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
    static thread_local duma::SharedBuffer gu;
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

// 全 GPU MoE 路径（Metal）：router norm+gemv+top-k、专家 norm、
// gate_up+GEGLU、down+加权累加全部编码进当前 GPU 批处理，无 flush。
// scratch 用共享内存缓冲并 thread_local 复用。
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
    static thread_local duma::SharedBuffer rtmp, logits, xin, gu, idx, wts;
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

}  // namespace

// ---- 中性接口 -------------------------------------------------------------
void note_backend_dtype(duma::BackendKind bk, uint32_t dtype) {
    if (bk == duma::BackendKind::Cpu) return;
    const duma::KernelTable& t = duma::KernelTable::instance();
    if (!t.gemv_available(bk, dtype))
        warn_gemv_fallback(bk, dtype, "后端能力表 gemv_dtypes 未声明");
    else if (bk == duma::BackendKind::Cuda && !duma::cuda::dtype_ok(dtype))
        warn_gemv_fallback(bk, dtype, "CUDA 内核未实现该 dtype");
}

bool gemv_dispatch(const Call& c, const WeightRef& w, const float* x,
                   float* y) {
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
    duma::flush_shared();         // CPU 读输入前先等挂起的 GPU 写完成
    c.host->host_gemv(w, x, y);   // CPU 参考路径
    return true;
}

bool gemv_route(const Call& c, const WeightRef& w, const float* x, float* y) {
    return gemv_dispatch(c, w, x, y);
}

bool gemv2_route(const Call& c, const WeightRef& w1, const WeightRef& w2,
                 const float* x, float* y1, float* y2) {
    const duma::KernelTable& t = duma::KernelTable::instance();
    const duma::BackendKind bk = c.backend;
    const bool same = w1.dtype == w2.dtype && w1.cols == w2.cols &&
                      w1.rows == w2.rows;
    note_backend_dtype(bk, w1.dtype);
    if (w2.dtype != w1.dtype) note_backend_dtype(bk, w2.dtype);
    if (bk == duma::BackendKind::Metal && same &&
        t.gemv_available(bk, w1.dtype) &&
        w1.rows <= 0xffffffff && w1.cols <= 0xffffffff &&
        duma::metal::gemv2_dtype(w1.dtype, (const uint8_t*)w1.data,
                                 (const uint8_t*)w2.data, x, y1, y2,
                                 (uint32_t)w1.rows, (uint32_t)w1.cols))
        return true;
    if (bk == duma::BackendKind::Cuda && same &&
        t.gemv_available(bk, w1.dtype) &&
        duma::cuda::gemv2(w1.dtype, w1.data, w2.data, x, y1, y2,
                          (uint32_t)w1.rows, (uint32_t)w1.cols))
        return true;
    duma::flush_shared();         // CPU 读输入前先等挂起的 GPU 写完成
    c.host->host_gemv2(w1, w2, x, y1, y2);
    return true;
}

bool gemm_route(const Call& c, const WeightRef& w, const float* X, int n,
                float* Y, bool fast) {
    const duma::KernelTable& t = duma::KernelTable::instance();
    const duma::BackendKind bk = c.backend;
    note_backend_dtype(bk, w.dtype);
    if (bk == duma::BackendKind::Cuda && n > 0 &&
        t.gemv_available(bk, w.dtype) &&
        duma::cuda::gemm(w.dtype, w.data, X, n, Y,
                         (uint32_t)w.rows, (uint32_t)w.cols))
        return true;
    if (fast && bk == duma::BackendKind::Metal && n >= 2 && n <= 16 &&
        t.gemv_available(bk, w.dtype) &&
        ((w.dtype == 8u && (w.cols & 31) == 0) ||
         ((w.dtype == 12u || w.dtype == 14u) && (w.cols & 255) == 0)) &&
        duma::metal::gemv_mt_dtype(w.dtype, (const uint8_t*)w.data, X, Y,
                                   (uint32_t)w.rows, (uint32_t)w.cols,
                                   (uint32_t)n))
        return true;
    if (fast && bk == duma::BackendKind::Metal && n > 0 &&
        t.gemv_available(bk, w.dtype) &&
        (w.dtype == 12u || w.dtype == 14u || w.dtype == 15u) &&
        (w.cols & 255) == 0 &&
        duma::metal::gemm_dtype(w.dtype, (const uint8_t*)w.data, X, Y,
                                (uint32_t)w.rows, (uint32_t)w.cols,
                                (uint32_t)n))
        return true;
    duma::flush_shared();
    c.host->host_gemm(w, X, n, Y);
    return true;
}

void begin_projection_batch() { duma::metal::begin_batch(); }
void end_projection_batch()   { duma::metal::end_batch(); }

void copy_route(const Call& c, float* dst, const float* src, uint32_t n) {
    if (c.backend == duma::BackendKind::Metal &&
        duma::metal::axpy_scaled(dst, src, n, 1.0f, true))
        return;
    duma::flush_shared();
    std::memcpy(dst, src, (size_t)n * sizeof(float));
}

void drafter_begin_batch(duma::BackendKind bk) {
    if (bk == duma::BackendKind::Metal) duma::metal::begin_batch();
}
void drafter_end_batch(duma::BackendKind bk) {
    if (bk == duma::BackendKind::Metal) duma::metal::end_batch();
}
bool drafter_rmsnorm(duma::BackendKind bk, const float* x, const float* w,
                     float* y, uint32_t rows, uint32_t cols, float eps,
                     bool plus_one) {
    return bk == duma::BackendKind::Metal &&
           duma::metal::rmsnorm(x, w, y, rows, cols, eps, plus_one);
}
bool drafter_residual_add(duma::BackendKind bk, float* dst, const float* src,
                          uint32_t n) {
    return bk == duma::BackendKind::Metal &&
           duma::metal::residual_add(dst, src, n);
}
bool drafter_swiglu_gu(duma::BackendKind bk, const float* gate,
                       const float* up, float* out, uint32_t n) {
    return bk == duma::BackendKind::Metal &&
           duma::metal::swiglu_gu(gate, up, out, n);
}
bool drafter_dyn_conv(duma::BackendKind bk, const float* x, const float* dyn,
                      const float* base, float* out, uint32_t n, uint32_t H,
                      uint32_t K, uint32_t groups, uint32_t G,
                      uint32_t dyn_stride) {
    return bk == duma::BackendKind::Metal &&
           duma::metal::dyn_conv_fused(x, dyn, base, out, n, H, K, groups, G,
                                       dyn_stride);
}
bool drafter_qk_norm_rope(duma::BackendKind bk, float* x, const float* w,
                          const float* rope, uint32_t n, uint32_t nheads,
                          uint32_t row_stride, uint32_t HD, float eps) {
    return bk == duma::BackendKind::Metal &&
           duma::metal::qk_norm_rope(x, w, rope, n, nheads, row_stride, HD, eps);
}
bool drafter_bidir_attn(duma::BackendKind bk, const float* q, const float* kb,
                        const float* vb, const float* kc, const float* vc,
                        float* out, uint32_t n, uint32_t NH, uint32_t NK,
                        uint32_t HD, uint32_t CAP, uint32_t KVD,
                        int64_t ctx_base, int64_t hi_ctx, int64_t pos0,
                        int32_t WIN, float scale) {
    return bk == duma::BackendKind::Metal &&
           duma::metal::dflash_bidir_attn(q, kb, vb, kc, vc, out, n, NH, NK, HD,
                                          CAP, KVD, ctx_base, hi_ctx, pos0, WIN,
                                          scale);
}

bool ple_prepare_device(uint32_t dtype, const void* proj_w, const void* x_dev,
                        const void* pe_dev, void* u_dev,
                        const float* norm_w_dev, int hidden, int ple_dim,
                        int n_layers, float eps, float pe_scale,
                        float inv_sqrt_h) {
    return duma::cuda::ple_prepare_dev(
        dtype, static_cast<const uint8_t*>(proj_w),
        static_cast<const float*>(x_dev), static_cast<const float*>(pe_dev),
        static_cast<float*>(u_dev), norm_w_dev, hidden, ple_dim, n_layers,
        eps, pe_scale, inv_sqrt_h);
}

void bind_moe_accel(duma::BackendKind bk, ops::MoeParams& mp) {
    if (bk != duma::BackendKind::Metal) return;
    mp.act_fn    = moe_act_metal;
    mp.axpy_fn   = moe_axpy_metal;
    mp.expert_fn = moe_expert_metal;
    mp.full_fn   = moe_full_metal;
}

}  // namespace kernels
}  // namespace lhm
