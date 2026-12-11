// L0 host kernel 集合（原 Qwen35::exec_graph_node 的 9 个 case）。
//
// 注册式派发：每个 OpType 注册一次，Cpu / Metal 共用同一组 host kernel；
// 权重投影按 kernels::Call::backend + KernelTable 的 BackendCapability
// 决定是否走 Metal/CUDA，失败时显式落回 CPU（与旧 wgemv 语义一致）。
// 图 IR 使用 typed attrs；kernel 失败返回 false。
#include <cstdio>
#include <cstring>

#include "duma/cuda_gemv.h"
#include "duma/kernel_table.h"
#include "duma/metal_gemv.h"
#include "kernels/kernel_call.h"
#include "models/ops/ops.h"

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

// 权重投影的后端路由：Capability 是唯一判据，不再有模型层布尔开关。
bool gemv_dispatch(const Call& c, const WMat& w, const float* x, float* y) {
    const duma::KernelTable& t = duma::KernelTable::instance();
    const duma::BackendKind bk = c.backend;
    if (bk == duma::BackendKind::Cuda &&
        t.gemv_available(bk, w.dtype) &&
        duma::cuda::gemv(w.dtype, w.data, x, y,
                         (uint32_t)w.rows, (uint32_t)w.cols))
        return true;
    if (bk == duma::BackendKind::Metal &&
        t.gemv_available(bk, w.dtype)) {
        const bool k = (w.cols & 255) == 0 &&
                       w.rows <= 0xffffffff && w.cols <= 0xffffffff;
        if (k && w.dtype == 12 &&
            duma::metal::gemv_q4k(w.data, x, y,
                                  (uint32_t)w.rows, (uint32_t)w.cols))
            return true;
        if (k && w.dtype == 14 &&
            duma::metal::gemv_q6k(w.data, x, y,
                                  (uint32_t)w.rows, (uint32_t)w.cols))
            return true;
    }
    c.host->host_gemv(w, x, y);   // CPU 参考路径
    return true;
}

bool gemv2_dispatch(const Call& c, const WMat& w1, const WMat& w2,
                    const float* x, float* y1, float* y2) {
    const duma::KernelTable& t = duma::KernelTable::instance();
    const duma::BackendKind bk = c.backend;
    const bool same = w1.dtype == w2.dtype && w1.cols == w2.cols &&
                      w1.rows == w2.rows;
    if (bk == duma::BackendKind::Cuda && same &&
        t.gemv_available(bk, w1.dtype) &&
        duma::cuda::gemv2(w1.dtype, w1.data, w2.data, x, y1, y2,
                          (uint32_t)w1.rows, (uint32_t)w1.cols))
        return true;
    if (bk == duma::BackendKind::Metal && w1.dtype == 12 &&
        w2.dtype == 12 && (w1.cols & 255) == 0 && same &&
        w1.rows <= 0xffffffff && w1.cols <= 0xffffffff &&
        t.gemv_available(bk, 12) &&
        duma::metal::gemv2_q4k(w1.data, w2.data, x, y1, y2,
                               (uint32_t)w1.rows, (uint32_t)w1.cols))
        return true;
    c.host->host_gemv2(w1, w2, x, y1, y2);
    return true;
}

bool gemm_dispatch(const Call& c, const WMat& w, const float* X, int n,
                   float* Y) {
    const duma::KernelTable& t = duma::KernelTable::instance();
    if (c.backend == duma::BackendKind::Cuda &&
        t.gemv_available(c.backend, w.dtype) &&
        duma::cuda::gemm(w.dtype, w.data, X, n, Y,
                         (uint32_t)w.rows, (uint32_t)w.cols))
        return true;
    c.host->host_gemm(w, X, n, Y);
    return true;
}

bool k_rmsnorm(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<NormAttrs>(c);
    ops::rmsnorm_eps(in(c, 0), p.weight, p.n, p.eps, out(c, 0));
    return true;
}
bool k_residual_add(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    ops::residual_add(in(c, 0), in(c, 1), attrs<ElemAttrs>(c).n);
    return true;
}
bool k_gemv(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    return gemv_dispatch(c, *attrs<MatAttrs>(c).weight, in(c, 0), out(c, 0));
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
    return gemm_dispatch(c, *p.weight, in(c, 0), p.n, out(c, 0));
}
bool k_attention_decode(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<AttnAttrs>(c);
    ops::AttnDecodeParams ap;
    ap.NH = p.NH; ap.NK = p.NK; ap.HD = p.HD; ap.half = p.half;
    ap.scale = p.scale; ap.eps = p.eps;
    ap.q_norm_w = p.q_norm_w; ap.k_norm_w = p.k_norm_w;
    ap.k_cache = p.k_cache; ap.v_cache = p.v_cache;
    ops::attention_decode(ap, in(c, 0), in(c, 1), in(c, 2), out(c, 0),
                          c.ctx->pos, c.ctx->rope_cos, c.ctx->rope_sin,
                          c.host->host_pool());
    return true;
}
bool k_deltanet_step(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<DeltaAttrs>(c);
    ops::DeltaNetParams dp;
    dp.nk = p.nk; dp.nv = p.nv; dp.dk = p.dk; dp.dv = p.dv; dp.kw = p.kw;
    dp.eps = p.eps;
    dp.conv_w = p.conv_w; dp.a_log = p.a_log;
    dp.dt_bias = p.dt_bias; dp.gnorm = p.gnorm;
    dp.dn_state = p.dn_state; dp.dn_conv_hist = p.dn_conv_hist;
    ops::deltanet_step(dp, in(c, 0), in(c, 1), in(c, 2), in(c, 3),
                       out(c, 0), c.host->host_pool());
    return true;
}
bool k_swiglu(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    ops::swiglu(out(c, 0), attrs<ElemAttrs>(c).n, c.host->host_pool());
    return true;
}
bool k_lmhead(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    // 输出先落图内槽位（Metal gemv 需 GPU 可访问内存），再拷回调用方。
    if (!gemv_dispatch(c, *attrs<MatAttrs>(c).weight, in(c, 0), out(c, 0)))
        return false;
    if (c.ctx->logits && c.ctx->vocab_size > 0)
        std::memcpy(c.ctx->logits, out(c, 0),
                    sizeof(float) * (size_t)c.ctx->vocab_size);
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
};

// 静态自注册：lhm_models 是 OBJECT 库，目标文件直接进最终二进制，
// 注册器符号不会被归档链接器丢弃。
struct HostRegistrar {
    HostRegistrar() {
        duma::KernelTable& t = duma::KernelTable::instance();
        duma::KernelCapability cap{};   // host 侧：非设备、不参与整图录制
        bool ok = true;
        for (const auto& r : kHostKernels) {
            const uint32_t id = op_id(r.op);
            if (!t.reg(id, duma::BackendKind::Cpu, r.fn, cap, op_name(r.op)))
                ok = false;
            if (!t.reg(id, duma::BackendKind::Metal, r.fn, cap, op_name(r.op)))
                ok = false;
        }
        if (!ok) std::fprintf(stderr, "lhm: host kernel registration failed\n");
    }
};
const HostRegistrar g_host_registrar;

} // namespace
} // namespace kernels
} // namespace lhm
