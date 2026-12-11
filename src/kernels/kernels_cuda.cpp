// L0 CUDA device kernel 集合（原 Qwen35::exec_graph_node_dev 的 9 个 case）。
//
// 注册式派发：槽位设备指针来自 MemoryPlane::ptr_dev，算子设备指针来自
// kernels::DeviceView（由执行计划在 load 期冻结）；kernel 参数在
// 录制前固定，整图 CUDA Graph 语义不变。本机无 CUDA 时这些函数连到
// duma 的 stub，仅做编译验证。
#include <cstdio>

#include "duma/cuda_gemv.h"
#include "duma/kernel_table.h"
#include "kernels/kernel_call.h"

namespace lhm {
namespace kernels {
namespace {

namespace cu = duma::cuda;

float* in(const Call& c, size_t i) {
    return c.graph->pool().ptr_dev(c.node->inputs[i]);
}
float* out(const Call& c, size_t i) {
    return c.graph->pool().ptr_dev(c.node->outputs[i]);
}
template <class T> const T& attrs(const Call& c) {
    return std::get<T>(c.node->attrs);
}
// 计划期冻结的 TensorView；未绑定设备视图时返回全空视图，kernel 显式失败。
const DeviceView& dev(const Call& c) {
    static const DeviceView kEmpty{};
    return c.dev ? *c.dev : kEmpty;
}

bool k_rmsnorm(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<NormAttrs>(c);
    const DeviceView& d = dev(c);
    if (!d.norm_w) return false;
    cu::rmsnorm_dev(in(c, 0), d.norm_w, out(c, 0), p.n, p.eps);
    return true;
}
bool k_residual_add(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    cu::residual_add_dev(in(c, 0), in(c, 1), attrs<ElemAttrs>(c).n);
    return true;
}
bool k_gemv(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<MatAttrs>(c);
    return cu::gemv_dev(p.weight->dtype, p.weight->data, in(c, 0), out(c, 0),
                        (uint32_t)p.weight->rows, (uint32_t)p.weight->cols);
}
bool k_gemv2(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<MatAttrs>(c);
    // [y1 | y2] 相邻布局在同一输出槽位内（gu = [gate | up]）。
    float* y1 = out(c, 0);
    float* y2 = y1 + p.weight->rows;
    return cu::gemv2_dev(p.weight->dtype, p.weight->data,
                         p.weight2->data, in(c, 0), y1, y2,
                         (uint32_t)p.weight->rows, (uint32_t)p.weight->cols);
}
bool k_gemm(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<MatAttrs>(c);
    // prefill 批量：无 gemm_dev 时按 token 逐次设备 gemv（等价实现）。
    for (int t = 0; t < p.n; ++t) {
        if (!cu::gemv_dev(p.weight->dtype, p.weight->data,
                          in(c, 0) + (size_t)t * p.weight->cols,
                          out(c, 0) + (size_t)t * p.weight->rows,
                          (uint32_t)p.weight->rows,
                          (uint32_t)p.weight->cols))
            return false;
    }
    return true;
}
bool k_attention_decode(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<AttnAttrs>(c);
    const DeviceView& d = dev(c);
    if (!d.q_norm_w || !d.k_cache || !d.v_cache ||
        !c.ctx->rope_cos_dev || !c.ctx->rope_sin_dev || !c.ctx->pos_dev)
        return false;
    return cu::attention_decode(in(c, 0), in(c, 1), in(c, 2),
                                d.q_norm_w, d.k_norm_w,
                                d.k_cache, d.v_cache,
                                c.ctx->rope_cos_dev, c.ctx->rope_sin_dev,
                                out(c, 0), p.NH, p.NK, p.HD, p.half,
                                c.ctx->pos_dev, c.max_ctx, p.scale, p.eps);
}
bool k_deltanet_step(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<DeltaAttrs>(c);
    const DeviceView& d = dev(c);
    if (!d.conv_w || !d.dn_state || !d.dn_conv_hist)
        return false;
    cu::deltanet_step_dev(in(c, 0), in(c, 1), in(c, 2), in(c, 3),
                          d.conv_w, d.dn_conv_hist, d.dn_state,
                          d.a_log, d.dt_bias, d.gnorm,
                          out(c, 0), p.nk, p.nv, p.dk, p.dv, p.kw, p.eps);
    return true;
}
bool k_swiglu(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const int n = attrs<ElemAttrs>(c).n;
    cu::swiglu_dev(in(c, 0), in(c, 0) + n, out(c, 0), n);
    return true;
}
bool k_lmhead(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<MatAttrs>(c);
    return cu::gemv_dev(p.weight->dtype, p.weight->data, in(c, 0), out(c, 0),
                        (uint32_t)p.weight->rows, (uint32_t)p.weight->cols);
}

struct CudaReg { OpType op; duma::KernelFn fn; };
const CudaReg kCudaKernels[] = {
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

struct CudaRegistrar {
    CudaRegistrar() {
        duma::KernelTable& t = duma::KernelTable::instance();
        duma::KernelCapability cap{};
        cap.device_backed = true;
        cap.graph_capture = true;
        bool ok = true;
        for (const auto& r : kCudaKernels) {
            duma::KernelCapability c = cap;
            if (r.op == OpType::Gemm) c.batchable = true;
            if (!t.reg(op_id(r.op), duma::BackendKind::Cuda, r.fn, c,
                       op_name(r.op)))
                ok = false;
        }
        if (!ok) std::fprintf(stderr, "lhm: cuda kernel registration failed\n");
    }
};
const CudaRegistrar g_cuda_registrar;

} // namespace
} // namespace kernels
} // namespace lhm
