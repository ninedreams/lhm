// L0 host kernel 集合（原 Qwen35::exec_graph_node 的 9 个 case）。
//
// 注册式派发：每个 OpType 注册一次，Cpu / Metal 共用同一组 host kernel；
// 权重投影按 kernels::Call::backend + KernelTable 的 BackendCapability
// 决定是否走 Metal/CUDA，失败时显式落回 CPU（与旧 wgemv 语义一致）。
// 图 IR 使用 typed attrs；kernel 失败返回 false。权重投影的 dispatch 与
// 后端回退提示在 kernels/fused_backend.cpp（L3 fused 算子共用同一入口）。
#include <cmath>
#include <cstdio>
#include <cstring>

#include "common/log.h"
#include "duma/cuda_gemv.h"
#include "duma/kernel_table.h"
#include "duma/metal_gemv.h"
#include "kernels/fused_backend.h"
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
    // 注意：Gemm（verify 批量 LMHead 尾图）保持 CPU wgemm —— 它必须与
    // decode LMHead 的 gemv 逐位一致（见 ModelBase::wgemm 注释），Metal
    // half MMA 批处理（gemm_dtype）的 fp16 舍入会破坏该逐位契约，故不在此处启用。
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
    {OpType::Extension,       &ext_dispatch},
};

// 静态自注册：lhm_models 是 OBJECT 库，目标文件直接进最终二进制，
// 注册器符号不会被归档链接器丢弃。
struct HostRegistrar {
    HostRegistrar() {
        duma::KernelTable& t = duma::KernelTable::instance();
        // 显式声明每格 kernel 的 snapshot_safe（KernelCapability 默认 false，
        // 漏声明 = 该算子上的投机解码自动关闭）。host 全 12 个通用算子与 Extension trampoline 都满足：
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
