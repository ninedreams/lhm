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
#include "duma/reference_ops.h"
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
                   float* Y, bool fast) {
    const duma::KernelTable& t = duma::KernelTable::instance();
    note_backend_dtype(c.backend, w.dtype);
    if (c.backend == duma::BackendKind::Cuda &&
        t.gemv_available(c.backend, w.dtype) &&
        duma::cuda::gemm(w.dtype, w.data, X, n, Y,
                         (uint32_t)w.rows, (uint32_t)w.cols))
        return true;
    // 批量快速路径（Metal half-MMA 批量 GEMM）：仅当调用方显式允许
    // （MatAttrs.fast_batch，数值近似、非逐位一致），且 dtype/列宽满足
    // gemm_dtype 前提时才启用。默认（fast=false）保持 CPU wgemm ——
    // 批量 LMHead 尾图必须与 decode LMHead 的 gemv 逐位一致（见
    // ModelBase::wgemm 注释），不能走 fp16 舍入路径。
    // 小批量（2..16 行）：多 token gemv 内核权重只流式读一遍且 fp32 累加，
    // 比 half-MMA gemm_kq 带宽利用率高得多，适合投机 verify 层栈。
    if (fast && c.backend == duma::BackendKind::Metal && n >= 2 && n <= 16 &&
        ((w.dtype == 8u && (w.cols & 31) == 0) ||
         ((w.dtype == 12u || w.dtype == 14u) && (w.cols & 255) == 0)) &&
        duma::metal::gemv_mt_dtype(w.dtype, (const uint8_t*)w.data, X, Y,
                                   (uint32_t)w.rows, (uint32_t)w.cols,
                                   (uint32_t)n))
        return true;
    if (fast && c.backend == duma::BackendKind::Metal && n > 0 &&
        (w.dtype == 12u || w.dtype == 14u || w.dtype == 15u) &&
        (w.cols & 255) == 0 &&
        duma::metal::gemm_dtype(w.dtype, (const uint8_t*)w.data, X, Y,
                                (uint32_t)w.rows, (uint32_t)w.cols,
                                (uint32_t)n))
        return true;
    duma::metal::flush();
    c.host->host_gemm(w, X, n, Y);
    return true;
}

bool k_rmsnorm(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<NormAttrs>(c);
    const int rows = p.rows > 0 ? p.rows : 1;
    // Metal：走同队列 GPU 内核，与相邻 gemv 并入同一 command buffer；
    // 小权重未注册时内部暂存。失败则回退 CPU 参考路径。
    if (c.backend == duma::BackendKind::Metal &&
        duma::metal::rmsnorm(in(c, 0), p.weight, out(c, 0), (uint32_t)rows,
                             (uint32_t)p.n, p.eps, p.plus_one))
        return true;
    duma::metal::flush();   // CPU 回退路径：等挂起 GPU 写完输入再读
    for (int r = 0; r < rows; ++r) {
        const float* xr = in(c, 0) + (size_t)r * (size_t)p.n;
        float* yr = out(c, 0) + (size_t)r * (size_t)p.n;
        if (p.plus_one)
            ops::rmsnorm_eps(xr, p.weight, p.n, p.eps, yr);
        else
            ops::rmsnorm_gated(xr, p.weight, p.n, p.eps, yr);
    }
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
    if (p.row_perm) {
        // 行间接寻址批量（Qwen4 交织 qkvz）：设备端无对应 kernel，按
        // token 行逐行委托 host gemv_perm（与单 token Gemv 逐位一致）。
        duma::metal::flush();
        const int64_t cols = p.weight->cols;
        for (int t = 0; t < p.n; ++t) {
            c.host->host_gemv_perm(
                *p.weight, p.row_perm, (int64_t)p.rows,
                in(c, 0) + (size_t)t * (size_t)cols,
                out(c, 0) + (size_t)t * (size_t)p.rows);
        }
        return true;
    }
    if (!gemm_dispatch(c, *p.weight, in(c, 0), p.n, out(c, 0), p.fast_batch))
        return false;
    // 批量 LMHead：logit_scale（Muse Glimmer output_multiplier）+ softcap
    // （以下在 CPU 侧逐元素改写 Y，先等挂起 GPU 批量 GEMM 写完输出）。
    if (p.logit_scale != 1.f || p.softcap > 0.f) {
        duma::metal::flush();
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
    const int n = p.n > 0 ? p.n : 1;
    // 每 token 行宽（input/output 槽按 token 行连续布局）
    const size_t qrow  = (size_t)p.NH * p.HD * (p.q_gate ? 2 : 1);
    const size_t kvrow = (size_t)p.NK * p.HD;
    const size_t orow  = (size_t)p.NH * p.HD;
    const size_t ogrow = (size_t)p.NH * p.HD;
    // 节点 rope 表在 n>1 时按 token 连续（stride 2*half：cos|sin）；
    // 未提供节点表时退回执行上下文的逐位置表（单 token 语义）。
    const bool node_rope = p.rope_cos != nullptr;
    // 批量 prefill（Metal）：n>1 时走批量设备内核，一次编排放完 n 个 token
    // 的 Q 预处理 / KV 写入 / 因果打分+门控（不再逐 token 发射多组内核）。
    if (c.backend == duma::BackendKind::Metal && n > 1) {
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
        a.rope_cos = node_rope ? p.rope_cos : c.ctx->rope_cos;
        a.rope_sin = node_rope ? p.rope_sin : c.ctx->rope_sin;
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
        a.n = n;
        a.q_row = qrow;
        a.kv_row = kvrow;
        a.o_row = orow;
        a.og_row = ogrow;
        a.rope_stride = node_rope ? (size_t)(2 * p.half) : 0;
        if (duma::metal::attention_decode(a)) return true;
        duma::metal::flush();   // 批量路径失败：排空后回退逐 token 路径
    }
    // 依序推进 n 个 token：token t 位于 pos+t，写 KV 后即可被后续 token
    // 因果可见（与逐 token 解码语义完全一致）。
    for (int t = 0; t < n; ++t) {
        const float* rc = node_rope
            ? p.rope_cos + (size_t)t * 2 * (size_t)p.half : c.ctx->rope_cos;
        const float* rs = node_rope
            ? p.rope_sin + (size_t)t * 2 * (size_t)p.half : c.ctx->rope_sin;
        const float* qbuf = in(c, 0) + (size_t)t * qrow;
        const float* kbuf = in(c, 1) + (size_t)t * kvrow;
        const float* vbuf = in(c, 2) + (size_t)t * kvrow;
        float* obuf = out(c, 0) + (size_t)t * orow;
        const float* ogbuf = p.out_gate ? in(c, 3) + (size_t)t * ogrow
                                        : nullptr;
        const int pos_t = c.ctx->pos + t;
        if (c.backend == duma::BackendKind::Metal) {
            duma::metal::AttnArgs a;
            a.qbuf = qbuf;
            a.kbuf = kbuf;
            a.vbuf = vbuf;
            a.out_gate = ogbuf;
            a.out = obuf;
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
            a.ctx_pos = pos_t;
            if (duma::metal::attention_decode(a)) continue;  // 并入 GPU 批处理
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
        ap.out_gate = ogbuf;
        ops::attention_decode(ap, qbuf, kbuf, vbuf, obuf, pos_t, rc, rs,
                              c.host->host_pool());
    }
    return true;
}
bool k_deltanet_step(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = attrs<DeltaAttrs>(c);
    const int n = p.n > 0 ? p.n : 1;
    // 每 token 行宽（input/output 槽按 token 行连续布局）
    const size_t qkvrow = 2 * (size_t)p.nk * p.dk + (size_t)p.nv * p.dv;
    const size_t zrow   = (size_t)p.nv * p.dv;
    // a/b 同槽（Qwen4 [beta|alpha] 单次投影）时每 token 行宽为
    // max(a_off, b_off) + nv（2*nv）；分槽时各为 nv。
    const bool shared_ab = c.node->inputs[2] == c.node->inputs[3];
    const size_t arow = shared_ab
        ? (size_t)(p.a_off > p.b_off ? p.a_off : p.b_off) + (size_t)p.nv
        : (size_t)p.nv;
    const size_t brow = arow;
    // 批量 prefill（Metal）：n>1 时走批量设备内核（一次办完 n 个 token 的
    // 卷积历史推进与递推状态更新），避免逐 token 发射 dispatch。
    if (c.backend == duma::BackendKind::Metal && n > 1) {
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
        a.n = n;
        a.qkv_row = qkvrow;
        a.z_row = zrow;
        a.a_row = arow;
        a.b_row = brow;
        if (duma::metal::deltanet_step(a)) return true;
        duma::metal::flush();   // 批量路径失败：排空后回退逐 token 路径
    }
    // 依序推进 n 个 token：递推状态与 conv 历史按 token 顺序更新。
    for (int t = 0; t < n; ++t) {
        float* qkv = in(c, 0) + (size_t)t * qkvrow;
        float* z   = in(c, 1) + (size_t)t * zrow;
        float* av  = in(c, 2) + (size_t)t * arow;
        float* bv  = in(c, 3) + (size_t)t * brow;
        float* obuf = out(c, 0) + (size_t)t * zrow;
        if (c.backend == duma::BackendKind::Metal) {
            duma::metal::DeltaNetArgs a;
            a.qkv_in = qkv;
            a.z = z;
            a.a = av;
            a.b = bv;
            a.out = obuf;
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
            if (duma::metal::deltanet_step(a)) continue;  // 已并入 GPU 批处理
            duma::metal::flush();   // 回退 CPU 前先排空挂起 GPU 工作
        }
        ops::DeltaNetParams dp;
        dp.nk = p.nk; dp.nv = p.nv; dp.dk = p.dk; dp.dv = p.dv; dp.kw = p.kw;
        dp.eps = p.eps;
        dp.conv_w = p.conv_w; dp.a_log = p.a_log;
        dp.dt_bias = p.dt_bias; dp.gnorm = p.gnorm;
        dp.dn_state = p.dn_state; dp.dn_conv_hist = p.dn_conv_hist;
        dp.a_off = p.a_off; dp.b_off = p.b_off; dp.z_sigmoid = p.z_sigmoid;
        ops::deltanet_step(dp, qkv, z, av, bv, obuf, c.host->host_pool());
    }
    return true;
}
bool k_swiglu(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const int n = attrs<ElemAttrs>(c).n;
    // 两输入形态（批量 MLP）：out = silu(gate) * up，gate/up 分槽。
    if (c.node->inputs.size() >= 2) {
        const float* gate = in(c, 0);
        const float* up   = in(c, 1);
        float* o          = out(c, 0);
        if (c.backend == duma::BackendKind::Metal &&
            duma::metal::swiglu_gu(gate, up, o, (uint32_t)n))
            return true;
        duma::metal::flush();
        for (int i = 0; i < n; ++i)
            o[i] = duma::ref::silu(gate[i]) * up[i];
        return true;
    }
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
    // 批量形态：行 r 输出 out[r*n..]，a 取 a[r*a_stride..]，b 取
    // b[r*b_stride+off_b..]（默认 rows=1/stride=0 即旧单行语义）。
    const int rows = p.rows > 0 ? p.rows : 1;
    const int64_t as = p.a_stride > 0 ? p.a_stride : p.n;
    const int64_t bs = p.b_stride;
    for (int r = 0; r < rows; ++r) {
        float* o = out(c, 0) + (size_t)r * (size_t)p.n;
        const float* a = in(c, 0) + (size_t)r * (size_t)as;
        const float* b = in(c, 1) + (size_t)r * (size_t)bs;
        if (c.backend == duma::BackendKind::Metal &&
            duma::metal::geglu(o, a, b, (uint32_t)p.n, (uint32_t)p.off_b))
            continue;
        duma::metal::flush();
        ops::geglu(o, a, b, p.n, p.off_b, c.host->host_pool());
    }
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
