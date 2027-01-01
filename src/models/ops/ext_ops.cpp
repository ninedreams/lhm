// L3 扩展算子实现：单架构 fused 算子的参数校验、执行与稳定 dump。
//
// 本文件是 OpType::Extension 的注册源：L1 只校验通用不变量，L2 只按
// KernelTable 的通用 Extension trampoline 派发；具体算子的全部语义都
// 由这里的 ExtensionOp 描述符提供（lower / check_shapes / kernel /
// device_kernel / dump_attrs）。
#include "models/ops/ext_ops.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

#include "common/log.h"
#include "duma/reference_ops.h"
#include "kernels/fused_backend.h"
#include "kernels/kernel_call.h"
#include "models/ops/ops.h"

namespace lhm {
namespace ext {
namespace {

using OpCode = duma::OpCode;
using Call   = kernels::Call;
using WMat   = WeightRef;

float* in(const Call& c, size_t i) {
    return c.graph->pool().ptr(c.node->inputs[i]);
}
float* out(const Call& c, size_t i) {
    return c.graph->pool().ptr(c.node->outputs[i]);
}
const void* params(const Call& c) {
    return std::get<ExtensionAttrs>(c.node->attrs).params;
}
const void* params(const GraphNode& nd) {
    return std::get<ExtensionAttrs>(nd.attrs).params;
}
template <class T>
std::shared_ptr<void> clone_as(const void* p) {
    return p ? std::make_shared<T>(*static_cast<const T*>(p)) : nullptr;
}
int64_t cap(const ComputeGraph& g, int slot) {
    const auto& ts = g.tensors();
    if (slot < 0 || (size_t)slot >= ts.size()) return -1;
    return ts[(size_t)slot].numel();
}

// ---- dump 辅助（与 v2 golden 格式逐字一致）-------------------------------
std::string wdesc(const WeightRef* w) {
    if (!w) return "-";
    return std::to_string(w->rows) + "x" + std::to_string(w->cols) +
           "@" + std::to_string(w->dtype);
}
struct AttrTail {
    std::string s;
    void kv(const char* k, const std::string& v) {
        if (!s.empty()) s += ',';
        s += k;
        s += '=';
        s += v;
    }
    void i(const char* k, long long v) { kv(k, std::to_string(v)); }
    void f(const char* k, float v) {
        char b[32];
        snprintf(b, sizeof(b), "%.9g", (double)v);
        kv(k, b);
    }
    void w(const char* k, const WeightRef* p) { kv(k, wdesc(p)); }
    void p(const char* k, const void* ptr) {
        if (ptr) kv(k, "1");
    }
};

std::string dump_ple_prep(const void* v) {
    const auto& p = *static_cast<const PlePrepParams*>(v);
    AttrTail e;
    e.i("hid", p.hidden);
    e.i("pd", p.ple_dim);
    e.i("nl", p.n_layers);
    if (p.rows > 1) e.i("nrows", p.rows);
    e.f("pe", p.pe_scale);
    e.f("ish", p.inv_sqrt_h);
    e.p("pnw", p.norm_w);
    e.w("pproj", p.proj);
    return e.s;
}
std::string dump_hc(const void* v) {
    const auto& p = *static_cast<const HcParams*>(v);
    AttrTail e;
    e.i("hid", p.hidden);
    e.i("hc", p.hc);
    e.i("lr", p.low_rank);
    if (p.rows > 1) e.i("nrows", p.rows);
    e.p("hnw", p.norm_w);
    e.w("down", p.down);
    e.w("up", p.up);
    e.w("inj", p.inject);
    return e.s;
}
std::string dump_moe(const void* v) {
    const auto& p = *static_cast<const MoeParams*>(v);
    AttrTail e;
    e.i("hid", p.hidden);
    e.i("inter", p.inter);
    e.i("E", p.n_experts);
    e.i("topk", p.top_k);
    if (p.rows > 1) e.i("nrows", p.rows);
    e.w("rtr", p.router);
    e.w("gu", p.gate_up);
    e.w("g", p.gate);
    e.w("u", p.up);
    e.w("d", p.down);
    e.w("sgu", p.sh_gate_up);
    e.w("sg", p.sh_gate);
    e.w("su", p.sh_up);
    e.w("sd", p.sh_down);
    e.p("sgv", p.sh_gate_v);
    return e.s;
}
std::string dump_ple_step(const void* v) {
    const auto& p = *static_cast<const PleStepParams*>(v);
    AttrTail e;
    e.i("hid", p.hidden);
    e.i("hc", p.hc);
    e.i("kw", p.kw);
    e.i("dil", p.dil);
    e.i("hd", p.head_dim);
    e.i("nh", p.n_heads);
    if (p.rows > 1) e.i("nrows", p.rows);
    e.w("key", p.key);
    e.w("val", p.value);
    e.p("psnk", p.norm_key);
    e.p("psnq", p.norm_query);
    e.p("psnc", p.norm_conv);
    e.p("pscw", p.conv_w);
    e.i("hl", p.hist_len);
    e.p("psch", p.conv_hist);
    return e.s;
}
std::string dump_qsa(const void* v) {
    const auto& p = *static_cast<const QsaParams*>(v);
    AttrTail e;
    e.i("qNH", p.NH);
    e.i("qNK", p.NK);
    e.i("qHD", p.HD);
    e.i("qhalf", p.half);
    e.f("qscale", p.scale);
    e.i("nih", p.nih);
    e.i("idm", p.idm);
    e.i("topk", p.top_k);
    e.i("ratio", p.ratio);
    if (p.rows > 1) e.i("nrows", p.rows);
    e.w("iqk", p.index_qk_proj);
    e.p("iqn", p.index_q_norm);
    e.p("ikn", p.index_k_norm);
    e.p("ikc", p.idx_k_cache);
    e.p("irc", p.idx_rope_cos);
    e.p("irs", p.idx_rope_sin);
    e.p("qkc", p.k_cache);
    e.p("qvc", p.v_cache);
    e.p("qrc", p.rope_cos);
    e.p("qrs", p.rope_sin);
    return e.s;
}

// ---- 形状/参数校验（原 L1 对单架构算子的前提，下沉到 L3）------------------
bool check_ple_prep(const ComputeGraph& g, const GraphNode& nd,
                    std::string* err) {
    const auto& p = *static_cast<const PlePrepParams*>(params(nd));
    const int64_t rows = p.rows > 0 ? p.rows : 1;
    const int64_t total = (int64_t)p.n_layers * p.ple_dim;
    const int64_t i0 = cap(g, nd.inputs[0]), o0 = cap(g, nd.outputs[0]);
    if (!(p.hidden > 0 && p.ple_dim > 0 && p.n_layers > 0 && p.rows > 0 &&
          nd.inputs.size() >= 2 && i0 >= rows * p.hidden &&
          cap(g, nd.inputs[1]) >= rows * total && o0 >= rows * total &&
          p.norm_w != nullptr && p.proj != nullptr &&
          p.proj->rows == total && p.proj->cols == p.hidden)) {
        *err = "PlePrepare 形状/权重不符";
        return false;
    }
    return true;
}
bool check_hc_mix(const ComputeGraph& g, const GraphNode& nd,
                  std::string* err) {
    const auto& p = *static_cast<const HcParams*>(params(nd));
    const int64_t rows = p.rows > 0 ? p.rows : 1;
    const int64_t hh = (int64_t)p.hidden * p.hc;
    const int64_t i0 = cap(g, nd.inputs[0]), o0 = cap(g, nd.outputs[0]);
    if (!(p.hidden > 0 && p.hc > 0 && p.low_rank > 0 && p.rows > 0 &&
          i0 >= rows * hh &&
          nd.outputs.size() >= 2 && o0 >= rows * p.hidden &&
          cap(g, nd.outputs[1]) >= rows * p.hc &&
          p.down != nullptr && p.up != nullptr &&
          p.down->rows == p.low_rank && p.down->cols == hh &&
          p.up->rows == hh && p.up->cols == p.low_rank)) {
        *err = "HcMix 形状/权重不符";
        return false;
    }
    return true;
}
bool check_hc_combine(const ComputeGraph& g, const GraphNode& nd,
                      std::string* err) {
    const auto& p = *static_cast<const HcParams*>(params(nd));
    const int64_t rows = p.rows > 0 ? p.rows : 1;
    const int64_t hh = (int64_t)p.hidden * p.hc;
    const int64_t i0 = cap(g, nd.inputs[0]);
    if (!(p.hidden > 0 && p.hc > 0 && p.low_rank > 0 && p.rows > 0 &&
          i0 >= rows * hh &&
          nd.inputs.size() >= 3 && nd.inputs[0] == nd.outputs[0] &&
          cap(g, nd.inputs[1]) >= rows * p.hidden &&
          cap(g, nd.inputs[2]) >= rows * p.hc)) {
        *err = "HcCombine 形状不符";
        return false;
    }
    return true;
}
bool check_moe(const ComputeGraph& g, const GraphNode& nd,
               std::string* err) {
    const auto& p = *static_cast<const MoeParams*>(params(nd));
    const int64_t rows = p.rows > 0 ? p.rows : 1;
    const int64_t i0 = cap(g, nd.inputs[0]), o0 = cap(g, nd.outputs[0]);
    if (!(p.hidden > 0 && p.inter > 0 && p.n_experts > 0 && p.top_k > 0 &&
          p.rows > 0 && p.top_k <= p.n_experts &&
          i0 >= rows * p.hidden && o0 >= rows * p.hidden &&
          p.router != nullptr && p.router->rows == p.n_experts &&
          p.router->cols == p.hidden)) {
        *err = "MoeFfn 形状/权重不符";
        return false;
    }
    return true;
}
bool check_ple_step(const ComputeGraph& g, const GraphNode& nd,
                    std::string* err) {
    const auto& p = *static_cast<const PleStepParams*>(params(nd));
    const int64_t rows = p.rows > 0 ? p.rows : 1;
    const int64_t hh = (int64_t)p.hidden * p.hc;
    const int64_t i0 = cap(g, nd.inputs[0]);
    if (!(p.hidden > 0 && p.hc > 0 && p.kw > 1 && p.hist_len >= 1 &&
          p.rows > 0 && nd.inputs.size() >= 2 && i0 >= rows * hh &&
          nd.inputs[0] == nd.outputs[0] &&
          cap(g, nd.inputs[1]) >=
              rows * (int64_t)p.n_heads * p.head_dim)) {
        *err = "PleStep 形状不符";
        return false;
    }
    return true;
}
bool check_qsa(const ComputeGraph& g, const GraphNode& nd,
               std::string* err) {
    const auto& p = *static_cast<const QsaParams*>(params(nd));
    const int64_t rows = p.rows > 0 ? p.rows : 1;
    const int64_t q  = rows * (int64_t)p.NH * 2 * p.HD;
    const int64_t kv = rows * (int64_t)p.NK * p.HD;
    // k_qsa 会读取 in(c, 3)（indexer 输入）并解引用 index_qk_proj，
    // finalize 必须把这些前提全部校验掉，否则 3 输入图会越界访问。
    if (!(p.NH > 0 && p.NK > 0 && p.HD > 0 && p.idm > 0 && p.nih > 0 &&
          p.ratio > 0 && p.rows > 0 && nd.inputs.size() >= 4 &&
          cap(g, nd.inputs[0]) >= q &&
          cap(g, nd.inputs[1]) >= kv && cap(g, nd.inputs[2]) >= kv &&
          p.index_qk_proj != nullptr &&
          cap(g, nd.inputs[3]) >= rows * p.index_qk_proj->cols &&
          cap(g, nd.outputs[0]) >= rows * (int64_t)p.NH * p.HD)) {
        *err = "QsaAttn 形状/权重不符";
        return false;
    }
    return true;
}

// ---- host / device kernel -------------------------------------------------
bool k_ple_prepare(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = *static_cast<const PlePrepParams*>(params(c));
    ops::PlePrepParams pp;
    pp.hidden = p.hidden; pp.ple_dim = p.ple_dim;
    pp.n_layers = p.n_layers; pp.eps = p.eps;
    pp.pe_scale = p.pe_scale; pp.inv_sqrt_h = p.inv_sqrt_h;
    pp.norm_w = p.norm_w; pp.proj = p.proj;
    // 批量：每 token 一行（x 宽 hidden、pe/u 宽 n_layers*ple_dim 连续）。
    const int rows = p.rows > 0 ? p.rows : 1;
    const int64_t total = (int64_t)p.n_layers * p.ple_dim;
    for (int r = 0; r < rows; ++r) {
        ops::ple_prepare(pp, in(c, 0) + (size_t)r * p.hidden,
                         in(c, 1) + (size_t)r * total,
                         out(c, 0) + (size_t)r * total, *c.host);
    }
    return true;
}
bool k_ple_prepare_cuda(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = *static_cast<const PlePrepParams*>(params(c));
    const kernels::DeviceView& d =
        c.dev ? *c.dev : kernels::DeviceView{};
    if (!d.norm_w || !p.proj || p.rows > 1) return false;
    return kernels::ple_prepare_device(
        p.proj->dtype, p.proj->data, c.graph->pool().ptr_dev(c.node->inputs[0]),
        c.graph->pool().ptr_dev(c.node->inputs[1]),
        c.graph->pool().ptr_dev(c.node->outputs[0]), d.norm_w, p.hidden,
        p.ple_dim, p.n_layers, p.eps, p.pe_scale, p.inv_sqrt_h);
}
bool k_hc_mix(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = *static_cast<const HcParams*>(params(c));
    ops::HcParams hp;
    hp.hidden = p.hidden; hp.hc = p.hc; hp.low_rank = p.low_rank;
    hp.eps = p.eps; hp.norm_w = p.norm_w;
    hp.down = p.down; hp.up = p.up; hp.inject = p.inject;
    // 批量：每 token 行独立做超连接混合（残差流块 [t][hc][H]）。
    const int rows = p.rows > 0 ? p.rows : 1;
    const size_t ch = (size_t)p.hidden * (size_t)p.hc;
    for (int r = 0; r < rows; ++r) {
        ops::hc_mix(hp, in(c, 0) + (size_t)r * ch,
                    out(c, 0) + (size_t)r * (size_t)p.hidden,
                    out(c, 1) + (size_t)r * (size_t)p.hc, *c.host,
                    c.host->host_pool());
    }
    return true;
}
bool k_hc_combine(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = *static_cast<const HcParams*>(params(c));
    ops::HcParams hp;
    hp.hidden = p.hidden; hp.hc = p.hc; hp.low_rank = p.low_rank;
    hp.eps = p.eps;
    const int rows = p.rows > 0 ? p.rows : 1;
    const size_t ch = (size_t)p.hidden * (size_t)p.hc;
    for (int r = 0; r < rows; ++r) {
        ops::hc_combine(hp, out(c, 0) + (size_t)r * ch,
                        in(c, 1) + (size_t)r * (size_t)p.hidden,
                        in(c, 2) + (size_t)r * (size_t)p.hc,
                        c.host->host_pool());
    }
    return true;
}

bool k_moe(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = *static_cast<const MoeParams*>(params(c));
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
    mp.gemv_fn = [](const void* ctx, const WeightRef& w, const float* x,
                    float* y) {
        kernels::gemv_dispatch(*static_cast<const Call*>(ctx), w, x, y);
    };
    mp.gemv_ctx = &c;
    // Metal 的融合钩子由 L2 注入（L3 不出现后端符号）。
    kernels::bind_moe_accel(c.backend, mp);
    // 批量：每 token 行独立路由/专家加权（out 行覆盖写）。
    const int rows = p.rows > 0 ? p.rows : 1;
    for (int r = 0; r < rows; ++r) {
        ops::moe_ffn(mp, in(c, 0) + (size_t)r * p.hidden,
                     out(c, 0) + (size_t)r * p.hidden, *c.host,
                     c.host->host_pool());
    }
    return true;
}
bool k_ple_step(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = *static_cast<const PleStepParams*>(params(c));
    ops::PleStepParams pp;
    pp.hidden = p.hidden; pp.hc = p.hc; pp.kw = p.kw; pp.dil = p.dil;
    pp.head_dim = p.head_dim; pp.n_heads = p.n_heads; pp.eps = p.eps;
    pp.key = p.key; pp.value = p.value;
    pp.norm_key = p.norm_key; pp.norm_query = p.norm_query;
    pp.norm_conv = p.norm_conv; pp.conv_w = p.conv_w;
    pp.conv_hist = p.conv_hist; pp.hist_len = p.hist_len;
    // 批量：按 token 顺序逐行推进 PLE 膨胀卷积历史（顺序语义不变）。
    const int rows = p.rows > 0 ? p.rows : 1;
    const size_t ch = (size_t)p.hidden * (size_t)p.hc;
    const size_t embrow = (size_t)p.n_heads * (size_t)p.head_dim;
    for (int r = 0; r < rows; ++r) {
        ops::ple_step(pp, out(c, 0) + (size_t)r * ch,
                      in(c, 1) + (size_t)r * embrow, *c.host,
                      c.host->host_pool());
    }
    return true;
}
bool k_qsa(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = *static_cast<const QsaParams*>(params(c));
    ops::QsaParams qp;
    qp.NH = p.NH; qp.NK = p.NK; qp.HD = p.HD; qp.half = p.half;
    qp.scale = p.scale; qp.eps = p.eps;
    qp.q_norm_w = p.q_norm_w; qp.k_norm_w = p.k_norm_w;
    qp.k_cache = p.k_cache; qp.v_cache = p.v_cache;
    qp.index_qk_proj = p.index_qk_proj;
    qp.index_q_norm = p.index_q_norm; qp.index_k_norm = p.index_k_norm;
    qp.idx_k_cache = p.idx_k_cache;
    qp.nih = p.nih; qp.idm = p.idm; qp.top_k = p.top_k; qp.ratio = p.ratio;
    // 批量：按 token 顺序逐行推进（pos+t）。rows>1 时节点 rope 表为每
    // token 连续布局（主表 stride 2*half，indexer 表 stride 2*(idm/2)）。
    const int rows = p.rows > 0 ? p.rows : 1;
    const int ihalf = p.idm / 2;
    const size_t qrow = (size_t)p.NH * 2 * (size_t)p.HD;
    const size_t kvrow = (size_t)p.NK * (size_t)p.HD;
    const size_t orow = (size_t)p.NH * (size_t)p.HD;
    const size_t xrow = (size_t)p.index_qk_proj->cols;
    for (int r = 0; r < rows; ++r) {
        const float* rc;
        const float* rs;
        if (rows > 1 && p.rope_cos) {
            rc = p.rope_cos + (size_t)r * 2 * (size_t)p.half;
            rs = p.rope_sin + (size_t)r * 2 * (size_t)p.half;
        } else {
            rc = p.rope_cos ? p.rope_cos : c.ctx->rope_cos;
            rs = p.rope_sin ? p.rope_sin : c.ctx->rope_sin;
        }
        const float* irc;
        const float* irs;
        if (rows > 1 && p.idx_rope_cos) {
            irc = p.idx_rope_cos + (size_t)r * 2 * (size_t)ihalf;
            irs = p.idx_rope_sin + (size_t)r * 2 * (size_t)ihalf;
        } else {
            irc = p.idx_rope_cos
                      ? p.idx_rope_cos
                      : (p.dynamic_idx_rope ? p.dynamic_idx_rope->cos : nullptr);
            irs = p.idx_rope_sin
                      ? p.idx_rope_sin
                      : (p.dynamic_idx_rope ? p.dynamic_idx_rope->sin : nullptr);
        }
        ops::qsa_attn(qp, in(c, 0) + (size_t)r * qrow,
                      in(c, 1) + (size_t)r * kvrow,
                      in(c, 2) + (size_t)r * kvrow,
                      in(c, 3) + (size_t)r * xrow,
                      out(c, 0) + (size_t)r * orow,
                      c.ctx->pos + r, rc, rs, irc, irs,
                      *c.host, c.host->host_pool());
    }
    return true;
}

// ---- 层输入特征捕获（Capture：out = in 逐元素拷贝）----------------------
bool check_capture(const ComputeGraph& g, const GraphNode& nd,
                   std::string* err) {
    const auto& p = *static_cast<const CaptureParams*>(params(nd));
    if (cap(g, nd.inputs[0]) != p.rows * p.elems ||
        cap(g, nd.outputs[0]) != p.rows * p.elems) {
        if (err) *err = "Capture 输入/输出槽位与 rows*elems 不符";
        return false;
    }
    return true;
}
bool k_capture(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& p = *static_cast<const CaptureParams*>(params(c));
    const uint32_t n = (uint32_t)((size_t)p.rows * (size_t)p.elems);
    // Metal 设备端拷贝并入当前 command buffer，不打断整图批提交（避免逐层
    // flush 导致 CPU/GPU 串行化）；其他后端经 L2 路由 flush 后 memcpy。
    kernels::copy_route(c, out(c, 0), in(c, 0), n);
    return true;
}
std::string dump_capture(const void* v) {
    const auto& p = *static_cast<const CaptureParams*>(v);
    AttrTail e;
    e.i("rows", p.rows);
    e.i("n", p.elems);
    return e.s;
}

} // namespace

// ---- ExtensionOp 描述符表（外部链接，供 L3 模型图构建引用）---------------
const ExtensionOp kExtCapture = {
    "Capture",
    {OpCode::COPY},
    false, StateKind::None, 1, 1, true,
    &check_capture, &k_capture, nullptr, &dump_capture,
    &clone_as<CaptureParams>,
    true,   // metal_batchable：设备路径只编码拷贝内核，不中途 flush
};
const ExtensionOp kExtPlePrepare = {
    "PlePrepare",
    {OpCode::GEMV, OpCode::RMSNORM, OpCode::ADD, OpCode::MUL},
    false, StateKind::None, 2, 1, true,
    &check_ple_prep, &k_ple_prepare, &k_ple_prepare_cuda, &dump_ple_prep, &clone_as<PlePrepParams>,
};
const ExtensionOp kExtHcMix = {
    "HcMix",
    {OpCode::RMSNORM, OpCode::GEMV, OpCode::SILU,
     OpCode::GEMV, OpCode::MUL, OpCode::ADD},
    false, StateKind::None, 1, 2, true,
    &check_hc_mix, &k_hc_mix, nullptr, &dump_hc, &clone_as<HcParams>,
};
const ExtensionOp kExtHcCombine = {
    "HcCombine", {OpCode::MUL, OpCode::ADD},
    true, StateKind::None, 3, 1, true,
    &check_hc_combine, &k_hc_combine, nullptr, &dump_hc, &clone_as<HcParams>,
};
const ExtensionOp kExtMoeFfn = {
    "MoeFfn",
    {OpCode::GEMV, OpCode::SOFTMAX, OpCode::GEMV, OpCode::SILU,
     OpCode::MUL, OpCode::GEMV, OpCode::ADD, OpCode::MUL},
    false, StateKind::None, 1, 1, true,
    &check_moe, &k_moe, nullptr, &dump_moe, &clone_as<MoeParams>, true,
};
const ExtensionOp kExtPleStep = {
    "PleStep",
    {OpCode::GEMV, OpCode::SILU, OpCode::ADD, OpCode::MUL,
     OpCode::RMSNORM, OpCode::COPY},
    true, StateKind::PleState, 2, 1, true,
    &check_ple_step, &k_ple_step, nullptr, &dump_ple_step, &clone_as<PleStepParams>,
};
const ExtensionOp kExtQsaAttn = {
    "QsaAttn",
    {OpCode::RMSNORM, OpCode::ROPE, OpCode::KV_CACHE_APPEND,
     OpCode::GEMV, OpCode::SOFTMAX, OpCode::MUL, OpCode::GEMV, OpCode::MUL},
    false, StateKind::KVCache, 4, 1, true,
    &check_qsa, &k_qsa, nullptr, &dump_qsa, &clone_as<QsaParams>,
};

} // namespace ext
} // namespace lhm
