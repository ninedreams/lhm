// L1 图 IR 实现：构建、finalize 校验、liveness 规划与稳定 dump。
//
// 依赖方向：本文件只 include graph/graph_ir.h（间接 duma/memory_plane.h），
// 不接触任何设备 API；设备指针由 L0 kernels::DeviceView 在计划生成期绑定。
#include "graph/graph_ir.h"
#include "graph/lowering.h"

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>

namespace lhm {
namespace {

constexpr float kDefaultEps = 1e-5f;   // 与原 OpParams::eps 默认值一致

template <class V, class T>
bool contains(const V& v, const T& x) {
    return std::find(v.begin(), v.end(), x) != v.end();
}

std::string wdesc(const WeightRef* w) {
    if (!w) return "-";
    return std::to_string(w->rows) + "x" + std::to_string(w->cols) +
           "@" + std::to_string(w->dtype);
}

std::string join(const std::vector<int>& v) {
    std::string r;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) r += ",";
        r += std::to_string(v[i]);
    }
    return r.empty() ? std::string("-") : r;
}

// dump 字段：从 typed attrs 投影回稳定列（缺省值保持一致）。
struct DumpFields {
    std::string w = "-", w2 = "-";
    int      n = 0;
    uint32_t rows = 0, cols = 0;
    float    eps = kDefaultEps, scale = 0.f;
    int      NH = 0, NK = 0, HD = 0, half = 0, fa = 0;
    int      nk = 0, nv = 0, dk = 0, dv = 0, kw = 0, dn = 0;
};

DumpFields project(const GraphNode& nd) {
    DumpFields f;
    if (auto* p = std::get_if<NormAttrs>(&nd.attrs)) {
        f.n = p->n; f.eps = p->eps;
    } else if (auto* p = std::get_if<ElemAttrs>(&nd.attrs)) {
        f.n = p->n;
    } else if (auto* p = std::get_if<MatAttrs>(&nd.attrs)) {
        f.w = wdesc(p->weight); f.w2 = wdesc(p->weight2);
        f.rows = p->rows; f.cols = p->cols; f.n = p->n;
    } else if (auto* p = std::get_if<AttnAttrs>(&nd.attrs)) {
        f.eps = p->eps; f.scale = p->scale;
        f.NH = p->NH; f.NK = p->NK; f.HD = p->HD; f.half = p->half;
        f.fa = p->fa_layer_idx;
    } else if (auto* p = std::get_if<DeltaAttrs>(&nd.attrs)) {
        f.eps = p->eps;
        f.nk = p->nk; f.nv = p->nv; f.dk = p->dk; f.dv = p->dv;
        f.kw = p->kw; f.dn = p->dn_layer_idx;
    }
    return f;
}

// ---------------------------------------------------------------------------
// dump 的 attrs 投影（v2 追加列）
// ---------------------------------------------------------------------------
// v1 只投影了 5 类 attrs（Norm/Elem/Mat/Attn/Delta），Gemma4 与 Qwen4 新引入的
// 8 类（Glu/Scale/PlePrep/Hc/Moe/PleStep/Qsa 与 Mat 的 softcap/perm）在 golden
// 里全被压成 0——图结构改了也看不出来。v2 把每类 attrs 的全部语义字段（含
// 「指针是否在场」与 row_perm 的指纹）追加到同一行末尾：`|st=` 是图外状态声明，
// `|a=` 是 attrs 明细，字段顺序固定，只打印有意义的字段。

uint32_t fnv1a32(const void* data, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= (uint32_t)p[i];
        h *= 16777619u;
    }
    return h;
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
    void h(const char* k, uint32_t v) {
        char b[16];
        snprintf(b, sizeof(b), "%08x", v);
        kv(k, b);
    }
    void w(const char* k, const WeightRef* p) { kv(k, wdesc(p)); }
    // 裸指针：只记录在场与否（地址不稳定，不能进 golden）
    void p(const char* k, const void* ptr) {
        if (ptr) kv(k, "1");
    }
};

std::string attr_extra(const GraphNode& nd) {
    AttrTail e;
    if (auto* p = std::get_if<NormAttrs>(&nd.attrs)) {
        e.i("p1", p->plus_one ? 1 : 0);   // (1+w) 还是 plain w
        e.p("w", p->weight);
    } else if (std::get_if<ElemAttrs>(&nd.attrs)) {
        // n 已在定长列，无额外字段
    } else if (auto* p = std::get_if<MatAttrs>(&nd.attrs)) {
        if (p->softcap > 0.f) e.f("cap", p->softcap);
        if (p->logit_scale != 1.f) e.f("ls", p->logit_scale);
        if (p->row_perm) {   // 行间接寻址：条数 + 指纹（错了会静默换行序）
            e.i("perm", p->rows);
            e.h("permh", fnv1a32(p->row_perm, sizeof(int32_t) * (size_t)p->rows));
        }
    } else if (auto* p = std::get_if<AttnAttrs>(&nd.attrs)) {
        if (p->window > 0) e.i("win", p->window);
        if (p->softcap > 0.f) e.f("cap", p->softcap);
        e.i("qg", p->q_gate ? 1 : 0);
        e.i("pn", p->plain_norm ? 1 : 0);
        e.i("vn", p->v_norm ? 1 : 0);
        e.i("wkv", p->write_kv ? 1 : 0);
        if (p->out_gate) e.i("og", 1);
        e.p("qnw", p->q_norm_w);
        e.p("knw", p->k_norm_w);
        e.p("kc", p->k_cache);
        e.p("vc", p->v_cache);
        e.p("rc", p->rope_cos);
        e.p("rs", p->rope_sin);
    } else if (auto* p = std::get_if<DeltaAttrs>(&nd.attrs)) {
        if (p->a_off) e.i("ao", p->a_off);
        if (p->b_off) e.i("bo", p->b_off);
        e.i("zs", p->z_sigmoid ? 1 : 0);   // z 门 silu / sigmoid
        e.p("cw", p->conv_w);
        e.p("al", p->a_log);
        e.p("db", p->dt_bias);
        e.p("gn", p->gnorm);
        e.p("dst", p->dn_state);
        e.p("dch", p->dn_conv_hist);
    } else if (auto* p = std::get_if<GluAttrs>(&nd.attrs)) {
        e.i("gn", (long long)p->n);
        e.i("goff", (long long)p->off_b);
    } else if (auto* p = std::get_if<ScaleAttrs>(&nd.attrs)) {
        e.i("sn", p->n);
        e.f("ss", p->s);
    } else if (auto* p = std::get_if<PlePrepAttrs>(&nd.attrs)) {
        e.i("hid", p->hidden);
        e.i("pd", p->ple_dim);
        e.i("nl", p->n_layers);
        e.f("pe", p->pe_scale);
        e.f("ish", p->inv_sqrt_h);
        e.p("pnw", p->norm_w);
        e.w("pproj", p->proj);
    } else if (auto* p = std::get_if<HcAttrs>(&nd.attrs)) {
        e.i("hid", p->hidden);
        e.i("hc", p->hc);
        e.i("lr", p->low_rank);
        e.p("hnw", p->norm_w);
        e.w("down", p->down);
        e.w("up", p->up);
        e.w("inj", p->inject);
    } else if (auto* p = std::get_if<MoeAttrs>(&nd.attrs)) {
        e.i("hid", p->hidden);
        e.i("inter", p->inter);
        e.i("E", p->n_experts);
        e.i("topk", p->top_k);
        e.w("rtr", p->router);
        e.w("gu", p->gate_up);
        e.w("g", p->gate);
        e.w("u", p->up);
        e.w("d", p->down);
        e.w("sgu", p->sh_gate_up);
        e.w("sg", p->sh_gate);
        e.w("su", p->sh_up);
        e.w("sd", p->sh_down);
        e.p("sgv", p->sh_gate_v);
    } else if (auto* p = std::get_if<PleStepAttrs>(&nd.attrs)) {
        e.i("hid", p->hidden);
        e.i("hc", p->hc);
        e.i("kw", p->kw);
        e.i("dil", p->dil);
        e.i("hd", p->head_dim);
        e.i("nh", p->n_heads);
        e.w("key", p->key);
        e.w("val", p->value);
        e.p("psnk", p->norm_key);
        e.p("psnq", p->norm_query);
        e.p("psnc", p->norm_conv);
        e.p("pscw", p->conv_w);
        e.i("hl", p->hist_len);
        e.p("psch", p->conv_hist);
    } else if (auto* p = std::get_if<QsaAttrs>(&nd.attrs)) {
        e.i("qNH", p->NH);
        e.i("qNK", p->NK);
        e.i("qHD", p->HD);
        e.i("qhalf", p->half);
        e.f("qscale", p->scale);
        e.i("nih", p->nih);
        e.i("idm", p->idm);
        e.i("topk", p->top_k);
        e.i("ratio", p->ratio);
        e.w("iqk", p->index_qk_proj);
        e.p("iqn", p->index_q_norm);
        e.p("ikn", p->index_k_norm);
        e.p("ikc", p->idx_k_cache);
        e.p("irc", p->idx_rope_cos);
        e.p("irs", p->idx_rope_sin);
        e.p("qkc", p->k_cache);
        e.p("qvc", p->v_cache);
        e.p("qrc", p->rope_cos);
        e.p("qrs", p->rope_sin);
    }
    return e.s;
}

// 图外状态声明：id:kind:elems:shared_of（YOCO 共享层复用此前的 state id）
std::string state_desc(const StateRef& st) {
    if (st.kind == StateKind::None && st.elems == 0) return "-";
    return std::to_string(st.id) + ":" + std::to_string((int)st.kind) + ":" +
           std::to_string(st.elems) + ":" + std::to_string(st.shared_of);
}

// 节点形状校验所需的槽位容量；槽位是 MemoryPlane 的容量单位（f32 元素）。
int64_t cap(const ComputeGraph& g, int slot) {
    const auto& ts = g.tensors();
    if (slot < 0 || (size_t)slot >= ts.size()) return -1;
    return ts[(size_t)slot].numel();
}

} // namespace

// ---------------------------------------------------------------------------
// ComputeGraph
// ---------------------------------------------------------------------------
int ComputeGraph::alloc(size_t elems) {
    const int s = pool_.alloc(elems);
    TensorDesc d;
    d.shape  = {(int64_t)elems};
    d.stride = {1};
    d.dtype  = DType::F32;
    d.slot   = s;
    tensors_.push_back(std::move(d));
    finalized_ = false;
    ++version_;
    return s;
}

size_t ComputeGraph::add_node(OpType op, std::vector<int> inputs,
                              std::vector<int> outputs, Attrs attrs,
                              StateRef state) {
    GraphNode node;
    node.op      = op;
    node.inputs  = std::move(inputs);
    node.outputs = std::move(outputs);
    node.attrs   = std::move(attrs);
    node.state   = state;
    nodes_.push_back(std::move(node));
    dev_masks_.push_back(0u);
    finalized_ = false;
    ++version_;
    return nodes_.size() - 1;
}

void ComputeGraph::set_dev_mask(size_t node, unsigned mask) {
    if (dev_masks_.size() < nodes_.size()) dev_masks_.resize(nodes_.size(), 0u);
    if (node < dev_masks_.size()) dev_masks_[node] = mask;
}

void ComputeGraph::clear() {
    nodes_.clear();
    tensors_.clear();
    dev_masks_.clear();
    external_inputs_.clear();
    pool_.clear();
    finalized_ = false;
    ++version_;
}

bool ComputeGraph::execute(Executor& exec, ExecContext& ctx) {
    if (!exec.prepare(*this, ctx)) return false;
    exec.execute_all(*this, ctx);
    return exec.finish(ctx);
}

bool ComputeGraph::capture(Executor& exec) {
    return exec.supports_graph() && exec.capture(*this);
}

void ComputeGraph::launch(Executor& exec) {
    exec.launch(*this);
}

void ComputeGraph::apply_slot_map(const std::vector<int>& map, int num_slots) {
    if (num_slots <= 0) return;
    ++version_;   // 槽位索引被重写：结构变了
    // 物理槽容量 = 映射到它的所有逻辑槽的最大容量。
    std::vector<size_t> caps((size_t)num_slots, 0);
    for (size_t s = 0; s < map.size() && s < tensors_.size(); ++s) {
        if (map[s] < 0 || map[s] >= num_slots) continue;
        caps[(size_t)map[s]] =
            std::max(caps[(size_t)map[s]], (size_t)tensors_[s].numel());
    }
    auto remap = [&](int slot) {
        return (slot >= 0 && (size_t)slot < map.size()) ? map[(size_t)slot]
                                                       : slot;
    };
    for (auto& nd : nodes_) {
        for (auto& s : nd.inputs)  s = remap(s);
        for (auto& s : nd.outputs) s = remap(s);
    }
    for (auto& s : external_inputs_) s = remap(s);
    tensors_.clear();
    for (int p = 0; p < num_slots; ++p) {
        TensorDesc d;
        d.shape  = {(int64_t)caps[(size_t)p]};
        d.stride = {1};
        d.dtype  = DType::F32;
        d.slot   = p;
        tensors_.push_back(std::move(d));
    }
    pool_.reset(caps);   // 保留 device_mirror 语义，重建 16KB 页对齐槽位
    finalized_ = false;
}

std::string ComputeGraph::dump() const {
    char line[1024];
    std::string s;
    snprintf(line, sizeof(line),
             "# lhm graph dump v2\nnodes=%d slots=%d elems=%zu bytes=%zu\n",
             num_nodes(), pool_.num_slots(), pool_.total_elems(),
             pool_.total_elems() * sizeof(float));
    s += line;
    for (size_t i = 0; i < nodes_.size(); ++i) {
        const GraphNode& nd = nodes_[i];
        const DumpFields f = project(nd);
        snprintf(line, sizeof(line),
                 "node %zu|%s|in=%s|out=%s|w=%s|w2=%s"
                 "|n=%d|rows=%u|cols=%u|eps=%.9g|scale=%.9g"
                 "|NH=%d|NK=%d|HD=%d|half=%d|fa=%d"
                 "|nk=%d|nv=%d|dk=%d|dv=%d|kw=%d|dn=%d|devmask=%x",
                 i, op_name(nd.op), join(nd.inputs).c_str(),
                 join(nd.outputs).c_str(), f.w.c_str(), f.w2.c_str(),
                 f.n, f.rows, f.cols, (double)f.eps, (double)f.scale,
                 f.NH, f.NK, f.HD, f.half, f.fa, f.nk, f.nv, f.dk, f.dv,
                 f.kw, f.dn, dev_mask(i));
        s += line;
        s += "|st=";
        s += state_desc(nd.state);
        const std::string extra = attr_extra(nd);
        s += "|a=";
        s += extra.empty() ? "-" : extra;
        s += '\n';
    }
    return s;
}

// ---------------------------------------------------------------------------
// GraphBuilder
// ---------------------------------------------------------------------------
// 允许原地写（out 槽 == 某个 input 槽）的算子：语义上就是"就地改写"。
static bool is_inplace_op(OpType op) {
    switch (op) {
        case OpType::RMSNorm:      // ref 实现先累计 ss 再写，in-place 安全
        case OpType::ResidualAdd:
        case OpType::SwiGLU:
        case OpType::GeGLU:
        case OpType::Scale:
        case OpType::HcCombine:
        case OpType::PleStep:
            return true;
        default:
            return false;
    }
}

bool GraphBuilder::fail(const std::string& msg) {
    error_ = msg;
    topo_.clear();
    return false;
}

bool GraphBuilder::check_structure() {
    ComputeGraph& g = *graph_;
    const int ns = g.pool().num_slots();
    const auto& nodes = g.nodes();
    std::vector<int> last_writer((size_t)ns, -1);   // 最近一次写入的节点下标
    std::vector<int> sole_writer((size_t)ns, -1);   // 非 in-place 写入者
    std::vector<int> first_writer((size_t)ns, -1);  // 首次写入（识别乱序）
    for (size_t i = 0; i < nodes.size(); ++i)
        for (int s : nodes[i].outputs)
            if (s >= 0 && s < ns && first_writer[(size_t)s] < 0)
                first_writer[(size_t)s] = (int)i;
    for (size_t i = 0; i < nodes.size(); ++i) {
        const GraphNode& nd = nodes[i];
        const std::string at = "node " + std::to_string(i) +
                               "(" + op_name(nd.op) + ")";
        // 图词汇表必须在 L0 OpCode 上有投影（可选 lowering 的完备性）。
        // 放在 attrs 匹配之前：未知 op 先报词汇表错误，根因更明确。
        if (lower(nd.op).empty())
            return fail(at + ": L0 OpCode 词汇表无 lowering");
        // op ↔ typed attrs 必须匹配
        if ((int)nd.attrs.index() != expected_attrs(nd.op))
            return fail(at + ": attrs 与 op 类型不符 (index=" +
                        std::to_string(nd.attrs.index()) + ")");
        // slot 越界
        for (int s : nd.inputs)
            if (s < 0 || s >= ns)
                return fail(at + ": 输入槽越界 " + std::to_string(s));
        for (int s : nd.outputs)
            if (s < 0 || s >= ns)
                return fail(at + ": 输出槽越界 " + std::to_string(s));
        if (nd.inputs.empty() || nd.outputs.empty())
            return fail(at + ": 输入/输出不得为空");
        // 读前必须已定义（拓扑/乱序）
        for (int s : nd.inputs) {
            if (last_writer[(size_t)s] >= (int)i)
                return fail(at + ": 前向引用（乱序）槽 " + std::to_string(s));
            if (last_writer[(size_t)s] < 0 &&
                !contains(g.external_inputs(), s)) {
                if (first_writer[(size_t)s] > (int)i)
                    return fail(at + ": 前向引用（乱序）槽 " +
                                std::to_string(s));
                return fail(at + ": 输入槽未定义 " + std::to_string(s));
            }
        }
        // in-place 别名：只允许明确声明为原地语义的算子
        for (int o : nd.outputs) {
            if (!contains(nd.inputs, o)) continue;
            if (!is_inplace_op(nd.op))
                return fail(at + ": 非法 in-place 别名槽 " +
                            std::to_string(o));
        }
        // 重复写：同一槽位至多一个非原地写入者
        for (int o : nd.outputs) {
            const bool inplace = contains(nd.inputs, o);
            if (!inplace && sole_writer[(size_t)o] >= 0)
                return fail(at + ": 重复写槽 " + std::to_string(o));
            if (!inplace) sole_writer[(size_t)o] = (int)i;
            last_writer[(size_t)o] = (int)i;
        }
    }
    return true;
}

bool GraphBuilder::check_shapes() {
    ComputeGraph& g = *graph_;
    const auto& nodes = g.nodes();
    for (size_t i = 0; i < nodes.size(); ++i) {
        const GraphNode& nd = nodes[i];
        const std::string at = "node " + std::to_string(i) +
                               "(" + op_name(nd.op) + ")";
        const int64_t i0 = nd.inputs.empty() ? -1 : cap(g, nd.inputs[0]);
        const int64_t o0 = nd.outputs.empty() ? -1 : cap(g, nd.outputs[0]);
        bool ok = true;
        if (auto* p = std::get_if<NormAttrs>(&nd.attrs)) {
            ok = p->n > 0 && i0 >= p->n && o0 >= p->n;
        } else if (auto* p = std::get_if<ElemAttrs>(&nd.attrs)) {
            ok = p->n > 0;
            if (nd.op == OpType::ResidualAdd) {
                ok = ok && i0 >= p->n && o0 >= p->n;
                for (int s : nd.inputs) ok = ok && cap(g, s) >= p->n;
            } else {  // SwiGLU：gu 槽容量为 2*n，输出为同一槽
                ok = ok && nd.inputs[0] == nd.outputs[0] && i0 >= 2 * p->n;
            }
        } else if (auto* p = std::get_if<MatAttrs>(&nd.attrs)) {
            // rows 是逻辑行数：无 row_perm 时必须等于物理行数；带 row_perm
            //（Qwen4 交织 qkvz 的分段投影）时物理行更多，逻辑行由 perm
            // 逐行间接寻址，perm 的每个下标必须落在物理行范围内。
            bool rows_ok = false;
            if (p->weight != nullptr) {
                if (p->row_perm == nullptr) {
                    rows_ok = p->weight->rows == (int64_t)p->rows;
                } else if (p->weight->rows >= (int64_t)p->rows) {
                    rows_ok = true;
                    for (uint32_t r = 0; r < p->rows; ++r) {
                        const int64_t src = p->row_perm[r];
                        if (src < 0 || src >= p->weight->rows) {
                            rows_ok = false;
                            break;
                        }
                    }
                }
            }
            ok = p->weight != nullptr && rows_ok &&
                 p->weight->cols == (int64_t)p->cols && i0 >= (int64_t)p->cols;
            if (nd.op == OpType::Gemv2) {
                ok = ok && p->weight2 != nullptr &&
                     p->weight2->rows == (int64_t)p->rows &&
                     p->weight2->cols == (int64_t)p->cols &&
                     o0 >= 2 * (int64_t)p->rows;
            } else if (nd.op == OpType::Gemm) {
                ok = ok && p->n > 0 && i0 >= (int64_t)p->n * p->cols &&
                     o0 >= (int64_t)p->n * p->rows;
            } else {
                ok = ok && o0 >= (int64_t)p->rows;
            }
        } else if (auto* p = std::get_if<AttnAttrs>(&nd.attrs)) {
            // q 槽：每 head 为 [q] 或 [q|gate]（q_gate 决定），
            // Gemma4 无 gate，Qwen3.5/Qwen4 有。
            const int64_t q = (int64_t)p->NH * p->HD * (p->q_gate ? 2 : 1);
            const int64_t kv = (int64_t)p->NK * p->HD;
            const int64_t og = (int64_t)p->NH * p->HD;
            ok = p->NH > 0 && p->NK > 0 && p->HD > 0 && nd.inputs.size() >= 3 &&
                 i0 >= q && cap(g, nd.inputs[1]) >= kv &&
                 cap(g, nd.inputs[2]) >= kv && o0 >= og;
            if (p->out_gate)
                ok = ok && nd.inputs.size() >= 4 &&
                     cap(g, nd.inputs[3]) >= og;
        } else if (auto* p = std::get_if<DeltaAttrs>(&nd.attrs)) {
            const int64_t c = 2 * (int64_t)p->nk * p->dk +
                              (int64_t)p->nv * p->dv;
            const int64_t z = (int64_t)p->nv * p->dv;
            ok = p->nk > 0 && p->nv > 0 && p->dk > 0 && p->dv > 0 &&
                 nd.inputs.size() >= 4 && i0 >= c &&
                 cap(g, nd.inputs[1]) >= z &&
                 cap(g, nd.inputs[2]) >= p->nv &&
                 cap(g, nd.inputs[3]) >= p->nv && o0 >= z;
        } else if (auto* p = std::get_if<GluAttrs>(&nd.attrs)) {
            // out = gelu(a) * b[off_b:]；out 可与 a 同槽（MLP）或独立槽（PLE）
            ok = p->n > 0 && p->off_b >= 0 && nd.inputs.size() >= 2 &&
                 i0 >= p->n && cap(g, nd.inputs[1]) >= p->off_b + p->n &&
                 o0 >= p->n;
        } else if (auto* p = std::get_if<ScaleAttrs>(&nd.attrs)) {
            ok = p->n > 0 && nd.inputs[0] == nd.outputs[0] && i0 >= p->n;
        } else if (auto* p = std::get_if<PlePrepAttrs>(&nd.attrs)) {
            const int64_t total = (int64_t)p->n_layers * p->ple_dim;
            ok = p->hidden > 0 && p->ple_dim > 0 && p->n_layers > 0 &&
                 nd.inputs.size() >= 2 && i0 >= p->hidden &&
                 cap(g, nd.inputs[1]) >= total && o0 >= total &&
                 p->norm_w != nullptr && p->proj != nullptr &&
                 p->proj->rows == total && p->proj->cols == p->hidden;
        } else if (auto* p = std::get_if<HcAttrs>(&nd.attrs)) {
            const int64_t hh = (int64_t)p->hidden * p->hc;
            ok = p->hidden > 0 && p->hc > 0 && p->low_rank > 0 &&
                 i0 >= hh;
            if (nd.op == OpType::HcMix) {
                ok = ok && nd.outputs.size() >= 2 && o0 >= p->hidden &&
                     cap(g, nd.outputs[1]) >= p->hc &&
                     p->down != nullptr && p->up != nullptr &&
                     p->down->rows == p->low_rank &&
                     p->down->cols == hh && p->up->rows == hh &&
                     p->up->cols == p->low_rank;
            } else {  // HcCombine：res(原地) += scatter(block, inject)
                ok = ok && nd.inputs.size() >= 3 &&
                     nd.inputs[0] == nd.outputs[0] &&
                     cap(g, nd.inputs[1]) >= p->hidden &&
                     cap(g, nd.inputs[2]) >= p->hc;
            }
        } else if (auto* p = std::get_if<MoeAttrs>(&nd.attrs)) {
            ok = p->hidden > 0 && p->inter > 0 && p->n_experts > 0 &&
                 p->top_k > 0 && p->top_k <= p->n_experts && i0 >= p->hidden &&
                 o0 >= p->hidden && p->router != nullptr &&
                 p->router->rows == p->n_experts &&
                 p->router->cols == p->hidden;
        } else if (auto* p = std::get_if<PleStepAttrs>(&nd.attrs)) {
            const int64_t hh = (int64_t)p->hidden * p->hc;
            ok = p->hidden > 0 && p->hc > 0 && p->kw > 1 && p->hist_len >= 1 &&
                 nd.inputs.size() >= 2 && i0 >= hh &&
                 nd.inputs[0] == nd.outputs[0] &&
                 cap(g, nd.inputs[1]) >=
                     (int64_t)p->n_heads * p->head_dim;
        } else if (auto* p = std::get_if<QsaAttrs>(&nd.attrs)) {
            const int64_t q  = (int64_t)p->NH * 2 * p->HD;
            const int64_t kv = (int64_t)p->NK * p->HD;
            // k_qsa 会读取 in(c, 3)（indexer 输入）并解引用 index_qk_proj，
            // finalize 必须把这些前提全部校验掉，否则 3 输入图会越界访问。
            ok = p->NH > 0 && p->NK > 0 && p->HD > 0 && p->idm > 0 &&
                 p->nih > 0 && p->ratio > 0 && nd.inputs.size() >= 4 &&
                 i0 >= q && cap(g, nd.inputs[1]) >= kv &&
                 cap(g, nd.inputs[2]) >= kv &&
                 p->index_qk_proj != nullptr &&
                 cap(g, nd.inputs[3]) >= p->index_qk_proj->cols &&
                 o0 >= (int64_t)p->NH * p->HD;
        }
        if (!ok)
            return fail(at + ": 形状/attrs 与槽位容量不符 (i0=" +
                        std::to_string(i0) + " o0=" + std::to_string(o0) +
                        " n_in=" + std::to_string(nd.inputs.size()) +
                        " n_out=" + std::to_string(nd.outputs.size()) + ")");
    }
    return true;
}

bool GraphBuilder::check_states() {
    ComputeGraph& g = *graph_;
    std::set<std::pair<int, uint32_t>> seen;
    std::vector<uint32_t> last_id(3, 0);
    std::vector<bool> has_id(3, false);
    for (size_t i = 0; i < g.nodes().size(); ++i) {
        const GraphNode& nd = g.nodes()[i];
        const StateRef& st = nd.state;
        StateKind want = StateKind::None;
        if (nd.op == OpType::AttentionDecode) want = StateKind::KVCache;
        if (nd.op == OpType::QsaAttn)         want = StateKind::KVCache;
        if (nd.op == OpType::DeltaNetStep)    want = StateKind::DeltaState;
        if (nd.op == OpType::PleStep)         want = StateKind::PleState;
        const std::string at = "node " + std::to_string(i) +
                               "(" + op_name(nd.op) + ")";
        if (st.kind != want)
            return fail(at + ": StateRef kind 与 op 不符");
        if (want == StateKind::None) {
            if (st.id != 0 || st.elems != 0)
                return fail(at + ": 无状态算子不得声明 StateRef 内容");
            continue;
        }
        const int k = (int)want;
        if (st.elems <= 0) return fail(at + ": StateRef elems 非法");
        if (st.shared_of >= 0) {
            // 共享状态（YOCO 跨层 KV）：必须指向此前已声明过的同 kind 状态，
            // 既不新增 id 也不参与递增校验。
            if (!seen.count({k, (uint32_t)st.shared_of}))
                return fail(at + ": StateRef shared_of 指向未声明的状态 " +
                            std::to_string(st.shared_of));
            continue;
        }
        if (st.id == (uint32_t)st.shared_of)
            return fail(at + ": StateRef shared_of 自引用");
        if (!seen.insert({k, st.id}).second)
            return fail(at + ": StateRef id 重复 " + std::to_string(st.id));
        if (has_id[k] && st.id <= last_id[k])
            return fail(at + ": StateRef id 未按拓扑序递增");
        last_id[k] = st.id;
        has_id[k]  = true;
    }
    return true;
}

void GraphBuilder::compute_topo() {
    // 节点序列已由 check_structure 证明无前向引用；这里再按「槽位定义→使用」
    // 边做一次 Kahn 拓扑排序，作为可被单独观测的拓扑结果。
    ComputeGraph& g = *graph_;
    const auto& nodes = g.nodes();
    const size_t n = nodes.size();
    std::vector<int> writer((size_t)g.pool().num_slots(), -1);
    std::vector<std::vector<size_t>> succ(n);
    std::vector<size_t> indeg(n, 0);
    for (size_t i = 0; i < n; ++i) {
        for (int s : nodes[i].inputs) {
            const int w = writer[(size_t)s];
            if (w >= 0 && !contains(succ[(size_t)w], i)) {
                succ[(size_t)w].push_back(i);
                ++indeg[i];
            }
        }
        for (int s : nodes[i].outputs) writer[(size_t)s] = (int)i;
    }
    topo_.clear();
    std::vector<size_t> ready;
    for (size_t i = 0; i < n; ++i) if (indeg[i] == 0) ready.push_back(i);
    for (size_t k = 0; k < ready.size(); ++k) {
        const size_t i = ready[k];
        topo_.push_back(i);
        for (size_t j : succ[i])
            if (--indeg[j] == 0) ready.push_back(j);
    }
    if (topo_.size() != n) topo_.clear();   // 有环：交由 finalize 报错
}

void GraphBuilder::compute_liveness() {
    ComputeGraph& g = *graph_;
    const int ns = g.pool().num_slots();
    const auto& nodes = g.nodes();
    slot_map_.assign((size_t)ns, -1);
    std::vector<size_t> first((size_t)ns, 0), last((size_t)ns, 0);
    for (size_t i = 0; i < nodes.size(); ++i) {
        for (int s : nodes[i].inputs)  last[(size_t)s] = i;
        for (int s : nodes[i].outputs) {
            last[(size_t)s] = std::max(last[(size_t)s], i);
            if (slot_map_[(size_t)s] == -1) first[(size_t)s] = i;
        }
    }
    // 外部输入槽的生命周期从 0 开始。
    for (int s : g.external_inputs()) first[(size_t)s] = 0;
    // 按首次定义顺序做区间着色：容量足够且生命周期已结束的物理槽可复用。
    std::vector<size_t> caps;
    std::vector<size_t> free_at;
    std::vector<int> order((size_t)ns);
    for (int s = 0; s < ns; ++s) order[(size_t)s] = s;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return first[(size_t)a] < first[(size_t)b];
    });
    for (int s : order) {
        const size_t need =
            (size_t)std::max<int64_t>(0, g.tensors()[(size_t)s].numel());
        int chosen = -1;
        for (size_t p = 0; p < caps.size(); ++p) {
            if (caps[p] >= need && free_at[p] <= first[(size_t)s]) {
                chosen = (int)p;
                break;
            }
        }
        if (chosen < 0) {
            chosen = (int)caps.size();
            caps.push_back(need);
            free_at.push_back(0);
        }
        slot_map_[(size_t)s] = chosen;
        free_at[(size_t)chosen] = last[(size_t)s] + 1;
    }
    planned_slots_ = (int)caps.size();
}

bool GraphBuilder::finalize(bool reuse_slots) {
    error_.clear();
    topo_.clear();
    slot_map_.clear();
    planned_slots_ = 0;
    if (!check_structure()) return false;
    if (!check_shapes())    return false;
    if (!check_states())    return false;
    compute_topo();
    if (topo_.empty() && !graph_->nodes().empty())
        return fail("图存在环：Kahn 拓扑排序失败");
    // liveness 只服务槽位压缩：不压缩就不计算，避免每次 load 白算一遍
    // 规划（并白分配 6 组 O(槽位) 的中间数组）。
    if (reuse_slots) {
        compute_liveness();
        graph_->apply_slot_map(slot_map_, planned_slots_);
    }
    graph_->mark_finalized();
    return true;
}

} // namespace lhm
