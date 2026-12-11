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
             "# lhm graph dump v1\nnodes=%d slots=%d elems=%zu bytes=%zu\n",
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
                 "|nk=%d|nv=%d|dk=%d|dv=%d|kw=%d|dn=%d|devmask=%x\n",
                 i, op_name(nd.op), join(nd.inputs).c_str(),
                 join(nd.outputs).c_str(), f.w.c_str(), f.w2.c_str(),
                 f.n, f.rows, f.cols, (double)f.eps, (double)f.scale,
                 f.NH, f.NK, f.HD, f.half, f.fa, f.nk, f.nv, f.dk, f.dv,
                 f.kw, f.dn, dev_mask(i));
        s += line;
    }
    return s;
}

// ---------------------------------------------------------------------------
// GraphBuilder
// ---------------------------------------------------------------------------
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
            if (nd.op != OpType::ResidualAdd && nd.op != OpType::SwiGLU)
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
            ok = p->weight != nullptr && p->weight->rows == (int64_t)p->rows &&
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
            const int64_t q = (int64_t)p->NH * 2 * p->HD;
            const int64_t kv = (int64_t)p->NK * p->HD;
            ok = p->NH > 0 && p->NK > 0 && p->HD > 0 && nd.inputs.size() >= 3 &&
                 i0 >= q && cap(g, nd.inputs[1]) >= kv &&
                 cap(g, nd.inputs[2]) >= kv && o0 >= (int64_t)p->NH * p->HD;
        } else if (auto* p = std::get_if<DeltaAttrs>(&nd.attrs)) {
            const int64_t c = 2 * (int64_t)p->nk * p->dk +
                              (int64_t)p->nv * p->dv;
            const int64_t z = (int64_t)p->nv * p->dv;
            ok = p->nk > 0 && p->nv > 0 && p->dk > 0 && p->dv > 0 &&
                 nd.inputs.size() >= 4 && i0 >= c &&
                 cap(g, nd.inputs[1]) >= z &&
                 cap(g, nd.inputs[2]) >= p->nv &&
                 cap(g, nd.inputs[3]) >= p->nv && o0 >= z;
        }
        if (!ok) return fail(at + ": 形状/attrs 与槽位容量不符");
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
        if (nd.op == OpType::DeltaNetStep)    want = StateKind::DeltaState;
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
    compute_liveness();
    if (reuse_slots) graph_->apply_slot_map(slot_map_, planned_slots_);
    graph_->mark_finalized();
    return true;
}

} // namespace lhm
