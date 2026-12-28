// kernel 执行现场 + load 期冻结的执行计划（L2）。
//
// 图 IR 的 OpType 在这里映射成 L0 注册表用的稳定整数 id；
// Executor 在 load 期把整张图的节点一次性解析成 KernelEntry 数组并冻结，
// 运行期只按节点下标取函数指针，不做 switch、也不在 CUDA capture 内查表。
// 设备指针经 DeviceView 随计划一并冻结；图 IR 不含任何设备指针。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "duma/kernel_table.h"
#include "graph/graph_ir.h"
#include "kernels/kernel_host.h"
#include "kernels/kernel_view.h"

namespace lhm {

// 执行上下文（运行时可变参数）。设备侧视图由 device 执行器填写，
// 不进图 IR，避免 L1 依赖具体后端。
struct ExecContext {
    int token = 0;
    int pos   = 0;
    const float* rope_cos = nullptr;
    const float* rope_sin = nullptr;
    float* k_cache = nullptr;
    float* v_cache = nullptr;
    float* dn_state = nullptr;
    float* dn_conv_hist = nullptr;
    float* logits = nullptr;
    int vocab_size = 0;

    // ---- 设备侧（device 执行器使用；host 执行器忽略）--------------------
    const float* rope_cos_dev = nullptr;
    const float* rope_sin_dev = nullptr;
    const int*   pos_dev      = nullptr;   // 设备端位置（整图录制兼容）
    float*       logits_dev   = nullptr;   // 设备端 logits（回拷前写入）
};

namespace kernels {

inline uint32_t op_id(OpType op) { return static_cast<uint32_t>(op); }

// 传给每个 KernelFn 的现场；device kernel 用 graph/node/ctx/dev。
struct Call {
    ComputeGraph*          graph      = nullptr;
    const GraphNode*       node       = nullptr;
    ExecContext*           ctx        = nullptr;
    const Host*            host       = nullptr;
    const DeviceView*      dev        = nullptr;  // 计划期冻结的设备指针视图
    bool*                  dev_failed = nullptr;
    int                    max_ctx    = 0;
    duma::BackendKind      backend    = duma::BackendKind::Cpu;
};

// Extension 的通用 trampoline：KernelTable 只为 Extension 注册这一份，
// 具体算子的 host/device 执行函数由 L3 的 ExtensionOp 描述符提供。
inline bool ext_dispatch(void* v) {
    const Call& c = *static_cast<const Call*>(v);
    const auto& ep = std::get<ExtensionAttrs>(c.node->attrs);
    if (!ep.op) return false;
    if (c.backend == duma::BackendKind::Cuda)
        return ep.op->device_kernel ? ep.op->device_kernel(v) : false;
    return ep.op->kernel ? ep.op->kernel(v) : false;
}

class Plan {
public:
    // 幂等：同一张图 + 同一后端 + 同一视图 + 结构版本/节点数不变时
    // 直接复用冻结结果。只用节点数做键会把"换算子但节点数不变"（图
    // 重写、融合开关切换）误判成幂等，沿用旧 KernelEntry 静默跑错内核；
    // 结构版本号由 ComputeGraph 在 add_node/alloc/clear/重排时自增。
    bool build(const ComputeGraph& graph, duma::BackendKind bk,
               const std::vector<DeviceView>* views = nullptr) {
        const auto& nodes = graph.nodes();
        if (built_ && graph_ == &graph && bk_ == bk && views_ == views &&
            ver_ == graph.version() && entries_.size() == nodes.size())
            return true;
        entries_.clear();
        entries_.reserve(nodes.size());
        const duma::KernelTable& t = duma::KernelTable::instance();
        for (const auto& n : nodes) {
            const duma::KernelEntry* e = t.get(op_id(n.op), bk);
            if (!e) {                 // 缺 kernel：load 期显式失败，不静默兜底
                entries_.clear();
                built_ = false;
                return false;
            }
            entries_.push_back(e);
        }
        graph_ = &graph;
        bk_    = bk;
        views_ = views;
        ver_   = graph.version();
        built_ = true;
        return true;
    }

    bool ready() const { return built_; }
    size_t size() const { return entries_.size(); }
    const duma::KernelEntry& at(size_t i) const { return *entries_[i]; }
    // 计划期冻结的 TensorView；无设备视图时返回 nullptr（host 执行器）。
    const DeviceView* view(size_t i) const {
        return views_ && i < views_->size() ? &(*views_)[i] : nullptr;
    }

private:
    std::vector<const duma::KernelEntry*> entries_;
    uint64_t                             ver_   = 0;   // 冻结时的结构版本
    const ComputeGraph*                  graph_ = nullptr;
    const std::vector<DeviceView>*       views_ = nullptr;
    duma::BackendKind                    bk_    = duma::BackendKind::Cpu;
    bool                                 built_ = false;
};

} // namespace kernels
} // namespace lhm
