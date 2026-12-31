#include "kernels/graph_exec.h"

#include "common/log.h"
#include "duma/metal_gemv.h"

namespace lhm {
namespace kernels {

namespace {
// Metal 后端下可延后提交（批处理）的算子：这些算子走同队列 GPU 内核或
// 权重投影，连续执行时累积进同一 command buffer，遇到纯 CPU 算子前
// flush。LMHead 内部自己 flush。轻量逐元素算子（RMSNorm/ResidualAdd/
// SwiGLU/Scale/GeGLU）若设备路径失败回退 CPU，会在其 CPU 分支内先 flush。
inline bool metal_deferred_op(duma::BackendKind k, const GraphNode& node) {
    if (k != duma::BackendKind::Metal) return false;
    switch (node.op) {
        case OpType::Gemv:
        case OpType::Gemv2:
        case OpType::Gemm:
        case OpType::LMHead:
        case OpType::RMSNorm:
        case OpType::ResidualAdd:
        case OpType::SwiGLU:
        case OpType::Scale:
        case OpType::GeGLU:
        case OpType::DeltaNetStep:
        case OpType::AttentionDecode:
            return true;
        case OpType::Extension: {
            // 扩展算子由描述符声明是否只编码进当前批处理；CPU 回退分支
            // 须自行 flush 后才能读 GPU 输出。
            const auto* ea = std::get_if<ExtensionAttrs>(&node.attrs);
            return ea && ea->op && ea->op->metal_batchable;
        }
        default:
            return false;
    }
}
} // namespace

bool HostGraphExecutor::freeze_plan(ComputeGraph& graph,
                                    const std::vector<DeviceView>* views) {
    if (!plan_.build(graph, kind_, views)) {
        LHM_ERROR("compute_graph(host): kernel 计划生成失败 backend={}",
                  (int)kind_);
        return false;
    }
    return true;
}

void HostGraphExecutor::execute_node(ComputeGraph& graph,
                                     const GraphNode& node,
                                     ExecContext& ctx) {
    if (!plan_.ready()) return;
    const size_t idx = (size_t)(&node - graph.nodes().data());
    duma::metal::begin_batch();
    if (idx < plan_.size()) dispatch(graph, node, ctx, idx);
    duma::metal::end_batch();   // 提交并等待挂起 GPU 工作
}

void HostGraphExecutor::execute_all(ComputeGraph& graph, ExecContext& ctx) {
    if (!plan_.ready()) return;
    const auto& nodes = graph.nodes();
    // 整图期间开启 Metal 批处理：连续 Gemv/Gemv2 合并为一次提交。
    duma::metal::begin_batch();
    for (size_t i = 0; i < nodes.size(); ++i) dispatch(graph, nodes[i], ctx, i);
    duma::metal::end_batch();   // 图尾：提交剩余挂起 GPU 工作
}

void HostGraphExecutor::dispatch(ComputeGraph& graph, const GraphNode& node,
                                 ExecContext& ctx, size_t idx) {
    // DEBUG: 逐节点对比（仅 pos<2 时启用；pos<0 表示 capture 试运行）
    const bool dbg = (ctx.pos >= 0 && ctx.pos < 2);
    if (dbg) {
        LHM_DEBUG("DBG cpu node[{:3d}] {} pos={}", dbg_idx_, op_name(node.op),
                  ctx.pos);
        ++dbg_idx_;
    }
    // 非延后算子（CPU 或 CUDA 路径）：执行前先 flush 挂起的 Metal 批处理，
    // 保证其 CPU 读到的输入已被 GPU 写好。
    if (!metal_deferred_op(kind_, node)) duma::metal::flush();
    Call call;
    call.graph      = &graph;
    call.node       = &node;
    call.ctx        = &ctx;
    call.host       = &host_;
    call.dev_failed = failed_;
    call.max_ctx    = max_ctx_;
    call.backend    = kind_;
    call.dev        = plan_.view(idx);
    if (!plan_.at(idx).fn(&call) && failed_) *failed_ = true;
}

} // namespace kernels
} // namespace lhm