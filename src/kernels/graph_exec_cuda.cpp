#include "kernels/graph_exec_cuda.h"

#include <cstddef>

#include "common/log.h"
#include "kernels/kernel_caps.h"

namespace lhm {
namespace kernels {

bool DeviceGraphExecutor::freeze_plan(ComputeGraph& graph) {
    // 契约检查：设备执行器只允许在后端能力位 device_resident &&
    // graph_capture 都就绪时使用。gemv 可用 ≠ 能跑整图（Metal 只有
    // gemv 与统一内存，没有 capture），误装在这里会静默算错/半途失败，
    // 因此加载期直接拒。
    if (!device_graph_active(duma::BackendKind::Cuda)) {
        LHM_ERROR("compute_graph(cuda): 后端能力位不足"
                  "（需要 device_resident && graph_capture），拒绝设备执行器");
        return false;
    }
    const bool fresh = !plan_.ready();
    if (!plan_.build(graph, duma::BackendKind::Cuda, views_)) {
        LHM_ERROR("compute_graph(cuda): kernel 计划生成失败");
        return false;
    }
    if (fresh)
        LHM_INFO("compute_graph(cuda): kernel plan frozen ({} nodes)",
                 plan_.size());
    return true;
}

void DeviceGraphExecutor::execute_node(ComputeGraph& graph,
                                      const GraphNode& node,
                                      ExecContext& ctx) {
    if (!plan_.ready()) return;
    const size_t idx = (size_t)(&node - graph.nodes().data());
    if (idx < plan_.size()) dispatch(graph, node, ctx, idx);
}

void DeviceGraphExecutor::execute_all(ComputeGraph& graph, ExecContext& ctx) {
    if (!plan_.ready()) return;
    const auto& nodes = graph.nodes();
    for (size_t i = 0; i < nodes.size(); ++i) dispatch(graph, nodes[i], ctx, i);
}

// 输入准备：embedding（host 槽位已由调用方填好）→ 设备槽位。
// rope/pos 的 H2D 由调用方每 token 经 StateManager::begin_step 完成，
// 不在图内、也不参与录制——kernel 只持有固定设备指针。
bool DeviceGraphExecutor::prepare(ComputeGraph& graph, ExecContext& ctx) {
    duma::MemoryPlane& pool = graph.pool();
    const size_t bytes = pool.size(x_slot_) * sizeof(float);
    if (!state_.upload(pool.ptr_dev(x_slot_), pool.ptr(x_slot_), bytes))
        return false;
    // 可选第二外部输入槽（Gemma4 PLE embedding 行）
    if (pe_slot_ >= 0) {
        const size_t pbytes = pool.size(pe_slot_) * sizeof(float);
        if (!state_.upload(pool.ptr_dev(pe_slot_), pool.ptr(pe_slot_), pbytes))
            return false;
    }
    ctx.logits_dev = pool.ptr_dev(logits_slot_);
    return true;
}

// 输出回拷：设备 logits → 调用方缓冲
bool DeviceGraphExecutor::finish(ExecContext& ctx) {
    // 无回拷目标（如 body 图的前缀 token）时视为成功。
    if (!ctx.logits || !ctx.logits_dev || ctx.vocab_size <= 0) return true;
    return state_.download(ctx.logits, ctx.logits_dev,
                           (size_t)ctx.vocab_size * sizeof(float));
}

// 录制整图：kernel 参数全部固定（权重/状态/槽位设备指针 + pos_dev）。
//
// capture 会真实执行一次 kernel（含 KV/递推状态更新），因此必须在状态
// 全零的加载期录制，录完由调用方清零持久状态、丢弃试运行副作用——否则
// 第一个 token 的状态会被更新两次。试运行输入也必须确定：先清零主机
// 输入槽并 H2D，再上传零 rope 表与 pos=0，避免未初始化内容（可能是 NaN）
// 让录制不可复现。
bool DeviceGraphExecutor::capture(ComputeGraph& graph) {
    if (state_.recorded()) return true;
    if (!freeze_plan(graph)) return false;
    if (!state_.rope_cos() || !state_.rope_sin() || !state_.position())
        return false;
    duma::MemoryPlane& pool = graph.pool();
    if (pe_slot_ >= 0) {
        if (!state_.prepare_trial(pool.ptr(x_slot_), pool.ptr_dev(x_slot_),
                                  pool.size(x_slot_), pool.ptr(pe_slot_),
                                  pool.ptr_dev(pe_slot_), pool.size(pe_slot_)))
            return false;
    } else if (!state_.prepare_trial(pool.ptr(x_slot_), pool.ptr_dev(x_slot_),
                                     pool.size(x_slot_))) {
        return false;
    }
    if (failed_) *failed_ = false;   // 试运行失败不得污染第一个真实 token
    if (!state_.begin_capture()) return false;
    ExecContext ctx;
    ctx.pos          = -1;   // 试运行：跳过逐节点 DBG 日志
    ctx.rope_cos_dev = state_.rope_cos();
    ctx.rope_sin_dev = state_.rope_sin();
    ctx.pos_dev      = state_.position();
    ctx.logits_dev   = pool.ptr_dev(logits_slot_);
    ctx.vocab_size   = vocab_size_;
    execute_all(graph, ctx);
    const bool recorded = state_.end_capture() != nullptr;
    if (failed_) *failed_ = false;
    if (!recorded)
        LHM_ERROR("cuda graph capture 失败，decode 走逐节点设备执行");
    return recorded;
}

void DeviceGraphExecutor::launch(ComputeGraph& graph) {
    (void)graph;
    state_.launch();
}

void DeviceGraphExecutor::dispatch(ComputeGraph& graph, const GraphNode& node,
                                   ExecContext& ctx, size_t idx) {
    const bool dbg = (ctx.pos >= 0 && ctx.pos < 2);
    if (dbg) {
        LHM_DEBUG("DBG dev node[{:3d}] {} pos={}", dbg_idx_, op_name(node.op),
                  ctx.pos);
        ++dbg_idx_;
    }
    Call call;
    call.graph      = &graph;
    call.node       = &node;
    call.ctx        = &ctx;
    call.dev_failed = failed_;
    call.max_ctx    = max_ctx_;
    call.backend    = duma::BackendKind::Cuda;
    call.dev        = plan_.view(idx);
    // kernel 失败置显式标记，由调用方终止本次 forward；不静默回退 CPU。
    if (!plan_.at(idx).fn(&call) && failed_) {
        LHM_ERROR("compute_graph(cuda): node[{}] {} kernel 执行失败", idx,
                  op_name(node.op));
        *failed_ = true;
    }
}

} // namespace kernels
} // namespace lhm