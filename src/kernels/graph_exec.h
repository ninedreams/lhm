// 通用 host 图执行器（Cpu / Metal 共用）。
//
// 从 Qwen35 内的私有 GraphExecutor 抽出：执行器只依赖 kernels::Host
// （模型提供的 host 侧能力）+ 冻结的 kernel 计划，与具体模型无关。
// 三个已图化模型（Qwen3.5 / Gemma4 / Qwen4）共用同一份实现，避免每个
// 模型各写一遍 dispatch/日志/失败标记逻辑。
#pragma once

#include <memory>
#include <vector>

#include "duma/kernel_table.h"
#include "graph/graph_ir.h"
#include "kernels/kernel_call.h"

namespace lhm {
namespace kernels {

class HostGraphExecutor final : public Executor {
public:
    HostGraphExecutor(const Host& host, duma::BackendKind kind, int max_ctx,
                      bool* failed)
        : host_(host), kind_(kind), max_ctx_(max_ctx), failed_(failed) {}

    bool plan_ready() const { return plan_.ready(); }

    // load 期冻结：缺 kernel 直接失败，不在 decode 时才报。
    bool freeze_plan(ComputeGraph& graph,
                     const std::vector<DeviceView>* views = nullptr);

    void execute_node(ComputeGraph& graph, const GraphNode& node,
                      ExecContext& ctx) override;
    void execute_all(ComputeGraph& graph, ExecContext& ctx) override;

    const Plan& plan() const { return plan_; }

private:
    void dispatch(ComputeGraph& graph, const GraphNode& node,
                  ExecContext& ctx, size_t idx);

    const Host&        host_;
    duma::BackendKind  kind_;
    int                max_ctx_;
    bool*              failed_;
    Plan               plan_;
    int                dbg_idx_ = 0;
};

} // namespace kernels
} // namespace lhm