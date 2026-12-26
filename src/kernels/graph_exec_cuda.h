// L2 设备图执行器（CUDA）：读写 MemoryPlane 的设备镜像槽位。
//
// 与 HostGraphExecutor 同构（load 期冻结 kernel 计划 → 运行期按下标调用
// 函数指针），额外实现设备执行器的四个钩子：
//   prepare —— 每 token 输入 H2D（embedding 行 → 设备槽位）
//   finish  —— logits D2H
//   capture —— 整图录制（一次性 launch 替代数百次 kernel launch）
//   launch  —— 执行已录制整图
//
// 边界：本类属 L2，模型层（L3）只把 L0 duma::StateManager、load 期冻结的
// 设备视图与失败标记注入进来，不再自己写上传/录制/回拷逻辑；新增模型直接
// 复用本执行器，不需要再复制一份设备执行路径。
#pragma once

#include <vector>

#include "duma/kernel_table.h"
#include "duma/state_manager.h"
#include "graph/graph_ir.h"
#include "kernels/kernel_call.h"

namespace lhm {
namespace kernels {

class DeviceGraphExecutor final : public Executor {
public:
    // state: L0 设备持久状态（KV/递推状态/rope/pos/录制句柄的唯一持有者）
    // views: load 期冻结的设备指针视图（可为空 → 逐节点 kernel 显式失败）
    // failed: kernel 失败标记，由调用方在每次 forward 前清零
    DeviceGraphExecutor(duma::StateManager& state,
                        const std::vector<DeviceView>* views, bool* failed,
                        int x_slot, int logits_slot, int max_ctx,
                        int vocab_size, int pe_slot = -1)
        : state_(state), views_(views), failed_(failed),
          x_slot_(x_slot), logits_slot_(logits_slot),
          max_ctx_(max_ctx), vocab_size_(vocab_size), pe_slot_(pe_slot) {}

    ~DeviceGraphExecutor() override = default;

    // load 期冻结 kernel 计划：capture 内不允许出现任何表查询。
    bool freeze_plan(ComputeGraph& graph);
    bool plan_ready() const { return plan_.ready(); }
    bool recorded() const { return state_.recorded(); }
    const Plan& plan() const { return plan_; }

    bool device_backed() const override { return true; }
    bool supports_graph() const override { return true; }

    void execute_node(ComputeGraph& graph, const GraphNode& node,
                      ExecContext& ctx) override;
    void execute_all(ComputeGraph& graph, ExecContext& ctx) override;

    bool prepare(ComputeGraph& graph, ExecContext& ctx) override;
    bool finish(ExecContext& ctx) override;
    bool capture(ComputeGraph& graph) override;
    void launch(ComputeGraph& graph) override;

private:
    void dispatch(ComputeGraph& graph, const GraphNode& node,
                  ExecContext& ctx, size_t idx);

    duma::StateManager&            state_;
    const std::vector<DeviceView>* views_;
    bool*                          failed_;
    int                            x_slot_;
    int                            logits_slot_;
    int                            max_ctx_;
    int                            vocab_size_;
    int                            pe_slot_;   // 第二外部输入槽（Gemma4 PLE），-1 = 无
    Plan                           plan_;
    int                            dbg_idx_ = 0;
};

} // namespace kernels
} // namespace lhm