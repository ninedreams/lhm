// L0 能力位 / L2 执行器契约测试。
//
// 覆盖本次「能力位语义」修复的三条不变量：
//   1. KernelCapability 默认 fail-closed（漏声明 snapshot_safe 即不支持
//      投机，而不是默认支持）——因此 KernelTable 里每一格都要显式声明；
//   2. BackendCapability 的 device_resident / graph_capture 描述的是
//      「路径形态」，与设备是否在位无关，且只有二者同时就绪才允许设备
//      执行器（gemv 可用 ≠ 能跑整图，Metal 就是反例）；
//   3. 设备执行器在能力位不足时拒绝冻结计划（构建期显式失败，不静默）。
#include <gtest/gtest.h>

#include <vector>

#include "duma/kernel_table.h"
#include "duma/state_manager.h"
#include "graph/graph_ir.h"
#include "kernels/graph_exec_cuda.h"
#include "kernels/kernel_caps.h"

using namespace lhm;

namespace {

const char* kNames[] = {"Cpu", "Metal", "Cuda"};

} // namespace

// 默认值必须 fail-closed：新 kernel 不显式声明就不能参与投机解码。
TEST(BackendCaps, KernelCapabilityDefaultsFailClosed) {
    const duma::KernelCapability c{};
    EXPECT_FALSE(c.snapshot_safe);
}

// 反向门禁：KernelTable 里每一个已注册的 (op, backend) 都必须显式声明
// snapshot_safe，否则该算子上的投机解码会被静默关闭（行为回退却无告警）。
TEST(BackendCaps, EveryRegisteredKernelDeclaresSnapshotSafe) {
    const duma::KernelTable& t = duma::KernelTable::instance();
    int host_cells = 0;
    for (uint8_t op = 0; op < kOpTypeCount; ++op) {
        for (duma::BackendKind bk : {duma::BackendKind::Cpu,
                                     duma::BackendKind::Metal}) {
            const duma::KernelEntry* e = t.get(op, bk);
            ASSERT_NE(e, nullptr) << "op " << (int)op << " (" << op_name((OpType)op)
                                  << ") 在 " << kNames[(int)bk] << " 上缺 kernel";
            EXPECT_TRUE(e->cap.snapshot_safe)
                << "op " << op_name((OpType)op) << " @ " << kNames[(int)bk]
                << " 未声明 snapshot_safe";
            ++host_cells;
        }
        // CUDA 只覆盖部分算子（未下沉的走 host 分派），注册了就要声明。
        if (const duma::KernelEntry* ce = t.get(op, duma::BackendKind::Cuda))
            EXPECT_TRUE(ce->cap.snapshot_safe)
                << "op " << op_name((OpType)op) << " @ Cuda 未声明 snapshot_safe";
    }
    EXPECT_EQ(host_cells, 2 * (int)kOpTypeCount);   // 17 ops × {Cpu, Metal}
}

// 路径形态位：与设备是否在位无关；可用性单独由 available 表达。
TEST(BackendCaps, PathShapeBitsAreBackendProperties) {
    kernels::probe("cpu");
    EXPECT_FALSE(kernels::cap(duma::BackendKind::Cpu).device_resident);
    EXPECT_FALSE(kernels::cap(duma::BackendKind::Cpu).graph_capture);
    EXPECT_FALSE(kernels::device_graph_active(duma::BackendKind::Cpu));

    kernels::probe("cuda");
    const auto& cuda = kernels::cap(duma::BackendKind::Cuda);
    EXPECT_TRUE(cuda.device_resident) << "CUDA 路径权重/状态驻显存";
    EXPECT_TRUE(cuda.graph_capture) << "CUDA 路径支持整图录制";
    // 本机无 CUDA 时 available=false → 设备执行器路径必须为假，
    // 但路径形态位本身不受影响（上面两条断言仍然成立）。
    if (!cuda.available) {
        EXPECT_FALSE(kernels::device_graph_active(duma::BackendKind::Cuda));
        EXPECT_FALSE(cuda.weights_ready);
    }

    kernels::probe("cpu");   // 复位全局选中后端，避免影响后续用例
    EXPECT_FALSE(kernels::device_resident(kernels::selected()));
}

// 设备执行器契约：能力位不足时 freeze_plan 必须失败（不能半途算错）。
TEST(BackendCaps, DeviceExecutorRejectsInactivePath) {
    kernels::probe("cpu");
    duma::StateManager st;   // 无 CUDA 构建下 init 必然失败 → ready()=false
    kernels::DeviceGraphExecutor ex(st, nullptr, nullptr, -1, -1, 8, 8);
    ComputeGraph g;
    EXPECT_FALSE(ex.freeze_plan(g));   // 路径未就绪，显式拒绝
    EXPECT_FALSE(ex.plan_ready());
}