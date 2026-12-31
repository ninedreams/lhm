// L1 → L0 的可选 lowering（两级词汇表）。
//
// OpType 是图节点 IR 粒度（模型级 fused 算子，保证 CUDA 整图录制与 Metal
// 融合 gemv 不被拆碎）；duma::OpCode 是 L0 kernel 粒度。lower() 给出每个
// 图节点在 L0 词汇表上的**粗粒度分解**，供新后端/能力推导使用：
//   - CPU / Metal 继续走注册式 fused kernel（kernels::Plan），不走 lowering；
//   - 新后端可据此把图节点展开为 L0 OpCode 序列再逐条派发；
//   - GraphBuilder::finalize() 用它校验「图词汇表都有 L0 投影」，因此
//     lowering 不是死代码，也不影响生产执行路径。
//
// 依赖方向：L1 只向下 include duma/ops.h（OpCode），不接触任何设备 API。
#pragma once

#include <vector>

#include "duma/ops.h"
#include "graph/graph_ir.h"

namespace lhm {

// 返回空向量表示未知 op（finalize 会把它当结构错误）。
std::vector<duma::OpCode> lower(OpType op);
// 融合节点：L0 上需要多个 OpCode 才能表达（Attention/DeltaNet/Gemv2/SwiGLU）。
bool fused_node(OpType op);

} // namespace lhm
