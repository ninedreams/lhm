// L2 提供给 L3 fused 扩展算子的后端能力入口（接口里不出现任何后端符号）。
//
// 模型层（src/models/**）不再 include duma/cuda_* / duma/metal_*：需要设备
// 加速的 fused 算子只在这里声明所需能力，具体后端实现留在 L2（本文件的
// .cpp 与 kernels_host.cpp）。ci/check_layers.py 的 model_no_backend_include
// 规则据此对模型层保持 0 命中。
#pragma once

#include <cstdint>

#include "kernels/kernel_call.h"

namespace lhm {
namespace ops {
struct MoeParams;   // L3 ops 参数（此处只需引用，定义在 models/ops/ops.h）
}  // namespace ops

namespace kernels {

// (backend, dtype) 的权重投影是否真的会用 GPU 算；不满足时按组合提示一次
// 「回退 CPU 参考路径」的告警（热路径只多一次 relaxed atomic 读）。
void note_backend_dtype(duma::BackendKind bk, uint32_t dtype);

// 权重投影的后端路由：Capability 是唯一判据。命中设备 kernel 时异步提交
// （CPU 读结果前由调用方 flush），否则同步落回 CPU 参考路径。
bool gemv_dispatch(const Call& c, const WeightRef& w, const float* x, float* y);

// Gemma4 PLE 预计算的设备实现（CUDA）。返回 false = 后端不可用或该构建未
// 包含实现，调用方应显式失败，不静默回落（试运行/录制语义要求显式）。
bool ple_prepare_device(uint32_t dtype, const void* proj_w, const void* x_dev,
                        const void* pe_dev, void* u_dev,
                        const float* norm_w_dev, int hidden, int ple_dim,
                        int n_layers, float eps, float pe_scale,
                        float inv_sqrt_h);

// 为 L3 MoE 参数注入后端加速钩子：Metal 注入 act / axpy / expert / full
// 四个融合回调；其它后端保持 CPU 参考路径（纯 no-op）。
void bind_moe_accel(duma::BackendKind bk, ops::MoeParams& mp);

}  // namespace kernels
}  // namespace lhm
