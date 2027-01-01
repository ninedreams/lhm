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

// 非图路径（投机 drafter / 视觉塔）的裸投影路由：只用到 Call.backend/host，
// 其余字段可缺省。x/y/w 须位于已注册共享内存（FBuf / 权重 mmap），否则
// 设备内核失败并落回 host CPU。非 batch 模式下设备路径同步完成，CPU 可
// 立即读回结果。
bool gemv_route(const Call& c, const WeightRef& w, const float* x, float* y);
bool gemv2_route(const Call& c, const WeightRef& w1, const WeightRef& w2,
                 const float* x, float* y1, float* y2);
// 批量投影 Y[n, rows] = X[n, cols] @ W^T。fast=true 允许设备端数值近似的
// half-MMA 批量内核；CPU 回退始终走精确 host_gemm。注意需要精确 top-1 的
// 场景（如投机草稿 logits 与 verify 对齐）必须用 gemv_route 逐行 fp32 累加，
// 近似批量内核会改变 argmax。
bool gemm_route(const Call& c, const WeightRef& w, const float* X, int n,
                float* Y, bool fast);

// 设备批处理作用域：一段内的多次投影编码进同一 command buffer，末尾一次
// commit+wait。仅用于"段内连续投影、末尾才由 CPU 读回"的场景（段中不得有
// CPU 读取投影输出，否则会读到未就绪数据）。begin/end 成对，非设备 no-op。
void begin_projection_batch();
void end_projection_batch();

// 设备端拷贝 dst = src（Metal 并入当前批处理；其他后端 flush 后 memcpy）。
void copy_route(const Call& c, float* dst, const float* src, uint32_t n);

// 投机 drafter 块前向的设备批处理与轻量算子（仅 Metal 实现；非 Metal 或
// 指针/形状不满足时返回 false，调用方回退 CPU 路径，不静默读脏数据）。
// begin/end 包裹全部 drafter_* 与 gemm(..., fast=true) 调用，结束时一次提交。
void drafter_begin_batch(duma::BackendKind bk);
void drafter_end_batch(duma::BackendKind bk);
bool drafter_rmsnorm(duma::BackendKind bk, const float* x, const float* w,
                     float* y, uint32_t rows, uint32_t cols, float eps,
                     bool plus_one);
bool drafter_residual_add(duma::BackendKind bk, float* dst, const float* src,
                          uint32_t n);
bool drafter_swiglu_gu(duma::BackendKind bk, const float* gate,
                       const float* up, float* out, uint32_t n);
bool drafter_dyn_conv(duma::BackendKind bk, const float* x, const float* dyn,
                      const float* base, float* out, uint32_t n, uint32_t H,
                      uint32_t K, uint32_t groups, uint32_t G,
                      uint32_t dyn_stride);
bool drafter_qk_norm_rope(duma::BackendKind bk, float* x, const float* w,
                          const float* rope, uint32_t n, uint32_t nheads,
                          uint32_t row_stride, uint32_t HD, float eps);
bool drafter_bidir_attn(duma::BackendKind bk, const float* q, const float* kb,
                        const float* vb, const float* kc, const float* vc,
                        float* out, uint32_t n, uint32_t NH, uint32_t NK,
                        uint32_t HD, uint32_t CAP, uint32_t KVD,
                        int64_t ctx_base, int64_t hi_ctx, int64_t pos0,
                        int32_t WIN, float scale);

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
