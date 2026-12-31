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

// ---- 批量 prefill（hybrid 层栈）设备加速中性接口 -------------------------
// 模型层在加载期构造一次描述（权重 / 归一化 / 递推状态指针），由 L2 创建
// 执行上下文并持有设备 scratch；每次调用按组处理 m 个 token。具体的设备
// 内核与命令批处理细节全部封装在 L2 实现内，接口不出现任何后端符号。
struct BatchGemmWeight {
    const void* data = nullptr;
    int64_t     rows = 0;
    int64_t     cols = 0;
    uint32_t    dtype = 0;
};

struct BatchLayerDesc {
    bool            full_attn = false;
    // full-attention 层
    BatchGemmWeight q_proj, k_proj, v_proj, o_proj;
    const float*    q_norm = nullptr;
    const float*    k_norm = nullptr;
    float*          k_cache = nullptr;
    float*          v_cache = nullptr;
    // deltanet 层
    BatchGemmWeight in_qkv, in_z, in_a, in_b, out_proj;
    const float*    conv_w = nullptr;
    const float*    gnorm = nullptr;
    const float*    a_log = nullptr;
    const float*    dt_bias = nullptr;
    float*          dn_state = nullptr;
    float*          dn_conv_hist = nullptr;
    // mlp + 归一化
    BatchGemmWeight gate_proj, up_proj, down_proj;
    const float*    input_ln = nullptr;
    const float*    post_ln = nullptr;
};

struct BatchPrefillDesc {
    int    hidden_size = 0;
    int    intermediate_size = 0;
    int    n_heads = 0;
    int    n_kv_heads = 0;
    int    head_dim = 0;
    int    lin_num_v_heads = 0;
    int    lin_num_k_heads = 0;
    int    lin_key_dim = 0;
    int    lin_value_dim = 0;
    int    lin_conv_kernel = 0;
    double rms_eps = 0.0;
    double rot_factor = 1.0;
    double rope_theta = 10000.0;
    bool   lin_gate_sigmoid = false;
    // 逐层描述（模型层构造并保持生命周期覆盖执行上下文）
    const BatchLayerDesc* layers = nullptr;
    int    n_layers = 0;
    const float* final_norm = nullptr;
};

// 不透明执行上下文（实现留 L2）。
struct BatchPrefillOp;

// 每组 token 上限。
constexpr int kBatchPrefillMaxTokens = 32;

// 创建/销毁：返回 nullptr 表示当前后端不支持或维度/dtype 不满足。
BatchPrefillOp* batch_prefill_create(const BatchPrefillDesc& desc);
void            batch_prefill_destroy(BatchPrefillOp* op);
// 输入缓冲（kBatchPrefillMaxTokens 行 × hidden_size）：调用方写入本组各
// token 的 embedding 行后调用 batch_prefill_run。
float*          batch_prefill_input(BatchPrefillOp* op);
// 运行：处理 m 个 token（组内起始位置 pos），推进 KV cache / deltanet
// 状态，并把每个 token 的 final RMSNorm 行写入输出缓冲。
bool            batch_prefill_run(BatchPrefillOp* op, int m, int pos);
// 输出缓冲（final RMSNorm 行，m × hidden_size）。
const float*    batch_prefill_out(const BatchPrefillOp* op);
// 上下文持有的设备共享 scratch 字节数（运行时内存统计用；空上下文为 0）。
int64_t         batch_prefill_scratch_bytes(const BatchPrefillOp* op);

}  // namespace kernels
}  // namespace lhm
