// L0 TensorView：设备侧指针镜像，在"计划生成期"由执行器绑定。
//
// 原 OpParams::DevParams（35 字段大联合里的设备指针）与
// ExecContext.*_dev 的设备细节从图 IR 中剥离。图 IR 只保留 StateRef
// 声明与一个诊断用 devmask；真正的设备指针由本结构承载，随
// kernels::Plan 在 load 期一并冻结，CUDA capture 内不查表、不重绑。
#pragma once

#include <cstdint>

namespace lhm {
namespace kernels {

struct DeviceView {
    const float* norm_w    = nullptr;
    const float* q_norm_w  = nullptr;
    const float* k_norm_w  = nullptr;
    const float* conv_w    = nullptr;
    const float* a_log     = nullptr;
    const float* dt_bias   = nullptr;
    const float* gnorm     = nullptr;
    float* k_cache         = nullptr;
    float* v_cache         = nullptr;
    float* dn_state        = nullptr;
    float* dn_conv_hist    = nullptr;
    // 节点专属 RoPE 表（Gemma4 full/sliding 双表；nullptr = 用 ExecContext）
    const float* rope_cos  = nullptr;
    const float* rope_sin  = nullptr;
};

// 与原 dump() 的 devmask 位序一致（诊断位，不含地址）。
inline unsigned dev_mask(const DeviceView& v) {
    const void* const p[] = {
        v.norm_w, v.q_norm_w, v.k_norm_w, v.conv_w, v.a_log, v.dt_bias,
        v.gnorm, v.k_cache, v.v_cache, v.dn_state, v.dn_conv_hist,
        v.rope_cos, v.rope_sin,
    };
    unsigned m = 0;
    for (size_t i = 0; i < sizeof(p) / sizeof(p[0]); ++i)
        if (p[i]) m |= (1u << i);
    return m;
}

} // namespace kernels
} // namespace lhm
