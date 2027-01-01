// duma Metal gemv 非 Metal 平台 stub（编译进无 Metal 后端的构建）。
// Metal 构建下本文件为空实现（metal_gemv.mm 提供真实实现）。
#include "duma/metal_gemv.h"

#ifndef DUMA_HAVE_METAL

namespace duma::metal {

bool gemv_supported() { return false; }

bool register_shared(const void*, size_t) { return false; }

void unregister_shared(const void*) {}

bool gemv_q4k(const uint8_t*, const float*, float*,
              uint32_t, uint32_t) {
    return false;
}

bool gemv_q6k(const uint8_t*, const float*, float*,
              uint32_t, uint32_t) {
    return false;
}

bool gemv2_q4k(const uint8_t*, const uint8_t*, const float*,
               float*, float*, uint32_t, uint32_t) {
    return false;
}

bool gemv_dtype(uint32_t, const uint8_t*, const float*, float*,
                uint32_t, uint32_t) {
    return false;
}

bool gemv2_dtype(uint32_t, const uint8_t*, const uint8_t*, const float*,
                 float*, float*, uint32_t, uint32_t) {
    return false;
}

bool gemm_dtype(uint32_t, const uint8_t*, const float*, float*,
                uint32_t, uint32_t, uint32_t) {
    return false;
}

bool gemv_mt_dtype(uint32_t, const uint8_t*, const float*, float*,
                   uint32_t, uint32_t, uint32_t) {
    return false;
}

bool dyn_conv_fused(const float*, const float*, const float*, float*,
                    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                    uint32_t) {
    return false;
}
bool qk_norm_rope(float*, const float*, const float*, uint32_t, uint32_t,
                  uint32_t, uint32_t, float) {
    return false;
}
bool dflash_bidir_attn(const float*, const float*, const float*,
                       const float*, const float*, float*, uint32_t,
                       uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                       int64_t, int64_t, int64_t, int32_t, float) {
    return false;
}

void flush() {}
void begin_batch() {}
void end_batch() {}

bool rmsnorm(const float*, const float*, float*, uint32_t, uint32_t, float,
             bool) {
    return false;
}
bool residual_add(float*, const float*, uint32_t) { return false; }
bool swiglu(float*, uint32_t) { return false; }
bool swiglu_gu(const float*, const float*, float*, uint32_t) { return false; }
bool scale(float*, uint32_t, float) { return false; }
bool geglu(float*, const float*, const float*, uint32_t, uint32_t) {
    return false;
}
bool axpy_scaled(float*, const float*, uint32_t, float, bool) {
    return false;
}
bool moe_gate_up_geglu_q4k(const uint8_t*, const float*, float*, uint32_t,
                           uint32_t, const uint32_t*, uint32_t) {
    return false;
}
bool moe_down_mix_q4_0(const uint8_t*, const float*, float*, uint32_t,
                       uint32_t, const uint32_t*, const float*, uint32_t) {
    return false;
}
bool moe_router_gate_up_down(const MoeArgs&) { return false; }

bool deltanet_step(const DeltaNetArgs&) { return false; }

bool attention_decode(const AttnArgs&) { return false; }

} // namespace duma::metal

#endif // !DUMA_HAVE_METAL
