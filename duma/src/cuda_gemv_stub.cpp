// duma CUDA gemv 非 CUDA 平台 stub（编译进无 CUDA 后端的构建）。
// CUDA 构建下本文件为空实现（cuda/cuda_gemv.cu 提供真实实现）。
#include "duma/cuda_gemv.h"

#ifndef DUMA_HAVE_CUDA

namespace duma::cuda {

bool gemv_supported() { return false; }

bool dtype_ok(uint32_t) { return false; }

void set_vram_reserve(size_t) {}

bool register_weights(const void*, size_t) { return false; }

void unregister_weights(const void*) {}

bool gemv(uint32_t, const uint8_t*, const float*, float*,
          uint32_t, uint32_t) {
    return false;
}

bool gemv2(uint32_t, const uint8_t*, const uint8_t*, const float*,
           float*, float*, uint32_t, uint32_t) {
    return false;
}

bool gemm(uint32_t, const uint8_t*, const float*, int, float*,
          uint32_t, uint32_t) {
    return false;
}

// ---- 设备端 API / attention / Graph stub ---------------------------------
// 非 CUDA 构建下模型层的全 GPU forward 代码路径仍需可链接：
// 全部返回失败（false / nullptr），模型层据此回退 CPU 路径。
bool gemv_dev(uint32_t, const uint8_t*, const float*, float*, uint32_t,
              uint32_t) {
    return false;
}

bool gemv2_dev(uint32_t, const uint8_t*, const uint8_t*, const float*,
               float*, float*, uint32_t, uint32_t) {
    return false;
}

bool alloc_dev(size_t, void**) { return false; }

void free_dev(void*) {}

bool h2d(void*, const void*, size_t) { return false; }

bool d2h(void*, const void*, size_t) { return false; }

bool attention_decode(const AttnArgs&) { return false; }

bool attention_prepare(int) { return false; }

void rmsnorm_dev(const float*, const float*, float*, int, float) {}

void rmsnorm_plain_dev(const float*, const float*, float*, int, float) {}

void scale_dev(float*, int, float) {}

void geglu_dev(const float*, const float*, float*, int, int64_t) {}

void softcap_dev(float*, int, float) {}

bool ple_prepare_dev(uint32_t, const uint8_t*, const float*, const float*,
                     float*, const float*, int, int, int, float, float,
                     float) {
    return false;
}

void swiglu_dev(const float*, const float*, float*, int) {}

void residual_add_dev(float*, const float*, int) {}

void deltanet_step_dev(const DeltaNetArgs&) {}

void* stream() { return nullptr; }

bool graph_begin_capture() { return false; }

void* graph_end_capture() { return nullptr; }

void graph_launch(void*) {}

void graph_destroy(void*) {}

} // namespace duma::cuda

#endif // !DUMA_HAVE_CUDA
