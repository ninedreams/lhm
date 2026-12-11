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

} // namespace duma::metal

#endif // !DUMA_HAVE_METAL
