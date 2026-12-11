// common/f16.h — f32 <-> f16 跨平台半精度转换（共用代码，仅头文件）。
//
// 约定：一律使用编译器原生半精度转换（IEEE round-to-nearest-even），
// 禁止手写位运算版（历史上"紧凑版"曾错误处理指数位）。
// ARM 用 __fp16；x86-64 / 其他平台用 C23 _Float16（GCC>=12 / Clang>=15 /
// MSVC 19.30+ 均支持）。
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__arm__) || defined(__aarch64__)
using lhm_f16_native = __fp16;
#else
using lhm_f16_native = _Float16;
#endif

namespace lhm {

// f32 -> f16 位模式（IEEE round-to-nearest-even）。
inline uint16_t f32_to_f16_bits(float v) {
    const lhm_f16_native h = (lhm_f16_native)v;
    uint16_t out;
    std::memcpy(&out, &h, 2);
    return out;
}

// f16 位模式 -> f32。
inline float f16_bits_to_f32(uint16_t h) {
    lhm_f16_native x;
    std::memcpy(&x, &h, 2);
    return (float)x;
}

} // namespace lhm
