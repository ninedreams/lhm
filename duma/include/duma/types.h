// duma - tensor computation backend library
// Basic types: dtype, shape, errors.
#pragma once

#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace duma {

enum class DType : uint32_t {
    F32 = 0,
    F16 = 1,
    I32 = 2,
    I64 = 3,
    U8  = 4,
};

constexpr size_t dtype_size(DType t) {
    switch (t) {
        case DType::F32: return 4;
        case DType::F16: return 2;
        case DType::I32: return 4;
        case DType::I64: return 8;
        case DType::U8:  return 1;
    }
    return 0;
}

constexpr const char* dtype_name(DType t) {
    switch (t) {
        case DType::F32: return "f32";
        case DType::F16: return "f16";
        case DType::I32: return "i32";
        case DType::I64: return "i64";
        case DType::U8:  return "u8";
    }
    return "?";
}

using Shape = std::vector<int64_t>;

inline int64_t num_elements(const Shape& s) {
    int64_t n = 1;
    for (auto d : s) n *= d;
    return n;
}

// Errors -----------------------------------------------------------------

struct Error : std::runtime_error {
    explicit Error(const std::string& msg) : std::runtime_error("duma: " + msg) {}
};

inline void check(bool cond, const std::string& msg) {
    if (!cond) throw Error(msg);
}

} // namespace duma
