// duma examples 共用的小工具：PASS/FAIL 统计、数值比对、张量读回、
// 后端选择。每个示例都可独立编译（include "common.h" 即可）。
#pragma once

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "duma/duma.h"

namespace ex {

inline int& failures() {
    static int f = 0;
    return f;
}

inline void expect(bool cond, const char* what) {
    if (cond) {
        std::printf("  [ok]   %s\n", what);
    } else {
        std::printf("  [FAIL] %s\n", what);
        ++failures();
    }
}

inline bool near(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol;
}

inline bool all_near(const std::vector<float>& a, const std::vector<float>& b,
                     float tol = 1e-4f) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!near(a[i], b[i], tol)) return false;
    return true;
}

inline std::vector<float> to_vec(const duma::Tensor& t) {
    std::vector<float> v((size_t)t.numel());
    for (int64_t i = 0; i < t.numel(); ++i) v[(size_t)i] = t.f32(i);
    return v;
}

// 解析 "--backend <name>" / "-b <name>"：默认有 metal 用 metal，否则 cpu。
inline std::string pick_backend(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--backend" || a == "-b") && i + 1 < argc)
            return argv[i + 1];
    }
    for (const auto& b : duma::available_backends())
        if (b == "metal") return "metal";
    return "cpu";
}

inline void print_backends() {
    std::printf("available backends:");
    for (const auto& b : duma::available_backends())
        std::printf(" %s", b.c_str());
    std::printf("\n");
}

inline int finish(const char* name) {
    if (failures() == 0) {
        std::printf("%s: PASS\n", name);
        return 0;
    }
    std::printf("%s: %d check(s) FAILED\n", name, failures());
    return 1;
}

} // namespace ex
