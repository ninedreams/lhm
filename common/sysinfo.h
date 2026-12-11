// 系统信息（仅头文件）：物理内存查询，供引擎加载前内存预算检查用。
//
// macOS: sysctl hw.memsize；Linux: sysconf(_SC_PHYS_PAGES)。
// 返回 0 表示查询失败（调用方按检查失败处理）。
#pragma once

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#else
#include <unistd.h>
#endif

#include <cstdint>

namespace lhm {
namespace sysinfo {

// 机器总物理内存（字节）
inline int64_t total_physical_memory() {
#if defined(__APPLE__)
    int64_t mem = 0;
    size_t len  = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) != 0) return 0;
    return mem;
#else
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long ps    = sysconf(_SC_PAGESIZE);
    if (pages <= 0 || ps <= 0) return 0;
    return (int64_t)pages * ps;
#endif
}

} // namespace sysinfo
} // namespace lhm
