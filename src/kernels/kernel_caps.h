// 模型层访问后端能力的只读/受控入口。
//
// 唯一状态源是 duma::KernelTable：init 期 probe 一次，load_weights 期
// register_weights 一次，之后模型/执行器只查询 Capability，不再持有开关。
#pragma once

#include <cstddef>
#include <cstdint>

#include "duma/kernel_table.h"

namespace lhm {
namespace kernels {

inline duma::BackendKind probe(const char* backend_name) {
    return duma::KernelTable::instance().probe(backend_name);
}
inline duma::BackendKind selected() {
    return duma::KernelTable::instance().selected();
}
inline const duma::BackendCapability& cap(duma::BackendKind bk) {
    return duma::KernelTable::instance().backend_cap(bk);
}
// 该后端的 gemv 路径是否可用（不区分 dtype 时传 dtype=32 跳过 dtype 掩码）。
inline bool gemv_active(duma::BackendKind bk, uint32_t dtype = 32) {
    return duma::KernelTable::instance().gemv_available(bk, dtype);
}
inline bool register_weights(const void* base, uint64_t bytes) {
    return duma::KernelTable::instance().register_weights(base, (size_t)bytes);
}

} // namespace kernels
} // namespace lhm
