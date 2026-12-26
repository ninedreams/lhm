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
// 该后端的「设备驻留 + 整图 capture」路径是否就绪：只有两者都为真才允许
// 走 L2 设备执行器（权重/状态在显存、支持录制回放）。
// 注意与 gemv_active 的区别：gemv 可用 ≠ 能跑整图（metal 就是这种情形）。
inline bool device_graph_active(duma::BackendKind bk) {
    const duma::BackendCapability& c =
        duma::KernelTable::instance().backend_cap(bk);
    return c.available && c.weights_ready && c.device_resident &&
           c.graph_capture;
}
// 该后端是否要求设备驻留执行（权重/状态在显存）。模型层用它在 init 期
// 判定「本架构只有 host 内核，无法在该后端执行」并显式失败。
inline bool device_resident(duma::BackendKind bk) {
    return duma::KernelTable::instance().backend_cap(bk).device_resident;
}
inline bool register_weights(const void* base, uint64_t bytes) {
    return duma::KernelTable::instance().register_weights(base, (size_t)bytes);
}
inline void unregister_weights(const void* base) {
    duma::KernelTable::instance().unregister_weights(base);
}

} // namespace kernels
} // namespace lhm
