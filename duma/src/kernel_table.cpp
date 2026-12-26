#include <cstring>

#include "duma/kernel_table.h"
#include "duma/cuda_gemv.h"
#include "duma/metal_gemv.h"

namespace duma {

KernelTable& KernelTable::instance() {
    // 函数内静态对象：任何 TU 的静态注册器先于 instance() 使用也安全。
    static KernelTable table;
    return table;
}

bool KernelTable::reg(uint32_t op, BackendKind bk, KernelFn fn,
                      KernelCapability cap) {
    if (op >= kMaxOps || !fn || static_cast<size_t>(bk) >= static_cast<size_t>(BackendKind::Count))
        return false;
    KernelEntry& e = entries_[op][static_cast<size_t>(bk)];
    if (e.fn) return false;  // 一个 (op, backend) 只允许一个实现
    e.fn   = fn;
    e.cap  = cap;
    return true;
}

const KernelEntry* KernelTable::get(uint32_t op, BackendKind bk) const {
    if (op >= kMaxOps || static_cast<size_t>(bk) >= static_cast<size_t>(BackendKind::Count))
        return nullptr;
    const KernelEntry& e = entries_[op][static_cast<size_t>(bk)];
    return e.fn ? &e : nullptr;
}

BackendKind KernelTable::probe(const char* backend_name) {
    for (auto& c : caps_) c = BackendCapability{};
    selected_ = BackendKind::Cpu;
    if (backend_name) {
        if (std::strcmp(backend_name, "metal") == 0)
            selected_ = BackendKind::Metal;
        else if (std::strcmp(backend_name, "cuda") == 0)
            selected_ = BackendKind::Cuda;
    }
    BackendCapability& c = caps_[static_cast<size_t>(selected_)];
    switch (selected_) {
        case BackendKind::Metal:
            c.available   = metal::gemv_supported();
            // f16(1) + 全部量化 dtype(8..15: Q8_0/Q4_0/Q2_K..Q8_K)
            c.gemv_dtypes = (1u << 1) | 0xff00u;
            // Apple 统一内存：主机指针即设备指针，无 capture 语义，
            // 由 host 执行器逐节点调度（gemv 内部走 Metal）。
            c.device_resident = false;
            c.graph_capture   = false;
            break;
        case BackendKind::Cuda:
            c.available       = cuda::gemv_supported();
            // 路径形态与设备是否在位无关：CUDA 路径的权重/持久状态都在
            // 显存，且支持整图录制。
            c.device_resident = true;
            c.graph_capture   = true;
            break;
        case BackendKind::Cpu:
        default:
            c.available = true;   // CPU kernel 永远可用
            break;
    }
    // 未注册权重前按「可用」处理：与旧实现一致——gemv 真正失败时
    // 由各 kernel 自行落回 CPU，不在此处静默改变执行路径。
    c.weights_ready = c.available;
    return selected_;
}

const BackendCapability& KernelTable::backend_cap(BackendKind bk) const {
    static const BackendCapability kEmpty{};
    if (static_cast<size_t>(bk) >= static_cast<size_t>(BackendKind::Count))
        return kEmpty;
    return caps_[static_cast<size_t>(bk)];
}

bool KernelTable::gemv_available(BackendKind bk, uint32_t dtype) const {
    const BackendCapability& c = backend_cap(bk);
    if (!c.available || !c.weights_ready) return false;
    if (c.gemv_dtypes && dtype < 32 &&
        !(c.gemv_dtypes & (1u << dtype)))
        return false;
    return true;
}

bool KernelTable::register_weights(const void* base, size_t bytes) {
    if (!base || bytes == 0) return false;
    const size_t i = static_cast<size_t>(selected_);
    BackendCapability& c = caps_[i];
    if (!c.available) return false;
    bool ok = true;
    if (selected_ == BackendKind::Metal)
        ok = metal::register_shared(base, bytes);
    else if (selected_ == BackendKind::Cuda)
        ok = cuda::register_weights(base, bytes);
    if (!ok) {                    // 注册失败：该后端整体回退 CPU
        c.available     = false;
        c.weights_ready = false;
    }
    return ok;
}

void KernelTable::unregister_weights(const void* base) {
    if (!base) return;
    if (selected_ == BackendKind::Metal)
        metal::unregister_shared(base);
    else if (selected_ == BackendKind::Cuda)
        cuda::unregister_weights(base);
}

void KernelTable::set_vram_reserve(size_t bytes) {
    cuda::set_vram_reserve(bytes);
}

} // namespace duma
