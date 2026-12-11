// L0 MemoryPlane：图内中间激活的物理内存规划。
//
// 原 lhm::TensorPool（src/models/compute_graph.h）下沉到 L0。计算图 IR
// 只持有槽位描述（TensorDesc），真正的页对齐分配、Metal 共享内存注册与
// CUDA 设备镜像全部由本类承担，因此 L1 不再出现任何具体设备 API。
//
// 语义约束（不可退化）：
//   - 按 sysconf(_SC_PAGESIZE) 对齐（Apple Silicon 真实页大小 16KB）；
//     用 4096 对齐会让 Metal register_shared 静默失败、gemv 回退 CPU；
//   - 每个槽位单独注册共享内存，clear/reset 时对称注销；
//   - set_device_mirror(true) 必须在 alloc/reset 之前调用，任一槽位设备
//     分配失败即整体关闭镜像，由调用方决定能否走设备执行路径。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace duma {

class MemoryPlane {
public:
    MemoryPlane() = default;
    ~MemoryPlane() { clear(); }
    MemoryPlane(const MemoryPlane&) = delete;
    MemoryPlane& operator=(const MemoryPlane&) = delete;

    // 分配一个 f32 槽位，返回槽位下标。
    int alloc(size_t elems);
    // 按新的 liveness 规划重建槽位（描述符顺序即新槽位下标）。
    // 保留 device_mirror 开关；旧的共享内存注册 / 设备副本全部释放。
    void reset(const std::vector<size_t>& elems);

    void set_device_mirror(bool on) { mirror_ = on; }
    bool device_mirror() const { return mirror_; }

    float*       ptr(int slot)       { return slots_[(size_t)slot].host; }
    const float* ptr(int slot) const { return slots_[(size_t)slot].host; }
    float*       ptr_dev(int slot)       { return slots_[(size_t)slot].dev; }
    const float* ptr_dev(int slot) const { return slots_[(size_t)slot].dev; }
    size_t size(int slot) const      { return slots_[(size_t)slot].elems; }
    int num_slots() const            { return (int)slots_.size(); }
    size_t total_elems() const {
        size_t n = 0;
        for (const auto& s : slots_) n += s.elems;
        return n;
    }
    void clear();

private:
    struct Slot {
        size_t elems = 0;
        float* host  = nullptr;
        float* dev   = nullptr;
    };
    std::vector<Slot> slots_;
    bool              mirror_ = false;
};

} // namespace duma
