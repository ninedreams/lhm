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

// 页对齐 f32 缓冲：Apple Silicon 统一内存下，设备 gemv 的输入/输出
// 必须位于 GPU 可访问的共享内存（页对齐基址 + 注册）。assign 时注册；
// CPU 模式（注册失败）退化为普通堆缓冲，语义不变。
// 与 MemoryPlane 一样，具体设备注册细节只出现在 L0 实现文件里。
class SharedBuffer {
public:
    SharedBuffer() = default;
    ~SharedBuffer();
    SharedBuffer(const SharedBuffer&)            = delete;
    SharedBuffer& operator=(const SharedBuffer&) = delete;
    // 可移动：便于作为 std::vector<Layer> 成员（非拷贝，仅转移所有权）。
    SharedBuffer(SharedBuffer&& o) noexcept;
    SharedBuffer& operator=(SharedBuffer&& o) noexcept;

    // 分配/复用 n 个 f32 并填充 v（容量足够时仅重填，不重新分配）。
    void assign(size_t n, float v = 0.f);

    size_t  size() const { return n_; }
    float&  operator[](size_t i)       { return p_[i]; }
    float   operator[](size_t i) const { return p_[i]; }
    float*  data()       { return p_; }
    const float* data() const { return p_; }
    // 迭代器：兼容 std::fill(buf.begin(), buf.end(), v) 等既有用法。
    float*       begin()       { return p_; }
    float*       end()         { return p_ ? p_ + n_ : p_; }
    const float* begin() const { return p_; }
    const float* end()   const { return p_ ? p_ + n_ : p_; }

private:
    void destroy();

    float* p_   = nullptr;
    size_t n_   = 0;
    size_t cap_ = 0;
};

// 等待挂起的共享内存设备写完成（CPU 读取设备输出前的同步点）。
// 具体后端由 L0 实现决定；上层只表达"同步"语义。
void flush_shared();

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
