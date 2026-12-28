#include "duma/memory_plane.h"

#include <cstdlib>
#include <unistd.h>

#include "duma/cuda_gemv.h"
#include "duma/metal_gemv.h"

namespace duma {

// 与 MemoryPlane::alloc 同一页对齐约定：Apple Silicon 真实页大小 16KB，
// Metal register_shared 按 getpagesize() 做对齐检查；按 4096 对齐会让
// 部分缓冲注册静默失败，其 gemv 每次回退 CPU（性能损失）。
static void* alloc_shared(size_t n, size_t* cap_elems) {
    const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    const size_t bytes = ((n * sizeof(float) + ps - 1) / ps) * ps;
    void* p = nullptr;
    if (posix_memalign(&p, ps, bytes) != 0 || !p) std::abort();
    metal::register_shared(p, bytes);
    *cap_elems = bytes / sizeof(float);
    return p;
}

SharedBuffer::~SharedBuffer() { destroy(); }
SharedBuffer::SharedBuffer(SharedBuffer&& o) noexcept
    : p_(o.p_), n_(o.n_), cap_(o.cap_) {
    o.p_ = nullptr;
    o.n_ = o.cap_ = 0;
}
SharedBuffer& SharedBuffer::operator=(SharedBuffer&& o) noexcept {
    if (this != &o) {
        destroy();
        p_   = o.p_;
        n_   = o.n_;
        cap_ = o.cap_;
        o.p_ = nullptr;
        o.n_ = o.cap_ = 0;
    }
    return *this;
}

void SharedBuffer::assign(size_t n, float v) {
    if (n > cap_) {
        destroy();
        p_   = (float*)alloc_shared(n, &cap_);
    }
    n_ = n;
    float* q = p_;
    for (size_t i = 0; i < n; ++i) q[i] = v;
}

void SharedBuffer::destroy() {
    if (p_) metal::unregister_shared(p_);
    std::free(p_);
    p_ = nullptr;
    n_ = cap_ = 0;
}

void flush_shared() { metal::flush(); }

int MemoryPlane::alloc(size_t elems) {
    Slot s;
    s.elems = elems;
    // 与 FBuf 同一约定：Apple Silicon 真实页大小为 16KB，Metal
    // register_shared 按 getpagesize() 做对齐检查；按 4096 对齐会
    // 使部分槽位注册静默失败，其 gemv 每次回退 CPU（性能损失）。
    const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    const size_t bytes = ((elems * sizeof(float) + ps - 1) / ps) * ps;
    void* p = nullptr;
    if (posix_memalign(&p, ps, bytes) != 0 || !p) std::abort();
    s.host = static_cast<float*>(p);
    metal::register_shared(s.host, bytes);
    // 设备镜像：须先于任何槽位分配开启；分配失败则整体关闭镜像，
    // 调用方据 device_mirror() 决定是否可用设备路径。
    if (mirror_ && !cuda::alloc_dev(bytes, (void**)&s.dev))
        mirror_ = false;
    slots_.push_back(std::move(s));
    return (int)slots_.size() - 1;
}

void MemoryPlane::reset(const std::vector<size_t>& elems) {
    const bool mirror = mirror_;
    clear();
    mirror_ = mirror;
    slots_.reserve(elems.size());
    for (size_t n : elems) alloc(n);
}

void MemoryPlane::clear() {
    for (auto& s : slots_) {
        metal::unregister_shared(s.host);
        std::free(s.host);
        if (s.dev) cuda::free_dev(s.dev);
    }
    slots_.clear();
    mirror_ = false;
}

} // namespace duma
