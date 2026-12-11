// duma CPU backend: buffer 内存池 + reference kernels。
//
// 内存池：中间 tensor 生命周期短且尺寸高度重复（每 token 重建同名
// 中间量）。free/malloc 交给 glibc 虽有 tcache，但 64B 对齐分配的
// 反复 mmap/munmap 开销可观。按“实际分配字节数”精确分桶缓存空闲块：
//   - alloc 命中同尺寸空闲块：零系统调用直接复用
//   - dtor  归还入池（不真正 free），每桶容量上限防泄漏
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "duma/backend.h"
#include "cpu/ops_cpu.h"
#include "duma/tensor.h"

namespace duma::cpu {

namespace {

// ---- Buffer 内存池 --------------------------------------------------------
class BufferPool {
public:
    static BufferPool& instance() {
        static BufferPool pool;
        return pool;
    }

    // 取一块 bytes（向上取整到 64B 对齐）的内存；命中池直接复用。
    void* acquire(size_t& bytes) {
        bytes = round64(bytes);
        if (bytes == 0) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = free_.find(bytes);
        if (it == free_.end() || it->second.empty()) return nullptr;
        void* p = it->second.back();
        it->second.pop_back();
        --pooled_blocks_;
        pooled_bytes_ -= bytes;
        ++reused_;
        return p;
    }

    // 归还一块同尺寸内存；桶满或超池总容量则拒绝（调用方自行 free）。
    bool release(void* p, size_t bytes) {
        if (!p || bytes == 0) return false;
        std::lock_guard<std::mutex> lk(mu_);
        auto& bucket = free_[bytes];
        if (bucket.size() >= kMaxPerBucket ||
            pooled_bytes_ + bytes > kMaxPooledBytes) {
            if (bucket.empty()) free_.erase(bytes);
            return false;
        }
        bucket.push_back(p);
        ++pooled_blocks_;
        pooled_bytes_ += bytes;
        return true;
    }

    size_t reused()  const { return reused_; }
    size_t blocks()  const { return pooled_blocks_; }
    size_t pooled()  const { return pooled_bytes_; }

private:
    static size_t round64(size_t n) { return (n + 63) / 64 * 64; }

    static constexpr size_t kMaxPerBucket   = 64;         // 每桶容量上限
    static constexpr size_t kMaxPooledBytes = 256 << 20;  // 池总字节上限

    mutable std::mutex mu_;
    std::unordered_map<size_t, std::vector<void*>> free_;
    size_t reused_        = 0;
    size_t pooled_blocks_ = 0;
    size_t pooled_bytes_  = 0;
};

class CpuBuffer;

class CpuBackend final : public Backend {
public:
    const char* name() const override { return "cpu"; }

    BufferPtr alloc(size_t bytes) override;

    void upload(Buffer& buf, const void* host, size_t bytes,
                size_t offset) override;
    void download(const Buffer& buf, void* host, size_t bytes,
                  size_t offset) override;
    void dispatch(OpCode op, const std::vector<Tensor*>& ins,
                  const std::vector<float>& fargs) override;
};

class CpuBuffer final : public Buffer {
public:
    CpuBuffer(CpuBackend* be, size_t bytes)
        : Buffer(static_cast<Backend*>(be), bytes, nullptr) {
        if (bytes > 0) {
            // 64-byte alignment for SIMD kernels. 先查内存池（同尺寸
            // 空闲块零系统调用复用），未命中再走 aligned_alloc。
            size_t want = bytes;
            raw_ = BufferPool::instance().acquire(want);
            if (raw_ == nullptr) {
                want = ((bytes + 63) / 64) * 64;
                raw_ = std::aligned_alloc(64, want);
            }
            size_ = want;  // 实际分配字节（池化/对齐后）
            check(raw_ != nullptr, "cpu: out of memory");
        }
    }
    ~CpuBuffer() override {
        if (raw_ == nullptr) return;
        if (!BufferPool::instance().release(raw_, size_)) std::free(raw_);
    }
    CpuBuffer(const CpuBuffer&) = delete;
    CpuBuffer& operator=(const CpuBuffer&) = delete;
};

inline BufferPtr CpuBackend::alloc(size_t bytes) {
    return std::make_shared<CpuBuffer>(this, bytes);
}

inline void CpuBackend::upload(Buffer& buf, const void* host, size_t bytes,
                               size_t offset) {
    check(offset + bytes <= buf.size(), "cpu.upload: out of range");
    std::memcpy((char*)buf.raw() + offset, host, bytes);
}

inline void CpuBackend::download(const Buffer& buf, void* host, size_t bytes,
                                 size_t offset) {
    check(offset + bytes <= buf.size(), "cpu.download: out of range");
    std::memcpy(host, (const char*)buf.raw() + offset, bytes);
}

inline void CpuBackend::dispatch(OpCode op, const std::vector<Tensor*>& ins,
                                 const std::vector<float>& fargs) {
    switch (op) {
        case OpCode::MATMUL:         matmul(ins); break;
        case OpCode::GEMV:           gemv(ins); break;
        case OpCode::ADD:            add(ins); break;
        case OpCode::MUL:            mul(ins); break;
        case OpCode::SILU:           silu(ins); break;
        case OpCode::SCALE:          scale(ins, fargs); break;
        case OpCode::RMSNORM:        rmsnorm(ins); break;
        case OpCode::SOFTMAX:        softmax(ins); break;
        case OpCode::ROPE:           rope(ins, fargs); break;
        case OpCode::COPY:           copy(ins); break;
        case OpCode::KV_CACHE_APPEND: kv_cache_append(ins); break;
        case OpCode::TRANSPOSE_2D:   transpose_2d(ins); break;
        default:
            check(false, std::string("cpu: unsupported op '") +
                  op_name(op) + "'");
    }
}
}

BackendPtr make_cpu_backend() { return std::make_shared<CpuBackend>(); }

const bool registered = [] {
    BackendRegistry::instance().add("cpu", &make_cpu_backend);
    return true;
}();

// ---- Buffer 内存池统计（单元测试 / benchmark 用）-------------------------
size_t pool_reused_allocs() {
    return BufferPool::instance().reused();
}
size_t pool_pooled_blocks() { return BufferPool::instance().blocks(); }
size_t pool_pooled_bytes()  { return BufferPool::instance().pooled(); }

} // namespace duma::cpu
