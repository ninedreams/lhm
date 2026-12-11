// duma Metal 量化 gemv 实现：模型权重投影（wgemv）走 Apple GPU。
//
// 零拷贝链路（Apple Silicon 统一内存）：
//   - 权重 mmap / 计算 scratch 经 register_shared 包装为共享存储
//     MTLBuffer（newBufferWithBytesNoCopy，页对齐基址，不复制）；
//   - 内核参数直接传 CPU 指针值（统一内存下即 GPU 地址），
//     指针存放在 constant space（setBytes 8 字节）。
//
// 内核形状：每行一个 128 线程组（dispatchThreadgroups）；每线程处理
// 32 元素 slice（Q4_K：16B 位流；Q6_K：24B 位流），simd_sum 归约。
// 数值与 CPU NEON 快路径一致：f = d*sc/7.5（或 /31.5），val = (q-mid)*f。
#import <Metal/Metal.h>

#include <mutex>
#include <map>

#include "duma/metal_gemv.h"

namespace duma::metal {

namespace {

std::mutex g_mutex;

struct MetalCtx {
    id<MTLDevice>       device = nil;
    id<MTLCommandQueue> queue  = nil;
    id<MTLLibrary>      lib    = nil;
    // 已注册共享内存：基址 -> MTLBuffer（保活用；指针即 GPU 地址）
    std::map<const void*, id<MTLBuffer>> regs;
    // pipeline 缓存
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    bool ok = false;
};

MetalCtx& ctx() {
    static MetalCtx* c = [] {
        auto* p = new MetalCtx();
        p->device = MTLCreateSystemDefaultDevice();
        if (!p->device) return p;
        p->queue = [p->device newCommandQueue];
        NSError* err = nil;
        p->lib = [p->device newLibraryWithSource:[NSString stringWithUTF8String:R"METAL(
#include <metal_stdlib>
using namespace metal;

// ---- Q4_K gemv：W (rows, cols) 行主序，块 138B（KHead 10B + 128B 位流）----
// 每行一个 threadgroup（128 线程）；每线程处理 32 元素 slice：
//   slice s：块 s>>3，块内 (s&7)；位流 16B，x 段 32 floats。
// 内存访问模式（macOS Apple Silicon 关键差异）：
//   GPU 不共享 CPU 虚拟地址（GPU 侧有独立页表），shader 内裸用 CPU
//   指针值无效。必须把宿主指针所在的 MTLBuffer 经 setBuffer 绑定到
//   [[buffer(N)]] 形参（指针值 = buffer GPU 地址 + 绑定 offset），
//   由 wrapper 查注册表换算 (buffer, offset)。
// 内核参数：w/x/y 三个 buffer 绑定 + constant uint2 dims（setBytes）。

kernel void gemv_q4k(const device uint8_t* w [[buffer(0)]],
                     const device float*   x [[buffer(1)]],
                     device float*         y [[buffer(2)]],
                     constant uint2&       dims [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]]) {
    const uint cols = dims.y;
    const device uint8_t* rowp = w + (size_t)row * ((size_t)(cols >> 8) * 138);
    device float* yp = y;
    const float inv = 1.0f / 7.5f;
    float acc = 0.0f;
    for (uint s = tid; s < (cols >> 5); s += 128) {
        const device uint8_t* blk = rowp + (size_t)(s >> 3) * 138;
        const float d = (float)*(const device half*)blk;
        const uint8_t scb = blk[2 + (s & 7)];
        const float f0 = d * (float)(scb & 0x0f) * inv;
        const float f1 = d * (float)(scb >> 4) * inv;
        const device uint8_t* bits = blk + 10 + (size_t)(s & 7) * 16;
        const device float* xs = x + (size_t)s * 32;
        for (uint j = 0; j < 16; ++j) {
            const uint8_t byte = bits[j];
            const float f = (j < 8) ? f0 : f1;
            acc += (((float)(byte & 0x0f) - 7.5f) * f) * xs[2 * j];
            acc += (((float)(byte >> 4) - 7.5f) * f) * xs[2 * j + 1];
        }
    }
    // 128 线程 = 4 个 simd 组：先组内归约，再经 threadgroup 内存合并，
    // 由 tid==0 写出。直接 tid==0 写 simd_sum 会丢后 3 组的累加。
    threadgroup float partial[4];
    acc = simd_sum(acc);
    if ((tid & 31) == 0) partial[tid >> 5] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0)
        yp[row] = partial[0] + partial[1] + partial[2] + partial[3];
}
kernel void gemv2_q4k(const device uint8_t* w1 [[buffer(0)]],
                      const device uint8_t* w2 [[buffer(1)]],
                      const device float*   x [[buffer(2)]],
                      device float*         y1 [[buffer(3)]],
                      device float*         y2 [[buffer(4)]],
                      constant uint2&       dims [[buffer(5)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]]) {
    const uint cols = dims.y;
    const size_t rowbytes = (size_t)(cols >> 8) * 138;
    const device uint8_t* r1 = w1 + (size_t)row * rowbytes;
    const device uint8_t* r2 = w2 + (size_t)row * rowbytes;
    device float* y1p = y1;
    device float* y2p = y2;
    const float inv = 1.0f / 7.5f;
    float a1 = 0.0f, a2 = 0.0f;
    for (uint s = tid; s < (cols >> 5); s += 128) {
        const device uint8_t* b1 = r1 + (size_t)(s >> 3) * 138;
        const device uint8_t* b2 = r2 + (size_t)(s >> 3) * 138;
        const device float* xs = x + (size_t)s * 32;
        const float d1 = (float)*(const device half*)b1;
        const float d2 = (float)*(const device half*)b2;
        const uint8_t s1 = b1[2 + (s & 7)];
        const uint8_t s2 = b2[2 + (s & 7)];
        const float fa0 = d1 * (float)(s1 & 0x0f) * inv;
        const float fa1 = d1 * (float)(s1 >> 4) * inv;
        const float fb0 = d2 * (float)(s2 & 0x0f) * inv;
        const float fb1 = d2 * (float)(s2 >> 4) * inv;
        const device uint8_t* bt1 = b1 + 10 + (size_t)(s & 7) * 16;
        const device uint8_t* bt2 = b2 + 10 + (size_t)(s & 7) * 16;
        for (uint j = 0; j < 16; ++j) {
            const uint8_t e1 = bt1[j];
            const uint8_t e2 = bt2[j];
            const float f1a = (j < 8) ? fa0 : fa1;
            const float f2a = (j < 8) ? fb0 : fb1;
            a1 += (((float)(e1 & 0x0f) - 7.5f) * f1a) * xs[2 * j];
            a1 += (((float)(e1 >> 4) - 7.5f) * f1a) * xs[2 * j + 1];
            a2 += (((float)(e2 & 0x0f) - 7.5f) * f2a) * xs[2 * j];
            a2 += (((float)(e2 >> 4) - 7.5f) * f2a) * xs[2 * j + 1];
        }
    }
    a1 = simd_sum(a1);
    a2 = simd_sum(a2);
    threadgroup float partial[4];
    threadgroup float partial2[4];
    if ((tid & 31) == 0) {
        partial[tid >> 5]  = a1;
        partial2[tid >> 5] = a2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        y1p[row] = partial[0] + partial[1] + partial[2] + partial[3];
        y2p[row] = partial2[0] + partial2[1] + partial2[2] + partial2[3];
    }
}

// ---- Q6_K gemv：块 202B（KHead 10B + 192B 位流）----
// 每 32 元素 slice = 24B 位流；64-bit 滑窗解包 6-bit 值。
kernel void gemv_q6k(const device uint8_t* w [[buffer(0)]],
                     const device float*   x [[buffer(1)]],
                     device float*         y [[buffer(2)]],
                     constant uint2&       dims [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]]) {
    const uint cols = dims.y;
    device float* yp = y;
    const device uint8_t* rowp = w + (size_t)row * ((size_t)(cols >> 8) * 202);
    const float inv = 1.0f / 31.5f;
    float acc = 0.0f;
    for (uint s = tid; s < (cols >> 5); s += 128) {
        const device uint8_t* blk = rowp + (size_t)(s >> 3) * 202;
        const float d = (float)*(const device half*)blk;
        const uint8_t scb = blk[2 + (s & 7)];
        const float f0 = d * (float)(scb & 0x0f) * inv;
        const float f1 = d * (float)(scb >> 4) * inv;
        const device uint8_t* bits = blk + 10 + (size_t)(s & 7) * 24;
        const device float* xs = x + (size_t)s * 32;
        uint64_t win = 0;
        int have = 0, bp = 0;
        for (uint e = 0; e < 32; ++e) {
            while (have < 6) {
                win |= (uint64_t)bits[bp++] << (uint64_t)have;
                have += 8;
            }
            const float f = (e < 16) ? f0 : f1;
            acc += (((float)(uint32_t)(win & 63ull) - 31.5f) * f) * xs[e];
            win >>= 6;
            have -= 6;
        }
    }
    acc = simd_sum(acc);
    threadgroup float partial[4];
    if ((tid & 31) == 0) partial[tid >> 5] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0)
        yp[row] = partial[0] + partial[1] + partial[2] + partial[3];
}
)METAL"]
                                      options:nil
                                        error:&err];
        if (!p->lib) {
            p->device = nil;   // shader 编译失败：回退 CPU
            std::fprintf(stderr,
                         "duma::metal: gemv shader 编译失败: %s\n",
                         err ? err.localizedDescription.UTF8String : "?");
            return p;
        }
        p->ok = true;
        return p;
    }();
    return *c;
}

id<MTLComputePipelineState> pipe(const char* fn) {
    MetalCtx& c = ctx();
    if (!c.ok) return nil;
    auto it = c.pipes.find(fn);
    if (it != c.pipes.end()) return it->second;
    id<MTLFunction> f = [c.lib newFunctionWithName:[NSString stringWithUTF8String:fn]];
    if (!f) return nil;
    NSError* err = nil;
    id<MTLComputePipelineState> p = [c.device newComputePipelineStateWithFunction:f
                                                                            error:&err];
    if (p) c.pipes[fn] = p;
    return p;
}

// 查指针所在的注册段：返回段对应的 MTLBuffer 与段内偏移。
// 未注册 / 越界返回 nil（调用方回退 CPU 路径）。
// upper_bound 找到首个 base > p 的项后回退，得到 base <= p 的最近段。
id<MTLBuffer> seg_of(const void* p, size_t* off) {
    MetalCtx& c = ctx();
    if (!c.ok || c.regs.empty()) return nil;
    auto it = c.regs.upper_bound(p);
    if (it == c.regs.begin()) return nil;
    --it;
    const uintptr_t o = (uintptr_t)p - (uintptr_t)it->first;
    if (o >= (uintptr_t)it->second.length) return nil;
    *off = (size_t)o;
    return it->second;
}

// 统一 dispatch：ptrs 内每个指针解析为 (buffer, offset) 后经
// setBuffer 绑定到 [[buffer(0..n-1)]]；cdata 为末尾 constant 数据
// （setBytes，落在 [[buffer(n)]]）。GPU 侧不使用 CPU 虚拟地址。
bool run_bound(const char* fn, const void* const* ptrs, size_t nptrs,
               const void* cdata, size_t cbytes,
               uint32_t grid, uint32_t tg) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    id<MTLComputePipelineState> p = pipe(fn);
    if (!p) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    // 先解析全部指针，再创建 command buffer：任一指针未注册时直接
    // 回退 CPU，不留未 commit 的 command buffer 挂在队列上占资源。
    size_t offs[8];
    id<MTLBuffer> bufs[8];
    if (nptrs > 8) return false;
    static std::map<std::string, int> warned;   // 每个指针只告警一次
    for (size_t i = 0; i < nptrs; ++i) {
        size_t off = 0;
        id<MTLBuffer> buf = seg_of(ptrs[i], &off);
        if (!buf) {
            char key[64];
            std::snprintf(key, sizeof key, "%s:%p", fn, ptrs[i]);
            if (warned[key]++ == 0)
                std::fprintf(stderr,
                             "duma::metal: %s ptr[%zu]=%p unregistered "
                             "(fallback CPU)\n", fn, i, ptrs[i]);
            return false;   // 未注册指针：回退 CPU
        }
        offs[i] = off;
        bufs[i] = buf;
    }
    @autoreleasepool {
    id<MTLCommandBuffer> cb = [c.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p];
    for (size_t i = 0; i < nptrs; ++i) {
        [enc setBuffer:bufs[i] offset:offs[i] atIndex:(uint32_t)i];
    }
    if (cbytes) [enc setBytes:cdata length:cbytes atIndex:(uint32_t)nptrs];
    [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        std::fprintf(stderr, "duma::metal: %s 执行失败: %s\n", fn,
                     cb.error.localizedDescription.UTF8String);
        return false;
    }
    } // @autoreleasepool
    return true;
}
} // namespace

bool gemv_supported() { return ctx().ok; }

bool register_shared(const void* base, size_t bytes) {
    MetalCtx& c = ctx();
    if (!c.ok || bytes == 0) return false;
    const size_t ps = (size_t)getpagesize();
    if ((uintptr_t)base % ps != 0) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    auto it = c.regs.find(base);
    if (it != c.regs.end()) return true;   // 幂等
    const size_t len = ((bytes + ps - 1) / ps) * ps;
    id<MTLBuffer> buf = [c.device
        newBufferWithBytesNoCopy:const_cast<void*>(base)
                          length:len
                         options:MTLResourceStorageModeShared
                     deallocator:nil];
    if (!buf) {
        std::fprintf(stderr, "duma::metal: register_shared %p (%zuB) 失败\n",
                     base, bytes);
        return false;
    }
    c.regs[base] = buf;
    return true;
}

void unregister_shared(const void* base) {
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(g_mutex);
    c.regs.erase(base);
}

bool gemv_q4k(const uint8_t* w, const float* x, float* y,
              uint32_t rows, uint32_t cols) {
    if ((cols & 255) != 0 || rows == 0) return false;
    const void* ptrs[3] = {w, x, y};
    const uint32_t dims[2] = {rows, cols};
    return run_bound("gemv_q4k", ptrs, 3, dims, sizeof(dims), rows, 128);
}

bool gemv_q6k(const uint8_t* w, const float* x, float* y,
              uint32_t rows, uint32_t cols) {
    if ((cols & 255) != 0 || rows == 0) return false;
    const void* ptrs[3] = {w, x, y};
    const uint32_t dims[2] = {rows, cols};
    return run_bound("gemv_q6k", ptrs, 3, dims, sizeof(dims), rows, 128);
}

bool gemv2_q4k(const uint8_t* w1, const uint8_t* w2, const float* x,
               float* y1, float* y2, uint32_t rows, uint32_t cols) {
    if ((cols & 255) != 0 || rows == 0) return false;
    const void* ptrs[5] = {w1, w2, x, y1, y2};
    const uint32_t dims[2] = {rows, cols};
    return run_bound("gemv2_q4k", ptrs, 5, dims, sizeof(dims), rows, 128);
}

} // namespace duma::metal
