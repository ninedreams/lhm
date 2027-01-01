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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <map>
#include <string>
#include <vector>

#include "duma/metal_gemv.h"

namespace duma::metal {

namespace {

std::mutex g_mutex;

// 可选 profiler（LHM_METAL_PROFILE=1）：统计 run_bound 调用次数与总耗时
// （commit + waitUntilCompleted），进程退出时打印，用于定位 Metal 开销。
struct ProfBucket {
    uint64_t calls = 0;
    double total_ms = 0.0;
    double gpu_ms = 0.0;
    uint64_t bytes = 0;
};
struct MetalProf {
    bool on = false;
    uint64_t calls = 0;
    double total_ms = 0.0;
    double gpu_ms = 0.0;
    std::map<std::string, ProfBucket> per_fn;
    ~MetalProf() {
        if (!(on && calls)) return;
        std::fprintf(stderr,
                     "duma::metal prof: %llu calls, wall=%.1f ms gpu=%.1f ms "
                     "(%.1f us/call wall, %.1f us/call gpu)\n",
                     (unsigned long long)calls, total_ms, gpu_ms,
                     total_ms * 1000.0 / (double)calls,
                     gpu_ms * 1000.0 / (double)calls);
        for (auto& kv : per_fn) {
            const auto& b = kv.second;
            std::fprintf(stderr,
                         "  %-14s calls=%-7llu wall=%8.1f ms gpu=%8.1f ms "
                         "avg=%7.1f us gpu_avg=%7.1f us readGB=%.3f\n",
                         kv.first.c_str(), (unsigned long long)b.calls,
                         b.total_ms, b.gpu_ms,
                         b.total_ms * 1000.0 / (double)b.calls,
                         b.gpu_ms * 1000.0 / (double)b.calls,
                         (double)b.bytes / 1e9);
        }
    }
};
MetalProf& prof() {
    static MetalProf p = [] {
        MetalProf m;
        m.on = std::getenv("LHM_METAL_PROFILE") != nullptr;
        return m;
    }();
    return p;
}

struct MetalCtx {
    id<MTLDevice>       device = nil;
    id<MTLCommandQueue> queue  = nil;
    id<MTLLibrary>      lib    = nil;
    // 已注册共享内存：段基址 -> MTLBuffer（保活用；指针即 GPU 地址）
    std::map<const void*, id<MTLBuffer>> regs;
    // 原始注册基址 -> 该次注册切出的所有段基址（超 maxBufferLength
    // 时分段包装；unregister_shared 按组回收）
    std::map<const void*, std::vector<const void*>> reg_groups;
    // 原始注册基址 -> 页对齐后的总字节数（跨段按需绑定用）
    std::map<const void*, size_t> reg_ranges;
    // 跨段按需绑定：页对齐起点 -> 覆盖该请求区间的 MTLBuffer 及其归属
    // 注册基址。分段边界可能切进某个大张量（如 qwen3.8-27b q6_k_m 的
    // lm_head 跨段），此时按请求区间另包一个独立的 MTLBuffer。
    struct ExtraSeg { id<MTLBuffer> buf = nil; size_t len = 0; const void* owner = nullptr; };
    std::map<const void*, ExtraSeg> reg_extras;
    // pipeline 缓存：按函数名字面量指针为键，热路径不做 std::string 堆分配
    std::map<const char*, id<MTLComputePipelineState>> pipes;
    // 批处理：连续 GPU dispatch 累积到同一 command buffer/encoder，
    // 直到 flush()（CPU 侧需要读结果前 / 图执行结束）才一次 commit+wait。
    // 每次 commit+wait 有固定同步开销（实测 ~150-270us），逐调用提交
    // 会占解码时间近半，故按段批处理。
    id<MTLCommandBuffer>         pend_cb  = nil;
    id<MTLComputeCommandEncoder> pend_enc = nil;
    bool batch = false;              // 批处理模式：仅图执行期间为 true
    bool ok = false;
    // 注册表变更代次：register/unregister/新增跨段绑定后自增，使 seg_of 的
    // 线程本地解析缓存整体失效。
    uint64_t seg_gen = 1;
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
#include <metal_simdgroup_matrix>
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

// Q4_K 单 slice（32 元素，16B 位流）点积，返回本线程的标量部分和。
// 供 MoE 融合内核复用；gemv_q4k 为双行交错访存单独内联展开，不用此函数。
// 位流 2 字节对齐（块头 10B、slice 步长 16B、行跨度 138B 均为偶数），
// 故按 ushort 一次取 4 个 nibble（8 次加载替代 16 次字节加载），并把
// 前/后 16 元素（f0/f1 两段 scale）拆成两个定长展开循环。
inline float q4k_slice(const device uint8_t* rowp, const device float* x,
                       uint s, float inv) {
    const device uint8_t* blk = rowp + (size_t)(s >> 3) * 138;
    const float d = (float)*(const device half*)blk;
    const uint8_t scb = blk[2 + (s & 7)];
    const float f0 = d * (float)(scb & 0x0f) * inv;
    const float f1 = d * (float)(scb >> 4) * inv;
    const device ushort* bits =
        (const device ushort*)(blk + 10 + (size_t)(s & 7) * 16);
    const device float* xs = x + (size_t)s * 32;
    float a = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 4; ++k) {
        const uint u = (uint)bits[k];
        const device float* xk = xs + 4 * k;
        a += (((float)(u & 15u) - 7.5f) * f0) * xk[0];
        a += (((float)((u >> 4) & 15u) - 7.5f) * f0) * xk[1];
        a += (((float)((u >> 8) & 15u) - 7.5f) * f0) * xk[2];
        a += (((float)(u >> 12) - 7.5f) * f0) * xk[3];
    }
    #pragma unroll
    for (uint k = 0; k < 4; ++k) {
        const uint u = (uint)bits[4 + k];
        const device float* xk = xs + 16 + 4 * k;
        a += (((float)(u & 15u) - 7.5f) * f1) * xk[0];
        a += (((float)((u >> 4) & 15u) - 7.5f) * f1) * xk[1];
        a += (((float)((u >> 8) & 15u) - 7.5f) * f1) * xk[2];
        a += (((float)(u >> 12) - 7.5f) * f1) * xk[3];
    }
    return a;
}

// Q4_K 单矩阵 gemv：每个 threadgroup 同时处理相邻两行（grid = ceil(rows/2)，
// 每行 128 线程）；两行的权重字节按迭代交错读取，形成两条独立访存流隐藏
// 延迟（同 gemv2_q4k 的双流思路，单矩阵即可跑满带宽）。K 位流按 2 字节
// 对齐保证：Q4_K 块头 10B + 行跨度 138B 均只有 2 字节对齐，不能做 4/16
// 字节向量加载（未对齐的 uint4 在 Apple GPU 上会读到错误数据）。
kernel void gemv_q4k(const device uint8_t* w [[buffer(0)]],
                     const device float*   x [[buffer(1)]],
                     device float*         y [[buffer(2)]],
                     constant uint2&       dims [[buffer(3)]],
                     uint gid [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]],
                     uint tgs [[threads_per_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint ns = cols >> 5;               // 32 元素 slice 数
    const size_t rowbytes = (size_t)(cols >> 8) * 138;
    const uint r0 = gid * 2;
    // 奇数行时 r1 收敛到 r0（重复读同一行，只在写出时判定是否有效）
    const uint r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
    const device uint8_t* p0 = w + (size_t)r0 * rowbytes;
    const device uint8_t* p1 = w + (size_t)r1 * rowbytes;
    const float inv = 1.0f / 7.5f;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint s = tid; s < ns; s += tgs) {
        const uint blk_i = s >> 3;
        const uint sub = s & 7;
        const device float* xs = x + (size_t)s * 32;
        const device uint8_t* b0 = p0 + (size_t)blk_i * 138;
        const device uint8_t* b1 = p1 + (size_t)blk_i * 138;
        const float d0 = (float)*(const device half*)b0;
        const float d1 = (float)*(const device half*)b1;
        const uint sc0 = b0[2 + sub];
        const uint sc1 = b1[2 + sub];
        const float f00 = d0 * (float)(sc0 & 0x0f) * inv;
        const float f01 = d0 * (float)(sc0 >> 4) * inv;
        const float f10 = d1 * (float)(sc1 & 0x0f) * inv;
        const float f11 = d1 * (float)(sc1 >> 4) * inv;
        const device ushort* h0 =
            (const device ushort*)(b0 + 10 + (size_t)sub * 16);
        const device ushort* h1 =
            (const device ushort*)(b1 + 10 + (size_t)sub * 16);
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            const uint e0 = (uint)h0[k];
            const uint e1 = (uint)h1[k];
            const device float* xk = xs + 4 * k;
            const float x0 = xk[0], x1 = xk[1], x2 = xk[2], x3 = xk[3];
            s0 += ((float)(e0 & 15u) - 7.5f) * f00 * x0;
            s0 += ((float)((e0 >> 4) & 15u) - 7.5f) * f00 * x1;
            s0 += ((float)((e0 >> 8) & 15u) - 7.5f) * f00 * x2;
            s0 += ((float)(e0 >> 12) - 7.5f) * f00 * x3;
            s1 += ((float)(e1 & 15u) - 7.5f) * f10 * x0;
            s1 += ((float)((e1 >> 4) & 15u) - 7.5f) * f10 * x1;
            s1 += ((float)((e1 >> 8) & 15u) - 7.5f) * f10 * x2;
            s1 += ((float)(e1 >> 12) - 7.5f) * f10 * x3;
        }
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            const uint e0 = (uint)h0[4 + k];
            const uint e1 = (uint)h1[4 + k];
            const device float* xk = xs + 16 + 4 * k;
            const float x0 = xk[0], x1 = xk[1], x2 = xk[2], x3 = xk[3];
            s0 += ((float)(e0 & 15u) - 7.5f) * f01 * x0;
            s0 += ((float)((e0 >> 4) & 15u) - 7.5f) * f01 * x1;
            s0 += ((float)((e0 >> 8) & 15u) - 7.5f) * f01 * x2;
            s0 += ((float)(e0 >> 12) - 7.5f) * f01 * x3;
            s1 += ((float)(e1 & 15u) - 7.5f) * f11 * x0;
            s1 += ((float)((e1 >> 4) & 15u) - 7.5f) * f11 * x1;
            s1 += ((float)((e1 >> 8) & 15u) - 7.5f) * f11 * x2;
            s1 += ((float)(e1 >> 12) - 7.5f) * f11 * x3;
        }
        a0 += s0;
        a1 += s1;
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    threadgroup float pa[4];
    threadgroup float pb[4];
    if ((tid & 31) == 0) {
        pa[tid >> 5] = a0;
        pb[tid >> 5] = a1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f;
        for (uint g = 0; g < (tgs >> 5); ++g) {
            t0 += pa[g];
            t1 += pb[g];
        }
        y[r0] = t0;
        if (r0 + 1 < rows) y[r0 + 1] = t1;
    }
}
kernel void gemv2_q4k(const device uint8_t* w1 [[buffer(0)]],
                      const device uint8_t* w2 [[buffer(1)]],
                      const device float*   x [[buffer(2)]],
                      device float*         y1 [[buffer(3)]],
                      device float*         y2 [[buffer(4)]],
                      constant uint2&       dims [[buffer(5)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]],
                      uint tgs [[threads_per_threadgroup]]) {
    const uint cols = dims.y;
    const uint ns = cols >> 5;
    const size_t rowbytes = (size_t)(cols >> 8) * 138;
    const device uint8_t* r1 = w1 + (size_t)row * rowbytes;
    const device uint8_t* r2 = w2 + (size_t)row * rowbytes;
    const float inv = 1.0f / 7.5f;
    float a1 = 0.0f, a2 = 0.0f;
    for (uint s = tid; s < ns; s += tgs) {
        const uint sub = s & 7;
        const device uint8_t* b1 = r1 + (size_t)(s >> 3) * 138;
        const device uint8_t* b2 = r2 + (size_t)(s >> 3) * 138;
        const device float* xs = x + (size_t)s * 32;
        const float d1 = (float)*(const device half*)b1;
        const float d2 = (float)*(const device half*)b2;
        const uint8_t s1 = b1[2 + sub];
        const uint8_t s2 = b2[2 + sub];
        const float fa0 = d1 * (float)(s1 & 0x0f) * inv;
        const float fa1 = d1 * (float)(s1 >> 4) * inv;
        const float fb0 = d2 * (float)(s2 & 0x0f) * inv;
        const float fb1 = d2 * (float)(s2 >> 4) * inv;
        const device ushort* h1 =
            (const device ushort*)(b1 + 10 + (size_t)sub * 16);
        const device ushort* h2 =
            (const device ushort*)(b2 + 10 + (size_t)sub * 16);
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            const uint e1 = (uint)h1[k];
            const uint e2 = (uint)h2[k];
            const device float* xk = xs + 4 * k;
            const float x0 = xk[0], x1 = xk[1], x2 = xk[2], x3 = xk[3];
            a1 += ((float)(e1 & 15u) - 7.5f) * fa0 * x0;
            a1 += ((float)((e1 >> 4) & 15u) - 7.5f) * fa0 * x1;
            a1 += ((float)((e1 >> 8) & 15u) - 7.5f) * fa0 * x2;
            a1 += ((float)(e1 >> 12) - 7.5f) * fa0 * x3;
            a2 += ((float)(e2 & 15u) - 7.5f) * fb0 * x0;
            a2 += ((float)((e2 >> 4) & 15u) - 7.5f) * fb0 * x1;
            a2 += ((float)((e2 >> 8) & 15u) - 7.5f) * fb0 * x2;
            a2 += ((float)(e2 >> 12) - 7.5f) * fb0 * x3;
        }
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            const uint e1 = (uint)h1[4 + k];
            const uint e2 = (uint)h2[4 + k];
            const device float* xk = xs + 16 + 4 * k;
            const float x0 = xk[0], x1 = xk[1], x2 = xk[2], x3 = xk[3];
            a1 += ((float)(e1 & 15u) - 7.5f) * fa1 * x0;
            a1 += ((float)((e1 >> 4) & 15u) - 7.5f) * fa1 * x1;
            a1 += ((float)((e1 >> 8) & 15u) - 7.5f) * fa1 * x2;
            a1 += ((float)(e1 >> 12) - 7.5f) * fa1 * x3;
            a2 += ((float)(e2 & 15u) - 7.5f) * fb1 * x0;
            a2 += ((float)((e2 >> 4) & 15u) - 7.5f) * fb1 * x1;
            a2 += ((float)((e2 >> 8) & 15u) - 7.5f) * fb1 * x2;
            a2 += ((float)(e2 >> 12) - 7.5f) * fb1 * x3;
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
        float t1 = 0.0f, t2 = 0.0f;
        for (uint g = 0; g < (tgs >> 5); ++g) {
            t1 += partial[g];
            t2 += partial2[g];
        }
        y1[row] = t1;
        y2[row] = t2;
    }
}

// ---- Q6_K gemv：块 202B（KHead 10B + 192B 位流）----
// 每 32 元素 slice = 24B 位流；每 3 字节精确解出 4 个 6-bit 值
// （v0=b0&63, v1=((b0>>6)|(b1<<2))&63, v2=((b1>>4)|(b2<<4))&63,
// v3=b2>>2），按定长展开消除滑窗 while 分支与运行期移位。
// 与 gemv_q4k 同形：每个 threadgroup 同时处理相邻两行，双访存流隐藏
// 延迟；grid = ceil(rows/2)，线程数由 host 按 slice 数自适应。
inline float q6k_chunk(const device uint8_t* bits, const device float* xs,
                       float f) {
    const uint o0 = bits[0], o1 = bits[1], o2 = bits[2];
    const uint u = o0 | (o1 << 8) | (o2 << 16);
    return (((float)(u & 63u) - 31.5f) * f) * xs[0]
         + (((float)((u >> 6) & 63u) - 31.5f) * f) * xs[1]
         + (((float)((u >> 12) & 63u) - 31.5f) * f) * xs[2]
         + (((float)((u >> 18) & 63u) - 31.5f) * f) * xs[3];
}
kernel void gemv_q6k(const device uint8_t* w [[buffer(0)]],
                     const device float*   x [[buffer(1)]],
                     device float*         y [[buffer(2)]],
                     constant uint2&       dims [[buffer(3)]],
                     uint gid [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]],
                     uint tgs [[threads_per_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint ns = cols >> 5;
    const size_t rowbytes = (size_t)(cols >> 8) * 202;
    const uint r0 = gid * 2;
    const uint r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
    const device uint8_t* p0 = w + (size_t)r0 * rowbytes;
    const device uint8_t* p1 = w + (size_t)r1 * rowbytes;
    const float inv = 1.0f / 31.5f;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint s = tid; s < ns; s += tgs) {
        const uint blk_i = s >> 3;
        const uint sub = s & 7;
        const device float* xs = x + (size_t)s * 32;
        const device uint8_t* b0 = p0 + (size_t)blk_i * 202;
        const device uint8_t* b1 = p1 + (size_t)blk_i * 202;
        const float d0 = (float)*(const device half*)b0;
        const float d1 = (float)*(const device half*)b1;
        const uint sc0 = b0[2 + sub];
        const uint sc1 = b1[2 + sub];
        const float f00 = d0 * (float)(sc0 & 0x0f) * inv;
        const float f01 = d0 * (float)(sc0 >> 4) * inv;
        const float f10 = d1 * (float)(sc1 & 0x0f) * inv;
        const float f11 = d1 * (float)(sc1 >> 4) * inv;
        const device uint8_t* bits0 = b0 + 10 + (size_t)sub * 24;
        const device uint8_t* bits1 = b1 + 10 + (size_t)sub * 24;
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            s0 += q6k_chunk(bits0 + 3 * c, xs + 4 * c, f00);
            s1 += q6k_chunk(bits1 + 3 * c, xs + 4 * c, f10);
        }
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            s0 += q6k_chunk(bits0 + 3 * (4 + c), xs + 16 + 4 * c, f01);
            s1 += q6k_chunk(bits1 + 3 * (4 + c), xs + 16 + 4 * c, f11);
        }
        a0 += s0;
        a1 += s1;
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    threadgroup float pa[4];
    threadgroup float pb[4];
    if ((tid & 31) == 0) {
        pa[tid >> 5] = a0;
        pb[tid >> 5] = a1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t0 = 0.0f, t1 = 0.0f;
        for (uint g = 0; g < (tgs >> 5); ++g) {
            t0 += pa[g];
            t1 += pb[g];
        }
        y[r0] = t0;
        if (r0 + 1 < rows) y[r0 + 1] = t1;
    }
}

// 双矩阵 Q6_K（gate/up 融合）：一次 dispatch，双矩阵交错读取。
kernel void gemv2_q6k(const device uint8_t* w1 [[buffer(0)]],
                      const device uint8_t* w2 [[buffer(1)]],
                      const device float*   x [[buffer(2)]],
                      device float*         y1 [[buffer(3)]],
                      device float*         y2 [[buffer(4)]],
                      constant uint2&       dims [[buffer(5)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]],
                      uint tgs [[threads_per_threadgroup]]) {
    const uint cols = dims.y;
    const uint ns = cols >> 5;
    const size_t rowbytes = (size_t)(cols >> 8) * 202;
    const device uint8_t* r1 = w1 + (size_t)row * rowbytes;
    const device uint8_t* r2 = w2 + (size_t)row * rowbytes;
    const float inv = 1.0f / 31.5f;
    float a1 = 0.0f, a2 = 0.0f;
    for (uint s = tid; s < ns; s += tgs) {
        const uint blk_i = s >> 3;
        const uint sub = s & 7;
        const device uint8_t* b1 = r1 + (size_t)blk_i * 202;
        const device uint8_t* b2 = r2 + (size_t)blk_i * 202;
        const device float* xs = x + (size_t)s * 32;
        const float d1 = (float)*(const device half*)b1;
        const float d2 = (float)*(const device half*)b2;
        const uint sc1 = b1[2 + sub];
        const uint sc2 = b2[2 + sub];
        const float fa0 = d1 * (float)(sc1 & 0x0f) * inv;
        const float fa1 = d1 * (float)(sc1 >> 4) * inv;
        const float fb0 = d2 * (float)(sc2 & 0x0f) * inv;
        const float fb1 = d2 * (float)(sc2 >> 4) * inv;
        const device uint8_t* t1 = b1 + 10 + (size_t)sub * 24;
        const device uint8_t* t2 = b2 + 10 + (size_t)sub * 24;
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            a1 += q6k_chunk(t1 + 3 * c, xs + 4 * c, fa0);
            a2 += q6k_chunk(t2 + 3 * c, xs + 4 * c, fb0);
        }
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            a1 += q6k_chunk(t1 + 3 * (4 + c), xs + 16 + 4 * c, fa1);
            a2 += q6k_chunk(t2 + 3 * (4 + c), xs + 16 + 4 * c, fb1);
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
        float t1 = 0.0f, t2 = 0.0f;
        for (uint g = 0; g < (tgs >> 5); ++g) {
            t1 += partial[g];
            t2 += partial2[g];
        }
        y1[row] = t1;
        y2[row] = t2;
    }
}

// ---- 其余量化 dtype 的通用 gemv（布局见 quant/quant.cpp）------------
// 说明：下列 helper 只计算本线程负责的元素点积（未归约），由 kernel
// 用 simd_sum + threadgroup 共享内存合并 4 个 simd 组的结果。

// f16：非块量化，行主序 half[cols]；不要求 cols 为 32 倍数。
inline float dot_f16(const device uint8_t* w, const device float* x,
                     uint row, uint tid, uint tgs, uint cols) {
    const device half* rowp =
        (const device half*)(w + (size_t)row * (size_t)cols * 2);
    float acc = 0.0f;
    for (uint i = tid; i < cols; i += tgs)
        acc += (float)rowp[i] * x[i];
    return acc;
}

// Q8_0：块 34B = [fp16 d | int8[32]]；cols 必须为 32 倍数。
inline float q8_0_dot(const device uint8_t* w, const device float* x,
                      uint row, uint tid, uint tgs, uint cols) {
    const device uint8_t* rowp =
        w + (size_t)row * ((size_t)(cols >> 5) * 34);
    float acc = 0.0f;
    for (uint s = tid; s < (cols >> 5); s += tgs) {
        const device uint8_t* blk = rowp + (size_t)s * 34;
        const float d = (float)*(const device half*)blk;
        const device int8_t* q = (const device int8_t*)(blk + 2);
        const device float* xs = x + (size_t)s * 32;
        float a = 0.0f;
        for (uint i = 0; i < 32; ++i) a += (float)q[i] * xs[i];
        acc += a * d;
    }
    return acc;
}

// Q4_0：块 18B = [fp16 d | 16B nibble]；低 4 位偶下标，高 4 位奇下标。
inline float q4_0_dot(const device uint8_t* w, const device float* x,
                      uint row, uint tid, uint tgs, uint cols) {
    const device uint8_t* rowp =
        w + (size_t)row * ((size_t)(cols >> 5) * 18);
    float acc = 0.0f;
    for (uint s = tid; s < (cols >> 5); s += tgs) {
        const device uint8_t* blk = rowp + (size_t)s * 18;
        const float d = (float)*(const device half*)blk;
        const device uint8_t* qs = blk + 2;
        const device float* xs = x + (size_t)s * 32;
        float a = 0.0f;
        for (uint j = 0; j < 16; ++j) {
            const uint8_t byte = qs[j];
            const float lo = (float)((int)(byte & 0x0f) - 8);
            const float hi = (float)((int)(byte >> 4) - 8);
            a += lo * xs[2 * j] + hi * xs[2 * j + 1];
        }
        acc += a * d;
    }
    return acc;
}

// Q8_K：超块 258B = [fp16 d | int8[256]]；cols 必须为 256 倍数。
inline float q8_k_dot(const device uint8_t* w, const device float* x,
                      uint row, uint tid, uint tgs, uint cols) {
    const device uint8_t* rowp =
        w + (size_t)row * ((size_t)(cols >> 8) * 258);
    float acc = 0.0f;
    for (uint s = tid; s < (cols >> 5); s += tgs) {
        const device uint8_t* blk = rowp + (size_t)(s >> 3) * 258;
        const float d = (float)*(const device half*)blk;
        const device int8_t* q =
            (const device int8_t*)(blk + 2) + (size_t)(s & 7) * 32;
        const device float* xs = x + (size_t)s * 32;
        float a = 0.0f;
        for (uint i = 0; i < 32; ++i) a += (float)q[i] * xs[i];
        acc += a * d;
    }
    return acc;
}

// ---- K-quant 特化（Q2_K / Q3_K / Q5_K）：固定位宽定长解包 ---------------
// 与通用滑窗 kq_dot 等价（LSB-first），但位宽/块大小/中点均为编译期常量，
// 内层展开为无分支的移位与掩码，且每 slice 前半 16 元素用 f0、后半用 f1。

// Q2_K：块 74B（10B 头 + 64B 位流）；slice = 8B，每字节 4 个 2-bit 值。
inline float q2k_dot(const device uint8_t* w, const device float* x,
                     uint row, uint tid, uint tgs, uint cols) {
    const device uint8_t* rowp = w + (size_t)row * ((size_t)(cols >> 8) * 74);
    float acc = 0.0f;
    for (uint s = tid; s < (cols >> 5); s += tgs) {
        const device uint8_t* blk = rowp + (size_t)(s >> 3) * 74;
        const float d = (float)*(const device half*)blk;
        const uint scb = blk[2 + (s & 7)];
        const float f0 = d * (float)(scb & 0x0f) * (1.0f / 1.5f);
        const float f1 = d * (float)(scb >> 4) * (1.0f / 1.5f);
        const device uint8_t* bits = blk + 10 + (size_t)(s & 7) * 8;
        const device float* xs = x + (size_t)s * 32;
        float a = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const uint b = bits[i];
            const device float* xk = xs + 4 * i;
            a += ((float)(b & 3u) - 1.5f) * f0 * xk[0];
            a += ((float)((b >> 2) & 3u) - 1.5f) * f0 * xk[1];
            a += ((float)((b >> 4) & 3u) - 1.5f) * f0 * xk[2];
            a += ((float)(b >> 6) - 1.5f) * f0 * xk[3];
        }
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const uint b = bits[4 + i];
            const device float* xk = xs + 16 + 4 * i;
            a += ((float)(b & 3u) - 1.5f) * f1 * xk[0];
            a += ((float)((b >> 2) & 3u) - 1.5f) * f1 * xk[1];
            a += ((float)((b >> 4) & 3u) - 1.5f) * f1 * xk[2];
            a += ((float)(b >> 6) - 1.5f) * f1 * xk[3];
        }
        acc += a;
    }
    return acc;
}

// Q3_K：块 106B（10B 头 + 96B 位流）；slice = 12B，每 3 字节 8 个 3-bit 值。
inline float q3k_dot(const device uint8_t* w, const device float* x,
                     uint row, uint tid, uint tgs, uint cols) {
    const device uint8_t* rowp = w + (size_t)row * ((size_t)(cols >> 8) * 106);
    float acc = 0.0f;
    for (uint s = tid; s < (cols >> 5); s += tgs) {
        const device uint8_t* blk = rowp + (size_t)(s >> 3) * 106;
        const float d = (float)*(const device half*)blk;
        const uint scb = blk[2 + (s & 7)];
        const float f0 = d * (float)(scb & 0x0f) * (1.0f / 3.5f);
        const float f1 = d * (float)(scb >> 4) * (1.0f / 3.5f);
        const device uint8_t* bits = blk + 10 + (size_t)(s & 7) * 12;
        const device float* xs = x + (size_t)s * 32;
        float a = 0.0f;
        #pragma unroll
        for (uint c = 0; c < 2; ++c) {
            const device uint8_t* bc = bits + 3 * c;
            const uint u = (uint)bc[0] | ((uint)bc[1] << 8) |
                           ((uint)bc[2] << 16);
            const device float* xk = xs + 8 * c;
            #pragma unroll
            for (uint j = 0; j < 8; ++j)
                a += ((float)((u >> (3 * j)) & 7u) - 3.5f) * f0 * xk[j];
        }
        #pragma unroll
        for (uint c = 0; c < 2; ++c) {
            const device uint8_t* bc = bits + 6 + 3 * c;
            const uint u = (uint)bc[0] | ((uint)bc[1] << 8) |
                           ((uint)bc[2] << 16);
            const device float* xk = xs + 16 + 8 * c;
            #pragma unroll
            for (uint j = 0; j < 8; ++j)
                a += ((float)((u >> (3 * j)) & 7u) - 3.5f) * f1 * xk[j];
        }
        acc += a;
    }
    return acc;
}

// Q5_K：块 170B（10B 头 + 160B 位流）；slice = 20B，每 5 字节 8 个 5-bit 值。
inline float q5k_dot(const device uint8_t* w, const device float* x,
                     uint row, uint tid, uint tgs, uint cols) {
    const device uint8_t* rowp = w + (size_t)row * ((size_t)(cols >> 8) * 170);
    float acc = 0.0f;
    for (uint s = tid; s < (cols >> 5); s += tgs) {
        const device uint8_t* blk = rowp + (size_t)(s >> 3) * 170;
        const float d = (float)*(const device half*)blk;
        const uint scb = blk[2 + (s & 7)];
        const float f0 = d * (float)(scb & 0x0f) * (1.0f / 15.5f);
        const float f1 = d * (float)(scb >> 4) * (1.0f / 15.5f);
        const device uint8_t* bits = blk + 10 + (size_t)(s & 7) * 20;
        const device float* xs = x + (size_t)s * 32;
        float a = 0.0f;
        #pragma unroll
        for (uint h = 0; h < 2; ++h) {
            const float f = h ? f1 : f0;
            const device uint8_t* bh = bits + 10 * h;
            const device float* xh = xs + 16 * h;
            #pragma unroll
            for (uint c = 0; c < 2; ++c) {
                const device uint8_t* bc = bh + 5 * c;
                const uint lo = (uint)bc[0] | ((uint)bc[1] << 8) |
                                ((uint)bc[2] << 16) | ((uint)bc[3] << 24);
                const uint b4 = bc[4];
                const device float* xk = xh + 8 * c;
                a += ((float)(lo & 31u) - 15.5f) * f * xk[0];
                a += ((float)((lo >> 5) & 31u) - 15.5f) * f * xk[1];
                a += ((float)((lo >> 10) & 31u) - 15.5f) * f * xk[2];
                a += ((float)((lo >> 15) & 31u) - 15.5f) * f * xk[3];
                a += ((float)((lo >> 20) & 31u) - 15.5f) * f * xk[4];
                a += ((float)((lo >> 25) & 31u) - 15.5f) * f * xk[5];
                a += ((float)((lo >> 30) | ((b4 & 7u) << 2)) - 15.5f) * f *
                     xk[6];
                a += ((float)(b4 >> 3) - 15.5f) * f * xk[7];
            }
        }
        acc += a;
    }
    return acc;
}

#define GEMV_KERNEL(NAME, EXPR)                                             \
kernel void NAME(const device uint8_t* w [[buffer(0)]],                     \
                 const device float* x [[buffer(1)]],                       \
                 device float* y [[buffer(2)]],                            \
                 constant uint2& dims [[buffer(3)]],                        \
                 uint row [[threadgroup_position_in_grid]],                 \
                 uint tid [[thread_position_in_threadgroup]],               \
                 uint tgs [[threads_per_threadgroup]]) {                    \
    float acc = (EXPR);                                                     \
    acc = simd_sum(acc);                                                    \
    threadgroup float partial[4];                                           \
    if ((tid & 31) == 0) partial[tid >> 5] = acc;                           \
    threadgroup_barrier(mem_flags::mem_threadgroup);                        \
    if (tid == 0) {                                                         \
        float t = 0.0f;                                                     \
        for (uint g = 0; g < (tgs >> 5); ++g) t += partial[g];              \
        y[row] = t;                                                         \
    }                                                                       \
}

#define GEMV2_KERNEL(NAME, EXPR1, EXPR2)                                    \
kernel void NAME(const device uint8_t* w1 [[buffer(0)]],                    \
                 const device uint8_t* w2 [[buffer(1)]],                    \
                 const device float* x [[buffer(2)]],                       \
                 device float* y1 [[buffer(3)]],                            \
                 device float* y2 [[buffer(4)]],                            \
                 constant uint2& dims [[buffer(5)]],                        \
                 uint row [[threadgroup_position_in_grid]],                 \
                 uint tid [[thread_position_in_threadgroup]],               \
                 uint tgs [[threads_per_threadgroup]]) {                    \
    float a1 = (EXPR1);                                                     \
    float a2 = (EXPR2);                                                     \
    a1 = simd_sum(a1);                                                      \
    a2 = simd_sum(a2);                                                      \
    threadgroup float partial[4];                                           \
    threadgroup float partial2[4];                                          \
    if ((tid & 31) == 0) {                                                  \
        partial[tid >> 5] = a1;                                             \
        partial2[tid >> 5] = a2;                                            \
    }                                                                       \
    threadgroup_barrier(mem_flags::mem_threadgroup);                        \
    if (tid == 0) {                                                         \
        float t1 = 0.0f, t2 = 0.0f;                                         \
        for (uint g = 0; g < (tgs >> 5); ++g) {                             \
            t1 += partial[g];                                               \
            t2 += partial2[g];                                              \
        }                                                                   \
        y1[row] = t1;                                                       \
        y2[row] = t2;                                                       \
    }                                                                       \
}

// f16
GEMV_KERNEL(gemv_f16, dot_f16(w, x, row, tid, tgs, dims.y))
GEMV2_KERNEL(gemv2_f16,
    dot_f16(w1, x, row, tid, tgs, dims.y),
    dot_f16(w2, x, row, tid, tgs, dims.y))

// Q8_0 / Q4_0
GEMV_KERNEL(gemv_q8_0, q8_0_dot(w, x, row, tid, tgs, dims.y))
GEMV2_KERNEL(gemv2_q8_0,
    q8_0_dot(w1, x, row, tid, tgs, dims.y),
    q8_0_dot(w2, x, row, tid, tgs, dims.y))
GEMV_KERNEL(gemv_q4_0, q4_0_dot(w, x, row, tid, tgs, dims.y))
GEMV2_KERNEL(gemv2_q4_0,
    q4_0_dot(w1, x, row, tid, tgs, dims.y),
    q4_0_dot(w2, x, row, tid, tgs, dims.y))

// Q2_K / Q3_K / Q5_K
GEMV_KERNEL(gemv_q2k, q2k_dot(w, x, row, tid, tgs, dims.y))
GEMV2_KERNEL(gemv2_q2k,
    q2k_dot(w1, x, row, tid, tgs, dims.y),
    q2k_dot(w2, x, row, tid, tgs, dims.y))
GEMV_KERNEL(gemv_q3k, q3k_dot(w, x, row, tid, tgs, dims.y))
GEMV2_KERNEL(gemv2_q3k,
    q3k_dot(w1, x, row, tid, tgs, dims.y),
    q3k_dot(w2, x, row, tid, tgs, dims.y))
GEMV_KERNEL(gemv_q5k, q5k_dot(w, x, row, tid, tgs, dims.y))
GEMV2_KERNEL(gemv2_q5k,
    q5k_dot(w1, x, row, tid, tgs, dims.y),
    q5k_dot(w2, x, row, tid, tgs, dims.y))

// Q6_K：gemv_q6k / gemv2_q6k 均为上方特化双流实现。

// Q8_K
GEMV_KERNEL(gemv_q8_k, q8_k_dot(w, x, row, tid, tgs, dims.y))
GEMV2_KERNEL(gemv2_q8_k,
    q8_k_dot(w1, x, row, tid, tgs, dims.y),
    q8_k_dot(w2, x, row, tid, tgs, dims.y))

// ---- 轻量逐元素/归一化算子（与 gemv 同队列，便于与相邻矩阵投影并入同一
// command buffer，减少 CPU↔GPU 同步次数）-------------------------------
struct RmsConst { uint n; float eps; uint plus_one; };
// y[r] = x[r] * rsqrt(mean(x^2)+eps) * (plus_one ? 1+w : w)
kernel void gpu_rmsnorm(const device float* x [[buffer(0)]],
                        const device float* w [[buffer(1)]],
                        device float* y [[buffer(2)]],
                        constant RmsConst& p [[buffer(3)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float partial[4];
    float ss = 0.0f;
    for (uint i = lid; i < p.n; i += 128) {
        const float v = x[row * p.n + i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if ((lid & 31) == 0) partial[lid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = partial[0] + partial[1] + partial[2] + partial[3];
    const float inv = rsqrt(total / (float)p.n + p.eps);
    for (uint i = lid; i < p.n; i += 128) {
        const float ww = p.plus_one ? (1.0f + w[i]) : w[i];
        y[row * p.n + i] = x[row * p.n + i] * inv * ww;
    }
}

struct AddConst { uint n; };
kernel void gpu_resadd(device float* dst [[buffer(0)]],
                       const device float* src [[buffer(1)]],
                       constant AddConst& p [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    if (i < p.n) dst[i] += src[i];
}

struct SwiConst { uint inter; };
// gu[i] = silu(gate[i]) * up[i]，gu 布局 [gate(0:inter)|up(inter:2*inter)]
kernel void gpu_swiglu(device float* gu [[buffer(0)]],
                       constant SwiConst& p [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= p.inter) return;
    const float g = gu[i];
    const float u = gu[p.inter + i];
    gu[i] = (g / (1.0f + exp(-g))) * u;
}

struct SwiGuConst { uint n; };
// 批量 SwiGLU：gate/up 分离布局，out[i] = silu(gate[i]) * up[i]
kernel void gpu_swiglu_gu(const device float* gate [[buffer(0)]],
                          const device float* up [[buffer(1)]],
                          device float* out [[buffer(2)]],
                          constant SwiGuConst& p [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + exp(-g))) * up[i];
}

struct ScaleConst { uint n; float s; };
kernel void gpu_scale(device float* x [[buffer(0)]],
                      constant ScaleConst& p [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < p.n) x[i] *= p.s;
}

struct GegluConst { uint n; uint off_b; };
// out[i] = gelu_tanh(a[i]) * b[off_b + i]
kernel void gpu_geglu(device float* o [[buffer(0)]],
                      const device float* a [[buffer(1)]],
                      const device float* b [[buffer(2)]],
                      constant GegluConst& p [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const float x = a[i];
    float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    // tanh 饱和区钳位：Metal GPU 的 tanh 实现（exp 展开）在 |inner| 较大
    // 时溢出成 inf/inf = NaN（实测 Gemma4 门控前激活 |x|>~10 即触发）。
    // 钳到 ±15 后 tanh 饱和为 ±1，数值与 CPU std::tanh 等价。
    inner = clamp(inner, -15.0f, 15.0f);
    const float gel = 0.5f * x * (1.0f + tanh(inner));
    o[i] = gel * b[p.off_b + i];
}

struct AxpyConst { uint n; float s; uint overwrite; };
// overwrite ? dst[i] = s*src[i] : dst[i] += s*src[i]
kernel void gpu_axpy(device float* dst [[buffer(0)]],
                     const device float* src [[buffer(1)]],
                     constant AxpyConst& p [[buffer(2)]],
                     uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    if (p.overwrite != 0u) dst[i] = p.s * src[i];
    else dst[i] += p.s * src[i];
}

// ---- MoE 融合专家内核 -----------------------------------------------------
// 常量布局与宿主侧 MoeGuConstC / MoeMixConstC 必须逐字段一致。
struct MoeGuConst { uint inter; uint cols; uint nk; uint row_offs[16]; };
// 每个 threadgroup 计算一个 (专家 j, 行 row)：gate = W[off+row]·x、
// up = W[off+inter+row]·x，GEGLU 后写 out[j*inter + row]。
kernel void moe_gate_up_geglu_q4k(const device uint8_t* w [[buffer(0)]],
                                  const device float* x [[buffer(1)]],
                                  device float* out [[buffer(2)]],
                                  constant MoeGuConst& p [[buffer(3)]],
                                  uint gid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_position_in_threadgroup]],
                                  uint tgs [[threads_per_threadgroup]]) {
    const uint j = gid / p.inter;
    const uint row = gid - j * p.inter;
    const uint cols = p.cols;
    const uint ns = cols >> 5;
    const size_t rowbytes = (size_t)(cols >> 8) * 138;
    const uint base = p.row_offs[j] + row;
    const device uint8_t* rg = w + (size_t)base * rowbytes;
    const device uint8_t* ru = w + (size_t)(base + p.inter) * rowbytes;
    const float inv = 1.0f / 7.5f;
    float ag = 0.0f, au = 0.0f;
    for (uint s = tid; s < ns; s += tgs) {
        ag += q4k_slice(rg, x, s, inv);
        au += q4k_slice(ru, x, s, inv);
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (tgs == 32) {
        if (tid == 0) {
            float inner =
                0.7978845608028654f * (ag + 0.044715f * ag * ag * ag);
            inner = clamp(inner, -15.0f, 15.0f);
            out[(size_t)j * p.inter + row] =
                0.5f * ag * (1.0f + tanh(inner)) * au;
        }
        return;
    }
    threadgroup float pg[4];
    threadgroup float pu[4];
    if ((tid & 31) == 0) { pg[tid >> 5] = ag; pu[tid >> 5] = au; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tg = 0.0f, tu = 0.0f;
        for (uint g = 0; g < (tgs >> 5); ++g) { tg += pg[g]; tu += pu[g]; }
        float inner = 0.7978845608028654f * (tg + 0.044715f * tg * tg * tg);
        inner = clamp(inner, -15.0f, 15.0f);
        out[(size_t)j * p.inter + row] =
            0.5f * tg * (1.0f + tanh(inner)) * tu;
    }
}

struct MoeMixConst {
    uint cols;
    uint nk;
    uint row_offs[16];
    float weights[16];
};
// 每个 threadgroup 负责一行输出：跨 top-k 专家（扁平化 block 索引）做
// Q4_0 点积并按 weights[j] 加权求和，覆盖写 out[row]。
kernel void moe_down_mix_q4_0(const device uint8_t* w [[buffer(0)]],
                              const device float* xs [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant MoeMixConst& p [[buffer(3)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint tgs [[threads_per_threadgroup]]) {
    const uint cols = p.cols;
    const uint nsb = cols >> 5;
    const uint total = p.nk * nsb;
    const size_t rowbytes = (size_t)nsb * 18;
    float acc = 0.0f;
    for (uint q = tid; q < total; q += tgs) {
        const uint j = q / nsb;
        const uint s = q - j * nsb;
        const uint wrow = p.row_offs[j] + row;
        const device uint8_t* blk =
            w + (size_t)wrow * rowbytes + (size_t)s * 18;
        const float d = (float)*(const device half*)blk;
        const device uint8_t* qs = blk + 2;
        const device float* xsj = xs + (size_t)j * cols + (size_t)s * 32;
        float a = 0.0f;
        for (uint i = 0; i < 16; ++i) {
            const uint8_t byte = qs[i];
            const float lo = (float)((int)(byte & 0x0f) - 8);
            const float hi = (float)((int)(byte >> 4) - 8);
            a += lo * xsj[2 * i] + hi * xsj[2 * i + 1];
        }
        acc += (a * d) * p.weights[j];
    }
    acc = simd_sum(acc);
    threadgroup float partial[4];
    if ((tid & 31) == 0) partial[tid >> 5] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint g = 0; g < (tgs >> 5); ++g) t += partial[g];
        out[row] = t;
    }
}

// ---- 全 GPU MoE：router top-k + 设备侧专家索引版 gate_up/down ------------
struct TopkConst { uint n; uint k; };
// 单线程：softmax(logits[n]) → 取 top-k → 重归一 × per_expert_scale。
// n <= 1024（threadgroup 暂存 probs/used，避免线程私有大数组）。
kernel void moe_router_topk(const device float* lg [[buffer(0)]],
                            const device float* exs [[buffer(1)]],
                            device float* idx [[buffer(2)]],
                            device float* wts [[buffer(3)]],
                            constant TopkConst& p [[buffer(4)]],
                            uint tid [[thread_position_in_grid]]) {
    if (tid != 0) return;
    const uint n = p.n;
    const uint k = p.k;
    threadgroup float probs[1024];
    threadgroup uchar used[1024];
    float mx = -1e30f;
    for (uint i = 0; i < n; ++i) {
        const float v = lg[i];
        if (v > mx) mx = v;
    }
    float sum = 0.0f;
    for (uint i = 0; i < n; ++i) {
        const float e = exp(lg[i] - mx);
        probs[i] = e;
        sum += e;
        used[i] = 0;
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
    for (uint i = 0; i < n; ++i) probs[i] *= inv;
    float wsum = 0.0f;
    for (uint j = 0; j < k; ++j) {
        uint best = 0;
        float bv = -1.0f;
        for (uint i = 0; i < n; ++i) {
            if (used[i] == 0 && probs[i] > bv) {
                bv = probs[i];
                best = i;
            }
        }
        used[best] = 1;
        idx[j] = (float)best;
        wts[j] = bv;   // 暂存选中概率，最后统一重归一
        wsum += bv;
    }
    if (wsum <= 0.0f) wsum = 1.0f;
    for (uint j = 0; j < k; ++j) {
        const uint e = (uint)idx[j];
        wts[j] = (wts[j] / wsum) * exs[e];
    }
}

struct MoeGuDevConst { uint inter; uint cols; uint nk; };
// 与 moe_gate_up_geglu_q4k 相同，但专家 id 由 GPU 缓冲 idx[j] 给出。
kernel void moe_gate_up_geglu_q4k_dev(
    const device uint8_t* w [[buffer(0)]],
    const device float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    const device float* idx [[buffer(3)]],
    constant MoeGuDevConst& p [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]]) {
    const uint j = gid / p.inter;
    const uint row = gid - j * p.inter;
    const uint cols = p.cols;
    const uint ns = cols >> 5;
    const size_t rowbytes = (size_t)(cols >> 8) * 138;
    const uint base = (uint)idx[j] * 2 * p.inter + row;
    const device uint8_t* rg = w + (size_t)base * rowbytes;
    const device uint8_t* ru = w + (size_t)(base + p.inter) * rowbytes;
    const float inv = 1.0f / 7.5f;
    float ag = 0.0f, au = 0.0f;
    for (uint s = tid; s < ns; s += tgs) {
        ag += q4k_slice(rg, x, s, inv);
        au += q4k_slice(ru, x, s, inv);
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (tgs == 32) {
        if (tid == 0) {
            float inner =
                0.7978845608028654f * (ag + 0.044715f * ag * ag * ag);
            inner = clamp(inner, -15.0f, 15.0f);
            out[(size_t)j * p.inter + row] =
                0.5f * ag * (1.0f + tanh(inner)) * au;
        }
        return;
    }
    threadgroup float pg[4];
    threadgroup float pu[4];
    if ((tid & 31) == 0) { pg[tid >> 5] = ag; pu[tid >> 5] = au; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tg = 0.0f, tu = 0.0f;
        for (uint g = 0; g < (tgs >> 5); ++g) { tg += pg[g]; tu += pu[g]; }
        float inner = 0.7978845608028654f * (tg + 0.044715f * tg * tg * tg);
        inner = clamp(inner, -15.0f, 15.0f);
        out[(size_t)j * p.inter + row] =
            0.5f * tg * (1.0f + tanh(inner)) * tu;
    }
}

struct MoeMixDevConst { uint cols; uint nk; uint hidden; };
// 与 moe_down_mix_q4_0 相同，但专家 id / 权重取自 GPU 缓冲。
kernel void moe_down_mix_q4_0_dev(
    const device uint8_t* w [[buffer(0)]],
    const device float* xs [[buffer(1)]],
    device float* out [[buffer(2)]],
    const device float* idx [[buffer(3)]],
    const device float* wts [[buffer(4)]],
    constant MoeMixDevConst& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]]) {
    const uint cols = p.cols;
    const uint nsb = cols >> 5;
    const uint total = p.nk * nsb;
    const size_t rowbytes = (size_t)nsb * 18;
    float acc = 0.0f;
    for (uint q = tid; q < total; q += tgs) {
        const uint j = q / nsb;
        const uint s = q - j * nsb;
        const uint wrow = (uint)idx[j] * p.hidden + row;
        const device uint8_t* blk =
            w + (size_t)wrow * rowbytes + (size_t)s * 18;
        const float d = (float)*(const device half*)blk;
        const device uint8_t* qs = blk + 2;
        const device float* xsj = xs + (size_t)j * cols + (size_t)s * 32;
        float a = 0.0f;
        for (uint i = 0; i < 16; ++i) {
            const uint8_t byte = qs[i];
            const float lo = (float)((int)(byte & 0x0f) - 8);
            const float hi = (float)((int)(byte >> 4) - 8);
            a += lo * xsj[2 * i] + hi * xsj[2 * i + 1];
        }
        acc += (a * d) * wts[j];
    }
    acc = simd_sum(acc);
    threadgroup float partial[4];
    if ((tid & 31) == 0) partial[tid >> 5] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (uint g = 0; g < (tgs >> 5); ++g) t += partial[g];
        out[row] = t;
    }
}

// ---- DeltaNetStep（线性注意力，与 gemv/逐元素算子同队列）-----------------
// D1：深度可分离因果卷积 + silu + 卷积历史移位（每通道独立）。
struct DeltaConvConst { uint C; uint kw; uint hist_rows; uint n; uint qkv_row; };
kernel void gpu_delta_conv(device float* qkv [[buffer(0)]],
                           const device float* conv_w [[buffer(1)]],
                           device float* hist [[buffer(2)]],
                           constant DeltaConvConst& p [[buffer(3)]],
                           uint ch [[thread_position_in_grid]]) {
    if (ch >= p.C) return;
    const uint C = p.C, kw = p.kw;
    const float cur = qkv[ch];
    float acc = 0.0f;
    for (uint j = 0; j < p.hist_rows; ++j)
        acc += conv_w[ch * kw + j] * hist[(size_t)j * C + ch];
    acc += conv_w[ch * kw + kw - 1] * cur;
    qkv[ch] = acc / (1.0f + exp(-acc));            // silu
    for (uint j = 0; j + 1 < p.hist_rows; ++j)
        hist[(size_t)j * C + ch] = hist[(size_t)(j + 1) * C + ch];
    if (p.hist_rows > 0)
        hist[(size_t)(p.hist_rows - 1) * C + ch] = cur;
}

// 批量卷积：每通道一个线程，按 token 顺序在自己的通道上原位推进卷积
// 历史（同一线程串行保证 qkv 原位覆盖安全，且与逐 token 内核算术顺序一致）。
kernel void gpu_delta_conv_batch(device float* qkv [[buffer(0)]],
                                 const device float* conv_w [[buffer(1)]],
                                 device float* hist [[buffer(2)]],
                                 constant DeltaConvConst& p [[buffer(3)]],
                                 uint ch [[thread_position_in_grid]]) {
    if (ch >= p.C) return;
    const uint C = p.C, kw = p.kw, hr = p.hist_rows;
    for (uint t = 0; t < p.n; ++t) {
        device float* row = qkv + (size_t)t * p.qkv_row;
        const float cur = row[ch];
        float acc = 0.0f;
        for (uint j = 0; j < hr; ++j)
            acc += conv_w[ch * kw + j] * hist[(size_t)j * C + ch];
        acc += conv_w[ch * kw + kw - 1] * cur;
        row[ch] = acc / (1.0f + exp(-acc));
        for (uint j = 0; j + 1 < hr; ++j)
            hist[(size_t)j * C + ch] = hist[(size_t)(j + 1) * C + ch];
        if (hr > 0)
            hist[(size_t)(hr - 1) * C + ch] = cur;
    }
}

// D2：每个 v-head 的 recurrent gated delta rule + gated RMSNorm * z 门。
// 每个 threadgroup 处理一个 v-head；线程负责状态矩阵的列 d（dv 维）。
// 三段严格同序（decay*S → u=(v-Sᵀk)*beta → S+=k uᵀ），与 CPU 参考对齐。
struct DeltaRecConst {
    uint nklin; uint nv; uint dk; uint dv; uint kw; float eps;
    uint a_off; uint b_off; uint z_sigmoid;
    uint n; uint qkv_row; uint z_row; uint a_row; uint b_row;
};
kernel void gpu_delta_rec(const device float* qkv [[buffer(0)]],
                          const device float* z [[buffer(1)]],
                          const device float* a [[buffer(2)]],
                          const device float* b [[buffer(3)]],
                          device float* out [[buffer(4)]],
                          device float* state [[buffer(5)]],
                          const device float* a_log [[buffer(6)]],
                          const device float* dt_bias [[buffer(7)]],
                          const device float* gnorm [[buffer(8)]],
                          constant DeltaRecConst& p [[buffer(9)]],
                          uint head [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint tgs [[threads_per_threadgroup]]) {
    if (head >= p.nv) return;
    const uint dk = p.dk, dv = p.dv, nklin = p.nklin;
    const uint rep = p.nv / nklin;
    const uint kh = head / rep;

    const device float* qp = qkv;
    const device float* kp = qkv + (size_t)nklin * dk;
    const device float* vp = qkv + (size_t)2 * nklin * dk;

    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float red[4];

    // l2norm(q) / l2norm(k)（eps 加在范数平方上，同 duma::ref::l2norm_row）
    float sq = 0.0f, sk = 0.0f;
    for (uint e = tid; e < dk; e += tgs) {
        const float qv = qp[(size_t)kh * dk + e];
        const float kv = kp[(size_t)kh * dk + e];
        sq += qv * qv;
        sk += kv * kv;
    }
    sq = simd_sum(sq);
    sk = simd_sum(sk);
    const uint ng = tgs >> 5;
    if ((tid & 31) == 0) red[tid >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_q = 0.0f;
    for (uint g = 0; g < ng; ++g) tot_q += red[g];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31) == 0) red[tid >> 5] = sk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_k = 0.0f;
    for (uint g = 0; g < ng; ++g) tot_k += red[g];

    const float inv_q = 1.0f / sqrt(tot_q + 1e-6f);
    const float inv_k = 1.0f / sqrt(tot_k + 1e-6f);
    const float qscale = rsqrt((float)dk);
    for (uint e = tid; e < dk; e += tgs) {
        sh_q[e] = qp[(size_t)kh * dk + e] * inv_q * qscale;
        sh_k[e] = kp[(size_t)kh * dk + e] * inv_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float beta = 1.0f / (1.0f + exp(-b[p.b_off + head]));
    const float a_arg = a[p.a_off + head] + dt_bias[head];
    const float sp = a_arg > 20.0f ? a_arg : log(1.0f + exp(a_arg));
    const float decay = exp(-exp(a_log[head]) * sp);

    device float* Si = state + (size_t)head * dk * dv;
    float ss = 0.0f;
    for (uint d = tid; d < dv; d += tgs) {
        float a1 = 0.0f;
        for (uint e = 0; e < dk; ++e) {
            const size_t idx = (size_t)e * dv + d;
            const float s = Si[idx] * decay;
            Si[idx] = s;
            a1 += s * sh_k[e];
        }
        const float u = (vp[(size_t)head * dv + d] - a1) * beta;
        for (uint e = 0; e < dk; ++e)
            Si[(size_t)e * dv + d] += sh_k[e] * u;
        float oh = 0.0f;
        for (uint e = 0; e < dk; ++e)
            oh += Si[(size_t)e * dv + d] * sh_q[e];
        out[(size_t)head * dv + d] = oh;
        ss += oh * oh;
    }
    ss = simd_sum(ss);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint g = 0; g < ng; ++g) tot += red[g];
    const float inv = 1.0f / sqrt(tot / (float)dv + p.eps);
    for (uint d = tid; d < dv; d += tgs) {
        const float oh = out[(size_t)head * dv + d];
        const float zv = z[(size_t)head * dv + d];
        const float zact = p.z_sigmoid ? (1.0f / (1.0f + exp(-zv)))
                                       : (zv / (1.0f + exp(-zv)));
        out[(size_t)head * dv + d] = oh * inv * gnorm[d] * zact;
    }
}

// 批量递推：每个 threadgroup 仍负责一个 v-head，但把 n 个 token 的递推在
// 同一 dispatch 内按 token 顺序推进（状态列 d 固定由同一线程负责，跨 token
// 无跨线程状态依赖；threadgroup 内 sh_q/sh_k/red 用 barrier 分段复用）。
// 算术操作顺序与逐 token 内核逐行一致。
kernel void gpu_delta_rec_batch(const device float* qkv [[buffer(0)]],
                                const device float* z [[buffer(1)]],
                                const device float* a [[buffer(2)]],
                                const device float* b [[buffer(3)]],
                                device float* out [[buffer(4)]],
                                device float* state [[buffer(5)]],
                                const device float* a_log [[buffer(6)]],
                                const device float* dt_bias [[buffer(7)]],
                                const device float* gnorm [[buffer(8)]],
                                constant DeltaRecConst& p [[buffer(9)]],
                                uint head [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]],
                                uint tgs [[threads_per_threadgroup]]) {
    if (head >= p.nv) return;
    const uint dk = p.dk, dv = p.dv, nklin = p.nklin;
    const uint rep = p.nv / nklin;
    const uint kh = head / rep;
    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    threadgroup float red[4];
    const uint ng = tgs >> 5;
    const float qscale = rsqrt((float)dk);
    device float* Si = state + (size_t)head * dk * dv;
    for (uint t = 0; t < p.n; ++t) {
        const device float* row = qkv + (size_t)t * p.qkv_row;
        const device float* qp = row;
        const device float* kp = row + (size_t)nklin * dk;
        const device float* vp = row + (size_t)2 * nklin * dk;
        const device float* zr = z + (size_t)t * p.z_row;
        const device float* ar = a + (size_t)t * p.a_row;
        const device float* br = b + (size_t)t * p.b_row;
        device float* orow = out + (size_t)t * p.z_row;
        float sq = 0.0f, sk = 0.0f;
        for (uint e = tid; e < dk; e += tgs) {
            const float qv = qp[(size_t)kh * dk + e];
            const float kv = kp[(size_t)kh * dk + e];
            sq += qv * qv;
            sk += kv * kv;
        }
        sq = simd_sum(sq);
        sk = simd_sum(sk);
        if ((tid & 31) == 0) red[tid >> 5] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_q = 0.0f;
        for (uint g = 0; g < ng; ++g) tot_q += red[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tid & 31) == 0) red[tid >> 5] = sk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_k = 0.0f;
        for (uint g = 0; g < ng; ++g) tot_k += red[g];
        const float inv_q = 1.0f / sqrt(tot_q + 1e-6f);
        const float inv_k = 1.0f / sqrt(tot_k + 1e-6f);
        for (uint e = tid; e < dk; e += tgs) {
            sh_q[e] = qp[(size_t)kh * dk + e] * inv_q * qscale;
            sh_k[e] = kp[(size_t)kh * dk + e] * inv_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float beta = 1.0f / (1.0f + exp(-br[p.b_off + head]));
        const float a_arg = ar[p.a_off + head] + dt_bias[head];
        const float sp = a_arg > 20.0f ? a_arg : log(1.0f + exp(a_arg));
        const float decay = exp(-exp(a_log[head]) * sp);
        float ss = 0.0f;
        for (uint d = tid; d < dv; d += tgs) {
            float a1 = 0.0f;
            for (uint e = 0; e < dk; ++e) {
                const size_t idx = (size_t)e * dv + d;
                const float s = Si[idx] * decay;
                Si[idx] = s;
                a1 += s * sh_k[e];
            }
            const float u = (vp[(size_t)head * dv + d] - a1) * beta;
            for (uint e = 0; e < dk; ++e)
                Si[(size_t)e * dv + d] += sh_k[e] * u;
            float oh = 0.0f;
            for (uint e = 0; e < dk; ++e)
                oh += Si[(size_t)e * dv + d] * sh_q[e];
            orow[(size_t)head * dv + d] = oh;
            ss += oh * oh;
        }
        ss = simd_sum(ss);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tid & 31) == 0) red[tid >> 5] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint g = 0; g < ng; ++g) tot += red[g];
        const float inv = 1.0f / sqrt(tot / (float)dv + p.eps);
        for (uint d = tid; d < dv; d += tgs) {
            const float oh = orow[(size_t)head * dv + d];
            const float zv = zr[(size_t)head * dv + d];
            const float zact = p.z_sigmoid ? (1.0f / (1.0f + exp(-zv)))
                                           : (zv / (1.0f + exp(-zv)));
            orow[(size_t)head * dv + d] = oh * inv * gnorm[d] * zact;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- AttentionDecode（GQA + QK-norm + RoPE + 在线 softmax + gate）--------
// 共享内存数组按 head_dim 上限 512 固定尺寸（Qwen3.5 HD=256 / Gemma4 512）。
struct AttnConst {
    uint NH; uint NK; uint HD; uint rot_half;
    float scale; float eps; float softcap;
    uint q_gate; uint plain_norm; uint v_norm; uint write_kv;
    uint lo; uint len; uint S; uint chunk;
    uint kvstride; uint qstride; uint ctx_pos;
    uint out_gate;
    // 批量 prefill（n>1）字段；单 token 内核不读取。
    uint n; uint qrow; uint kvrow; uint orow; uint ogrow; uint rope_tok;
    uint window;
};
// K0：Q 预处理（RMSNorm + RoPE）→ qh[head][HD]。
// plain_norm=true 用 *w，否则 *(1+w)；RoPE 旋转 [0,2*half)，其余维度原样保留。
kernel void gpu_attn_qprep(const device float* qbuf [[buffer(0)]],
                           const device float* q_norm_w [[buffer(1)]],
                           const device float* rope_cos [[buffer(2)]],
                           const device float* rope_sin [[buffer(3)]],
                           device float* qh [[buffer(4)]],
                           constant AttnConst& p [[buffer(5)]],
                           uint head [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint tgs [[threads_per_threadgroup]]) {
    if (head >= p.NH) return;
    const uint HD = p.HD;
    const device float* qsrc = qbuf + (size_t)head * p.qstride;
    threadgroup float sh[512];
    threadgroup float red[4];
    float ss = 0.0f;
    for (uint d = tid; d < HD; d += tgs) {
        const float v = qsrc[d];
        sh[d] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint ng = tgs >> 5;
    float tot = 0.0f;
    for (uint g = 0; g < ng; ++g) tot += red[g];
    const float inv = 1.0f / sqrt(tot / (float)HD + p.eps);
    for (uint d = tid; d < HD; d += tgs) {
        const float ww = p.plain_norm ? q_norm_w[d] : (1.0f + q_norm_w[d]);
        sh[d] = sh[d] * inv * ww;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* qout = qh + (size_t)head * HD;
    for (uint d = tid; d < p.rot_half; d += tgs) {
        const float x1 = sh[d], x2 = sh[d + p.rot_half];
        qout[d]           = x1 * rope_cos[d] - x2 * rope_sin[d];
        qout[d + p.rot_half]  = x2 * rope_cos[d] + x1 * rope_sin[d];
    }
    for (uint d = 2 * p.rot_half + tid; d < HD; d += tgs) qout[d] = sh[d];
}

// K1k：K 的 RMSNorm + RoPE，写入 k_cache 当前行第 j 个 kv 头。
// KV cache 以 fp16 存于原 f32 缓冲（4B/元素容量足够，仅用前一半），
// 读写两侧都按 half 解释，字节布局自洽；降低长上下文 KV 读带宽约一半。
kernel void gpu_attn_kwrite(const device float* kbuf [[buffer(0)]],
                            const device float* k_norm_w [[buffer(1)]],
                            const device float* rope_cos [[buffer(2)]],
                            const device float* rope_sin [[buffer(3)]],
                            device half* k_cache [[buffer(4)]],
                            constant AttnConst& p [[buffer(5)]],
                            uint j [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint tgs [[threads_per_threadgroup]]) {
    if (j >= p.NK) return;
    const uint HD = p.HD;
    const device float* kin = kbuf + (size_t)j * HD;
    device half* krow = k_cache + (size_t)p.ctx_pos * p.kvstride
                        + (size_t)j * HD;
    threadgroup float sh[512];
    threadgroup float red[4];
    float ss = 0.0f;
    for (uint d = tid; d < HD; d += tgs) {
        const float v = kin[d];
        sh[d] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint ng = tgs >> 5;
    float tot = 0.0f;
    for (uint g = 0; g < ng; ++g) tot += red[g];
    const float inv = 1.0f / sqrt(tot / (float)HD + p.eps);
    for (uint d = tid; d < HD; d += tgs) {
        const float ww = p.plain_norm ? k_norm_w[d] : (1.0f + k_norm_w[d]);
        sh[d] = sh[d] * inv * ww;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < p.rot_half; d += tgs) {
        const float x1 = sh[d], x2 = sh[d + p.rot_half];
        krow[d]          = (half)(x1 * rope_cos[d] - x2 * rope_sin[d]);
        krow[d + p.rot_half] = (half)(x2 * rope_cos[d] + x1 * rope_sin[d]);
    }
    for (uint d = 2 * p.rot_half + tid; d < HD; d += tgs)
        krow[d] = (half)sh[d];
}

// K1v：V 写入 v_cache 当前行第 j 个 kv 头（v_norm 时过无权 RMSNorm）。
kernel void gpu_attn_vwrite(const device float* vbuf [[buffer(0)]],
                            device half* v_cache [[buffer(1)]],
                            constant AttnConst& p [[buffer(2)]],
                            uint j [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint tgs [[threads_per_threadgroup]]) {
    if (j >= p.NK) return;
    const uint HD = p.HD;
    const device float* vin = vbuf + (size_t)j * HD;
    device half* vrow = v_cache + (size_t)p.ctx_pos * p.kvstride
                        + (size_t)j * HD;
    if (!p.v_norm) {
        for (uint d = tid; d < HD; d += tgs) vrow[d] = (half)vin[d];
        return;
    }
    threadgroup float shv[512];
    threadgroup float red[4];
    float sv = 0.0f;
    for (uint d = tid; d < HD; d += tgs) {
        const float v = vin[d];
        shv[d] = v;
        sv += v * v;
    }
    sv = simd_sum(sv);
    if ((tid & 31) == 0) red[tid >> 5] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint ng = tgs >> 5;
    float tot = 0.0f;
    for (uint g = 0; g < ng; ++g) tot += red[g];
    const float inv = 1.0f / sqrt(tot / (float)HD + p.eps);
    for (uint d = tid; d < HD; d += tgs) vrow[d] = (half)(shv[d] * inv);
}

// ---- 批量 prefill（n>1）注意力内核：一次 dispatch 处理全部 token --------
// 布局：qh[(t*NH + head)*HD]；Q/K/V 输入与 out 按 token 行连续（qrow/
// kvrow/orow/ogrow），RoPE 表每 token 前进 rope_tok 个 float（0 共享）。
// Kb/Qb：逐 (token, head) 线程组做 Q 预处理（RMSNorm + RoPE）。
kernel void gpu_attn_qprep_b(const device float* qbuf [[buffer(0)]],
                             const device float* q_norm_w [[buffer(1)]],
                             const device float* rope_cos [[buffer(2)]],
                             const device float* rope_sin [[buffer(3)]],
                             device float* qh [[buffer(4)]],
                             constant AttnConst& p [[buffer(5)]],
                             uint gid [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint tgs [[threads_per_threadgroup]]) {
    const uint NH = p.NH;
    const uint t = gid / NH;
    const uint head = gid - t * NH;
    if (t >= p.n || head >= NH) return;
    const uint HD = p.HD;
    const device float* qsrc =
        qbuf + (size_t)t * p.qrow + (size_t)head * p.qstride;
    const device float* rcos = rope_cos + (size_t)t * p.rope_tok;
    const device float* rsin = rope_sin + (size_t)t * p.rope_tok;
    threadgroup float sh[512];
    threadgroup float red[4];
    float ss = 0.0f;
    for (uint d = tid; d < HD; d += tgs) {
        const float v = qsrc[d];
        sh[d] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint ng = tgs >> 5;
    float tot = 0.0f;
    for (uint g = 0; g < ng; ++g) tot += red[g];
    const float inv = 1.0f / sqrt(tot / (float)HD + p.eps);
    for (uint d = tid; d < HD; d += tgs) {
        const float ww = p.plain_norm ? q_norm_w[d] : (1.0f + q_norm_w[d]);
        sh[d] = sh[d] * inv * ww;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* qout = qh + (size_t)(t * NH + head) * HD;
    for (uint d = tid; d < p.rot_half; d += tgs) {
        const float x1 = sh[d], x2 = sh[d + p.rot_half];
        qout[d] = x1 * rcos[d] - x2 * rsin[d];
        qout[d + p.rot_half] = x2 * rcos[d] + x1 * rsin[d];
    }
    for (uint d = 2 * p.rot_half + tid; d < HD; d += tgs) qout[d] = sh[d];
}

// Kb：逐 (token, kv head) 写 K cache（RMSNorm + RoPE，fp16 存）。
kernel void gpu_attn_kwrite_b(const device float* kbuf [[buffer(0)]],
                              const device float* k_norm_w [[buffer(1)]],
                              const device float* rope_cos [[buffer(2)]],
                              const device float* rope_sin [[buffer(3)]],
                              device half* k_cache [[buffer(4)]],
                              constant AttnConst& p [[buffer(5)]],
                              uint gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint tgs [[threads_per_threadgroup]]) {
    const uint NK = p.NK;
    const uint t = gid / NK;
    const uint j = gid - t * NK;
    if (t >= p.n || j >= NK) return;
    const uint HD = p.HD;
    const device float* kin = kbuf + (size_t)t * p.kvrow + (size_t)j * HD;
    device half* krow = k_cache + (size_t)(p.ctx_pos + t) * p.kvstride +
                        (size_t)j * HD;
    const device float* rcos = rope_cos + (size_t)t * p.rope_tok;
    const device float* rsin = rope_sin + (size_t)t * p.rope_tok;
    threadgroup float sh[512];
    threadgroup float red[4];
    float ss = 0.0f;
    for (uint d = tid; d < HD; d += tgs) {
        const float v = kin[d];
        sh[d] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint ng = tgs >> 5;
    float tot = 0.0f;
    for (uint g = 0; g < ng; ++g) tot += red[g];
    const float inv = 1.0f / sqrt(tot / (float)HD + p.eps);
    for (uint d = tid; d < HD; d += tgs) {
        const float ww = p.plain_norm ? k_norm_w[d] : (1.0f + k_norm_w[d]);
        sh[d] = sh[d] * inv * ww;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < p.rot_half; d += tgs) {
        const float x1 = sh[d], x2 = sh[d + p.rot_half];
        krow[d] = (half)(x1 * rcos[d] - x2 * rsin[d]);
        krow[d + p.rot_half] = (half)(x2 * rcos[d] + x1 * rsin[d]);
    }
    for (uint d = 2 * p.rot_half + tid; d < HD; d += tgs)
        krow[d] = (half)sh[d];
}

// Vb：逐 (token, kv head) 写 V cache（v_norm 时过无权 RMSNorm）。
kernel void gpu_attn_vwrite_b(const device float* vbuf [[buffer(0)]],
                              device half* v_cache [[buffer(1)]],
                              constant AttnConst& p [[buffer(2)]],
                              uint gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint tgs [[threads_per_threadgroup]]) {
    const uint NK = p.NK;
    const uint t = gid / NK;
    const uint j = gid - t * NK;
    if (t >= p.n || j >= NK) return;
    const uint HD = p.HD;
    const device float* vin = vbuf + (size_t)t * p.kvrow + (size_t)j * HD;
    device half* vrow = v_cache + (size_t)(p.ctx_pos + t) * p.kvstride +
                        (size_t)j * HD;
    if (!p.v_norm) {
        for (uint d = tid; d < HD; d += tgs) vrow[d] = (half)vin[d];
        return;
    }
    threadgroup float shv[512];
    threadgroup float red[4];
    float sv = 0.0f;
    for (uint d = tid; d < HD; d += tgs) {
        const float v = vin[d];
        shv[d] = v;
        sv += v * v;
    }
    sv = simd_sum(sv);
    if ((tid & 31) == 0) red[tid >> 5] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint ng = tgs >> 5;
    float tot = 0.0f;
    for (uint g = 0; g < ng; ++g) tot += red[g];
    const float inv = 1.0f / sqrt(tot / (float)HD + p.eps);
    for (uint d = tid; d < HD; d += tgs) vrow[d] = (half)(shv[d] * inv);
}

// 因果 prefill 打分 + 归一化 + 门控（单 simdgroup 负责一个 query head：
// 由调用方按 GQA 分组或逐 head 展开；上界严格截断到 pos_t = ctx_pos+t）。
inline void attn_prefill_one(const device float* qrow,
                             const device half* k_cache,
                             const device half* v_cache,
                             device float* orow,
                             const device float* gate,
                             uint HD, uint base_k, uint kvstride,
                             uint lo, uint hi,
                             float scale, float softcap, uint lane) {
    const uint nd = HD / 32;
    float m = -1e30f;
    float l = 0.0f;
    float o[16];
    for (uint u = 0; u < nd; ++u) o[u] = 0.0f;
    for (uint t = lo; t <= hi; ++t) {
        const device half* krow = k_cache + (size_t)t * kvstride + base_k;
        float dotp = 0.0f;
        for (uint u = 0; u < nd; ++u) {
            const uint d = lane + u * 32;
            dotp += qrow[d] * (float)krow[d];
        }
        dotp = simd_sum(dotp);
        float sc = dotp * scale;
        if (softcap > 0.0f) {
            float inner = clamp(sc / softcap, -15.0f, 15.0f);
            sc = softcap * tanh(inner);
        }
        const float new_m = max(m, sc);
        const float alpha = exp(m - new_m);
        const float w = exp(sc - new_m);
        l = l * alpha + w;
        m = new_m;
        const device half* vrow = v_cache + (size_t)t * kvstride + base_k;
        for (uint u = 0; u < nd; ++u) {
            const uint d = lane + u * 32;
            o[u] = o[u] * alpha + w * (float)vrow[d];
        }
    }
    const float inv_l = 1.0f / l;
    for (uint u = 0; u < nd; ++u) {
        const uint d = lane + u * 32;
        float v = o[u] * inv_l;
        if (gate) v = v / (1.0f + exp(-gate[d]));
        orow[d] = v;
    }
}

// 分组版：一个 threadgroup 处理一个 (token, kv-head) 下的 grp 个 query
// head（grp = NH/NK ≤ 4；每 simdgroup 一个 head），grid = n * NK。
kernel void gpu_attn_prefill_grp(const device float* qh [[buffer(0)]],
                                 const device half* k_cache [[buffer(1)]],
                                 const device half* v_cache [[buffer(2)]],
                                 const device float* qbuf [[buffer(3)]],
                                 const device float* gate_buf [[buffer(4)]],
                                 device float* out [[buffer(5)]],
                                 constant AttnConst& p [[buffer(6)]],
                                 uint gid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_position_in_threadgroup]]) {
    const uint NK = p.NK, NH = p.NH, HD = p.HD;
    const uint t = gid / NK;
    const uint gidx = gid - t * NK;
    if (t >= p.n || gidx >= NK) return;
    const uint grp = NH / NK;
    const uint sg = tid >> 5;
    if (sg >= grp) return;
    const uint head = gidx * grp + sg;
    const uint lane = tid & 31;
    const uint pos_t = p.ctx_pos + t;
    const uint T = pos_t + 1;
    uint lo = 0;
    if (p.window > 0 && T > (uint)p.window) lo = T - (uint)p.window;
    const device float* qrow = qh + (size_t)(t * NH + head) * HD;
    const device float* gate = (const device float*)0;
    if (p.q_gate)
        gate = qbuf + (size_t)t * p.qrow + (size_t)head * p.qstride + HD;
    else if (p.out_gate)
        gate = gate_buf + (size_t)t * p.ogrow + (size_t)head * HD;
    device float* orow = out + (size_t)t * p.orow + (size_t)head * HD;
    attn_prefill_one(qrow, k_cache, v_cache, orow, gate, HD, gidx * HD,
                     p.kvstride, lo, pos_t, p.scale, p.softcap, lane);
}

// 逐 head 版（grp > 4）：grid = n * NH，每 threadgroup 一个 simdgroup。
kernel void gpu_attn_prefill_head(const device float* qh [[buffer(0)]],
                                  const device half* k_cache [[buffer(1)]],
                                  const device half* v_cache [[buffer(2)]],
                                  const device float* qbuf [[buffer(3)]],
                                  const device float* gate_buf [[buffer(4)]],
                                  device float* out [[buffer(5)]],
                                  constant AttnConst& p [[buffer(6)]],
                                  uint gid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_position_in_threadgroup]]) {
    const uint NH = p.NH, HD = p.HD;
    const uint t = gid / NH;
    const uint head = gid - t * NH;
    if (t >= p.n || head >= NH) return;
    const uint grp = NH / p.NK;
    const uint gidx = head / grp;
    const uint pos_t = p.ctx_pos + t;
    const uint T = pos_t + 1;
    uint lo = 0;
    if (p.window > 0 && T > (uint)p.window) lo = T - (uint)p.window;
    const device float* qrow = qh + (size_t)(t * NH + head) * HD;
    const device float* gate = (const device float*)0;
    if (p.q_gate)
        gate = qbuf + (size_t)t * p.qrow + (size_t)head * p.qstride + HD;
    else if (p.out_gate)
        gate = gate_buf + (size_t)t * p.ogrow + (size_t)head * HD;
    device float* orow = out + (size_t)t * p.orow + (size_t)head * HD;
    attn_prefill_one(qrow, k_cache, v_cache, orow, gate, HD, gidx * HD,
                     p.kvstride, lo, pos_t, p.scale, p.softcap, tid & 31);
}

// K2：打分 + 在线 softmax（每线程组一个 simdgroup，处理一个 (head, split)）。
// 线程组内 32 线程各持有 HD/32 个分量；dot 用 simd_sum 归约。
kernel void gpu_attn_score(const device float* qh [[buffer(0)]],
                           const device half* k_cache [[buffer(1)]],
                           const device half* v_cache [[buffer(2)]],
                           device float* pm [[buffer(3)]],
                           device float* pl [[buffer(4)]],
                           device float* po [[buffer(5)]],
                           constant AttnConst& p [[buffer(6)]],
                           uint gid [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]]) {
    const uint head = gid / p.S;
    const uint split = gid % p.S;
    if (head >= p.NH) return;
    const uint HD = p.HD;
    const uint nd = HD / 32;
    const uint grp = p.NH / p.NK;
    const uint gidx = head / grp;
    const uint base_k = gidx * HD;
    const uint t0 = p.lo + split * p.chunk;
    const uint t1 = min(p.lo + (split + 1) * p.chunk, p.lo + p.len);
    if (t0 >= t1) {
        if (tid == 0) {
            pm[gid] = -1e30f;
            pl[gid] = 0.0f;
        }
        for (uint u = 0; u < nd; ++u)
            po[(size_t)gid * HD + (tid + u * 32)] = 0.0f;
        return;
    }
    const device float* qrow = qh + (size_t)head * HD;
    float m = -1e30f;
    float l = 0.0f;
    float o[16];
    for (uint u = 0; u < nd; ++u) o[u] = 0.0f;
    for (uint t = t0; t < t1; ++t) {
        const device half* krow = k_cache + (size_t)t * p.kvstride + base_k;
        float dotp = 0.0f;
        for (uint u = 0; u < nd; ++u) {
            const uint d = tid + u * 32;
            dotp += qrow[d] * (float)krow[d];
        }
        dotp = simd_sum(dotp);
        float sc = dotp * p.scale;
        if (p.softcap > 0.0f) {
            float inner = clamp(sc / p.softcap, -15.0f, 15.0f);
            sc = p.softcap * tanh(inner);
        }
        const float new_m = max(m, sc);
        const float alpha = exp(m - new_m);
        const float w = exp(sc - new_m);
        l = l * alpha + w;
        m = new_m;
        const device half* vrow = v_cache + (size_t)t * p.kvstride + base_k;
        for (uint u = 0; u < nd; ++u) {
            const uint d = tid + u * 32;
            o[u] = o[u] * alpha + w * (float)vrow[d];
        }
    }
    if (tid == 0) {
        pm[gid] = m;
        pl[gid] = l;
    }
    for (uint u = 0; u < nd; ++u) {
        const uint d = tid + u * 32;
        po[(size_t)gid * HD + d] = o[u];
    }
}

// K2（GQA 分组）：一个 threadgroup 处理一个 kv-head 下的 grp 个 query head
// （grp = NH/NK ≤ 4），threadgroup 内每个 simdgroup（32 线程）负责一个
// query head。K/V 行地址在所有 simdgroup 间相同，靠 L1 命中只从内存取
// 一次，避免逐 query head 重复搬运 KV（长上下文 decode 的主要增益）；
// 线程组大小 32*grp 保证总线程数与逐 head 版本一致。
// grid = NK * S，按 kv-head 与 split 划分；pm/pl/po 的布局仍按
// (head * S + split)，K3 combine 无需改动。
kernel void gpu_attn_score_grp(const device float* qh [[buffer(0)]],
                               const device half* k_cache [[buffer(1)]],
                               const device half* v_cache [[buffer(2)]],
                               device float* pm [[buffer(3)]],
                               device float* pl [[buffer(4)]],
                               device float* po [[buffer(5)]],
                               constant AttnConst& p [[buffer(6)]],
                               uint gid [[threadgroup_position_in_grid]],
                               uint tid [[thread_position_in_threadgroup]]) {
    const uint S = p.S;
    const uint gidx = gid / S;      // kv-head 下标
    const uint split = gid % S;
    const uint grp = p.NH / p.NK;
    const uint sg = tid >> 5;       // 本 simdgroup 负责的 query head 偏移
    if (gidx >= p.NK || sg >= grp) return;
    const uint head = gidx * grp + sg;
    const uint HD = p.HD;
    const uint nd = HD / 32;
    const uint base_k = gidx * HD;
    const uint t0 = p.lo + split * p.chunk;
    const uint t1 = min(p.lo + (split + 1) * p.chunk, p.lo + p.len);
    const uint lane = tid & 31;
    const size_t gl = (size_t)head * S + split;
    if (t0 >= t1) {
        if (lane == 0) {
            pm[gl] = -1e30f;
            pl[gl] = 0.0f;
        }
        for (uint u = 0; u < nd; ++u)
            po[gl * HD + (lane + u * 32)] = 0.0f;
        return;
    }
    const device float* qrow = qh + (size_t)head * HD;
    float m = -1e30f;
    float l = 0.0f;
    float o[16];
    for (uint u = 0; u < nd; ++u) o[u] = 0.0f;
    for (uint t = t0; t < t1; ++t) {
        const device half* krow = k_cache + (size_t)t * p.kvstride + base_k;
        float dotp = 0.0f;
        for (uint u = 0; u < nd; ++u) {
            const uint d = lane + u * 32;
            dotp += qrow[d] * (float)krow[d];
        }
        dotp = simd_sum(dotp);
        float sc = dotp * p.scale;
        if (p.softcap > 0.0f) {
            float inner = clamp(sc / p.softcap, -15.0f, 15.0f);
            sc = p.softcap * tanh(inner);
        }
        const float new_m = max(m, sc);
        const float alpha = exp(m - new_m);
        const float w = exp(sc - new_m);
        l = l * alpha + w;
        m = new_m;
        const device half* vrow = v_cache + (size_t)t * p.kvstride + base_k;
        for (uint u = 0; u < nd; ++u) {
            const uint d = lane + u * 32;
            o[u] = o[u] * alpha + w * (float)vrow[d];
        }
    }
    if (lane == 0) {
        pm[gl] = m;
        pl[gl] = l;
    }
    for (uint u = 0; u < nd; ++u) {
        const uint d = lane + u * 32;
        po[gl * HD + d] = o[u];
    }
}

// K3：合并各 split 的在线 softmax 部分解，应用 q_gate / out_gate 后写 out。
kernel void gpu_attn_combine(const device float* qbuf [[buffer(0)]],
                             const device float* pm [[buffer(1)]],
                             const device float* pl [[buffer(2)]],
                             const device float* po [[buffer(3)]],
                             device float* out [[buffer(4)]],
                             const device float* gate_buf [[buffer(5)]],
                             constant AttnConst& p [[buffer(6)]],
                             uint head [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]]) {
    if (head >= p.NH) return;
    const uint HD = p.HD;
    const uint S = p.S;
    const uint nd = HD / 32;
    float mf = -1e30f;
    for (uint s = 0; s < S; ++s) {
        const float ms = pm[(size_t)head * S + s];
        if (ms > mf) mf = ms;
    }
    float lf = 0.0f;
    for (uint s = 0; s < S; ++s) {
        const float ms = pm[(size_t)head * S + s];
        const float ls = pl[(size_t)head * S + s];
        lf += ls * exp(ms - mf);
    }
    const float inv_l = 1.0f / lf;
    const device float* gate =
        p.q_gate ? (qbuf + (size_t)head * p.qstride + HD)
                 : (p.out_gate ? gate_buf + (size_t)head * HD
                               : (const device float*)0);
    device float* orow = out + (size_t)head * HD;
    for (uint u = 0; u < nd; ++u) {
        const uint d = tid + u * 32;
        float acc = 0.0f;
        for (uint s = 0; s < S; ++s) {
            const float ms = pm[(size_t)head * S + s];
            acc += po[(size_t)(head * S + s) * HD + d] * exp(ms - mf);
        }
        float v = acc * inv_l;
        if (p.q_gate || p.out_gate) v = v / (1.0f + exp(-gate[d]));
        orow[d] = v;
    }
}

// ---- 批量量化 GEMM（prefill / batch LMHead）：Y (n, rows) = X (n, cols) @ W^T ----
// 仅支持 Q4_K(dtype=12) / Q6_K(dtype=14)（cols % 256 == 0，host 侧校验）。
// 设计：half MMA（simdgroup_matrix<half,8,8> 累加到 float 8x8）摊薄权重。
//   线程组 tile：RN=32 行 × BN=32 token（tg=128，4 simdgroup 各 8 行）；
//   K 分块 BK=128（= 每行 K 量化块的半块，4 个 32 元素 slice）：
//     1) 128 线程把 [32 行 × 128 K] 量化权重反量化成 half 写入 threadgroup
//        共享内存 Ws[32][128]（每线程 1 个 32 元素 slice）；
//     2) 同线程组把 X 的 [m × 128 K] float 转 half 并转置成 [K][token]
//        写入 Xs[128][32]（每线程 32 个连续 x 值）；
//     3) 16 个 K 步（步长 8）MMA：A(8 行×8K) 取自 Ws，B(8K×8token) 取自 Xs，
//        同一 A 复用于 4 个 8-token tile（实际 tile 数 = ceil(m/8)）；
//   K 循环结束后累加器经共享内存 Ys[32][32] 转置写回 Y[token][row]。
struct GemmConst {
    uint rows;
    uint cols;
    uint n;          // token 数（线程组按 32 向上取整 padding）
    uint nrowtiles;  // ceil(rows / 32)
    uint dtype;      // 12 = Q4_K, 14 = Q6_K, 15 = Q8_K
};

// 反量化 [32 行 × 64 K] 权重到 threadgroup half Ws（行主序 [32][64]）。
// tid 布局：r = tid >> 2（行 0..31），q = tid & 3（K 象限 0..3，每象限
// 16 个元素 = 半个 32 元素 slice，同一 scale nibble）。
inline void gemm_dequant_tile(const device uint8_t* w, uint dtype,
                              uint cols, uint rows, uint row0, uint kb,
                              uint tid, threadgroup half* Ws) {
    const uint r = tid >> 2;
    const uint q = tid & 3;
    const uint grow = row0 + r;
    const uint kbase = q * 16;
    threadgroup half* dst = Ws + r * 64 + kbase;
    if (grow >= rows) {
        for (uint e = 0; e < 16; ++e) dst[e] = half(0.0f);
        return;
    }
    // kb 按 64 递增；256 块内偏移 off ∈ {0,64,128,192}
    const uint off = kb & 255u;
    const uint slice = (off >> 5) + (q >> 1);   // 256 块内 slice 0..7
    const uint halfbit = q & 1u;                // 0: 前 16 元素 f0, 1: 后 f1
    if (dtype == 12u) {
        const device uint8_t* blk =
            w + (size_t)grow * ((size_t)(cols >> 8) * 138) +
            (size_t)(kb >> 8) * 138;
        const float d = (float)*(const device half*)blk;
        const uint scb = blk[2 + slice];
        const float f = d * (float)(halfbit ? (scb >> 4) : (scb & 0x0f)) *
                        (1.0f / 7.5f);
        const device uint8_t* bits = blk + 10 + (size_t)slice * 16 +
                                     (size_t)halfbit * 8;
        for (uint j = 0; j < 8; ++j) {
            const uint8_t byte = bits[j];
            dst[2 * j]     = half(((float)(byte & 0x0f) - 7.5f) * f);
            dst[2 * j + 1] = half(((float)(byte >> 4) - 7.5f) * f);
        }
    } else if (dtype == 14u) {
        const device uint8_t* blk =
            w + (size_t)grow * ((size_t)(cols >> 8) * 202) +
            (size_t)(kb >> 8) * 202;
        const float d = (float)*(const device half*)blk;
        const uint scb = blk[2 + slice];
        const float f = d * (float)(halfbit ? (scb >> 4) : (scb & 0x0f)) *
                        (1.0f / 31.5f);
        const device uint8_t* bits = blk + 10 + (size_t)slice * 24 +
                                     (size_t)halfbit * 12;
        uint32_t win = 0;
        int have = 0, bp = 0;
        for (uint e = 0; e < 16; ++e) {
            while (have < 6) {
                win |= (uint32_t)bits[bp++] << have;
                have += 8;
            }
            dst[e] = half(((float)(uint32_t)(win & 63u) - 31.5f) * f);
            win >>= 6;
            have -= 6;
        }
    } else {
        // Q8_K（dtype 15）：块 258B = [fp16 d | int8[256]]，每 slice 32 个 int8
        const device uint8_t* blk =
            w + (size_t)grow * ((size_t)(cols >> 8) * 258) +
            (size_t)(kb >> 8) * 258;
        const float d = (float)*(const device half*)blk;
        const device int8_t* q =
            (const device int8_t*)(blk + 2) + (size_t)slice * 32 +
            (size_t)halfbit * 16;
        for (uint e = 0; e < 16; ++e) dst[e] = half(d * (float)q[e]);
    }
}

kernel void gemm_kq(const device uint8_t* w [[buffer(0)]],
                    const device float* X [[buffer(1)]],
                    device float* Y [[buffer(2)]],
                    constant GemmConst& p [[buffer(3)]],
                    uint gid [[threadgroup_position_in_grid]],
                    uint tid [[thread_position_in_threadgroup]]) {
    const uint rt = gid % p.nrowtiles;
    const uint tt = gid / p.nrowtiles;
    const uint row0 = rt * 32;
    const uint tok0 = tt * 32;
    if (tok0 >= p.n) return;
    const uint m = min(32u, p.n - tok0);
    const uint ntiles = (m + 7u) >> 3;   // 1..4 个 8-token MMA tile

    // 共享内存 8KB（Ws 4KB + Xs 4KB）；输出阶段复用 Ws 作 float staging
    // （32x32 float = 4KB 正好等于 Ws 字节数），把 threadgroup 占用压到
    // 8KB 以提高每核可驻留线程组数、隐藏 shared/MMA 延迟。
    threadgroup half Ws[32 * 64];
    threadgroup half Xs[64 * 32];

    const uint sg = tid >> 5;            // simdgroup 0..3（每组 8 行）
    simdgroup_matrix<float, 8, 8> acc0 =
        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc1 =
        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc2 =
        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc3 =
        make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint t_ld = tid >> 2;          // 0..31 token 槽位
    const uint q_ld = tid & 3;           // K 象限 0..3（每象限 16 个元素）

    for (uint kb = 0; kb < p.cols; kb += 64) {
        gemm_dequant_tile(w, p.dtype, p.cols, p.rows, row0, kb, tid, Ws);
        {
            const uint kk = q_ld * 16;
            if (t_ld < m) {
                const device float* xs =
                    X + (size_t)(tok0 + t_ld) * p.cols + kb + kk;
                for (uint i = 0; i < 16; ++i)
                    Xs[(kk + i) * 32 + t_ld] = half(xs[i]);
            } else {
                for (uint i = 0; i < 16; ++i)
                    Xs[(kk + i) * 32 + t_ld] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint arow = sg * 8;
        #pragma unroll
        for (uint ks = 0; ks < 8; ++ks) {
            simdgroup_matrix<half, 8, 8> a;
            simdgroup_load(a, Ws + arow * 64 + ks * 8, 64);
            const uint kbase = ks * 8 * 32;
            simdgroup_matrix<half, 8, 8> b0;
            simdgroup_load(b0, Xs + kbase + 0, 32);
            simdgroup_multiply_accumulate(acc0, a, b0, acc0);
            if (ntiles >= 2) {
                simdgroup_matrix<half, 8, 8> b1;
                simdgroup_load(b1, Xs + kbase + 8, 32);
                simdgroup_multiply_accumulate(acc1, a, b1, acc1);
            }
            if (ntiles >= 3) {
                simdgroup_matrix<half, 8, 8> b2;
                simdgroup_load(b2, Xs + kbase + 16, 32);
                simdgroup_multiply_accumulate(acc2, a, b2, acc2);
            }
            if (ntiles >= 4) {
                simdgroup_matrix<half, 8, 8> b3;
                simdgroup_load(b3, Xs + kbase + 24, 32);
                simdgroup_multiply_accumulate(acc3, a, b3, acc3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 累加器 [sg*8..+8 行][jt*8..+8 token] → Ys[row][token]（行主序 [32][32]，
    // 复用 Ws 的 4KB 空间），再转置写回 Y[token][row]。
    threadgroup float* Ys = reinterpret_cast<threadgroup float*>(Ws);
    simdgroup_store(acc0, Ys + (sg * 8) * 32 + 0, 32);
    if (ntiles >= 2) simdgroup_store(acc1, Ys + (sg * 8) * 32 + 8, 32);
    if (ntiles >= 3) simdgroup_store(acc2, Ys + (sg * 8) * 32 + 16, 32);
    if (ntiles >= 4) simdgroup_store(acc3, Ys + (sg * 8) * 32 + 24, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 32 * 32; idx += 128) {
        const uint r = idx >> 5;
        const uint t = idx & 31;
        if (t < m && row0 + r < p.rows)
            Y[(size_t)(tok0 + t) * p.rows + row0 + r] = Ys[idx];
    }
}


// 多 token GEMV（fp32 累加）：2 行/组，权重块读一次与 MT 个 token 做点积。

kernel void gemv_q4k_mt2(const device uint8_t* w [[buffer(0)]],
                         const device float* x [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant uint4& dims [[buffer(3)]],
                         uint gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tgs [[threads_per_threadgroup]]) {
    const uint rows = dims.x, cols = dims.y, ns = cols >> 5;
    const size_t rowbytes = (size_t)(cols >> 8) * 138;
    const uint r0 = gid * 2, r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
    const device uint8_t* p0 = w + (size_t)r0 * rowbytes;
    const device uint8_t* p1 = w + (size_t)r1 * rowbytes;
    const float inv = 1.0f / 7.5f;
    float a0_0 = 0.0f;
    float a0_1 = 0.0f;
    float a1_0 = 0.0f;
    float a1_1 = 0.0f;
    for (uint sl = tid; sl < ns; sl += tgs) {
        const uint sub = sl & 7;
        const size_t boff = (size_t)(sl >> 3) * 138;
        const device uint8_t* b0 = p0 + boff;
        const float d0 = (float)*(const device half*)b0; const uint sc0 = b0[2+sub];
        const float f0a = d0*(float)(sc0&15u)*inv, f0b = d0*(float)(sc0>>4)*inv;
        const device uint8_t* b1 = p1 + boff;
        const float d1 = (float)*(const device half*)b1; const uint sc1 = b1[2+sub];
        const float f1a = d1*(float)(sc1&15u)*inv, f1b = d1*(float)(sc1>>4)*inv;
        const device ushort* h0 = (const device ushort*)(b0 + 10 + (size_t)sub*16);
        const device ushort* h1 = (const device ushort*)(b1 + 10 + (size_t)sub*16);
        float s0_0 = 0.0f;
        float s0_1 = 0.0f;
        float s1_0 = 0.0f;
        float s1_1 = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 8; ++g) {
            const float sca = (g < 4u) ? 1.0f : 0.0f; (void)sca;
            const uint e0 = (uint)h0[g], e1 = (uint)h1[g];
            const float sa0 = (g < 4u) ? f0a : f0b, sb0 = (g < 4u) ? f1a : f1b;
            const float4 w0v = float4((float)(e0 & 15u) - 7.5f, (float)((e0 >> 4) & 15u) - 7.5f,
                                     (float)((e0 >> 8) & 15u) - 7.5f, (float)(e0 >> 12) - 7.5f) * sa0;
            const float4 w1v = float4((float)(e1 & 15u) - 7.5f, (float)((e1 >> 4) & 15u) - 7.5f,
                                     (float)((e1 >> 8) & 15u) - 7.5f, (float)(e1 >> 12) - 7.5f) * sb0;
            const uint xo = sl * 32u + g * 4u;
            { const float4 xv = *(const device float4*)(x + xo + (uint)0 * cols);
              s0_0 += dot(w0v, xv); s1_0 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)1 * cols);
              s0_1 += dot(w0v, xv); s1_1 += dot(w1v, xv); }
        }
        a0_0 += s0_0;
        a0_1 += s0_1;
        a1_0 += s1_0;
        a1_1 += s1_1;
    }
    a0_0 = simd_sum(a0_0);
    a0_1 = simd_sum(a0_1);
    a1_0 = simd_sum(a1_0);
    a1_1 = simd_sum(a1_1);
    threadgroup float pa[8], pb[8];
    if ((tid & 31u) == 0u) {
        const uint sg = tid >> 5;
        pa[sg*2 + 0] = a0_0; pb[sg*2 + 0] = a1_0;
        pa[sg*2 + 1] = a0_1; pb[sg*2 + 1] = a1_1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 2u) {
        float ta = 0.0f, tb = 0.0f;
        for (uint g = 0; g < (tgs >> 5); ++g) { ta += pa[g*2 + tid]; tb += pb[g*2 + tid]; }
        y[(size_t)tid * rows + r0] = ta;
        if (r0 != r1) y[(size_t)tid * rows + r1] = tb;
    }
}

kernel void gemv_q4k_mt3(const device uint8_t* w [[buffer(0)]],
                         const device float* x [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant uint4& dims [[buffer(3)]],
                         uint gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tgs [[threads_per_threadgroup]]) {
    const uint rows = dims.x, cols = dims.y, ns = cols >> 5;
    const size_t rowbytes = (size_t)(cols >> 8) * 138;
    const uint r0 = gid * 2, r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
    const device uint8_t* p0 = w + (size_t)r0 * rowbytes;
    const device uint8_t* p1 = w + (size_t)r1 * rowbytes;
    const float inv = 1.0f / 7.5f;
    float a0_0 = 0.0f;
    float a0_1 = 0.0f;
    float a0_2 = 0.0f;
    float a1_0 = 0.0f;
    float a1_1 = 0.0f;
    float a1_2 = 0.0f;
    for (uint sl = tid; sl < ns; sl += tgs) {
        const uint sub = sl & 7;
        const size_t boff = (size_t)(sl >> 3) * 138;
        const device uint8_t* b0 = p0 + boff;
        const float d0 = (float)*(const device half*)b0; const uint sc0 = b0[2+sub];
        const float f0a = d0*(float)(sc0&15u)*inv, f0b = d0*(float)(sc0>>4)*inv;
        const device uint8_t* b1 = p1 + boff;
        const float d1 = (float)*(const device half*)b1; const uint sc1 = b1[2+sub];
        const float f1a = d1*(float)(sc1&15u)*inv, f1b = d1*(float)(sc1>>4)*inv;
        const device ushort* h0 = (const device ushort*)(b0 + 10 + (size_t)sub*16);
        const device ushort* h1 = (const device ushort*)(b1 + 10 + (size_t)sub*16);
        float s0_0 = 0.0f;
        float s0_1 = 0.0f;
        float s0_2 = 0.0f;
        float s1_0 = 0.0f;
        float s1_1 = 0.0f;
        float s1_2 = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 8; ++g) {
            const float sca = (g < 4u) ? 1.0f : 0.0f; (void)sca;
            const uint e0 = (uint)h0[g], e1 = (uint)h1[g];
            const float sa0 = (g < 4u) ? f0a : f0b, sb0 = (g < 4u) ? f1a : f1b;
            const float4 w0v = float4((float)(e0 & 15u) - 7.5f, (float)((e0 >> 4) & 15u) - 7.5f,
                                     (float)((e0 >> 8) & 15u) - 7.5f, (float)(e0 >> 12) - 7.5f) * sa0;
            const float4 w1v = float4((float)(e1 & 15u) - 7.5f, (float)((e1 >> 4) & 15u) - 7.5f,
                                     (float)((e1 >> 8) & 15u) - 7.5f, (float)(e1 >> 12) - 7.5f) * sb0;
            const uint xo = sl * 32u + g * 4u;
            { const float4 xv = *(const device float4*)(x + xo + (uint)0 * cols);
              s0_0 += dot(w0v, xv); s1_0 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)1 * cols);
              s0_1 += dot(w0v, xv); s1_1 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)2 * cols);
              s0_2 += dot(w0v, xv); s1_2 += dot(w1v, xv); }
        }
        a0_0 += s0_0;
        a0_1 += s0_1;
        a0_2 += s0_2;
        a1_0 += s1_0;
        a1_1 += s1_1;
        a1_2 += s1_2;
    }
    a0_0 = simd_sum(a0_0);
    a0_1 = simd_sum(a0_1);
    a0_2 = simd_sum(a0_2);
    a1_0 = simd_sum(a1_0);
    a1_1 = simd_sum(a1_1);
    a1_2 = simd_sum(a1_2);
    threadgroup float pa[12], pb[12];
    if ((tid & 31u) == 0u) {
        const uint sg = tid >> 5;
        pa[sg*3 + 0] = a0_0; pb[sg*3 + 0] = a1_0;
        pa[sg*3 + 1] = a0_1; pb[sg*3 + 1] = a1_1;
        pa[sg*3 + 2] = a0_2; pb[sg*3 + 2] = a1_2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 3u) {
        float ta = 0.0f, tb = 0.0f;
        for (uint g = 0; g < (tgs >> 5); ++g) { ta += pa[g*3 + tid]; tb += pb[g*3 + tid]; }
        y[(size_t)tid * rows + r0] = ta;
        if (r0 != r1) y[(size_t)tid * rows + r1] = tb;
    }
}

kernel void gemv_q4k_mt4(const device uint8_t* w [[buffer(0)]],
                         const device float* x [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant uint4& dims [[buffer(3)]],
                         uint gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tgs [[threads_per_threadgroup]]) {
    const uint rows = dims.x, cols = dims.y, ns = cols >> 5;
    const size_t rowbytes = (size_t)(cols >> 8) * 138;
    const uint r0 = gid * 2, r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
    const device uint8_t* p0 = w + (size_t)r0 * rowbytes;
    const device uint8_t* p1 = w + (size_t)r1 * rowbytes;
    const float inv = 1.0f / 7.5f;
    float a0_0 = 0.0f;
    float a0_1 = 0.0f;
    float a0_2 = 0.0f;
    float a0_3 = 0.0f;
    float a1_0 = 0.0f;
    float a1_1 = 0.0f;
    float a1_2 = 0.0f;
    float a1_3 = 0.0f;
    for (uint sl = tid; sl < ns; sl += tgs) {
        const uint sub = sl & 7;
        const size_t boff = (size_t)(sl >> 3) * 138;
        const device uint8_t* b0 = p0 + boff;
        const float d0 = (float)*(const device half*)b0; const uint sc0 = b0[2+sub];
        const float f0a = d0*(float)(sc0&15u)*inv, f0b = d0*(float)(sc0>>4)*inv;
        const device uint8_t* b1 = p1 + boff;
        const float d1 = (float)*(const device half*)b1; const uint sc1 = b1[2+sub];
        const float f1a = d1*(float)(sc1&15u)*inv, f1b = d1*(float)(sc1>>4)*inv;
        const device ushort* h0 = (const device ushort*)(b0 + 10 + (size_t)sub*16);
        const device ushort* h1 = (const device ushort*)(b1 + 10 + (size_t)sub*16);
        float s0_0 = 0.0f;
        float s0_1 = 0.0f;
        float s0_2 = 0.0f;
        float s0_3 = 0.0f;
        float s1_0 = 0.0f;
        float s1_1 = 0.0f;
        float s1_2 = 0.0f;
        float s1_3 = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 8; ++g) {
            const float sca = (g < 4u) ? 1.0f : 0.0f; (void)sca;
            const uint e0 = (uint)h0[g], e1 = (uint)h1[g];
            const float sa0 = (g < 4u) ? f0a : f0b, sb0 = (g < 4u) ? f1a : f1b;
            const float4 w0v = float4((float)(e0 & 15u) - 7.5f, (float)((e0 >> 4) & 15u) - 7.5f,
                                     (float)((e0 >> 8) & 15u) - 7.5f, (float)(e0 >> 12) - 7.5f) * sa0;
            const float4 w1v = float4((float)(e1 & 15u) - 7.5f, (float)((e1 >> 4) & 15u) - 7.5f,
                                     (float)((e1 >> 8) & 15u) - 7.5f, (float)(e1 >> 12) - 7.5f) * sb0;
            const uint xo = sl * 32u + g * 4u;
            { const float4 xv = *(const device float4*)(x + xo + (uint)0 * cols);
              s0_0 += dot(w0v, xv); s1_0 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)1 * cols);
              s0_1 += dot(w0v, xv); s1_1 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)2 * cols);
              s0_2 += dot(w0v, xv); s1_2 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)3 * cols);
              s0_3 += dot(w0v, xv); s1_3 += dot(w1v, xv); }
        }
        a0_0 += s0_0;
        a0_1 += s0_1;
        a0_2 += s0_2;
        a0_3 += s0_3;
        a1_0 += s1_0;
        a1_1 += s1_1;
        a1_2 += s1_2;
        a1_3 += s1_3;
    }
    a0_0 = simd_sum(a0_0);
    a0_1 = simd_sum(a0_1);
    a0_2 = simd_sum(a0_2);
    a0_3 = simd_sum(a0_3);
    a1_0 = simd_sum(a1_0);
    a1_1 = simd_sum(a1_1);
    a1_2 = simd_sum(a1_2);
    a1_3 = simd_sum(a1_3);
    threadgroup float pa[16], pb[16];
    if ((tid & 31u) == 0u) {
        const uint sg = tid >> 5;
        pa[sg*4 + 0] = a0_0; pb[sg*4 + 0] = a1_0;
        pa[sg*4 + 1] = a0_1; pb[sg*4 + 1] = a1_1;
        pa[sg*4 + 2] = a0_2; pb[sg*4 + 2] = a1_2;
        pa[sg*4 + 3] = a0_3; pb[sg*4 + 3] = a1_3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) {
        float ta = 0.0f, tb = 0.0f;
        for (uint g = 0; g < (tgs >> 5); ++g) { ta += pa[g*4 + tid]; tb += pb[g*4 + tid]; }
        y[(size_t)tid * rows + r0] = ta;
        if (r0 != r1) y[(size_t)tid * rows + r1] = tb;
    }
}

kernel void gemv_q6k_mt2(const device uint8_t* w [[buffer(0)]],
                         const device float* x [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant uint4& dims [[buffer(3)]],
                         uint gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tgs [[threads_per_threadgroup]]) {
    const uint rows = dims.x, cols = dims.y, ns = cols >> 5;
    const size_t rowbytes = (size_t)(cols >> 8) * 202;
    const uint r0 = gid * 2, r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
    const device uint8_t* p0 = w + (size_t)r0 * rowbytes;
    const device uint8_t* p1 = w + (size_t)r1 * rowbytes;
    const float inv = 1.0f / 31.5f;
    float a0_0 = 0.0f;
    float a0_1 = 0.0f;
    float a1_0 = 0.0f;
    float a1_1 = 0.0f;
    for (uint sl = tid; sl < ns; sl += tgs) {
        const uint sub = sl & 7;
        const size_t boff = (size_t)(sl >> 3) * 202;
        const device uint8_t* b0 = p0 + boff;
        const float d0 = (float)*(const device half*)b0; const uint sc0 = b0[2+sub];
        const float f0a = d0*(float)(sc0&15u)*inv, f0b = d0*(float)(sc0>>4)*inv;
        const device uint8_t* b1 = p1 + boff;
        const float d1 = (float)*(const device half*)b1; const uint sc1 = b1[2+sub];
        const float f1a = d1*(float)(sc1&15u)*inv, f1b = d1*(float)(sc1>>4)*inv;
        const device ushort* h0 = (const device ushort*)(b0 + 10 + (size_t)sub*16);
        const device ushort* h1 = (const device ushort*)(b1 + 10 + (size_t)sub*16);
        const device uint8_t* q0 = b0 + 10 + (size_t)sub*24;
        const device uint8_t* q1 = b1 + 10 + (size_t)sub*24;
        float s0_0 = 0.0f;
        float s0_1 = 0.0f;
        float s1_0 = 0.0f;
        float s1_1 = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 8; ++g) {
            const float sca = (g < 4u) ? 1.0f : 0.0f; (void)sca;
            const device uint8_t* qa = q0 + 3u*g; const device uint8_t* qb = q1 + 3u*g;
            const uint u0 = (uint)qa[0] | ((uint)qa[1] << 8) | ((uint)qa[2] << 16);
            const uint u1 = (uint)qb[0] | ((uint)qb[1] << 8) | ((uint)qb[2] << 16);
            const float sa0 = (g < 4u) ? f0a : f0b, sb0 = (g < 4u) ? f1a : f1b;
            const float4 w0v = float4((float)(u0 & 63u) - 31.5f, (float)((u0 >> 6) & 63u) - 31.5f,
                                     (float)((u0 >> 12) & 63u) - 31.5f, (float)((u0 >> 18) & 63u) - 31.5f) * sa0;
            const float4 w1v = float4((float)(u1 & 63u) - 31.5f, (float)((u1 >> 6) & 63u) - 31.5f,
                                     (float)((u1 >> 12) & 63u) - 31.5f, (float)((u1 >> 18) & 63u) - 31.5f) * sb0;
            const uint xo = sl * 32u + g * 4u;
            { const float4 xv = *(const device float4*)(x + xo + (uint)0 * cols);
              s0_0 += dot(w0v, xv); s1_0 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)1 * cols);
              s0_1 += dot(w0v, xv); s1_1 += dot(w1v, xv); }
        }
        a0_0 += s0_0;
        a0_1 += s0_1;
        a1_0 += s1_0;
        a1_1 += s1_1;
    }
    a0_0 = simd_sum(a0_0);
    a0_1 = simd_sum(a0_1);
    a1_0 = simd_sum(a1_0);
    a1_1 = simd_sum(a1_1);
    threadgroup float pa[8], pb[8];
    if ((tid & 31u) == 0u) {
        const uint sg = tid >> 5;
        pa[sg*2 + 0] = a0_0; pb[sg*2 + 0] = a1_0;
        pa[sg*2 + 1] = a0_1; pb[sg*2 + 1] = a1_1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 2u) {
        float ta = 0.0f, tb = 0.0f;
        for (uint g = 0; g < (tgs >> 5); ++g) { ta += pa[g*2 + tid]; tb += pb[g*2 + tid]; }
        y[(size_t)tid * rows + r0] = ta;
        if (r0 != r1) y[(size_t)tid * rows + r1] = tb;
    }
}

kernel void gemv_q6k_mt3(const device uint8_t* w [[buffer(0)]],
                         const device float* x [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant uint4& dims [[buffer(3)]],
                         uint gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tgs [[threads_per_threadgroup]]) {
    const uint rows = dims.x, cols = dims.y, ns = cols >> 5;
    const size_t rowbytes = (size_t)(cols >> 8) * 202;
    const uint r0 = gid * 2, r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
    const device uint8_t* p0 = w + (size_t)r0 * rowbytes;
    const device uint8_t* p1 = w + (size_t)r1 * rowbytes;
    const float inv = 1.0f / 31.5f;
    float a0_0 = 0.0f;
    float a0_1 = 0.0f;
    float a0_2 = 0.0f;
    float a1_0 = 0.0f;
    float a1_1 = 0.0f;
    float a1_2 = 0.0f;
    for (uint sl = tid; sl < ns; sl += tgs) {
        const uint sub = sl & 7;
        const size_t boff = (size_t)(sl >> 3) * 202;
        const device uint8_t* b0 = p0 + boff;
        const float d0 = (float)*(const device half*)b0; const uint sc0 = b0[2+sub];
        const float f0a = d0*(float)(sc0&15u)*inv, f0b = d0*(float)(sc0>>4)*inv;
        const device uint8_t* b1 = p1 + boff;
        const float d1 = (float)*(const device half*)b1; const uint sc1 = b1[2+sub];
        const float f1a = d1*(float)(sc1&15u)*inv, f1b = d1*(float)(sc1>>4)*inv;
        const device ushort* h0 = (const device ushort*)(b0 + 10 + (size_t)sub*16);
        const device ushort* h1 = (const device ushort*)(b1 + 10 + (size_t)sub*16);
        const device uint8_t* q0 = b0 + 10 + (size_t)sub*24;
        const device uint8_t* q1 = b1 + 10 + (size_t)sub*24;
        float s0_0 = 0.0f;
        float s0_1 = 0.0f;
        float s0_2 = 0.0f;
        float s1_0 = 0.0f;
        float s1_1 = 0.0f;
        float s1_2 = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 8; ++g) {
            const float sca = (g < 4u) ? 1.0f : 0.0f; (void)sca;
            const device uint8_t* qa = q0 + 3u*g; const device uint8_t* qb = q1 + 3u*g;
            const uint u0 = (uint)qa[0] | ((uint)qa[1] << 8) | ((uint)qa[2] << 16);
            const uint u1 = (uint)qb[0] | ((uint)qb[1] << 8) | ((uint)qb[2] << 16);
            const float sa0 = (g < 4u) ? f0a : f0b, sb0 = (g < 4u) ? f1a : f1b;
            const float4 w0v = float4((float)(u0 & 63u) - 31.5f, (float)((u0 >> 6) & 63u) - 31.5f,
                                     (float)((u0 >> 12) & 63u) - 31.5f, (float)((u0 >> 18) & 63u) - 31.5f) * sa0;
            const float4 w1v = float4((float)(u1 & 63u) - 31.5f, (float)((u1 >> 6) & 63u) - 31.5f,
                                     (float)((u1 >> 12) & 63u) - 31.5f, (float)((u1 >> 18) & 63u) - 31.5f) * sb0;
            const uint xo = sl * 32u + g * 4u;
            { const float4 xv = *(const device float4*)(x + xo + (uint)0 * cols);
              s0_0 += dot(w0v, xv); s1_0 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)1 * cols);
              s0_1 += dot(w0v, xv); s1_1 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)2 * cols);
              s0_2 += dot(w0v, xv); s1_2 += dot(w1v, xv); }
        }
        a0_0 += s0_0;
        a0_1 += s0_1;
        a0_2 += s0_2;
        a1_0 += s1_0;
        a1_1 += s1_1;
        a1_2 += s1_2;
    }
    a0_0 = simd_sum(a0_0);
    a0_1 = simd_sum(a0_1);
    a0_2 = simd_sum(a0_2);
    a1_0 = simd_sum(a1_0);
    a1_1 = simd_sum(a1_1);
    a1_2 = simd_sum(a1_2);
    threadgroup float pa[12], pb[12];
    if ((tid & 31u) == 0u) {
        const uint sg = tid >> 5;
        pa[sg*3 + 0] = a0_0; pb[sg*3 + 0] = a1_0;
        pa[sg*3 + 1] = a0_1; pb[sg*3 + 1] = a1_1;
        pa[sg*3 + 2] = a0_2; pb[sg*3 + 2] = a1_2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 3u) {
        float ta = 0.0f, tb = 0.0f;
        for (uint g = 0; g < (tgs >> 5); ++g) { ta += pa[g*3 + tid]; tb += pb[g*3 + tid]; }
        y[(size_t)tid * rows + r0] = ta;
        if (r0 != r1) y[(size_t)tid * rows + r1] = tb;
    }
}

kernel void gemv_q6k_mt4(const device uint8_t* w [[buffer(0)]],
                         const device float* x [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant uint4& dims [[buffer(3)]],
                         uint gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tgs [[threads_per_threadgroup]]) {
    const uint rows = dims.x, cols = dims.y, ns = cols >> 5;
    const size_t rowbytes = (size_t)(cols >> 8) * 202;
    const uint r0 = gid * 2, r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
    const device uint8_t* p0 = w + (size_t)r0 * rowbytes;
    const device uint8_t* p1 = w + (size_t)r1 * rowbytes;
    const float inv = 1.0f / 31.5f;
    float a0_0 = 0.0f;
    float a0_1 = 0.0f;
    float a0_2 = 0.0f;
    float a0_3 = 0.0f;
    float a1_0 = 0.0f;
    float a1_1 = 0.0f;
    float a1_2 = 0.0f;
    float a1_3 = 0.0f;
    for (uint sl = tid; sl < ns; sl += tgs) {
        const uint sub = sl & 7;
        const size_t boff = (size_t)(sl >> 3) * 202;
        const device uint8_t* b0 = p0 + boff;
        const float d0 = (float)*(const device half*)b0; const uint sc0 = b0[2+sub];
        const float f0a = d0*(float)(sc0&15u)*inv, f0b = d0*(float)(sc0>>4)*inv;
        const device uint8_t* b1 = p1 + boff;
        const float d1 = (float)*(const device half*)b1; const uint sc1 = b1[2+sub];
        const float f1a = d1*(float)(sc1&15u)*inv, f1b = d1*(float)(sc1>>4)*inv;
        const device ushort* h0 = (const device ushort*)(b0 + 10 + (size_t)sub*16);
        const device ushort* h1 = (const device ushort*)(b1 + 10 + (size_t)sub*16);
        const device uint8_t* q0 = b0 + 10 + (size_t)sub*24;
        const device uint8_t* q1 = b1 + 10 + (size_t)sub*24;
        float s0_0 = 0.0f;
        float s0_1 = 0.0f;
        float s0_2 = 0.0f;
        float s0_3 = 0.0f;
        float s1_0 = 0.0f;
        float s1_1 = 0.0f;
        float s1_2 = 0.0f;
        float s1_3 = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 8; ++g) {
            const float sca = (g < 4u) ? 1.0f : 0.0f; (void)sca;
            const device uint8_t* qa = q0 + 3u*g; const device uint8_t* qb = q1 + 3u*g;
            const uint u0 = (uint)qa[0] | ((uint)qa[1] << 8) | ((uint)qa[2] << 16);
            const uint u1 = (uint)qb[0] | ((uint)qb[1] << 8) | ((uint)qb[2] << 16);
            const float sa0 = (g < 4u) ? f0a : f0b, sb0 = (g < 4u) ? f1a : f1b;
            const float4 w0v = float4((float)(u0 & 63u) - 31.5f, (float)((u0 >> 6) & 63u) - 31.5f,
                                     (float)((u0 >> 12) & 63u) - 31.5f, (float)((u0 >> 18) & 63u) - 31.5f) * sa0;
            const float4 w1v = float4((float)(u1 & 63u) - 31.5f, (float)((u1 >> 6) & 63u) - 31.5f,
                                     (float)((u1 >> 12) & 63u) - 31.5f, (float)((u1 >> 18) & 63u) - 31.5f) * sb0;
            const uint xo = sl * 32u + g * 4u;
            { const float4 xv = *(const device float4*)(x + xo + (uint)0 * cols);
              s0_0 += dot(w0v, xv); s1_0 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)1 * cols);
              s0_1 += dot(w0v, xv); s1_1 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)2 * cols);
              s0_2 += dot(w0v, xv); s1_2 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)3 * cols);
              s0_3 += dot(w0v, xv); s1_3 += dot(w1v, xv); }
        }
        a0_0 += s0_0;
        a0_1 += s0_1;
        a0_2 += s0_2;
        a0_3 += s0_3;
        a1_0 += s1_0;
        a1_1 += s1_1;
        a1_2 += s1_2;
        a1_3 += s1_3;
    }
    a0_0 = simd_sum(a0_0);
    a0_1 = simd_sum(a0_1);
    a0_2 = simd_sum(a0_2);
    a0_3 = simd_sum(a0_3);
    a1_0 = simd_sum(a1_0);
    a1_1 = simd_sum(a1_1);
    a1_2 = simd_sum(a1_2);
    a1_3 = simd_sum(a1_3);
    threadgroup float pa[16], pb[16];
    if ((tid & 31u) == 0u) {
        const uint sg = tid >> 5;
        pa[sg*4 + 0] = a0_0; pb[sg*4 + 0] = a1_0;
        pa[sg*4 + 1] = a0_1; pb[sg*4 + 1] = a1_1;
        pa[sg*4 + 2] = a0_2; pb[sg*4 + 2] = a1_2;
        pa[sg*4 + 3] = a0_3; pb[sg*4 + 3] = a1_3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) {
        float ta = 0.0f, tb = 0.0f;
        for (uint g = 0; g < (tgs >> 5); ++g) { ta += pa[g*4 + tid]; tb += pb[g*4 + tid]; }
        y[(size_t)tid * rows + r0] = ta;
        if (r0 != r1) y[(size_t)tid * rows + r1] = tb;
    }
}

// Q8_0 MT4 S4（4 lanes 协作一个 32 元素 slice：每 lane 仅解 2 组 4 个 int8，
// 经 2B 对齐 ushort 读取）。实测在 drafter 各形状比原 MT4 快 1.5–3 倍。
kernel void gemv_q8_0_mt4_s4(const device uint8_t* w [[buffer(0)]],
                             const device float* x [[buffer(1)]],
                             device float* y [[buffer(2)]],
                             constant uint4& dims [[buffer(3)]],
                             uint gid [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint tgs [[threads_per_threadgroup]]) {
    const uint rows = dims.x, cols = dims.y, ns = cols >> 5;
    const size_t rowbytes = (size_t)ns * 34u;
    const uint r0 = gid * 2, r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
    const uint l = tid & 3u;
    float a00=0.0f, a01=0.0f, a02=0.0f, a03=0.0f;
    float a10=0.0f, a11=0.0f, a12=0.0f, a13=0.0f;
    const uint step = tgs >> 2;
    for (uint sl = (tid >> 2); sl < ns; sl += step) {
        const device uint8_t* b0 = w + (size_t)r0 * rowbytes + (size_t)sl * 34u;
        const device uint8_t* b1 = w + (size_t)r1 * rowbytes + (size_t)sl * 34u;
        const float d0 = (float)*(const device half*)b0;
        const float d1 = (float)*(const device half*)b1;
        const device ushort* h0 = (const device ushort*)(b0 + 2u + l*8u);
        const device ushort* h1 = (const device ushort*)(b1 + 2u + l*8u);
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            const uint u00 = (uint)h0[j*2], u01 = (uint)h0[j*2+1];
            const uint u10 = (uint)h1[j*2], u11 = (uint)h1[j*2+1];
            const float4 w0 = float4((float)(int)(char)(u00 & 0xFFu), (float)(int)(char)(u00 >> 8),
                                     (float)(int)(char)(u01 & 0xFFu), (float)(int)(char)(u01 >> 8)) * d0;
            const float4 w1 = float4((float)(int)(char)(u10 & 0xFFu), (float)(int)(char)(u10 >> 8),
                                     (float)(int)(char)(u11 & 0xFFu), (float)(int)(char)(u11 >> 8)) * d1;
            const uint xo = sl*32u + (l*2u + j)*4u;
            const float4 x0 = *(const device float4*)(x + xo);
            const float4 x1 = *(const device float4*)(x + xo + cols);
            const float4 x2 = *(const device float4*)(x + xo + 2u*cols);
            const float4 x3 = *(const device float4*)(x + xo + 3u*cols);
            a00 += dot(w0,x0); a10 += dot(w1,x0); a01 += dot(w0,x1); a11 += dot(w1,x1);
            a02 += dot(w0,x2); a12 += dot(w1,x2); a03 += dot(w0,x3); a13 += dot(w1,x3);
        }
    }
    a00=simd_sum(a00); a01=simd_sum(a01); a02=simd_sum(a02); a03=simd_sum(a03);
    a10=simd_sum(a10); a11=simd_sum(a11); a12=simd_sum(a12); a13=simd_sum(a13);
    threadgroup float pa[64], pb[64];
    if ((tid & 31u) == 0u) {
        const uint s = (tid >> 5) * 4u;
        pa[s+0]=a00; pa[s+1]=a01; pa[s+2]=a02; pa[s+3]=a03;
        pb[s+0]=a10; pb[s+1]=a11; pb[s+2]=a12; pb[s+3]=a13;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nsg = tgs >> 5;
    if (tid < 4u) {
        float ta=0.0f, tb=0.0f;
        for (uint j=0; j<nsg; ++j) { ta += pa[j*4+tid]; tb += pb[j*4+tid]; }
        y[(size_t)tid*rows + r0] = ta;
        if (r0 != r1) y[(size_t)tid*rows + r1] = tb;
    }
}

// Q4_K MT4（4 lanes 协作一个 32 元素 slice：每 lane 仅解 2 个 ushort=4 组中的 2 组，
// 减半单线程展开长度与寄存器压力；实测比 1 lane 全展开 MT4 快约 25–35%）。
kernel void gemv_q4k_mt4_s4(const device uint8_t* w [[buffer(0)]],
                            const device float* x [[buffer(1)]],
                            device float* y [[buffer(2)]],
                            constant uint4& dims [[buffer(3)]],
                            uint gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint tgs [[threads_per_threadgroup]]) {
    const uint rows = dims.x, cols = dims.y, ns = cols >> 5;
    const size_t rowbytes = (size_t)(cols >> 8) * 138;
    const uint r0 = gid * 2, r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
    const uint l = tid & 3u;
    const uint gb = l * 2u;
    const float inv = 1.0f / 7.5f;
    float a00=0.0f, a01=0.0f, a02=0.0f, a03=0.0f;
    float a10=0.0f, a11=0.0f, a12=0.0f, a13=0.0f;
    const uint step = tgs >> 2;
    for (uint sl = (tid >> 2); sl < ns; sl += step) {
        const uint sub = sl & 7u;
        const size_t boff = (size_t)(sl >> 3) * 138;
        const device uint8_t* b0 = w + (size_t)r0 * rowbytes + boff;
        const device uint8_t* b1 = w + (size_t)r1 * rowbytes + boff;
        const float d0 = (float)*(const device half*)b0; const uint sc0 = b0[2+sub];
        const float d1 = (float)*(const device half*)b1; const uint sc1 = b1[2+sub];
        const float sa0 = (gb < 4u) ? (d0*(float)(sc0&15u)*inv) : (d0*(float)(sc0>>4)*inv);
        const float sa1 = (gb < 4u) ? (d1*(float)(sc1&15u)*inv) : (d1*(float)(sc1>>4)*inv);
        const device ushort* h0 = (const device ushort*)(b0 + 10u + sub*16u + l*4u);
        const device ushort* h1 = (const device ushort*)(b1 + 10u + sub*16u + l*4u);
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            const uint e0 = (uint)h0[j], e1 = (uint)h1[j];
            const float4 w0 = float4((float)(e0 & 15u) - 7.5f, (float)((e0 >> 4) & 15u) - 7.5f,
                                     (float)((e0 >> 8) & 15u) - 7.5f, (float)(e0 >> 12) - 7.5f) * sa0;
            const float4 w1 = float4((float)(e1 & 15u) - 7.5f, (float)((e1 >> 4) & 15u) - 7.5f,
                                     (float)((e1 >> 8) & 15u) - 7.5f, (float)(e1 >> 12) - 7.5f) * sa1;
            const uint xo = sl * 32u + (gb + j) * 4u;
            const float4 x0 = *(const device float4*)(x + xo);
            const float4 x1 = *(const device float4*)(x + xo + cols);
            const float4 x2 = *(const device float4*)(x + xo + 2u*cols);
            const float4 x3 = *(const device float4*)(x + xo + 3u*cols);
            a00 += dot(w0, x0); a10 += dot(w1, x0);
            a01 += dot(w0, x1); a11 += dot(w1, x1);
            a02 += dot(w0, x2); a12 += dot(w1, x2);
            a03 += dot(w0, x3); a13 += dot(w1, x3);
        }
    }
    a00=simd_sum(a00); a01=simd_sum(a01); a02=simd_sum(a02); a03=simd_sum(a03);
    a10=simd_sum(a10); a11=simd_sum(a11); a12=simd_sum(a12); a13=simd_sum(a13);
    threadgroup float pa[64], pb[64];
    if ((tid & 31u) == 0u) {
        const uint s = (tid >> 5) * 4u;
        pa[s+0]=a00; pa[s+1]=a01; pa[s+2]=a02; pa[s+3]=a03;
        pb[s+0]=a10; pb[s+1]=a11; pb[s+2]=a12; pb[s+3]=a13;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nsg = tgs >> 5;
    if (tid < 4u) {
        float ta=0.0f, tb=0.0f;
        for (uint j=0; j<nsg; ++j) { ta += pa[j*4+tid]; tb += pb[j*4+tid]; }
        y[(size_t)tid*rows + r0] = ta;
        if (r0 != r1) y[(size_t)tid*rows + r1] = tb;
    }
}

// Q6_K 宽 K 维度 MT4（8 lanes 协作一个 32 元素 slice：每 lane 仅解 1 组 4 个权重，
// 避免单线程 8 组全展开在宽 K 下掉速至 ~96GB/s；tg=256 单趟可达 ~216GB/s，
// 优于 2 趟 MT2 的 ~150GB/s 有效带宽）。
kernel void gemv_q6k_mt4_s8(const device uint8_t* w [[buffer(0)]],
                            const device float* x [[buffer(1)]],
                            device float* y [[buffer(2)]],
                            constant uint4& dims [[buffer(3)]],
                            uint gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint tgs [[threads_per_threadgroup]]) {
    const uint rows = dims.x, cols = dims.y, ns = cols >> 5;
    const size_t rowbytes = (size_t)(cols >> 8) * 202;
    const uint r0 = gid * 2, r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
    const uint g = tid & 7u;
    const uint dbase = g * 4u;
    const float inv = 1.0f / 31.5f;
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    const uint step = tgs >> 3;
    for (uint sl = (tid >> 3); sl < ns; sl += step) {
        const uint sub = sl & 7u;
        const size_t boff = (size_t)(sl >> 3) * 202;
        const device uint8_t* b0 = w + (size_t)r0 * rowbytes + boff;
        const device uint8_t* b1 = w + (size_t)r1 * rowbytes + boff;
        const float d0 = (float)*(const device half*)b0;
        const float d1 = (float)*(const device half*)b1;
        const uint sc0 = b0[2u + sub];
        const uint sc1 = b1[2u + sub];
        const device uint8_t* p0 = b0 + 10u + sub*24u + g*3u;
        const device uint8_t* p1 = b1 + 10u + sub*24u + g*3u;
        const uint u0 = (uint)p0[0] | ((uint)p0[1] << 8) | ((uint)p0[2] << 16);
        const uint u1 = (uint)p1[0] | ((uint)p1[1] << 8) | ((uint)p1[2] << 16);
        const float sa0 = (g < 4u) ? (d0*(float)(sc0&15u)*inv) : (d0*(float)(sc0>>4)*inv);
        const float sa1 = (g < 4u) ? (d1*(float)(sc1&15u)*inv) : (d1*(float)(sc1>>4)*inv);
        const float4 w0 = float4((float)(u0 & 63u) - 31.5f, (float)((u0 >> 6) & 63u) - 31.5f,
                                 (float)((u0 >> 12) & 63u) - 31.5f, (float)((u0 >> 18) & 63u) - 31.5f) * sa0;
        const float4 w1 = float4((float)(u1 & 63u) - 31.5f, (float)((u1 >> 6) & 63u) - 31.5f,
                                 (float)((u1 >> 12) & 63u) - 31.5f, (float)((u1 >> 18) & 63u) - 31.5f) * sa1;
        const uint xo = sl * 32u + dbase;
        const float4 x0 = *(const device float4*)(x + xo);
        const float4 x1 = *(const device float4*)(x + xo + cols);
        const float4 x2 = *(const device float4*)(x + xo + 2u*cols);
        const float4 x3 = *(const device float4*)(x + xo + 3u*cols);
        a00 += dot(w0, x0); a10 += dot(w1, x0);
        a01 += dot(w0, x1); a11 += dot(w1, x1);
        a02 += dot(w0, x2); a12 += dot(w1, x2);
        a03 += dot(w0, x3); a13 += dot(w1, x3);
    }
    a00 = simd_sum(a00); a01 = simd_sum(a01); a02 = simd_sum(a02); a03 = simd_sum(a03);
    a10 = simd_sum(a10); a11 = simd_sum(a11); a12 = simd_sum(a12); a13 = simd_sum(a13);
    threadgroup float pa[64], pb[64];
    if ((tid & 31u) == 0u) {
        const uint s = (tid >> 5) * 4u;
        pa[s+0] = a00; pa[s+1] = a01; pa[s+2] = a02; pa[s+3] = a03;
        pb[s+0] = a10; pb[s+1] = a11; pb[s+2] = a12; pb[s+3] = a13;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nsg = tgs >> 5;
    if (tid < 4u) {
        float ta = 0.0f, tb = 0.0f;
        for (uint j = 0; j < nsg; ++j) { ta += pa[j*4 + tid]; tb += pb[j*4 + tid]; }
        y[(size_t)tid * rows + r0] = ta;
        if (r0 != r1) y[(size_t)tid * rows + r1] = tb;
    }
}

// 多 token GEMV Q8_0（dtype 8，块 34B = fp16 d + 32×int8）：2 行/组，fp32 累加。
kernel void gemv_q8_0_mt2(const device uint8_t* w [[buffer(0)]],
                         const device float* x [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant uint4& dims [[buffer(3)]],
                         uint gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tgs [[threads_per_threadgroup]]) {
    const uint rows = dims.x, cols = dims.y, ns = cols >> 5;
    const size_t rowbytes = (size_t)ns * 34;
    const uint r0 = gid * 2, r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
    const device uint8_t* p0 = w + (size_t)r0 * rowbytes;
    const device uint8_t* p1 = w + (size_t)r1 * rowbytes;
    float a0_0 = 0.0f;
    float a0_1 = 0.0f;
    float a1_0 = 0.0f;
    float a1_1 = 0.0f;
    for (uint sl = tid; sl < ns; sl += tgs) {
        const size_t boff = (size_t)sl * 34;
        const device uint8_t* b0 = p0 + boff;
        const device uint8_t* b1 = p1 + boff;
        const float d0 = (float)*(const device half*)b0;
        const float d1 = (float)*(const device half*)b1;
        const device int8_t* q0 = (const device int8_t*)(b0 + 2);
        const device int8_t* q1 = (const device int8_t*)(b1 + 2);
        float s0_0 = 0.0f;
        float s0_1 = 0.0f;
        float s1_0 = 0.0f;
        float s1_1 = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 8; ++g) {
            const float4 w0v = float4((float)q0[4*g+0], (float)q0[4*g+1], (float)q0[4*g+2], (float)q0[4*g+3]) * d0;
            const float4 w1v = float4((float)q1[4*g+0], (float)q1[4*g+1], (float)q1[4*g+2], (float)q1[4*g+3]) * d1;
            const uint xo = sl * 32u + g * 4u;
            { const float4 xv = *(const device float4*)(x + xo + (uint)0 * cols);
              s0_0 += dot(w0v, xv); s1_0 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)1 * cols);
              s0_1 += dot(w0v, xv); s1_1 += dot(w1v, xv); }
        }
        a0_0 += s0_0;
        a0_1 += s0_1;
        a1_0 += s1_0;
        a1_1 += s1_1;
    }
    a0_0 = simd_sum(a0_0);
    a0_1 = simd_sum(a0_1);
    a1_0 = simd_sum(a1_0);
    a1_1 = simd_sum(a1_1);
    threadgroup float pa[64], pb[64];
    if ((tid & 31u) == 0u) {
        const uint sg = tid >> 5;
        pa[sg*2 + 0] = a0_0; pb[sg*2 + 0] = a1_0;
        pa[sg*2 + 1] = a0_1; pb[sg*2 + 1] = a1_1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 2u) {
        float ta = 0.0f, tb = 0.0f;
        for (uint g = 0; g < (tgs >> 5); ++g) { ta += pa[g*2 + tid]; tb += pb[g*2 + tid]; }
        y[(size_t)tid * rows + r0] = ta;
        if (r0 != r1) y[(size_t)tid * rows + r1] = tb;
    }
}
kernel void gemv_q8_0_mt3(const device uint8_t* w [[buffer(0)]],
                         const device float* x [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant uint4& dims [[buffer(3)]],
                         uint gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tgs [[threads_per_threadgroup]]) {
    const uint rows = dims.x, cols = dims.y, ns = cols >> 5;
    const size_t rowbytes = (size_t)ns * 34;
    const uint r0 = gid * 2, r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
    const device uint8_t* p0 = w + (size_t)r0 * rowbytes;
    const device uint8_t* p1 = w + (size_t)r1 * rowbytes;
    float a0_0 = 0.0f;
    float a0_1 = 0.0f;
    float a0_2 = 0.0f;
    float a1_0 = 0.0f;
    float a1_1 = 0.0f;
    float a1_2 = 0.0f;
    for (uint sl = tid; sl < ns; sl += tgs) {
        const size_t boff = (size_t)sl * 34;
        const device uint8_t* b0 = p0 + boff;
        const device uint8_t* b1 = p1 + boff;
        const float d0 = (float)*(const device half*)b0;
        const float d1 = (float)*(const device half*)b1;
        const device int8_t* q0 = (const device int8_t*)(b0 + 2);
        const device int8_t* q1 = (const device int8_t*)(b1 + 2);
        float s0_0 = 0.0f;
        float s0_1 = 0.0f;
        float s0_2 = 0.0f;
        float s1_0 = 0.0f;
        float s1_1 = 0.0f;
        float s1_2 = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 8; ++g) {
            const float4 w0v = float4((float)q0[4*g+0], (float)q0[4*g+1], (float)q0[4*g+2], (float)q0[4*g+3]) * d0;
            const float4 w1v = float4((float)q1[4*g+0], (float)q1[4*g+1], (float)q1[4*g+2], (float)q1[4*g+3]) * d1;
            const uint xo = sl * 32u + g * 4u;
            { const float4 xv = *(const device float4*)(x + xo + (uint)0 * cols);
              s0_0 += dot(w0v, xv); s1_0 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)1 * cols);
              s0_1 += dot(w0v, xv); s1_1 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)2 * cols);
              s0_2 += dot(w0v, xv); s1_2 += dot(w1v, xv); }
        }
        a0_0 += s0_0;
        a0_1 += s0_1;
        a0_2 += s0_2;
        a1_0 += s1_0;
        a1_1 += s1_1;
        a1_2 += s1_2;
    }
    a0_0 = simd_sum(a0_0);
    a0_1 = simd_sum(a0_1);
    a0_2 = simd_sum(a0_2);
    a1_0 = simd_sum(a1_0);
    a1_1 = simd_sum(a1_1);
    a1_2 = simd_sum(a1_2);
    threadgroup float pa[96], pb[96];
    if ((tid & 31u) == 0u) {
        const uint sg = tid >> 5;
        pa[sg*3 + 0] = a0_0; pb[sg*3 + 0] = a1_0;
        pa[sg*3 + 1] = a0_1; pb[sg*3 + 1] = a1_1;
        pa[sg*3 + 2] = a0_2; pb[sg*3 + 2] = a1_2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 3u) {
        float ta = 0.0f, tb = 0.0f;
        for (uint g = 0; g < (tgs >> 5); ++g) { ta += pa[g*3 + tid]; tb += pb[g*3 + tid]; }
        y[(size_t)tid * rows + r0] = ta;
        if (r0 != r1) y[(size_t)tid * rows + r1] = tb;
    }
}
kernel void gemv_q8_0_mt4(const device uint8_t* w [[buffer(0)]],
                         const device float* x [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant uint4& dims [[buffer(3)]],
                         uint gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint tgs [[threads_per_threadgroup]]) {
    const uint rows = dims.x, cols = dims.y, ns = cols >> 5;
    const size_t rowbytes = (size_t)ns * 34;
    const uint r0 = gid * 2, r1 = (r0 + 1 < rows) ? (r0 + 1) : r0;
    const device uint8_t* p0 = w + (size_t)r0 * rowbytes;
    const device uint8_t* p1 = w + (size_t)r1 * rowbytes;
    float a0_0 = 0.0f;
    float a0_1 = 0.0f;
    float a0_2 = 0.0f;
    float a0_3 = 0.0f;
    float a1_0 = 0.0f;
    float a1_1 = 0.0f;
    float a1_2 = 0.0f;
    float a1_3 = 0.0f;
    for (uint sl = tid; sl < ns; sl += tgs) {
        const size_t boff = (size_t)sl * 34;
        const device uint8_t* b0 = p0 + boff;
        const device uint8_t* b1 = p1 + boff;
        const float d0 = (float)*(const device half*)b0;
        const float d1 = (float)*(const device half*)b1;
        const device int8_t* q0 = (const device int8_t*)(b0 + 2);
        const device int8_t* q1 = (const device int8_t*)(b1 + 2);
        float s0_0 = 0.0f;
        float s0_1 = 0.0f;
        float s0_2 = 0.0f;
        float s0_3 = 0.0f;
        float s1_0 = 0.0f;
        float s1_1 = 0.0f;
        float s1_2 = 0.0f;
        float s1_3 = 0.0f;
        #pragma unroll
        for (uint g = 0; g < 8; ++g) {
            const float4 w0v = float4((float)q0[4*g+0], (float)q0[4*g+1], (float)q0[4*g+2], (float)q0[4*g+3]) * d0;
            const float4 w1v = float4((float)q1[4*g+0], (float)q1[4*g+1], (float)q1[4*g+2], (float)q1[4*g+3]) * d1;
            const uint xo = sl * 32u + g * 4u;
            { const float4 xv = *(const device float4*)(x + xo + (uint)0 * cols);
              s0_0 += dot(w0v, xv); s1_0 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)1 * cols);
              s0_1 += dot(w0v, xv); s1_1 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)2 * cols);
              s0_2 += dot(w0v, xv); s1_2 += dot(w1v, xv); }
            { const float4 xv = *(const device float4*)(x + xo + (uint)3 * cols);
              s0_3 += dot(w0v, xv); s1_3 += dot(w1v, xv); }
        }
        a0_0 += s0_0;
        a0_1 += s0_1;
        a0_2 += s0_2;
        a0_3 += s0_3;
        a1_0 += s1_0;
        a1_1 += s1_1;
        a1_2 += s1_2;
        a1_3 += s1_3;
    }
    a0_0 = simd_sum(a0_0);
    a0_1 = simd_sum(a0_1);
    a0_2 = simd_sum(a0_2);
    a0_3 = simd_sum(a0_3);
    a1_0 = simd_sum(a1_0);
    a1_1 = simd_sum(a1_1);
    a1_2 = simd_sum(a1_2);
    a1_3 = simd_sum(a1_3);
    threadgroup float pa[128], pb[128];
    if ((tid & 31u) == 0u) {
        const uint sg = tid >> 5;
        pa[sg*4 + 0] = a0_0; pb[sg*4 + 0] = a1_0;
        pa[sg*4 + 1] = a0_1; pb[sg*4 + 1] = a1_1;
        pa[sg*4 + 2] = a0_2; pb[sg*4 + 2] = a1_2;
        pa[sg*4 + 3] = a0_3; pb[sg*4 + 3] = a1_3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u) {
        float ta = 0.0f, tb = 0.0f;
        for (uint g = 0; g < (tgs >> 5); ++g) { ta += pa[g*4 + tid]; tb += pb[g*4 + tid]; }
        y[(size_t)tid * rows + r0] = ta;
        if (r0 != r1) y[(size_t)tid * rows + r1] = tb;
    }
}

// 批量（n>1）split-K 注意力打分：每 query 位置 t 按各自窗口 [lo_t, pos_t] 均分 S 段。
kernel void gpu_attn_score_b(const device float* qh [[buffer(0)]],
                             const device half* k_cache [[buffer(1)]],
                             const device half* v_cache [[buffer(2)]],
                             device float* pm [[buffer(3)]],
                             device float* pl [[buffer(4)]],
                             device float* po [[buffer(5)]],
                             constant AttnConst& p [[buffer(6)]],
                             uint gid [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]]) {
    const uint NS = p.NH * p.S;
    const uint t = gid / NS;
    const uint rem = gid - t * NS;
    const uint head = rem / p.S;
    const uint split = rem - head * p.S;
    if (t >= p.n || head >= p.NH) return;
    const uint HD = p.HD;
    const uint nd = HD / 32;
    const uint grp = p.NH / p.NK;
    const uint gidx = head / grp;
    const uint base_k = gidx * HD;
    const uint pos_t = p.ctx_pos + t;
    const uint hi = pos_t + 1u;
    uint lo = 0;
    if (p.window > 0 && hi > p.window) lo = hi - p.window;
    const uint len = hi - lo;
    const uint chunk = (len + p.S - 1u) / p.S;
    const uint t0 = lo + split * chunk;
    uint t1 = t0 + chunk;
    if (t1 > hi) t1 = hi;
    const size_t slot = (size_t)(t * p.NH + head) * p.S + split;
    if (t0 >= t1) {
        if (tid == 0) { pm[slot] = -1e30f; pl[slot] = 0.0f; }
        for (uint u = 0; u < nd; ++u) po[slot * HD + (tid + u * 32)] = 0.0f;
        return;
    }
    const device float* qrow = qh + (size_t)(t * p.NH + head) * HD;
    float m = -1e30f, l = 0.0f, o[16];
    for (uint u = 0; u < nd; ++u) o[u] = 0.0f;
    for (uint tt = t0; tt < t1; ++tt) {
        const device half* krow = k_cache + (size_t)tt * p.kvstride + base_k;
        float dotp = 0.0f;
        for (uint u = 0; u < nd; ++u) dotp += qrow[(tid + u * 32)] * (float)krow[(tid + u * 32)];
        dotp = simd_sum(dotp);
        float sc = dotp * p.scale;
        if (p.softcap > 0.0f) {
            float inner = clamp(sc / p.softcap, -15.0f, 15.0f);
            sc = p.softcap * tanh(inner);
        }
        const float new_m = max(m, sc);
        const float alpha = exp(m - new_m);
        const float w = exp(sc - new_m);
        l = l * alpha + w;
        m = new_m;
        const device half* vrow = v_cache + (size_t)tt * p.kvstride + base_k;
        for (uint u = 0; u < nd; ++u) {
            const uint d = tid + u * 32;
            o[u] = o[u] * alpha + w * (float)vrow[d];
        }
    }
    if (tid == 0) { pm[slot] = m; pl[slot] = l; }
    for (uint u = 0; u < nd; ++u) {
        const uint d = tid + u * 32;
        po[slot * HD + d] = o[u];
    }
}

kernel void gpu_attn_combine_b(const device float* qbuf [[buffer(0)]],
                               const device float* pm [[buffer(1)]],
                               const device float* pl [[buffer(2)]],
                               const device float* po [[buffer(3)]],
                               device float* out [[buffer(4)]],
                               const device float* gate_buf [[buffer(5)]],
                               constant AttnConst& p [[buffer(6)]],
                               uint gid [[threadgroup_position_in_grid]],
                               uint tid [[thread_position_in_threadgroup]]) {
    const uint t = gid / p.NH;
    const uint head = gid - t * p.NH;
    if (t >= p.n || head >= p.NH) return;
    const uint HD = p.HD;
    const uint S = p.S;
    const uint nd = HD / 32;
    const size_t base = (size_t)(t * p.NH + head) * S;
    float mf = -1e30f;
    for (uint s = 0; s < S; ++s) { const float ms = pm[base + s]; if (ms > mf) mf = ms; }
    float lf = 0.0f;
    for (uint s = 0; s < S; ++s) lf += pl[base + s] * exp(pm[base + s] - mf);
    const float inv_l = 1.0f / lf;
    const device float* gate =
        p.q_gate ? (qbuf + (size_t)t * p.qrow + (size_t)head * p.qstride + HD)
                 : (p.out_gate ? gate_buf + (size_t)t * p.ogrow + (size_t)head * HD
                               : (const device float*)0);
    device float* orow = out + (size_t)t * p.orow + (size_t)head * HD;
    for (uint u = 0; u < nd; ++u) {
        const uint d = tid + u * 32;
        float acc = 0.0f;
        for (uint s = 0; s < S; ++s) acc += po[(base + s) * HD + d] * exp(pm[base + s] - mf);
        float v = acc * inv_l;
        if (p.q_gate || p.out_gate) v = v / (1.0f + exp(-gate[d]));
        orow[d] = v;
    }
}

// 批量 RMSNorm（cols 为 16 倍数）：float4 读写、256 线程减少串行循环长度。
kernel void gpu_rmsnorm_b(const device float* x [[buffer(0)]],
                          const device float* w [[buffer(1)]],
                          device float* y [[buffer(2)]],
                          constant RmsConst& p [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lid [[thread_position_in_threadgroup]],
                          uint tgs [[threads_per_threadgroup]]) {
    threadgroup float partial[8];
    const uint n4 = p.n >> 2;
    const device float4* x4 = (const device float4*)x + (size_t)row * n4;
    float4 ss4 = float4(0.0f);
    for (uint i = lid; i < n4; i += tgs) {
        const float4 v = x4[i];
        ss4 += v * v;
    }
    float ss = (ss4.x + ss4.y) + (ss4.z + ss4.w);
    ss = simd_sum(ss);
    if ((lid & 31u) == 0u) partial[lid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < (tgs >> 5); ++g) total += partial[g];
    const float inv = rsqrt(total / (float)p.n + p.eps);
    const device float4* w4 = (const device float4*)w;
    device float4* y4 = (device float4*)y + (size_t)row * n4;
    for (uint i = lid; i < n4; i += tgs) {
        const float4 ww = w4[i];
        const float4 wv = p.plus_one ? (float4(1.0f) + ww) : ww;
        y4[i] = x4[i] * inv * wv;
    }
}

// ---- DFlash2 drafter 块前向专用算子（全部并入外层批处理）-------------------
// 动态分组因果卷积：out[t,e] = Σ_{off<K, t-off>=0}
//   (base[off,e] + dyn[t, off, e/G]) * x[t-off, e]（off 升序累加对齐 CPU）。
struct DcConst { uint n, H, K, groups, G, dyn_stride; };
kernel void dflash_dyn_conv(const device float* x [[buffer(0)]],
                            const device float* dyn [[buffer(1)]],
                            const device float* base [[buffer(2)]],
                            device float* out [[buffer(3)]],
                            constant DcConst& p [[buffer(4)]],
                            uint idx [[thread_position_in_grid]]) {
    const uint total = p.n * p.H;
    if (idx >= total) return;
    const uint t = idx / p.H;
    const uint e = idx - t * p.H;
    const uint g = e / p.G;
    float acc = 0.0f;
    for (uint off = 0; off < p.K; ++off) {
        if (t < off) continue;
        const float dv = dyn[t * p.dyn_stride + off * p.groups + g];
        acc += (base[off * p.H + e] + dv) * x[(t - off) * p.H + e];
    }
    out[idx] = acc;
}

// per-head plain-w RMSNorm + split-half RoPE（x 原地处理）。
// rope 布局每行 [cos(half) | sin(half)]，行跨度 2*half。
struct QkConst { uint n, nheads, row_stride, HD, rot_half; float eps; };
kernel void dflash_qk_norm_rope(device float* x [[buffer(0)]],
                                const device float* w [[buffer(1)]],
                                const device float* rope [[buffer(2)]],
                                constant QkConst& p [[buffer(3)]],
                                uint gid [[threadgroup_position_in_grid]],
                                uint lid [[thread_position_in_threadgroup]],
                                uint tgs [[threads_per_threadgroup]]) {
    if (gid >= p.n * p.nheads) return;
    const uint t = gid / p.nheads;
    const uint h = gid - t * p.nheads;
    const size_t base = (size_t)t * p.row_stride + (size_t)h * p.HD;
    threadgroup float partial[8];
    threadgroup float sh[512];
    float ss = 0.0f;
    for (uint i = lid; i < p.HD; i += tgs) {
        const float v = x[base + i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if ((lid & 31u) == 0u) partial[lid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < (tgs >> 5); ++g) total += partial[g];
    const float inv = rsqrt(total / (float)p.HD + p.eps);
    for (uint i = lid; i < p.HD; i += tgs) sh[i] = x[base + i] * inv * w[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float* rp = rope + (size_t)t * 2 * p.rot_half;
    for (uint d = lid; d < p.rot_half; d += tgs) {
        const float c = rp[d], s = rp[p.rot_half + d];
        const float x1 = sh[d], x2 = sh[d + p.rot_half];
        x[base + d] = x1 * c - x2 * s;
        x[base + d + p.rot_half] = x2 * c + x1 * s;
    }
}

// DFlash2 双向（±window）块注意力：上下文环形 KV（float，行跨度 KVD，
// 下标 p%CAP）+ 块内 K/V（kb/vb）。按 (t, head, split) 两阶段在线 softmax，
// 无 softcap、无输出 gate。上下文有效绝对位置 [lo_t, hi_ctx)，块内 rr∈[0,n)。
struct DFlashAttnConst {
    uint n, NH, NK, HD, KVD, CAP, S;
    uint ctx_base, hi_ctx, pos0, WIN;
    float scale;
};
kernel void dflash_attn_score(const device float* q [[buffer(0)]],
                              const device float* kc [[buffer(1)]],
                              const device float* vc [[buffer(2)]],
                              const device float* kb [[buffer(3)]],
                              const device float* vb [[buffer(4)]],
                              device float* pm [[buffer(5)]],
                              device float* pl [[buffer(6)]],
                              device float* po [[buffer(7)]],
                              constant DFlashAttnConst& p [[buffer(8)]],
                              uint gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_position_in_threadgroup]]) {
    const uint NS = p.NH * p.S;
    const uint t = gid / NS;
    const uint rem = gid - t * NS;
    const uint head = rem / p.S;
    const uint split = rem - head * p.S;
    if (t >= p.n || head >= p.NH) return;
    const uint HD = p.HD;
    const uint nd = HD >> 5;
    const uint kh = head / (p.NH / p.NK);
    const size_t slot = (size_t)(t * p.NH + head) * p.S + split;

    const long qp = (long)p.pos0 + (long)t;
    long lo = (long)p.ctx_base;
    if (p.WIN > 0) {
        const long l2 = qp - (long)p.WIN + 1;
        if (l2 > lo) lo = l2;
    }
    if (lo > (long)p.hi_ctx) lo = (long)p.hi_ctx;
    const uint ctx_len = (uint)((long)p.hi_ctx - lo);
    const uint tot = ctx_len + p.n;
    const uint chunk = (tot + p.S - 1u) / p.S;
    const uint u0 = split * chunk;
    uint u1 = u0 + chunk;
    if (u1 > tot) u1 = tot;

    float m = -1e30f, l = 0.0f, o[16];
    for (uint u = 0; u < 16; ++u) o[u] = 0.0f;
    const device float* qh = q + ((size_t)t * p.NH + head) * HD;
    for (uint u = u0; u < u1; ++u) {
        const device float *kp, *vp;
        if (u < ctx_len) {
            const uint row = (uint)((lo + (long)u) % (long)p.CAP);
            const size_t off = (size_t)row * p.KVD + (size_t)kh * HD;
            kp = kc + off; vp = vc + off;
        } else {
            const uint rr = u - ctx_len;
            const int delta = (int)t - (int)rr;
            if (p.WIN > 0 && (delta >= (int)p.WIN || -delta >= (int)p.WIN)) continue;
            const size_t off = (size_t)rr * p.KVD + (size_t)kh * HD;
            kp = kb + off; vp = vb + off;
        }
        float dotp = 0.0f;
        for (uint j = 0; j < nd; ++j) {
            const uint d = tid + j * 32u;
            dotp += qh[d] * kp[d];
        }
        dotp = simd_sum(dotp);
        const float sc = dotp * p.scale;
        const float new_m = max(m, sc);
        const float alpha = exp(m - new_m);
        const float w = exp(sc - new_m);
        l = l * alpha + w;
        m = new_m;
        for (uint j = 0; j < nd; ++j) {
            const uint d = tid + j * 32u;
            o[j] = o[j] * alpha + w * vp[d];
        }
    }
    if (tid == 0) { pm[slot] = m; pl[slot] = l; }
    for (uint j = 0; j < nd; ++j) po[slot * HD + (tid + j * 32u)] = o[j];
}

kernel void dflash_attn_combine(const device float* pm [[buffer(0)]],
                                const device float* pl [[buffer(1)]],
                                const device float* po [[buffer(2)]],
                                device float* out [[buffer(3)]],
                                constant DFlashAttnConst& p [[buffer(4)]],
                                uint gid [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]]) {
    if (gid >= p.n * p.NH) return;
    const uint HD = p.HD;
    const uint S = p.S;
    const uint nd = HD >> 5;
    const size_t base = (size_t)gid * S;
    float mf = -1e30f;
    for (uint s = 0; s < S; ++s) { const float ms = pm[base + s]; if (ms > mf) mf = ms; }
    float lf = 0.0f;
    for (uint s = 0; s < S; ++s) lf += pl[base + s] * exp(pm[base + s] - mf);
    const float inv_l = lf > 0.0f ? 1.0f / lf : 0.0f;
    device float* orow = out + (size_t)gid * HD;
    for (uint j = 0; j < nd; ++j) {
        const uint d = tid + j * 32u;
        float acc = 0.0f;
        for (uint s = 0; s < S; ++s)
            acc += po[(base + s) * HD + d] * exp(pm[base + s] - mf);
        orow[d] = acc * inv_l;
    }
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
    // 热路径线程本地直接映射缓存：内核名均为常量字符串字面量（每调用点
    // 地址稳定），命中时无互斥量、无 map 查找、无字符串分配。
    struct PipeSlot { const char* fn; id<MTLComputePipelineState> p; };
    static thread_local PipeSlot pc[64] = {};
    PipeSlot& slot = pc[(((uintptr_t)fn) >> 3) & 63u];
    if (slot.fn == fn) return slot.p;
    MetalCtx& c = ctx();
    if (!c.ok) return nil;
    // 未命中：c.pipes 共享 map 由独立互斥量保护（与 g_mutex 无反向嵌套），
    // 避免并发首次编译竞争；键为函数名常量字符串指针（无字符串构造）。
    static std::mutex pipe_m;
    std::lock_guard<std::mutex> lk(pipe_m);
    auto it = c.pipes.find(fn);
    id<MTLComputePipelineState> p = nil;
    if (it != c.pipes.end()) {
        p = it->second;
    } else {
        id<MTLFunction> f =
            [c.lib newFunctionWithName:[NSString stringWithUTF8String:fn]];
        if (f) {
            NSError* err = nil;
            p = [c.device newComputePipelineStateWithFunction:f error:&err];
            if (p) c.pipes[fn] = p;
        }
    }
    if (p) {
        slot.fn = fn;
        slot.p = p;
    }
    return p;
}

// 查指针所在的注册段：返回段对应的 MTLBuffer 与段内偏移。
// 未注册 / 越界返回 nil（调用方回退 CPU 路径）。
// upper_bound 找到首个 base > p 的项后回退，得到 base <= p 的最近段。
id<MTLBuffer> seg_of(const void* p, size_t* off) {
    MetalCtx& c = ctx();
    if (!c.ok || c.regs.empty()) return nil;
    // 热路径直接映射缓存：同一批指针（图槽位/权重）每 token 重复解析，
    // 命中时跳过 regs 树的 upper_bound 查找；注册表变更（代次变化）自动失效。
    // 调用方均持有 g_mutex。
    struct SegSlot { uintptr_t key; id<MTLBuffer> buf; size_t off; uint64_t gen; };
    static thread_local SegSlot cache[64] = {};
    const uintptr_t key = (uintptr_t)p;
    SegSlot& sl = cache[(key >> 4) & 63u];
    if (sl.gen == c.seg_gen && sl.key == key) {
        *off = sl.off;
        return sl.buf;
    }
    auto it = c.regs.upper_bound(p);
    if (it == c.regs.begin()) return nil;
    --it;
    const uintptr_t o = key - (uintptr_t)it->first;
    if (o >= (uintptr_t)it->second.length) return nil;
    *off = (size_t)o;
    sl.key = key;
    sl.buf = it->second;
    sl.off = (size_t)o;
    sl.gen = c.seg_gen;
    return it->second;
}

// 查 [p, p+need) 所在的 MTLBuffer：现有分段完整覆盖时直接复用；
// 跨段时（分段边界切进某个大张量）在原始注册区间内按页对齐起止另包
// 一个不超过 maxBufferLength 的 MTLBuffer（按页对齐起点缓存），使大
// 张量的投影仍落在单个连续 buffer 内。调用方须持有 g_mutex。
// 未注册 / 越界 / 区间超过 maxBufferLength 返回 nil（调用方回退 CPU）。
id<MTLBuffer> seg_of_range(const void* p, size_t need, size_t* off) {
    MetalCtx& c = ctx();
    if (!c.ok || need == 0) return seg_of(p, off);
    // 快速路径：现有分段已完整覆盖请求区间
    if (auto it = c.regs.upper_bound(p); it != c.regs.begin()) {
        --it;
        const size_t o = (size_t)((uintptr_t)p - (uintptr_t)it->first);
        const size_t len = (size_t)it->second.length;
        if (o < len && need <= len - o) {
            *off = o;
            return it->second;
        }
    }
    if (c.reg_ranges.empty()) return nil;
    auto rit = c.reg_ranges.upper_bound(p);
    if (rit == c.reg_ranges.begin()) return nil;
    --rit;
    const size_t ro = (size_t)((uintptr_t)p - (uintptr_t)rit->first);
    if (ro > rit->second || need > rit->second - ro) return nil;  // 越界
    const size_t ps = (size_t)getpagesize();
    const uintptr_t start = (uintptr_t)p & ~(uintptr_t)(ps - 1);
    const uintptr_t end = ((uintptr_t)p + need + ps - 1) & ~(uintptr_t)(ps - 1);
    const size_t len = (size_t)(end - start);
    if (len > (size_t)[c.device maxBufferLength]) return nil;
    auto eit = c.reg_extras.find((const void*)start);
    if (eit != c.reg_extras.end() && eit->second.owner == rit->first &&
        eit->second.len >= len) {
        *off = (size_t)((uintptr_t)p - start);
        return eit->second.buf;
    }
    id<MTLBuffer> buf = [c.device
        newBufferWithBytesNoCopy:const_cast<void*>((const void*)start)
                          length:len
                         options:MTLResourceStorageModeShared
                     deallocator:nil];
    if (!buf) return nil;
    // 旧条目只替换不释放（与 regs 同约定：可能仍被未完成的命令缓冲引用）。
    c.reg_extras[(const void*)start] = {buf, len, rit->first};
    ++c.seg_gen;   // 新绑定不影响 seg_of，但保守失效缓存
    *off = (size_t)((uintptr_t)p - start);
    return buf;
}

void flush_locked(MetalCtx& c);

// 已解析的绑定参数：buffer + 段内偏移。
struct BoundBuf { id<MTLBuffer> buf; size_t off; };

// 小常量暂存：把未注册的宿主机小张量（如 rmsnorm 权重 f32 向量）一次性
// 拷进 GPU 可访问的共享 MTLBuffer 并缓存（按 (ptr,bytes) 键，权重稳定）。
// 返回 nil 表示分配失败（调用方回退 CPU）。
id<MTLBuffer> stage_buffer(const void* p, size_t nbytes) {
    if (!p || nbytes == 0) return nil;
    MetalCtx& c = ctx();
    if (!c.ok) return nil;
    // 调用方均持有 g_mutex：去掉独立互斥量；键为原始指针（无字符串构造），
    // 常驻条目数 = 各层权重/小常量指针数，不设上限避免抖动。
    static std::map<std::pair<const void*, size_t>, id<MTLBuffer>> cache;
    auto key = std::make_pair(p, nbytes);
    auto it = cache.find(key);
    if (it != cache.end() && std::memcmp(it->second.contents, p, nbytes) == 0)
        return it->second;
    // 未命中，或指针地址被复用（模型卸载/重建后新权重落在同一地址）且
    // 内容已变：新建缓冲替换旧条目（不原地改，避免与挂起命令缓冲竞争）。
    id<MTLBuffer> b = [c.device newBufferWithBytes:p length:nbytes
                                           options:MTLResourceStorageModeShared];
    if (!b) return nil;
    cache[key] = b;
    return b;
}

// 编码一个 dispatch 到 pending command buffer（锁已持有）；非批处理模式
// 立即提交并等待以保持同步语义。
void encode_locked(MetalCtx& c, id<MTLComputePipelineState> p,
                   const BoundBuf* bufs, size_t nb,
                   const void* cdata, size_t cbytes,
                   uint32_t grid, uint32_t tg) {
    if (!c.pend_cb) {
        @autoreleasepool {
            c.pend_cb  = [[c.queue commandBuffer] retain];
            c.pend_enc = [[c.pend_cb computeCommandEncoder] retain];
        }
    }
    id<MTLComputeCommandEncoder> enc = c.pend_enc;
    [enc setComputePipelineState:p];
    for (size_t i = 0; i < nb; ++i)
        [enc setBuffer:bufs[i].buf offset:bufs[i].off atIndex:(uint32_t)i];
    if (cbytes) [enc setBytes:cdata length:cbytes atIndex:(uint32_t)nb];
    [enc dispatchThreadgroups:MTLSizeMake(grid, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    if (!c.batch) flush_locked(c);
}

// 统一 dispatch：ptrs 内每个指针解析为 (buffer, offset) 后经
// setBuffer 绑定到 [[buffer(0..n-1)]]；cdata 为末尾 constant 数据
// （setBytes，落在 [[buffer(n)]]）。GPU 侧不使用 CPU 虚拟地址。
bool run_bound(const char* fn, const void* const* ptrs, size_t nptrs,
               const void* cdata, size_t cbytes,
               uint32_t grid, uint32_t tg, size_t wbytes = 0,
               const size_t* needs = nullptr) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    id<MTLComputePipelineState> p = pipe(fn);
    if (!p) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    // 先解析全部指针，再创建 command buffer：任一指针未注册时直接
    // 回退 CPU，不留未 commit 的 command buffer 挂在队列上占资源。
    BoundBuf bb[8];
    if (nptrs > 8) return false;
    static std::map<std::string, int> warned;   // 每个指针只告警一次
    for (size_t i = 0; i < nptrs; ++i) {
        size_t off = 0;
        const size_t need = needs ? needs[i] : 0;
        id<MTLBuffer> buf = need ? seg_of_range(ptrs[i], need, &off)
                                 : seg_of(ptrs[i], &off);
        if (!buf) {
            char key[64];
            std::snprintf(key, sizeof key, "%s:%p", fn, ptrs[i]);
            if (warned[key]++ == 0)
                std::fprintf(stderr,
                             "duma::metal: %s ptr[%zu]=%p unregistered "
                             "(fallback CPU)\n", fn, i, ptrs[i]);
            return false;   // 未注册/跨段不可绑定指针：回退 CPU
        }
        bb[i] = {buf, off};
    }
    if (prof().on) {
        prof().calls += 1;
        auto& b = prof().per_fn[fn];
        b.calls += 1;
        b.bytes += wbytes;
    }
    // 批处理：把本次 dispatch 编码进 pending command buffer，不提交；
    // 由 flush()（CPU 需读结果前 / 图执行结束）统一 commit + wait。
    encode_locked(c, p, bb, nptrs, cdata, cbytes, grid, tg);
    return true;
}

void flush_locked(MetalCtx& c) {
    if (!c.pend_enc) return;
    const auto t0 = prof().on ? std::chrono::steady_clock::now()
                              : std::chrono::steady_clock::time_point{};
    [c.pend_enc endEncoding];
    [c.pend_enc release];
    c.pend_enc = nil;
    [c.pend_cb commit];
    [c.pend_cb waitUntilCompleted];
    if (prof().on) {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        const double gms = (c.pend_cb.GPUEndTime - c.pend_cb.GPUStartTime)
                           * 1000.0;
        prof().total_ms += ms;
        prof().gpu_ms += gms;
        auto& b = prof().per_fn["<flush>"];
        b.calls += 1;
        b.total_ms += ms;
        b.gpu_ms += gms;
    }
    if (c.pend_cb.error) {
        std::fprintf(stderr, "duma::metal: flush 执行失败: %s\n",
                     c.pend_cb.error.localizedDescription.UTF8String);
    }
    [c.pend_cb release];
    c.pend_cb = nil;
}
} // namespace

void flush() {
    MetalCtx& c = ctx();
    if (!c.ok) return;
    std::lock_guard<std::mutex> lk(g_mutex);
    flush_locked(c);
}

void begin_batch() {
    MetalCtx& c = ctx();
    if (!c.ok) return;
    std::lock_guard<std::mutex> lk(g_mutex);
    c.batch = true;
}

void end_batch() {
    MetalCtx& c = ctx();
    if (!c.ok) return;
    std::lock_guard<std::mutex> lk(g_mutex);
    flush_locked(c);
    c.batch = false;
}

bool gemv_supported() { return ctx().ok; }

bool register_shared(const void* base, size_t bytes) {
    MetalCtx& c = ctx();
    if (!c.ok || bytes == 0) return false;
    const size_t ps = (size_t)getpagesize();
    if ((uintptr_t)base % ps != 0) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    if (c.reg_groups.find(base) != c.reg_groups.end()) return true;  // 幂等
    ++c.seg_gen;   // 注册表即将变更，失效 seg_of 缓存
    // 单个 MTLBuffer 长度受 device.maxBufferLength 限制（M4 Max 实测
    // 约 21.06 GiB），超过上限的大权重 mmap（如 qwen3.8-27b q6_k_m
    // 约 22.25 GiB）必须按页对齐切成多个相邻段分别包装；seg_of 按段
    // 基址二分查找，对多段透明。
    size_t dev_max = (size_t)[c.device maxBufferLength];
    // 测试/排障用：允许用环境变量把分段上限压小，覆盖跨段路径的用例。
    if (const char* e = std::getenv("LHM_METAL_CHUNK_BYTES")) {
        const long long v = std::atoll(e);
        if (v > 0 && (size_t)v < dev_max) dev_max = (size_t)v;
    }
    const size_t max_chunk = (dev_max / ps) * ps;
    if (max_chunk == 0) {
        std::fprintf(stderr,
                     "duma::metal: register_shared %p (%zuB) 失败："
                     "maxBufferLength=%zu 无效\n",
                     base, bytes, dev_max);
        return false;
    }
    const size_t total = ((bytes + ps - 1) / ps) * ps;
    std::vector<const void*> keys;
    bool ok = true;
    for (size_t off = 0; off < total; off += max_chunk) {
        const size_t len = std::min(max_chunk, total - off);
        const uint8_t* ptr = static_cast<const uint8_t*>(base) + off;
        id<MTLBuffer> buf = [c.device
            newBufferWithBytesNoCopy:const_cast<uint8_t*>(ptr)
                              length:len
                             options:MTLResourceStorageModeShared
                         deallocator:nil];
        if (!buf) { ok = false; break; }
        c.regs[ptr] = buf;
        keys.push_back(ptr);
    }
    if (!ok) {
        // 回滚本次已注册的段，避免半注册状态被 seg_of 命中
        for (const void* k : keys) c.regs.erase(k);
        std::fprintf(stderr, "duma::metal: register_shared %p (%zuB) 失败\n",
                     base, bytes);
        return false;
    }
    c.reg_groups[base] = std::move(keys);
    c.reg_ranges[base] = total;
    return true;
}

void unregister_shared(const void* base) {
    MetalCtx& c = ctx();
    std::lock_guard<std::mutex> lk(g_mutex);
    ++c.seg_gen;   // 注册表即将变更，失效 seg_of 缓存
    for (auto it = c.reg_extras.begin(); it != c.reg_extras.end();) {
        if (it->second.owner == base)
            it = c.reg_extras.erase(it);
        else
            ++it;
    }
    c.reg_ranges.erase(base);
    auto git = c.reg_groups.find(base);
    if (git == c.reg_groups.end()) return;
    for (const void* k : git->second) c.regs.erase(k);
    c.reg_groups.erase(git);
}

bool gemv_q4k(const uint8_t* w, const float* x, float* y,
              uint32_t rows, uint32_t cols) {
    return gemv_dtype(12, w, x, y, rows, cols);
}

bool gemv_q6k(const uint8_t* w, const float* x, float* y,
              uint32_t rows, uint32_t cols) {
    return gemv_dtype(14, w, x, y, rows, cols);
}

bool gemv2_q4k(const uint8_t* w1, const uint8_t* w2, const float* x,
               float* y1, float* y2, uint32_t rows, uint32_t cols) {
    return gemv2_dtype(12, w1, w2, x, y1, y2, rows, cols);
}

// gemv 线程组大小：按每行 slice 数选 32 的倍数（32..128），保证线程槽
// 尽量被有效 slice 填满。ns 为每行 32 元素 slice 数（f16 为 cols/32 上取整）。
static uint32_t gemv_tg_for_slices(uint32_t ns) {
    uint32_t tg = ((ns + 31u) / 32u) * 32u;
    if (tg < 32u) tg = 32u;
    if (tg > 128u) tg = 128u;
    return tg;
}

bool gemv_dtype(uint32_t dtype, const uint8_t* w, const float* x, float* y,
                uint32_t rows, uint32_t cols) {
    const char* fn = nullptr;
    switch (dtype) {
        case 1:  fn = "gemv_f16";  break;
        case 8:  fn = "gemv_q8_0"; break;
        case 9:  fn = "gemv_q4_0"; break;
        case 10: fn = "gemv_q2k";  break;
        case 11: fn = "gemv_q3k";  break;
        case 12: fn = "gemv_q4k";  break;
        case 13: fn = "gemv_q5k";  break;
        case 14: fn = "gemv_q6k";  break;
        case 15: fn = "gemv_q8_k"; break;
        default: return false;
    }
    if (rows == 0 || cols == 0) return false;
    if (dtype >= 10 && dtype <= 15) {
        if ((cols & 255) != 0) return false;   // K-quant 超块对齐
    } else if (dtype == 8 || dtype == 9) {
        if ((cols & 31) != 0) return false;    // 基础块 32 对齐
    }
    const void* ptrs[3] = {w, x, y};
    const uint32_t dims[2] = {rows, cols};
    size_t wbytes = 0;
    switch (dtype) {
        case 1:  wbytes = (size_t)rows * cols * 2; break;
        case 8:  wbytes = (size_t)rows * (cols >> 5) * 34; break;
        case 9:  wbytes = (size_t)rows * (cols >> 5) * 18; break;
        case 10: wbytes = (size_t)rows * (cols >> 8) * 74; break;
        case 11: wbytes = (size_t)rows * (cols >> 8) * 106; break;
        case 12: wbytes = (size_t)rows * (cols >> 8) * 138; break;
        case 13: wbytes = (size_t)rows * (cols >> 8) * 170; break;
        case 14: wbytes = (size_t)rows * (cols >> 8) * 202; break;
        case 15: wbytes = (size_t)rows * (cols >> 8) * 258; break;
    }
    // 线程组大小按本行 slice 数 ns 自适应（32 的倍数，上限 128）：
    // 例如 cols=2560 → ns=80 → tg=96，避免 128 线程里 48 个空转；Q4_K/Q6_K
    // 单矩阵内核每个 threadgroup 处理相邻两行（grid = ceil(rows/2)）。
    // 其余 dtype 一行一组，线程数同样按 ns 自适应。
    const uint32_t ns = (dtype == 1u) ? ((cols + 31u) >> 5) : (cols >> 5);
    const uint32_t tg = gemv_tg_for_slices(ns);
    const bool dual_row = (dtype == 12u || dtype == 14u);
    const uint32_t grid =
        dual_row ? ((rows >> 1) + (rows & 1u)) : rows;
    // 权重区间 wbytes 交给 run_bound：大张量跨分段边界时按区间重新绑定
    const size_t needs[3] = {wbytes, 0, 0};
    return run_bound(fn, ptrs, 3, dims, sizeof(dims), grid, tg, wbytes,
                     needs);
}

bool gemv2_dtype(uint32_t dtype, const uint8_t* w1, const uint8_t* w2,
                 const float* x, float* y1, float* y2,
                 uint32_t rows, uint32_t cols) {
    const char* fn = nullptr;
    switch (dtype) {
        case 1:  fn = "gemv2_f16";  break;
        case 8:  fn = "gemv2_q8_0"; break;
        case 9:  fn = "gemv2_q4_0"; break;
        case 10: fn = "gemv2_q2k";  break;
        case 11: fn = "gemv2_q3k";  break;
        case 12: fn = "gemv2_q4k";  break;
        case 13: fn = "gemv2_q5k";  break;
        case 14: fn = "gemv2_q6k";  break;
        case 15: fn = "gemv2_q8_k"; break;
        default: return false;
    }
    if (rows == 0 || cols == 0) return false;
    if (dtype >= 10 && dtype <= 15) {
        if ((cols & 255) != 0) return false;
    } else if (dtype == 8 || dtype == 9) {
        if ((cols & 31) != 0) return false;
    }
    const void* ptrs[5] = {w1, w2, x, y1, y2};
    const uint32_t dims[2] = {rows, cols};
    size_t wbytes = 0;
    switch (dtype) {
        case 1:  wbytes = (size_t)rows * cols * 4; break;
        case 8:  wbytes = (size_t)rows * (cols >> 5) * 68; break;
        case 9:  wbytes = (size_t)rows * (cols >> 5) * 36; break;
        case 10: wbytes = (size_t)rows * (cols >> 8) * 148; break;
        case 11: wbytes = (size_t)rows * (cols >> 8) * 212; break;
        case 12: wbytes = (size_t)rows * (cols >> 8) * 276; break;
        case 13: wbytes = (size_t)rows * (cols >> 8) * 340; break;
        case 14: wbytes = (size_t)rows * (cols >> 8) * 404; break;
        case 15: wbytes = (size_t)rows * (cols >> 8) * 516; break;
    }
    // wbytes 是两个同形状矩阵的总字节数：每个矩阵各占一半区间
    const size_t half = wbytes / 2;
    const size_t needs[5] = {half, half, 0, 0, 0};
    const uint32_t ns = (dtype == 1u) ? ((cols + 31u) >> 5) : (cols >> 5);
    const uint32_t tg = gemv_tg_for_slices(ns);
    return run_bound(fn, ptrs, 5, dims, sizeof(dims), rows, tg, wbytes,
                     needs);
}

// 批量 GEMM（half MMA）：仅 Q4_K(12)/Q6_K(14)，cols % 256 == 0；
// 线程组 tile = 32 行 × 32 token，K 按 128 分块，grid = 行块数 × token 块数。
bool gemv_mt_dtype(uint32_t dtype, const uint8_t* w, const float* x,
                   float* y, uint32_t rows, uint32_t cols, uint32_t n) {
    if (n < 2 || n > 16 || rows == 0 || cols == 0) return false;
    if (dtype == 8u) {
        if ((cols & 31u) != 0) return false;
    } else if (dtype == 12u || dtype == 14u) {
        if ((cols & 255u) != 0) return false;
    } else {
        return false;
    }
    const size_t wbytes = (dtype == 8u)
        ? (size_t)rows * (cols >> 5) * 34u
        : (size_t)rows * (cols >> 8) * (dtype == 12u ? 138u : 202u);
    const uint32_t tg = gemv_tg_for_slices(cols >> 5);
    const uint32_t grid = (rows >> 1) + (rows & 1u);
    auto call_mt = [&](uint32_t m, const float* xp, float* yp) -> bool {
        const char* fn = nullptr;
        if (dtype == 8u)
            fn = m == 2u ? "gemv_q8_0_mt2" : (m == 3u ? "gemv_q8_0_mt3" : "gemv_q8_0_mt4");
        else if (dtype == 12u)
            fn = m == 2u ? "gemv_q4k_mt2" : (m == 3u ? "gemv_q4k_mt3" : "gemv_q4k_mt4");
        else if (dtype == 14u)
            fn = m == 2u ? "gemv_q6k_mt2" : (m == 3u ? "gemv_q6k_mt3" : "gemv_q6k_mt4");
        else
            return false;
        struct GemvMtConst { uint32_t rows, cols, n, pad; } gc{rows, cols, m, 0u};
        if (dtype == 8u && m == 4u) {
            const void* ptrs[3] = {w, xp, yp};
            const size_t needs[3] = {wbytes, (size_t)m * cols * 4u,
                                     (size_t)m * rows * 4u};
            if (run_bound("gemv_q8_0_mt4_s4", ptrs, 3, &gc, sizeof(gc), grid, 128u,
                          wbytes, needs))
                return true;
        }
        if (dtype == 12u && m == 4u) {
            const void* ptrs[3] = {w, xp, yp};
            const size_t needs[3] = {wbytes, (size_t)m * cols * 4u,
                                     (size_t)m * rows * 4u};
            if (run_bound("gemv_q4k_mt4_s4", ptrs, 3, &gc, sizeof(gc), grid, 128u,
                          wbytes, needs))
                return true;
        }
        const void* ptrs[3] = {w, xp, yp};
        const size_t needs[3] = {wbytes, (size_t)m * cols * 4u,
                                 (size_t)m * rows * 4u};
        return run_bound(fn, ptrs, 3, &gc, sizeof(gc), grid, tg, wbytes, needs);
    };
    uint32_t done = 0;
    // down_proj 等宽 K 矩阵（cols 大、ns 大）：传统 MT4 内核访存悬崖
    // （实测 cols=19968 时 Q6K MT4 仅 ~96 GB/s）。Q6K 改用 8-lane 协作 slice 的
    // S8 内核单趟完成（~216 GB/s），其余 dtype 回退两趟 MT2。
    if (n == 4u && cols > 8192u && dtype != 8u) {
        if (dtype == 14u) {
            struct GemvMtConst { uint32_t rows, cols, n, pad; } gc{rows, cols, 4u, 0u};
            const void* ptrs[3] = {w, x, y};
            const size_t needs[3] = {wbytes, (size_t)4 * cols * 4u,
                                     (size_t)4 * rows * 4u};
            if (run_bound("gemv_q6k_mt4_s8", ptrs, 3, &gc, sizeof(gc), grid, 256u,
                          wbytes, needs))
                return true;
        }
        for (uint32_t pass = 0; pass < 2; ++pass) {
            const float* xp = x + (size_t)(2u * pass) * cols;
            float* yp = y + (size_t)(2u * pass) * rows;
            const char* fn = (dtype == 8u) ? "gemv_q8_0_mt2"
                           : (dtype == 12u ? "gemv_q4k_mt2" : "gemv_q6k_mt2");
            struct GemvMtConst { uint32_t rows, cols, n, pad; } gc{rows, cols, 2u, 0u};
            const void* ptrs[3] = {w, xp, yp};
            const size_t needs[3] = {wbytes, (size_t)2 * cols * 4u,
                                     (size_t)2 * rows * 4u};
            if (!run_bound(fn, ptrs, 3, &gc, sizeof(gc), grid, tg, wbytes, needs))
                return false;
        }
        return true;
    }
    while (n - done >= 2u) {
        uint32_t m = n - done;
        if (m > 4u) m = (m == 5u) ? 3u : 4u;   // 避免余下 1 行
        if (!call_mt(m, x + (size_t)done * cols, y + (size_t)done * rows))
            return false;
        done += m;
    }
    return done == n;
}

bool gemm_dtype(uint32_t dtype, const uint8_t* w, const float* X, float* Y,
                uint32_t rows, uint32_t cols, uint32_t n) {
    if (dtype != 12u && dtype != 14u && dtype != 15u) return false;
    if (rows == 0 || cols == 0 || n == 0) return false;
    if ((cols & 255u) != 0) return false;
    const uint32_t nrowtiles = (rows + 31u) / 32u;
    const uint32_t ntoktiles = (n + 31u) / 32u;
    if ((uint64_t)nrowtiles * ntoktiles > 0xffffffffull) return false;
    struct GemmConstHost {
        uint32_t rows, cols, n, nrowtiles, dtype;
    };
    const GemmConstHost gc{rows, cols, n, nrowtiles, dtype};
    const void* ptrs[3] = {w, X, Y};
    const size_t wbytes = (size_t)rows * (cols >> 8) *
                          (dtype == 12u ? 138u : (dtype == 14u ? 202u : 258u));
    const size_t needs[3] = {wbytes, (size_t)n * cols * 4u,
                             (size_t)n * rows * 4u};
    const uint32_t grid = nrowtiles * ntoktiles;
    return run_bound("gemm_kq", ptrs, 3, &gc, sizeof(gc), grid, 128, wbytes,
                     needs);
}

// ---------------------------------------------------------------------------
// 轻量逐元素/归一化算子（与 gemv 同 Metal 上下文，便于并入同一 command buffer）
// ---------------------------------------------------------------------------

namespace {
struct RmsConst { uint32_t n; float eps; uint32_t plus_one; };
struct AxpyConst { uint32_t n; float s; uint32_t overwrite; };
struct AddConst { uint32_t n; };
struct SwiConst { uint32_t inter; };
struct SwiGuConst { uint32_t n; };
struct ScaleConst { uint32_t n; float s; };
struct GegluConst { uint32_t n; uint32_t off_b; };
} // namespace

bool rmsnorm(const float* x, const float* w, float* y, uint32_t rows,
             uint32_t cols, float eps, bool plus_one) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    const bool use_b = (rows > 1u && (cols & 15u) == 0u);
    id<MTLComputePipelineState> p = pipe(use_b ? "gpu_rmsnorm_b" : "gpu_rmsnorm");
    if (!p) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    size_t xo = 0, yo = 0, wo = 0;
    id<MTLBuffer> xb = seg_of(x, &xo);
    id<MTLBuffer> yb = seg_of(y, &yo);
    if (!xb || !yb) return false;
    // 权重可能位于大权重 mmap 的尾段跨分段边界处：按完整区间查找；
    // 未注册/不可绑定时暂存一份（通常是宿主 f32 向量）。
    id<MTLBuffer> wb = seg_of_range(w, (size_t)cols * sizeof(float), &wo);
    if (!wb) {
        wb = stage_buffer(w, (size_t)cols * sizeof(float));
        wo = 0;
        if (!wb) return false;
    }
    BoundBuf bb[3] = {{xb, xo}, {wb, wo}, {yb, yo}};
    RmsConst rc{cols, eps, plus_one ? 1u : 0u};
    encode_locked(c, p, bb, 3, &rc, sizeof(rc), rows, use_b ? 256u : 128u);
    return true;
}

bool residual_add(float* dst, const float* src, uint32_t n) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    id<MTLComputePipelineState> p = pipe("gpu_resadd");
    if (!p) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    size_t doff = 0, soff = 0;
    id<MTLBuffer> db = seg_of(dst, &doff);
    id<MTLBuffer> sb = seg_of(src, &soff);
    if (!db || !sb) return false;
    BoundBuf bb[2] = {{db, doff}, {sb, soff}};
    AddConst ac{n};
    encode_locked(c, p, bb, 2, &ac, sizeof(ac), (n + 63) / 64, 64);
    return true;
}

bool swiglu(float* gu, uint32_t inter) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    id<MTLComputePipelineState> p = pipe("gpu_swiglu");
    if (!p) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    size_t goff = 0;
    id<MTLBuffer> gb = seg_of(gu, &goff);
    if (!gb) return false;
    BoundBuf bb[1] = {{gb, goff}};
    SwiConst sc{inter};
    encode_locked(c, p, bb, 1, &sc, sizeof(sc), (inter + 63) / 64, 64);
    return true;
}

bool swiglu_gu(const float* gate, const float* up, float* out, uint32_t n) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    id<MTLComputePipelineState> p = pipe("gpu_swiglu_gu");
    if (!p) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    size_t aoff = 0, uoff = 0, ooff = 0;
    id<MTLBuffer> ab = seg_of(gate, &aoff);
    id<MTLBuffer> ub = seg_of(up, &uoff);
    id<MTLBuffer> ob = seg_of(out, &ooff);
    if (!ab || !ub || !ob) return false;
    BoundBuf bb[3] = {{ab, aoff}, {ub, uoff}, {ob, ooff}};
    SwiGuConst sc{n};
    encode_locked(c, p, bb, 3, &sc, sizeof(sc), (n + 63) / 64, 64);
    return true;
}

bool scale(float* x, uint32_t n, float s) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    id<MTLComputePipelineState> p = pipe("gpu_scale");
    if (!p) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    size_t xo = 0;
    id<MTLBuffer> xb = seg_of(x, &xo);
    if (!xb) return false;
    BoundBuf bb[1] = {{xb, xo}};
    ScaleConst sc{n, s};
    encode_locked(c, p, bb, 1, &sc, sizeof(sc), (n + 63) / 64, 64);
    return true;
}

bool geglu(float* o, const float* a, const float* b, uint32_t n,
           uint32_t off_b) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    id<MTLComputePipelineState> p = pipe("gpu_geglu");
    if (!p) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    size_t oo = 0, ao = 0, bo = 0;
    id<MTLBuffer> ob = seg_of(o, &oo);
    id<MTLBuffer> ab = seg_of(a, &ao);
    id<MTLBuffer> bbuf = seg_of(b, &bo);
    if (!ob || !ab || !bbuf) return false;
    BoundBuf bb[3] = {{ob, oo}, {ab, ao}, {bbuf, bo}};
    GegluConst gc{n, off_b};
    encode_locked(c, p, bb, 3, &gc, sizeof(gc), (n + 63) / 64, 64);
    return true;
}

bool axpy_scaled(float* dst, const float* src, uint32_t n, float s,
                 bool overwrite) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    id<MTLComputePipelineState> p = pipe("gpu_axpy");
    if (!p) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    size_t doff = 0, soff = 0;
    id<MTLBuffer> db = seg_of(dst, &doff);
    id<MTLBuffer> sb = seg_of(src, &soff);
    if (!db || !sb) return false;
    BoundBuf bb[2] = {{db, doff}, {sb, soff}};
    AxpyConst ac{n, s, overwrite ? 1u : 0u};
    encode_locked(c, p, bb, 2, &ac, sizeof(ac), (n + 63) / 64, 64);
    return true;
}

struct MoeGuConstC {
    uint32_t inter;
    uint32_t cols;
    uint32_t nk;
    uint32_t row_offs[16];
};

bool moe_gate_up_geglu_q4k(const uint8_t* w, const float* x, float* out,
                           uint32_t inter, uint32_t cols,
                           const uint32_t* row_offs, uint32_t nk) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    if (nk == 0 || nk > 16 || inter == 0 || cols == 0) return false;
    if ((cols & 255u) != 0) return false;   // K-quant 超块对齐
    id<MTLComputePipelineState> p = pipe("moe_gate_up_geglu_q4k");
    if (!p) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    size_t wo = 0, xo = 0, oo = 0;
    uint32_t max_row = 0;
    for (uint32_t j = 0; j < nk; ++j) max_row = std::max(max_row, row_offs[j]);
    // 权重覆盖区间：最高专家起始行 + 2*inter 行（gate/up 各 inter 行）
    const size_t wbytes = (size_t)(max_row + 2u * inter) *
                          (size_t)(cols >> 8) * 138u;
    id<MTLBuffer> wb = seg_of_range(w, wbytes, &wo);
    id<MTLBuffer> xb = seg_of(x, &xo);
    id<MTLBuffer> ob = seg_of(out, &oo);
    if (!wb || !xb || !ob) return false;
    BoundBuf bb[3] = {{wb, wo}, {xb, xo}, {ob, oo}};
    MoeGuConstC cc{inter, cols, nk, {}};
    for (uint32_t j = 0; j < nk; ++j) cc.row_offs[j] = row_offs[j];
    encode_locked(c, p, bb, 3, &cc, sizeof(cc), nk * inter, 32);
    return true;
}

struct MoeMixConstC {
    uint32_t cols;
    uint32_t nk;
    uint32_t row_offs[16];
    float weights[16];
};

bool moe_down_mix_q4_0(const uint8_t* w, const float* xs, float* out,
                       uint32_t hidden, uint32_t cols,
                       const uint32_t* row_offs, const float* weights,
                       uint32_t nk) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    if (nk == 0 || nk > 16 || hidden == 0 || cols == 0) return false;
    if ((cols & 31u) != 0) return false;    // 基础块 32 对齐
    id<MTLComputePipelineState> p = pipe("moe_down_mix_q4_0");
    if (!p) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    size_t wo = 0, xo = 0, oo = 0;
    uint32_t max_row = 0;
    for (uint32_t j = 0; j < nk; ++j) max_row = std::max(max_row, row_offs[j]);
    // 权重覆盖区间：最高专家起始行 + hidden 行（每专家 hidden 行）
    const size_t wbytes = (size_t)(max_row + hidden) *
                          (size_t)(cols >> 5) * 18u;
    id<MTLBuffer> wb = seg_of_range(w, wbytes, &wo);
    id<MTLBuffer> xb = seg_of(xs, &xo);
    id<MTLBuffer> ob = seg_of(out, &oo);
    if (!wb || !xb || !ob) return false;
    BoundBuf bb[3] = {{wb, wo}, {xb, xo}, {ob, oo}};
    MoeMixConstC cc{cols, nk, {}, {}};
    for (uint32_t j = 0; j < nk; ++j) {
        cc.row_offs[j] = row_offs[j];
        cc.weights[j] = weights[j];
    }
    encode_locked(c, p, bb, 3, &cc, sizeof(cc), hidden, 128);
    return true;
}

namespace {
struct TopkConstC { uint32_t n; uint32_t k; };
struct MoeGuDevConstC { uint32_t inter; uint32_t cols; uint32_t nk; };
struct MoeMixDevConstC { uint32_t cols; uint32_t nk; uint32_t hidden; };
} // namespace

// router top-k：softmax + top-k + 重归一 × per_expert_scale（单线程内核）。
static bool moe_topk_dev(const float* logits, const float* ex_scale,
                         float* idx, float* wts, uint32_t n, uint32_t k) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    id<MTLComputePipelineState> p = pipe("moe_router_topk");
    if (!p) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    size_t lo = 0, io = 0, wo = 0;
    id<MTLBuffer> lb = seg_of(logits, &lo);
    id<MTLBuffer> ib = seg_of(idx, &io);
    id<MTLBuffer> wb = seg_of(wts, &wo);
    if (!lb || !ib || !wb) return false;
    size_t eo = 0;
    id<MTLBuffer> eb = seg_of(ex_scale, &eo);
    if (!eb) {   // per_expert_scale 为宿主常量向量：暂存一份（按指针缓存）
        eb = stage_buffer(ex_scale, (size_t)n * sizeof(float));
        eo = 0;
        if (!eb) return false;
    }
    BoundBuf bb[4] = {{lb, lo}, {eb, eo}, {ib, io}, {wb, wo}};
    TopkConstC tc{n, k};
    encode_locked(c, p, bb, 4, &tc, sizeof(tc), 1, 1);
    return true;
}

// 设备索引版 gate_up+GEGLU（专家 id 取自 GPU 缓冲 idx）。
static bool moe_gate_up_geglu_q4k_dev(const uint8_t* w, const float* x,
                                      float* out, const float* idx,
                                      uint32_t inter, uint32_t cols,
                                      uint32_t nk, uint32_t n_experts) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    if (nk == 0 || nk > 16 || inter == 0 || cols == 0) return false;
    if ((cols & 255u) != 0) return false;
    id<MTLComputePipelineState> p = pipe("moe_gate_up_geglu_q4k_dev");
    if (!p) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    size_t wo = 0, xo = 0, oo = 0, io = 0;
    // 权重覆盖区间：全部专家 × 每专家 2*inter 行
    const size_t wbytes = (size_t)n_experts * 2u * inter *
                          (size_t)(cols >> 8) * 138u;
    id<MTLBuffer> wb = seg_of_range(w, wbytes, &wo);
    id<MTLBuffer> xb = seg_of(x, &xo);
    id<MTLBuffer> ob = seg_of(out, &oo);
    id<MTLBuffer> ib = seg_of(idx, &io);
    if (!wb || !xb || !ob || !ib) return false;
    BoundBuf bb[4] = {{wb, wo}, {xb, xo}, {ob, oo}, {ib, io}};
    MoeGuDevConstC cc{inter, cols, nk};
    encode_locked(c, p, bb, 4, &cc, sizeof(cc), nk * inter, 32);
    return true;
}

// 设备索引版 down + 加权累加（专家 id / 权重取自 GPU 缓冲）。
static bool moe_down_mix_q4_0_dev(const uint8_t* w, const float* xs,
                                  float* out, const float* idx,
                                  const float* wts, uint32_t hidden,
                                  uint32_t cols, uint32_t nk,
                                  uint32_t n_experts) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    if (nk == 0 || nk > 16 || hidden == 0 || cols == 0) return false;
    if ((cols & 31u) != 0) return false;
    id<MTLComputePipelineState> p = pipe("moe_down_mix_q4_0_dev");
    if (!p) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    size_t wo = 0, xo = 0, oo = 0, io = 0, wto = 0;
    // 权重覆盖区间：全部专家 × 每专家 hidden 行
    const size_t wbytes = (size_t)n_experts * hidden *
                          (size_t)(cols >> 5) * 18u;
    id<MTLBuffer> wb = seg_of_range(w, wbytes, &wo);
    id<MTLBuffer> xb = seg_of(xs, &xo);
    id<MTLBuffer> ob = seg_of(out, &oo);
    id<MTLBuffer> ib = seg_of(idx, &io);
    id<MTLBuffer> wtb = seg_of(wts, &wto);
    if (!wb || !xb || !ob || !ib || !wtb) return false;
    BoundBuf bb[5] = {{wb, wo}, {xb, xo}, {ob, oo}, {ib, io}, {wtb, wto}};
    MoeMixDevConstC cc{cols, nk, hidden};
    encode_locked(c, p, bb, 5, &cc, sizeof(cc), hidden, 128);
    return true;
}

bool moe_router_gate_up_down(const MoeArgs& a) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    if (a.hidden == 0 || a.inter == 0 || a.n_experts == 0 ||
        a.n_experts > 1024 || a.top_k == 0 || a.top_k > 16)
        return false;
    if ((a.hidden & 255u) != 0 || (a.inter & 31u) != 0) return false;
    // router 输入：rmsnorm_plain(x) * 1/sqrt(H) * router.scale
    if (!rmsnorm(a.x, a.router_scale, a.rtmp, 1, a.hidden, a.eps, false))
        return false;
    if (!scale(a.rtmp, a.hidden, 1.0f / std::sqrt((float)a.hidden)))
        return false;
    if (!gemv_dtype(a.router_dtype, a.router_w, a.rtmp, a.logits,
                    a.n_experts, a.hidden))
        return false;
    if (!moe_topk_dev(a.logits, a.per_expert_scale, a.topk_idx, a.topk_w,
                      a.n_experts, a.top_k))
        return false;
    // 专家输入：rmsnorm_gated(x, pre_norm_w)
    if (!rmsnorm(a.x, a.pre_norm_w, a.xin, 1, a.hidden, a.eps, false))
        return false;
    if (!moe_gate_up_geglu_q4k_dev(a.gate_up_w, a.xin, a.gu, a.topk_idx,
                                   a.inter, a.hidden, a.top_k, a.n_experts))
        return false;
    if (!moe_down_mix_q4_0_dev(a.down_w, a.gu, a.out, a.topk_idx, a.topk_w,
                               a.hidden, a.inter, a.top_k, a.n_experts))
        return false;
    return true;
}

namespace {
struct DeltaConvConstC { uint32_t C; uint32_t kw; uint32_t hist_rows; uint32_t n; uint32_t qkv_row; };
struct DeltaRecConstC {
    uint32_t nklin; uint32_t nv; uint32_t dk; uint32_t dv; uint32_t kw;
    float eps; uint32_t a_off; uint32_t b_off; uint32_t z_sigmoid;
    uint32_t n; uint32_t qkv_row; uint32_t z_row; uint32_t a_row; uint32_t b_row;
};
} // namespace

// DeltaNetStep 设备实现：两次 dispatch 并入当前批处理（不提交），由
// flush()/end_batch() 统一提交。n>1 时走批量卷积/批量递推内核（一次
// 编排放完全部 token），n==1 保持逐 token 内核。任一主缓冲未注册/维度
// 超限则返回 false 让调用方回退 CPU。
bool deltanet_step(const DeltaNetArgs& a) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    // 输入校验：维度合法且不超内核线程组共享内存上限。
    if (a.nk <= 0 || a.nv <= 0 || a.dk <= 0 || a.dv <= 0 || a.kw <= 0)
        return false;
    if (a.nv % a.nk != 0) return false;
    if (a.dk > 128 || a.dv > 128) return false;
    if (!a.qkv_in || !a.z || !a.a || !a.b || !a.out ||
        !a.dn_state || !a.dn_conv_hist ||
        !a.conv_w || !a.a_log || !a.dt_bias || !a.gnorm)
        return false;
    const uint32_t C = (uint32_t)(2 * a.nk * a.dk + a.nv * a.dv);
    const uint32_t n = (uint32_t)(a.n > 1 ? a.n : 1);
    const bool batch = n > 1;
    const uint32_t qkv_row = a.qkv_row ? (uint32_t)a.qkv_row : C;
    const uint32_t z_row = a.z_row ? (uint32_t)a.z_row : (uint32_t)(a.nv * a.dv);
    const uint32_t a_row = a.a_row ? (uint32_t)a.a_row : (uint32_t)a.nv;
    const uint32_t b_row = a.b_row ? (uint32_t)a.b_row : (uint32_t)a.nv;
    id<MTLComputePipelineState> pc =
        pipe(batch ? "gpu_delta_conv_batch" : "gpu_delta_conv");
    id<MTLComputePipelineState> pr =
        pipe(batch ? "gpu_delta_rec_batch" : "gpu_delta_rec");
    if (!pc || !pr) return false;

    std::lock_guard<std::mutex> lk(g_mutex);
    size_t o = 0;
    // 激活/持久状态：必须位于已注册共享内存内。批量时按整个区间绑定，
    // 跨注册分段时退回（调用方回退 CPU）。
    // 逐 token 行宽（n>1 时需绑定整段多 token 区间）。
    auto bind_act = [&](const void* ptr, size_t need, size_t* offp)
        -> id<MTLBuffer> {
        return batch ? seg_of_range(ptr, need, offp) : seg_of(ptr, offp);
    };
    const size_t qkv_need = (size_t)(n - 1) * qkv_row + (size_t)C;
    id<MTLBuffer> qkv_b = bind_act(a.qkv_in, qkv_need, &o);
    if (!qkv_b) return false;
    const size_t qkv_o = o;
    const size_t z_need = (size_t)(n - 1) * z_row + (size_t)a.nv * a.dv;
    id<MTLBuffer> z_b = bind_act(a.z, z_need, &o);
    if (!z_b) return false;
    const size_t z_o = o;
    const size_t ab_tail =
        (size_t)std::max(a.a_off, a.b_off) + (size_t)a.nv;
    id<MTLBuffer> a_b = bind_act(a.a, (size_t)(n - 1) * a_row + ab_tail, &o);
    if (!a_b) return false;
    const size_t a_o = o;
    id<MTLBuffer> b_b = bind_act(a.b, (size_t)(n - 1) * b_row + ab_tail, &o);
    if (!b_b) return false;
    const size_t b_o = o;
    id<MTLBuffer> out_b = bind_act(a.out, z_need, &o);
    if (!out_b) return false;
    const size_t out_o = o;
    id<MTLBuffer> st_b = seg_of(a.dn_state, &o);
    if (!st_b) return false;
    const size_t st_o = o;
    id<MTLBuffer> hist_b = seg_of(a.dn_conv_hist, &o);
    if (!hist_b) return false;
    const size_t hist_o = o;

    // 小常量权重：通常未注册，暂存一份（按指针缓存，权重稳定）；
    // 已注册时按完整区间查找，兼容大 mmap 尾段跨分段边界。
    size_t cw_o = 0;
    id<MTLBuffer> cw_b = seg_of_range(
        a.conv_w, (size_t)C * (size_t)a.kw * sizeof(float), &cw_o);
    if (!cw_b) {
        cw_b = stage_buffer(a.conv_w, (size_t)C * (size_t)a.kw * sizeof(float));
        cw_o = 0;
        if (!cw_b) return false;
    }
    size_t al_o = 0;
    id<MTLBuffer> al_b =
        seg_of_range(a.a_log, (size_t)a.nv * sizeof(float), &al_o);
    if (!al_b) {
        al_b = stage_buffer(a.a_log, (size_t)a.nv * sizeof(float));
        al_o = 0;
        if (!al_b) return false;
    }
    size_t db_o = 0;
    id<MTLBuffer> db_b =
        seg_of_range(a.dt_bias, (size_t)a.nv * sizeof(float), &db_o);
    if (!db_b) {
        db_b = stage_buffer(a.dt_bias, (size_t)a.nv * sizeof(float));
        db_o = 0;
        if (!db_b) return false;
    }
    size_t gn_o = 0;
    id<MTLBuffer> gn_b =
        seg_of_range(a.gnorm, (size_t)a.dv * sizeof(float), &gn_o);
    if (!gn_b) {
        gn_b = stage_buffer(a.gnorm, (size_t)a.dv * sizeof(float));
        gn_o = 0;
        if (!gn_b) return false;
    }

    // D1：卷积 + silu + 历史移位
    {
        BoundBuf bb[3] = {{qkv_b, qkv_o}, {cw_b, cw_o}, {hist_b, hist_o}};
        DeltaConvConstC cc{C, (uint32_t)a.kw, (uint32_t)(a.kw - 1), n, qkv_row};
        encode_locked(c, pc, bb, 3, &cc, sizeof(cc), (C + 63) / 64, 64);
    }
    // D2：递推 + gated RMSNorm
    {
        BoundBuf bb[9] = {
            {qkv_b, qkv_o}, {z_b, z_o}, {a_b, a_o}, {b_b, b_o},
            {out_b, out_o}, {st_b, st_o}, {al_b, al_o}, {db_b, db_o},
            {gn_b, gn_o}
        };
        DeltaRecConstC rc{(uint32_t)a.nk, (uint32_t)a.nv, (uint32_t)a.dk,
                          (uint32_t)a.dv, (uint32_t)a.kw, a.eps,
                          (uint32_t)a.a_off, (uint32_t)a.b_off,
                          (uint32_t)(a.z_sigmoid ? 1 : 0),
                          n, qkv_row, z_row, a_row, b_row};
        encode_locked(c, pr, bb, 9, &rc, sizeof(rc), (uint32_t)a.nv, 128);
    }
    return true;
}

namespace {
struct AttnConstC {
    uint32_t NH, NK, HD, half;
    float scale, eps, softcap;
    uint32_t q_gate, plain_norm, v_norm, write_kv;
    uint32_t lo, len, S, chunk;
    uint32_t kvstride, qstride, ctx_pos;
    uint32_t out_gate;
    uint32_t n, qrow, kvrow, orow, ogrow, rope_tok;
    uint32_t window;
};

// GPU 内部持久 scratch（按槽位复用；增长时旧缓冲不释放，避免与仍在执行
// 队列中被引用的命令缓冲竞争）。调用方持有 g_mutex，不再需要独立互斥量
// 与字符串键查找。
enum AttnScratchSlot { kAttnQh = 0, kAttnPm, kAttnPl, kAttnPo, kAttnSlots };
id<MTLBuffer> ensure_scratch_locked(int slot, size_t bytes) {
    static id<MTLBuffer> slots[kAttnSlots] = {};
    id<MTLBuffer>& b = slots[slot];
    if (!b || (size_t)b.length < bytes) {
        MetalCtx& c = ctx();
        b = [c.device newBufferWithLength:bytes
                                  options:MTLResourceStorageModeShared];
        if (!b) return nil;
    }
    return b;
}

// 可变内容表镜像：按指针复用缓冲，每次调用 memcpy 刷新内容（如每步刷新
// 的 RoPE 表）。不能用 stage_buffer 的指针缓存（那会保留旧内容）。
// 调用方持有 g_mutex：去掉独立互斥量，按原始指针复用缓冲（无字符串键）。
id<MTLBuffer> mirror_const_locked(const void* ptr, size_t nbytes) {
    if (!ptr || nbytes == 0) return nil;
    struct MirrorEntry { id<MTLBuffer> buf; size_t cap; };
    static std::map<const void*, MirrorEntry> cache;
    auto it = cache.find(ptr);
    if (it == cache.end() || it->second.cap < nbytes) {
        MetalCtx& c = ctx();
        id<MTLBuffer> nb = [c.device newBufferWithLength:nbytes
                                                 options:MTLResourceStorageModeShared];
        if (!nb) return nil;
        cache[ptr] = MirrorEntry{nb, nbytes};
        it = cache.find(ptr);
    }
    std::memcpy(it->second.buf.contents, ptr, nbytes);
    return it->second.buf;
}
} // namespace

// 批量 prefill 注意力（n>1）：Q 预处理 / KV 写入 / 因果打分+门控各一次
// dispatch 处理全部 token，避免逐 token 重复发射与短上下文 split 浪费。
// 调用前 attention_decode 已完成公共参数校验。
static bool attention_decode_batch(const AttnArgs& a) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    const uint32_t n = (uint32_t)a.n;
    const uint32_t HD = (uint32_t)a.HD;
    const uint32_t NH = (uint32_t)a.NH;
    const uint32_t NK = (uint32_t)a.NK;
    const uint32_t qstride = HD * (a.q_gate ? 2u : 1u);
    const uint32_t qrow = a.q_row ? (uint32_t)a.q_row : NH * qstride;
    const uint32_t kvrow = a.kv_row ? (uint32_t)a.kv_row : NK * HD;
    const uint32_t orow = a.o_row ? (uint32_t)a.o_row : NH * HD;
    const uint32_t ogrow = a.og_row ? (uint32_t)a.og_row : NH * HD;
    const uint32_t rope_tok = (uint32_t)a.rope_stride;
    const uint32_t grp = NH / NK;
    const bool use_grp = (grp >= 1u && grp <= 4u);
    id<MTLComputePipelineState> p_q = pipe("gpu_attn_qprep_b");
    id<MTLComputePipelineState> p_k = pipe("gpu_attn_kwrite_b");
    id<MTLComputePipelineState> p_v = pipe("gpu_attn_vwrite_b");
    id<MTLComputePipelineState> p_g = pipe("gpu_attn_prefill_grp");
    id<MTLComputePipelineState> p_h = pipe("gpu_attn_prefill_head");
    id<MTLComputePipelineState> p_sb = pipe("gpu_attn_score_b");
    id<MTLComputePipelineState> p_cb = pipe("gpu_attn_combine_b");
    const bool use_split = (p_sb && p_cb && (HD % 32u) == 0u && HD <= 512u);
    if (!p_q || (!use_split && !p_h)) return false;
    if (a.write_kv && (!p_k || !p_v)) return false;
    if (use_grp && !p_g) return false;

    std::lock_guard<std::mutex> lk(g_mutex);
    const size_t q_need = (size_t)(n - 1) * qrow + (size_t)NH * qstride;
    const size_t kv_need = (size_t)(n - 1) * kvrow + (size_t)NK * HD;
    const size_t o_need = (size_t)(n - 1) * orow + (size_t)NH * HD;
    const size_t og_need = (size_t)(n - 1) * ogrow + (size_t)NH * HD;
    size_t qo = 0, oo = 0, kco = 0, vco = 0;
    id<MTLBuffer> qb = seg_of_range(a.qbuf, q_need, &qo);
    if (!qb) return false;
    id<MTLBuffer> ob = seg_of_range(a.out, o_need, &oo);
    if (!ob) return false;
    id<MTLBuffer> kcb = seg_of(a.k_cache, &kco);
    if (!kcb) return false;
    id<MTLBuffer> vcb = seg_of(a.v_cache, &vco);
    if (!vcb) return false;

    size_t qn_o = 0;
    id<MTLBuffer> qnb =
        seg_of_range(a.q_norm_w, (size_t)HD * sizeof(float), &qn_o);
    if (!qnb) {
        qnb = stage_buffer(a.q_norm_w, (size_t)HD * sizeof(float));
        qn_o = 0;
        if (!qnb) return false;
    }
    id<MTLBuffer> knb = nil;
    size_t kn_o = 0;
    if (a.write_kv) {
        knb = seg_of_range(a.k_norm_w, (size_t)HD * sizeof(float), &kn_o);
        if (!knb) {
            knb = stage_buffer(a.k_norm_w, (size_t)HD * sizeof(float));
            kn_o = 0;
            if (!knb) return false;
        }
    }
    id<MTLBuffer> kb = nil;
    id<MTLBuffer> vb = nil;
    size_t kbo = 0, vbo = 0;
    if (a.write_kv) {
        kb = seg_of_range(a.kbuf, kv_need, &kbo);
        if (!kb) return false;
        vb = seg_of_range(a.vbuf, kv_need, &vbo);
        if (!vb) return false;
    }
    id<MTLBuffer> gb = nil;
    size_t go = 0;
    if (a.out_gate) {
        gb = seg_of_range(a.out_gate, og_need, &go);
        if (!gb) return false;
    }

    const size_t rope_need =
        ((size_t)(n - 1) * (size_t)rope_tok + (size_t)a.half) * sizeof(float);
    id<MTLBuffer> rcb = mirror_const_locked(a.rope_cos, rope_need);
    id<MTLBuffer> rsb = mirror_const_locked(a.rope_sin, rope_need);
    if (!rcb || !rsb) return false;
    id<MTLBuffer> qh_b = ensure_scratch_locked(
        kAttnQh, (size_t)n * NH * HD * sizeof(float));
    if (!qh_b) return false;

    AttnConstC ac{};
    ac.NH = NH;
    ac.NK = NK;
    ac.HD = HD;
    ac.half = (uint32_t)a.half;
    ac.scale = a.scale;
    ac.eps = a.eps;
    ac.softcap = a.softcap;
    ac.q_gate = a.q_gate ? 1u : 0u;
    ac.plain_norm = a.plain_norm ? 1u : 0u;
    ac.v_norm = a.v_norm ? 1u : 0u;
    ac.write_kv = a.write_kv ? 1u : 0u;
    ac.lo = 0;
    ac.len = 0;
    uint32_t S_b = 1u;
    if (use_split) {
        const uint32_t last_pos = (uint32_t)a.ctx_pos + n - 1u;
        uint32_t lo_last = 0;
        if (a.window > 0 && (last_pos + 1u) > (uint32_t)a.window)
            lo_last = (last_pos + 1u) - (uint32_t)a.window;
        const uint32_t len_last = last_pos + 1u - lo_last;
        uint32_t s = (len_last + 47u) / 48u;
        if (s < 4u) s = 4u;
        if (s > 32u) s = 32u;
        S_b = s;
        ac.S = s;
        ac.chunk = (len_last + s - 1u) / s;
    } else {
        ac.S = 1;
        ac.chunk = 1;
    }
    ac.kvstride = NK * HD;
    ac.qstride = qstride;
    ac.ctx_pos = (uint32_t)a.ctx_pos;
    ac.out_gate = a.out_gate ? 1u : 0u;
    ac.n = n;
    ac.qrow = qrow;
    ac.kvrow = kvrow;
    ac.orow = orow;
    ac.ogrow = ogrow;
    ac.rope_tok = rope_tok;
    ac.window = a.window > 0 ? (uint32_t)a.window : 0u;

    // 批量 Q 预处理（grid = n * NH）
    {
        BoundBuf bb[5] = {{qb, qo}, {qnb, qn_o}, {rcb, 0}, {rsb, 0},
                          {qh_b, 0}};
        encode_locked(c, p_q, bb, 5, &ac, sizeof(ac), n * NH, 128);
    }
    // 批量 KV 写入（grid = n * NK）
    if (a.write_kv) {
        BoundBuf bb[5] = {{kb, kbo}, {knb, kn_o}, {rcb, 0}, {rsb, 0},
                          {kcb, kco}};
        encode_locked(c, p_k, bb, 5, &ac, sizeof(ac), n * NK, 128);
        BoundBuf bv[2] = {{vb, vbo}, {vcb, vco}};
        encode_locked(c, p_v, bv, 2, &ac, sizeof(ac), n * NK, 128);
    }
    // 因果打分 + 归一化 + 门控（一次写出最终 out）
    if (use_split) {
        const size_t qh_cnt = (size_t)n * NH * S_b;
        id<MTLBuffer> pm_b = ensure_scratch_locked(kAttnPm, qh_cnt * sizeof(float));
        id<MTLBuffer> pl_b = ensure_scratch_locked(kAttnPl, qh_cnt * sizeof(float));
        id<MTLBuffer> po_b = ensure_scratch_locked(kAttnPo, qh_cnt * HD * sizeof(float));
        if (!pm_b || !pl_b || !po_b) return false;
        {
            BoundBuf bb[6] = {{qh_b, 0}, {kcb, kco}, {vcb, vco}, {pm_b, 0}, {pl_b, 0}, {po_b, 0}};
            encode_locked(c, p_sb, bb, 6, &ac, sizeof(ac), n * NH * S_b, 32);
        }
        {
            BoundBuf bb[6] = {{qb, qo}, {pm_b, 0}, {pl_b, 0}, {po_b, 0}, {ob, oo}, {gb ? gb : qb, gb ? go : qo}};
            encode_locked(c, p_cb, bb, 6, &ac, sizeof(ac), n * NH, 32);
        }
    } else {
        BoundBuf bb[6] = {{qh_b, 0}, {kcb, kco}, {vcb, vco}, {qb, qo},
                          {gb ? gb : qb, gb ? go : qo}, {ob, oo}};
        if (use_grp)
            encode_locked(c, p_g, bb, 6, &ac, sizeof(ac), n * NK, 32u * grp);
        else
            encode_locked(c, p_h, bb, 6, &ac, sizeof(ac), n * NH, 32);
    }
    return true;
}

// AttentionDecode 设备实现：K0 Q 预处理 → K1 KV 写入 → K2 打分+在线
// softmax（NH*S 线程组）→ K3 合并+gate，全部并入当前批处理（不提交）。
// 任一主缓冲未注册/维度超限则返回 false 让调用方回退 CPU。
static bool attention_decode_batch(const AttnArgs& a);

bool attention_decode(const AttnArgs& a) {
    MetalCtx& c = ctx();
    if (!c.ok) return false;
    if (a.NH <= 0 || a.NK <= 0 || a.HD <= 0 || a.half <= 0) return false;
    if (a.HD > 512 || (a.HD % 32) != 0) return false;
    if (a.half > a.HD / 2) return false;
    if (a.NH % a.NK != 0) return false;
    if (a.ctx_pos < 0) return false;
    if (!a.qbuf || !a.out || !a.k_cache || !a.v_cache) return false;
    if (!a.q_norm_w || !a.rope_cos || !a.rope_sin) return false;
    if (a.write_kv && (!a.kbuf || !a.vbuf || !a.k_norm_w)) return false;
    if (a.n > 1) return attention_decode_batch(a);

    const uint32_t T = (uint32_t)(a.ctx_pos + 1);
    uint32_t lo = 0u;
    if (a.window > 0 && (int)T > a.window) lo = (uint32_t)((int)T - a.window);
    const uint32_t len = T - lo;
    // 沿 T 切分的 split 数 S：目标每个 split ~64 个 token，使长上下文并行度
    // 随长度增长（旧实现硬上限 64，len >4096 后单 split 串行 token 数增长、
    // 并行度不再提升）。上限由 po scratch 字节预算（32 MiB）约束，避免长
    // ctx 下 po（NH*S*HD*f32）无界膨胀；再叠一个硬上限约束 combine 的
    // O(S) 循环长度。
    const uint64_t po_per_split =
        (uint64_t)a.NH * (uint64_t)a.HD * sizeof(float);
    const uint64_t po_budget = 32ull * 1024ull * 1024ull;
    uint32_t maxS = (uint32_t)std::max<uint64_t>(
        1ull, po_budget / std::max<uint64_t>(1ull, po_per_split));
    if (maxS > 4096u) maxS = 4096u;
    // GQA 分组打分内核：grp = NH/NK ≤ 4 时由一个 threadgroup（32*grp 线程）
    // 处理同一 kv-head 下的全部 query head，K/V 在 simdgroup 间共享（L1
    // 命中），总线程数不变；grid 从 NH*S 降为 NK*S，因此 S 保底 24 组，
    // 避免短上下文线程组过少损失并行度。grp > 4 时退回逐 head 内核。
    const uint32_t grp = (uint32_t)(a.NH / a.NK);
    const bool use_grp = (grp >= 1u && grp <= 4u);
    uint32_t S = (len + 63u) / 64u;
    if (S < 1u) S = 1u;
    if (use_grp && S < 24u) S = 24u;
    if (S > maxS) S = maxS;
    const uint32_t chunk = (len + S - 1u) / S;

    id<MTLComputePipelineState> p_q = pipe("gpu_attn_qprep");
    id<MTLComputePipelineState> p_k = pipe("gpu_attn_kwrite");
    id<MTLComputePipelineState> p_v = pipe("gpu_attn_vwrite");
    id<MTLComputePipelineState> p_s = pipe("gpu_attn_score");
    id<MTLComputePipelineState> p_sg = pipe("gpu_attn_score_grp");
    id<MTLComputePipelineState> p_c = pipe("gpu_attn_combine");
    if (!p_q || !p_k || !p_v || !p_s || !p_c) return false;
    if (use_grp && !p_sg) return false;

    std::lock_guard<std::mutex> lk(g_mutex);
    size_t o = 0;
    id<MTLBuffer> qb = seg_of(a.qbuf, &o);
    if (!qb) return false;
    const size_t qo = o;
    id<MTLBuffer> ob = seg_of(a.out, &o);
    if (!ob) return false;
    const size_t oo = o;
    id<MTLBuffer> kcb = seg_of(a.k_cache, &o);
    if (!kcb) return false;
    const size_t kco = o;
    id<MTLBuffer> vcb = seg_of(a.v_cache, &o);
    if (!vcb) return false;
    const size_t vco = o;

    // 常量权重：未注册则暂存一份（按指针缓存）；已注册时按完整区间
    // 查找，兼容大 mmap 尾段跨分段边界。
    size_t qn_o = 0;
    id<MTLBuffer> qnb =
        seg_of_range(a.q_norm_w, (size_t)a.HD * sizeof(float), &qn_o);
    if (!qnb) {
        qnb = stage_buffer(a.q_norm_w, (size_t)a.HD * sizeof(float));
        qn_o = 0;
        if (!qnb) return false;
    }
    id<MTLBuffer> knb = nil;
    size_t kn_o = 0;
    if (a.write_kv) {
        knb = seg_of_range(a.k_norm_w, (size_t)a.HD * sizeof(float), &kn_o);
        if (!knb) {
            knb = stage_buffer(a.k_norm_w, (size_t)a.HD * sizeof(float));
            kn_o = 0;
            if (!knb) return false;
        }
    }

    // K/V 输入（仅写 cache 时用）。
    id<MTLBuffer> kb = nil;
    id<MTLBuffer> vb = nil;
    size_t kbo = 0;
    size_t vbo = 0;
    if (a.write_kv) {
        kb = seg_of(a.kbuf, &kbo);
        if (!kb) return false;
        vb = seg_of(a.vbuf, &vbo);
        if (!vb) return false;
    }

    // 独立输出门（Muse Glimmer）：与 q 同指针布局 (NH, HD)。
    id<MTLBuffer> gb = nil;
    size_t go = 0;
    if (a.out_gate) {
        gb = seg_of_range(a.out_gate,
                          (size_t)a.NH * a.HD * sizeof(float), &go);
        if (!gb) return false;
    }

    // RoPE 表：每步刷新内容，镜像到 GPU 缓冲。
    id<MTLBuffer> rcb = mirror_const_locked(a.rope_cos,
                                            (size_t)a.half * sizeof(float));
    id<MTLBuffer> rsb = mirror_const_locked(a.rope_sin,
                                            (size_t)a.half * sizeof(float));
    if (!rcb || !rsb) return false;

    // GPU 内部 scratch。
    const size_t pm_bytes = (size_t)a.NH * S * sizeof(float);
    id<MTLBuffer> qh_b = ensure_scratch_locked(
        kAttnQh, (size_t)a.NH * a.HD * sizeof(float));
    id<MTLBuffer> pm_b = ensure_scratch_locked(kAttnPm, pm_bytes);
    id<MTLBuffer> pl_b = ensure_scratch_locked(kAttnPl, pm_bytes);
    id<MTLBuffer> po_b = ensure_scratch_locked(
        kAttnPo, (size_t)a.NH * S * a.HD * sizeof(float));
    if (!qh_b || !pm_b || !pl_b || !po_b) return false;

    AttnConstC ac;
    ac.NH = (uint32_t)a.NH;
    ac.NK = (uint32_t)a.NK;
    ac.HD = (uint32_t)a.HD;
    ac.half = (uint32_t)a.half;
    ac.scale = a.scale;
    ac.eps = a.eps;
    ac.softcap = a.softcap;
    ac.q_gate = (uint32_t)(a.q_gate ? 1 : 0);
    ac.plain_norm = (uint32_t)(a.plain_norm ? 1 : 0);
    ac.v_norm = (uint32_t)(a.v_norm ? 1 : 0);
    ac.write_kv = (uint32_t)(a.write_kv ? 1 : 0);
    ac.lo = lo;
    ac.len = len;
    ac.S = S;
    ac.chunk = chunk;
    ac.kvstride = (uint32_t)a.NK * (uint32_t)a.HD;
    ac.qstride = (uint32_t)a.HD * (a.q_gate ? 2u : 1u);
    ac.ctx_pos = (uint32_t)a.ctx_pos;
    ac.out_gate = (uint32_t)(a.out_gate ? 1 : 0);
    ac.n = 1;
    ac.qrow = 0; ac.kvrow = 0; ac.orow = 0; ac.ogrow = 0; ac.rope_tok = 0;
    ac.window = a.window > 0 ? (uint32_t)a.window : 0u;

    // K0：Q 预处理
    {
        BoundBuf bb[5] = {{qb, qo}, {qnb, qn_o}, {rcb, 0}, {rsb, 0},
                          {qh_b, 0}};
        encode_locked(c, p_q, bb, 5, &ac, sizeof(ac), (uint32_t)a.NH, 128);
    }
    // K1：KV 写入（仅 write_kv）
    if (a.write_kv) {
        BoundBuf bb[5] = {{kb, kbo}, {knb, kn_o}, {rcb, 0}, {rsb, 0},
                          {kcb, kco}};
        encode_locked(c, p_k, bb, 5, &ac, sizeof(ac), (uint32_t)a.NK, 128);
        BoundBuf bv[2] = {{vb, vbo}, {vcb, vco}};
        encode_locked(c, p_v, bv, 2, &ac, sizeof(ac), (uint32_t)a.NK, 128);
    }
    // K2：打分 + 在线 softmax（GQA 分组内核：grid = NK*S，32*grp 线程）
    {
        BoundBuf bb[6] = {{qh_b, 0}, {kcb, kco}, {vcb, vco},
                          {pm_b, 0}, {pl_b, 0}, {po_b, 0}};
        if (use_grp)
            encode_locked(c, p_sg, bb, 6, &ac, sizeof(ac),
                          (uint32_t)a.NK * S, 32u * grp);
        else
            encode_locked(c, p_s, bb, 6, &ac, sizeof(ac),
                          (uint32_t)a.NH * S, 32);
    }
    // K3：合并 + gate（buffer(5) 为独立输出门；无门时绑定占位缓冲）
    {
        BoundBuf bb[6] = {{qb, qo}, {pm_b, 0}, {pl_b, 0}, {po_b, 0},
                          {ob, oo},
                          {gb ? gb : qb, gb ? go : qo}};
        encode_locked(c, p_c, bb, 6, &ac, sizeof(ac), (uint32_t)a.NH, 32);
    }
    return true;
}

// ---- DFlash2 drafter 块前向算子封装：全部先解析再编码，失败不留半成品 dispatch ----
bool dyn_conv_fused(const float* x, const float* dyn, const float* base,
                    float* out, uint32_t n, uint32_t H, uint32_t K,
                    uint32_t groups, uint32_t G, uint32_t dyn_stride) {
    MetalCtx& c = ctx();
    if (!c.ok || n == 0 || H == 0 || K == 0 || groups == 0 || G == 0) return false;
    if (groups * G != H) return false;
    id<MTLComputePipelineState> p = pipe("dflash_dyn_conv");
    if (!p) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    size_t xo = 0, doff = 0, bo = 0, oo = 0;
    id<MTLBuffer> xb = seg_of(x, &xo);
    id<MTLBuffer> db = seg_of(dyn, &doff);
    id<MTLBuffer> ob = seg_of(out, &oo);
    if (!xb || !db || !ob) return false;
    id<MTLBuffer> bb = seg_of_range(base, (size_t)K * H * sizeof(float), &bo);
    if (!bb) {
        bb = stage_buffer(base, (size_t)K * H * sizeof(float));
        bo = 0;
        if (!bb) return false;
    }
    struct DcConst { uint32_t n, H, K, groups, G, dyn_stride; };
    DcConst dc{n, H, K, groups, G, dyn_stride};
    BoundBuf b[4] = {{xb, xo}, {db, doff}, {bb, bo}, {ob, oo}};
    encode_locked(c, p, b, 4, &dc, sizeof(dc), (n * H + 63u) / 64u, 64u);
    return true;
}

bool qk_norm_rope(float* x, const float* w, const float* rope, uint32_t n,
                  uint32_t nheads, uint32_t row_stride, uint32_t HD, float eps) {
    MetalCtx& c = ctx();
    if (!c.ok || n == 0 || nheads == 0 || HD == 0 || HD > 512u || (HD & 1u)) return false;
    id<MTLComputePipelineState> p = pipe("dflash_qk_norm_rope");
    if (!p) return false;
    std::lock_guard<std::mutex> lk(g_mutex);
    size_t xo = 0, ro = 0, wo = 0;
    id<MTLBuffer> xb = seg_of(x, &xo);
    id<MTLBuffer> rb = seg_of(rope, &ro);
    if (!xb || !rb) return false;
    id<MTLBuffer> wb = seg_of_range(w, (size_t)HD * sizeof(float), &wo);
    if (!wb) {
        wb = stage_buffer(w, (size_t)HD * sizeof(float));
        wo = 0;
        if (!wb) return false;
    }
    struct QkConst { uint32_t n, nheads, row_stride, HD, rot_half; float eps; };
    QkConst qc{n, nheads, row_stride, HD, HD / 2u, eps};
    BoundBuf b[3] = {{xb, xo}, {wb, wo}, {rb, ro}};
    encode_locked(c, p, b, 3, &qc, sizeof(qc), n * nheads, 128u);
    return true;
}

bool dflash_bidir_attn(const float* q, const float* kb, const float* vb,
                       const float* kc, const float* vc, float* out,
                       uint32_t n, uint32_t NH, uint32_t NK, uint32_t HD,
                       uint32_t CAP, uint32_t KVD, int64_t ctx_base,
                       int64_t hi_ctx, int64_t pos0, int32_t WIN, float scale) {
    MetalCtx& c = ctx();
    if (!c.ok || n == 0 || n > 64u || NH == 0 || NK == 0 || (NH % NK) != 0) return false;
    if (HD == 0 || HD > 512u || (HD % 32u) != 0 || CAP == 0 || KVD == 0) return false;
    if (ctx_base < 0 || hi_ctx < ctx_base || pos0 < 0) return false;
    id<MTLComputePipelineState> p_s = pipe("dflash_attn_score");
    id<MTLComputePipelineState> p_c = pipe("dflash_attn_combine");
    if (!p_s || !p_c) return false;
    int64_t qp = pos0 + (int64_t)n - 1;
    int64_t lo = WIN > 0 ? std::max<int64_t>(ctx_base, qp - WIN + 1) : ctx_base;
    if (lo > hi_ctx) lo = hi_ctx;
    const uint32_t tot = (uint32_t)(hi_ctx - lo) + n;
    uint32_t S = (tot + 63u) / 64u;
    if (S < 4u) S = 4u;
    if (S > 16u) S = 16u;
    std::lock_guard<std::mutex> lk(g_mutex);
    const size_t slots = (size_t)n * NH * S;
    id<MTLBuffer> pm_b = ensure_scratch_locked(kAttnPm, slots * sizeof(float));
    id<MTLBuffer> pl_b = ensure_scratch_locked(kAttnPl, slots * sizeof(float));
    id<MTLBuffer> po_b = ensure_scratch_locked(kAttnPo, slots * HD * sizeof(float));
    if (!pm_b || !pl_b || !po_b) return false;
    size_t qo = 0, kbo = 0, vbo = 0, kco = 0, vco = 0, oo = 0;
    id<MTLBuffer> qb = seg_of(q, &qo);
    id<MTLBuffer> kbb = seg_of(kb, &kbo);
    id<MTLBuffer> vbb = seg_of(vb, &vbo);
    id<MTLBuffer> kcb = seg_of(kc, &kco);
    id<MTLBuffer> vcb = seg_of(vc, &vco);
    id<MTLBuffer> ob = seg_of(out, &oo);
    if (!qb || !kbb || !vbb || !kcb || !vcb || !ob) return false;
    struct DFlashAttnConst {
        uint32_t n, NH, NK, HD, KVD, CAP, S;
        uint32_t ctx_base, hi_ctx, pos0, WIN;
        float scale;
    } ac{n, NH, NK, HD, KVD, CAP, S, (uint32_t)ctx_base, (uint32_t)hi_ctx,
         (uint32_t)pos0, WIN > 0 ? (uint32_t)WIN : 0u, scale};
    BoundBuf bs[8] = {{qb, qo}, {kcb, kco}, {vcb, vco}, {kbb, kbo},
                      {vbb, vbo}, {pm_b, 0}, {pl_b, 0}, {po_b, 0}};
    encode_locked(c, p_s, bs, 8, &ac, sizeof(ac), n * NH * S, 32u);
    BoundBuf bc[4] = {{pm_b, 0}, {pl_b, 0}, {po_b, 0}, {ob, oo}};
    encode_locked(c, p_c, bc, 4, &ac, sizeof(ac), n * NH, 32u);
    return true;
}

} // namespace duma::metal
