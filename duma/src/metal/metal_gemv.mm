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
                         "avg=%7.1f us gpu_avg=%7.1f us bw=%6.1f GB/s\n",
                         kv.first.c_str(), (unsigned long long)b.calls,
                         b.total_ms, b.gpu_ms,
                         b.total_ms * 1000.0 / (double)b.calls,
                         b.gpu_ms * 1000.0 / (double)b.calls,
                         b.gpu_ms > 0 ? (double)b.bytes / (b.gpu_ms * 1e6)
                                      : 0.0);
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
    // pipeline 缓存
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    // 批处理：连续 GPU dispatch 累积到同一 command buffer/encoder，
    // 直到 flush()（CPU 侧需要读结果前 / 图执行结束）才一次 commit+wait。
    // 每次 commit+wait 有固定同步开销（实测 ~150-270us），逐调用提交
    // 会占解码时间近半，故按段批处理。
    id<MTLCommandBuffer>         pend_cb  = nil;
    id<MTLComputeCommandEncoder> pend_enc = nil;
    bool batch = false;              // 批处理模式：仅图执行期间为 true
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
inline float q4k_slice(const device uint8_t* rowp, const device float* x,
                       uint s, float inv) {
    const device uint8_t* blk = rowp + (size_t)(s >> 3) * 138;
    const float d = (float)*(const device half*)blk;
    const uint8_t scb = blk[2 + (s & 7)];
    const float f0 = d * (float)(scb & 0x0f) * inv;
    const float f1 = d * (float)(scb >> 4) * inv;
    const device uint8_t* bits = blk + 10 + (size_t)(s & 7) * 16;
    const device float* xs = x + (size_t)s * 32;
    float a = 0.0f;
    for (uint j = 0; j < 16; ++j) {
        const uint8_t byte = bits[j];
        const float f = (j < 8) ? f0 : f1;
        a += (((float)(byte & 0x0f) - 7.5f) * f) * xs[2 * j];
        a += (((float)(byte >> 4) - 7.5f) * f) * xs[2 * j + 1];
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
        const device uint8_t* bits0 = b0 + 10 + (size_t)sub * 16;
        const device uint8_t* bits1 = b1 + 10 + (size_t)sub * 16;
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 16; ++j) {
            const uint8_t e0 = bits0[j];
            const uint8_t e1 = bits1[j];
            const float f0 = (j < 8) ? f00 : f01;
            const float f1 = (j < 8) ? f10 : f11;
            const float x0 = xs[2 * j];
            const float x1 = xs[2 * j + 1];
            s0 += ((float)(e0 & 0x0f) - 7.5f) * f0 * x0;
            s0 += ((float)(e0 >> 4) - 7.5f) * f0 * x1;
            s1 += ((float)(e1 & 0x0f) - 7.5f) * f1 * x0;
            s1 += ((float)(e1 >> 4) - 7.5f) * f1 * x1;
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

// ---- 其余量化 dtype 的通用 gemv（布局见 src/quant/quant.cpp）------------
// 说明：下列 helper 只计算本线程负责的元素点积（未归约），由 kernel
// 用 simd_sum + threadgroup 共享内存合并 4 个 simd 组的结果。

// f16：非块量化，行主序 half[cols]；不要求 cols 为 32 倍数。
inline float dot_f16(const device uint8_t* w, const device float* x,
                     uint row, uint tid, uint cols) {
    const device half* rowp =
        (const device half*)(w + (size_t)row * (size_t)cols * 2);
    float acc = 0.0f;
    for (uint i = tid; i < cols; i += 128)
        acc += (float)rowp[i] * x[i];
    return acc;
}

// Q8_0：块 34B = [fp16 d | int8[32]]；cols 必须为 32 倍数。
inline float q8_0_dot(const device uint8_t* w, const device float* x,
                      uint row, uint tid, uint cols) {
    const device uint8_t* rowp =
        w + (size_t)row * ((size_t)(cols >> 5) * 34);
    float acc = 0.0f;
    for (uint s = tid; s < (cols >> 5); s += 128) {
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
                      uint row, uint tid, uint cols) {
    const device uint8_t* rowp =
        w + (size_t)row * ((size_t)(cols >> 5) * 18);
    float acc = 0.0f;
    for (uint s = tid; s < (cols >> 5); s += 128) {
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
                      uint row, uint tid, uint cols) {
    const device uint8_t* rowp =
        w + (size_t)row * ((size_t)(cols >> 8) * 258);
    float acc = 0.0f;
    for (uint s = tid; s < (cols >> 5); s += 128) {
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

// K-quant 通用版（Q2_K/Q3_K/Q5_K；Q4_K/Q6_K 另有特化 kernel）。
// 块头 10B + 32*bits 字节位流；每 32 元素 slice = 2 个 sub-block，
// 位流用 64-bit 滑窗按 LSB-first 解包（与 quant.cpp 完全一致）。
inline float kq_dot(const device uint8_t* w, const device float* x,
                    uint row, uint tid, uint cols, uint bits,
                    uint block_bytes, float mid, float inv_mid) {
    const device uint8_t* rowp =
        w + (size_t)row * ((size_t)(cols >> 8) * block_bytes);
    const uint mask = (1u << bits) - 1u;
    const uint slice_bytes = bits * 4u;   // 32 * bits / 8
    float acc = 0.0f;
    for (uint s = tid; s < (cols >> 5); s += 128) {
        const device uint8_t* blk = rowp + (size_t)(s >> 3) * block_bytes;
        const float d = (float)*(const device half*)blk;
        const uint8_t scb = blk[2 + (s & 7)];
        const float f0 = d * (float)(scb & 0x0f) * inv_mid;
        const float f1 = d * (float)(scb >> 4) * inv_mid;
        const device uint8_t* bp = blk + 10 + (size_t)(s & 7) * slice_bytes;
        const device float* xs = x + (size_t)s * 32;
        uint64_t win = 0;
        uint have = 0, pos = 0;
        for (uint e = 0; e < 32; ++e) {
            while (have < bits) {
                win |= (uint64_t)bp[pos++] << have;
                have += 8;
            }
            const uint q = (uint)(win & mask);
            win >>= bits;
            have -= bits;
            const float f = (e < 16) ? f0 : f1;
            acc += (((float)q - mid) * f) * xs[e];
        }
    }
    return acc;
}

#define GEMV_KERNEL(NAME, EXPR)                                             \
kernel void NAME(const device uint8_t* w [[buffer(0)]],                     \
                 const device float* x [[buffer(1)]],                       \
                 device float* y [[buffer(2)]],                            \
                 constant uint2& dims [[buffer(3)]],                        \
                 uint row [[threadgroup_position_in_grid]],                 \
                 uint tid [[thread_position_in_threadgroup]]) {             \
    float acc = (EXPR);                                                     \
    acc = simd_sum(acc);                                                    \
    threadgroup float partial[4];                                           \
    if ((tid & 31) == 0) partial[tid >> 5] = acc;                           \
    threadgroup_barrier(mem_flags::mem_threadgroup);                        \
    if (tid == 0)                                                           \
        y[row] = partial[0] + partial[1] + partial[2] + partial[3];         \
}

#define GEMV2_KERNEL(NAME, EXPR1, EXPR2)                                    \
kernel void NAME(const device uint8_t* w1 [[buffer(0)]],                    \
                 const device uint8_t* w2 [[buffer(1)]],                    \
                 const device float* x [[buffer(2)]],                       \
                 device float* y1 [[buffer(3)]],                            \
                 device float* y2 [[buffer(4)]],                            \
                 constant uint2& dims [[buffer(5)]],                        \
                 uint row [[threadgroup_position_in_grid]],                 \
                 uint tid [[thread_position_in_threadgroup]]) {             \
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
        y1[row] = partial[0] + partial[1] + partial[2] + partial[3];        \
        y2[row] = partial2[0] + partial2[1] + partial2[2] + partial2[3];    \
    }                                                                       \
}

// f16
GEMV_KERNEL(gemv_f16,
    dot_f16(w, x, row, tid, dims.y))
GEMV2_KERNEL(gemv2_f16,
    dot_f16(w1, x, row, tid, dims.y),
    dot_f16(w2, x, row, tid, dims.y))

// Q8_0 / Q4_0
GEMV_KERNEL(gemv_q8_0,
    q8_0_dot(w, x, row, tid, dims.y))
GEMV2_KERNEL(gemv2_q8_0,
    q8_0_dot(w1, x, row, tid, dims.y),
    q8_0_dot(w2, x, row, tid, dims.y))
GEMV_KERNEL(gemv_q4_0,
    q4_0_dot(w, x, row, tid, dims.y))
GEMV2_KERNEL(gemv2_q4_0,
    q4_0_dot(w1, x, row, tid, dims.y),
    q4_0_dot(w2, x, row, tid, dims.y))

// Q2_K / Q3_K / Q5_K（mid = (2^bits - 1) / 2）
GEMV_KERNEL(gemv_q2k,
    kq_dot(w, x, row, tid, dims.y, 2u, 74u, 1.5f, 1.0f / 1.5f))
GEMV2_KERNEL(gemv2_q2k,
    kq_dot(w1, x, row, tid, dims.y, 2u, 74u, 1.5f, 1.0f / 1.5f),
    kq_dot(w2, x, row, tid, dims.y, 2u, 74u, 1.5f, 1.0f / 1.5f))
GEMV_KERNEL(gemv_q3k,
    kq_dot(w, x, row, tid, dims.y, 3u, 106u, 3.5f, 1.0f / 3.5f))
GEMV2_KERNEL(gemv2_q3k,
    kq_dot(w1, x, row, tid, dims.y, 3u, 106u, 3.5f, 1.0f / 3.5f),
    kq_dot(w2, x, row, tid, dims.y, 3u, 106u, 3.5f, 1.0f / 3.5f))
GEMV_KERNEL(gemv_q5k,
    kq_dot(w, x, row, tid, dims.y, 5u, 170u, 15.5f, 1.0f / 15.5f))
GEMV2_KERNEL(gemv2_q5k,
    kq_dot(w1, x, row, tid, dims.y, 5u, 170u, 15.5f, 1.0f / 15.5f),
    kq_dot(w2, x, row, tid, dims.y, 5u, 170u, 15.5f, 1.0f / 15.5f))

// Q6_K（gemv 已有特化实现，gemv2 复用通用滑窗）
GEMV2_KERNEL(gemv2_q6k,
    kq_dot(w1, x, row, tid, dims.y, 6u, 202u, 31.5f, 1.0f / 31.5f),
    kq_dot(w2, x, row, tid, dims.y, 6u, 202u, 31.5f, 1.0f / 31.5f))

// Q8_K
GEMV_KERNEL(gemv_q8_k,
    q8_k_dot(w, x, row, tid, dims.y))
GEMV2_KERNEL(gemv2_q8_k,
    q8_k_dot(w1, x, row, tid, dims.y),
    q8_k_dot(w2, x, row, tid, dims.y))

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
struct DeltaConvConst { uint C; uint kw; uint hist_rows; };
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

// D2：每个 v-head 的 recurrent gated delta rule + gated RMSNorm * z 门。
// 每个 threadgroup 处理一个 v-head；线程负责状态矩阵的列 d（dv 维）。
// 三段严格同序（decay*S → u=(v-Sᵀk)*beta → S+=k uᵀ），与 CPU 参考对齐。
struct DeltaRecConst {
    uint nklin; uint nv; uint dk; uint dv; uint kw; float eps;
    uint a_off; uint b_off; uint z_sigmoid;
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

// ---- AttentionDecode（GQA + QK-norm + RoPE + 在线 softmax + gate）--------
// 共享内存数组按 head_dim 上限 512 固定尺寸（Qwen3.5 HD=256 / Gemma4 512）。
struct AttnConst {
    uint NH; uint NK; uint HD; uint rot_half;
    float scale; float eps; float softcap;
    uint q_gate; uint plain_norm; uint v_norm; uint write_kv;
    uint lo; uint len; uint S; uint chunk;
    uint kvstride; uint qstride; uint ctx_pos;
    uint out_gate;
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
    // 调用方通常在 g_mutex 之外取 pipeline；c.pipes 是共享 std::map，
    // 用独立互斥量保护（与 g_mutex 无反向嵌套），避免并发首次编译竞争。
    static std::mutex pipe_m;
    std::lock_guard<std::mutex> lk(pipe_m);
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
    static std::mutex m;
    std::lock_guard<std::mutex> lk(m);
    static std::map<std::pair<const void*, size_t>, id<MTLBuffer>> cache;
    auto key = std::make_pair(p, nbytes);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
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
    // q4k 单矩阵内核每个 threadgroup 处理相邻两行（grid = ceil(rows/2)），
    // 每行 128 线程；列数偏小（slice 数 < 64）时降到 32 线程/行避免大量
    // 空闲线程。其余 dtype 仍是一行一组、128 线程。
    const uint32_t tg = (dtype == 12) ? ((cols >= 2048u) ? 128u : 32u) : 128u;
    const uint32_t grid =
        (dtype == 12) ? ((rows >> 1) + (rows & 1u)) : rows;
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
    return run_bound(fn, ptrs, 5, dims, sizeof(dims), rows, 128, wbytes,
                     needs);
}

// 批量 GEMM（half MMA）：仅 Q4_K(12)/Q6_K(14)，cols % 256 == 0；
// 线程组 tile = 32 行 × 32 token，K 按 128 分块，grid = 行块数 × token 块数。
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
    id<MTLComputePipelineState> p = pipe("gpu_rmsnorm");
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
    encode_locked(c, p, bb, 3, &rc, sizeof(rc), rows, 128);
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
struct DeltaConvConstC { uint32_t C; uint32_t kw; uint32_t hist_rows; };
struct DeltaRecConstC {
    uint32_t nklin; uint32_t nv; uint32_t dk; uint32_t dv; uint32_t kw;
    float eps; uint32_t a_off; uint32_t b_off; uint32_t z_sigmoid;
};
} // namespace

// DeltaNetStep 设备实现：两次 dispatch 并入当前批处理（不提交），由
// flush()/end_batch() 统一提交。任一主缓冲未注册/维度超限则返回 false
// 让调用方回退 CPU。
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
    id<MTLComputePipelineState> pc = pipe("gpu_delta_conv");
    id<MTLComputePipelineState> pr = pipe("gpu_delta_rec");
    if (!pc || !pr) return false;

    std::lock_guard<std::mutex> lk(g_mutex);
    size_t o = 0;
    // 激活/持久状态：必须位于已注册共享内存内。
    id<MTLBuffer> qkv_b = seg_of(a.qkv_in, &o);
    if (!qkv_b) return false;
    const size_t qkv_o = o;
    id<MTLBuffer> z_b = seg_of(a.z, &o);
    if (!z_b) return false;
    const size_t z_o = o;
    id<MTLBuffer> a_b = seg_of(a.a, &o);
    if (!a_b) return false;
    const size_t a_o = o;
    id<MTLBuffer> b_b = seg_of(a.b, &o);
    if (!b_b) return false;
    const size_t b_o = o;
    id<MTLBuffer> out_b = seg_of(a.out, &o);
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
        DeltaConvConstC cc{C, (uint32_t)a.kw, (uint32_t)(a.kw - 1)};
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
                          (uint32_t)(a.z_sigmoid ? 1 : 0)};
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
};

// GPU 内部持久 scratch（按名字复用；增长时旧缓冲保留不释放，避免与仍在
// 执行队列中被引用的命令缓冲竞争）。
id<MTLBuffer> ensure_scratch_locked(const char* name, size_t bytes) {
    static std::mutex m;
    std::lock_guard<std::mutex> lk(m);
    static std::map<std::string, id<MTLBuffer>> slots;
    id<MTLBuffer>& b = slots[name];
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
id<MTLBuffer> mirror_const_locked(const void* ptr, size_t nbytes) {
    if (!ptr || nbytes == 0) return nil;
    static std::mutex m;
    std::lock_guard<std::mutex> lk(m);
    static std::map<const void*, id<MTLBuffer>> slots;
    id<MTLBuffer>& b = slots[ptr];
    if (!b || (size_t)b.length < nbytes) {
        MetalCtx& c = ctx();
        b = [c.device newBufferWithLength:nbytes
                                  options:MTLResourceStorageModeShared];
        if (!b) return nil;
    }
    std::memcpy(b.contents, ptr, nbytes);
    return b;
}
} // namespace

// AttentionDecode 设备实现：K0 Q 预处理 → K1 KV 写入 → K2 打分+在线
// softmax（NH*S 线程组）→ K3 合并+gate，全部并入当前批处理（不提交）。
// 任一主缓冲未注册/维度超限则返回 false 让调用方回退 CPU。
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
        "attn_qh", (size_t)a.NH * a.HD * sizeof(float));
    id<MTLBuffer> pm_b = ensure_scratch_locked("attn_pm", pm_bytes);
    id<MTLBuffer> pl_b = ensure_scratch_locked("attn_pl", pm_bytes);
    id<MTLBuffer> po_b = ensure_scratch_locked(
        "attn_po", (size_t)a.NH * S * a.HD * sizeof(float));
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

} // namespace duma::metal
