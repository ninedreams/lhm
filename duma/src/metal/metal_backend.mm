// duma Metal backend (macOS): MTLBuffer memory + compute kernels.
// Kernel source is embedded and compiled at runtime so the build needs no
// extra Metal toolchain step. Unsupported ops fall back to the CPU kernels
// on the shared-storage buffer (correctness first).
#import <Metal/Metal.h>

#include <cstdio>
#include <cstring>
#include <map>

#include "duma/backend.h"
#include "cpu/ops_cpu.h"
#include "duma/tensor.h"

namespace duma::metal {

namespace {

// ---- embedded kernel source ----------------------------------------------
static NSString* kKernelSource = @R"METAL(
#include <metal_stdlib>
using namespace metal;

// C[M,N] = A[M,K] @ B[K,N]，行主序 f32。
// 32x32 tile 分块（BK=8）：tg 8x8=64 线程，每线程算 4x4 微块，
// A/B tile 进 threadgroup memory 复用（实测优于 64x64/256 线程：
// 小组在 M1 上占用率更高）。
// grid = (ceil(N/32), ceil(M/32))，边界用 0 填充、store 前守护。
kernel void matmul(device const float* a,
                   device const float* b,
                   device float* c,
                   constant uint3& dims,   // (K, N, M)
                   uint2 gid [[threadgroup_position_in_grid]],
                   uint2 lid [[thread_position_in_threadgroup]]) {
    const uint K = dims.x, N = dims.y, M = dims.z;
    const uint m0 = gid.y * 32;   // tile 左上角
    const uint n0 = gid.x * 32;
    threadgroup float tma[8 * 32];
    threadgroup float tmb[8 * 32];

    float acc[4][4] = {};
    const uint tid = lid.y * 8 + lid.x;   // 0..63
    const uint lm  = lid.y * 4;           // 行内偏移 (M 方向)
    const uint ln  = lid.x * 4;           // 列内偏移 (N 方向)

    for (uint k0 = 0; k0 < K; k0 += 8) {
        // 256 元素 / 64 线程 = 每线程 4 个；越界补 0。
        // A tile：k = e&7（行内连续，合并读）；tma 布局 [k*32+m]。
        // B tile：n = e&31（行内连续，合并读）；tmb 布局 [k*32+n]。
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const uint e  = tid + i * 64;
            const uint ka = e & 7,  ma = e >> 3;
            const uint kb = e >> 5, nb = e & 31;
            tma[ka * 32 + ma] =
                ((k0 + ka) < K && (m0 + ma) < M)
                    ? a[(m0 + ma) * K + k0 + ka] : 0.0f;
            tmb[kb * 32 + nb] =
                ((k0 + kb) < K && (n0 + nb) < N)
                    ? b[(k0 + kb) * N + n0 + nb] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0; k < 8; ++k) {
            float ar[4], br[4];
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                ar[j] = tma[k * 32 + lm + j];
                br[j] = tmb[k * 32 + ln + j];
            }
            #pragma unroll
            for (uint j = 0; j < 4; ++j)
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    acc[j][i] += ar[j] * br[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        if (m0 + lm + j >= M) continue;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            if (n0 + ln + i >= N) continue;
            c[(m0 + lm + j) * N + n0 + ln + i] = acc[j][i];
        }
    }
}

kernel void add(device const float* a, device const float* b,
                device float* c, uint i [[thread_position_in_grid]]) {
    c[i] = a[i] + b[i];
}

kernel void mul(device const float* a, device const float* b,
                device float* c, uint i [[thread_position_in_grid]]) {
    c[i] = a[i] * b[i];
}

kernel void silu(device const float* x, device float* y,
                 uint i [[thread_position_in_grid]]) {
    const float v = x[i];
    y[i] = v / (1.0f + exp(-v));
}

kernel void scale_op(device const float* x, device float* y,
                     constant float& s,
                     uint i [[thread_position_in_grid]]) {
    y[i] = x[i] * s;
}

// y[r,:] = x[r,:] * rsqrt(mean(x^2)+eps) * w[:]
// 每行一个 128 线程组：strided 累加 + simd_sum 归约（4 组 partial），
// 替代原 per-thread 全行循环（每行 O(n^2)）。
kernel void rmsnorm(device const float* x, device const float* w,
                    device float* y, constant uint& n,
                    uint r [[threadgroup_position_in_grid]],
                    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float partial[4];
    float ss = 0.0f;
    for (uint i = lid; i < n; i += 128) {
        const float v = x[r * n + i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if ((lid & 31) == 0) partial[lid >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = partial[0] + partial[1] + partial[2] + partial[3];
    const float inv = rsqrt(total / (float)n + 1e-5f);
    for (uint i = lid; i < n; i += 128)
        y[r * n + i] = x[r * n + i] * inv * w[i];
}

// softmax along the last dim; 每行一个 128 线程组
// （simd_max / simd_sum 归约，替代原单线程串行扫行）
kernel void softmax(device const float* x, device float* y,
                    constant uint& n,
                    uint r [[threadgroup_position_in_grid]],
                    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup float pmax[4];
    threadgroup float psum[4];
    float mx = -INFINITY;
    for (uint i = lid; i < n; i += 128) mx = max(mx, x[r * n + i]);
    mx = simd_max(mx);
    if ((lid & 31) == 0) pmax[lid >> 5] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = max(max(pmax[0], pmax[1]), max(pmax[2], pmax[3]));
    float sum = 0.0f;
    for (uint i = lid; i < n; i += 128) {
        const float e = exp(x[r * n + i] - mx);
        y[r * n + i] = e;   // 先写未归一化值，末轮统一缩放
        sum += e;
    }
    sum = simd_sum(sum);
    if ((lid & 31) == 0) psum[lid >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = 1.0f / (psum[0] + psum[1] + psum[2] + psum[3]);
    for (uint i = lid; i < n; i += 128)
        y[r * n + i] *= inv;
}

// RoPE; grid=(hd/2, rows); tp=(theta, pos0)
kernel void rope(device const float* q, device float* y,
                 constant float2& tp, constant uint& hd,
                 uint2 gid [[thread_position_in_grid]]) {
    const uint r = gid.y;
    const uint i = gid.x;              // pair index
    const float theta = tp.x;
    const float pos   = tp.y + (float)r;
    const float freq  = pow(theta, -(float)(2 * i) / (float)hd);
    const float ang   = pos * freq;
    const float c = cos(ang), s = sin(ang);
    const float x0 = q[r * hd + 2 * i];
    const float x1 = q[r * hd + 2 * i + 1];
    y[r * hd + 2 * i]     = x0 * c - x1 * s;
    y[r * hd + 2 * i + 1] = x0 * s + x1 * c;
}

kernel void copy32(device const float* src, device float* dst,
                   uint i [[thread_position_in_grid]]) {
    dst[i] = src[i];
}
)METAL";

struct Shape2 { uint32_t x, y; };
struct Shape3 { uint32_t x, y, z; };

class MetalBackend;

class MetalBuffer final : public Buffer {
public:
    MetalBuffer(Backend* be, size_t bytes, void* contents)
        : Buffer(be, bytes, contents) {}
};

class MetalBackendState;

class MetalBackend final : public Backend {
public:
    const char* name() const override { return "metal"; }

    static BackendPtr create() {
        auto b = std::shared_ptr<MetalBackend>(new MetalBackend());
        if (!b->device_) return nullptr;
        return b;
    }

    BufferPtr alloc(size_t bytes) override {
        if (bytes == 0) bytes = 4;
        id<MTLBuffer> buf =
            [device_ newBufferWithLength:bytes
                                 options:MTLResourceStorageModeShared];
        check(buf != nil, "metal: buffer alloc failed");
        auto out = std::make_shared<MetalBuffer>(this, bytes, buf.contents);
        bufs_[out.get()] = buf; // keep the MTLBuffer alive with the wrapper
        return out;
    }

    void upload(Buffer& buf, const void* host, size_t bytes,
                size_t offset) override {
        check(offset + bytes <= buf.size(), "metal.upload: out of range");
        std::memcpy((char*)buf.raw() + offset, host, bytes);
    }

    void download(const Buffer& buf, void* host, size_t bytes,
                  size_t offset) override {
        check(offset + bytes <= buf.size(), "metal.download: out of range");
        std::memcpy(host, (const char*)buf.raw() + offset, bytes);
    }

    void dispatch(OpCode op, const std::vector<Tensor*>& ins,
                  const std::vector<float>& fargs) override;

private:
    MetalBackend() {
        device_ = MTLCreateSystemDefaultDevice();
        if (!device_) return;
        queue_ = [device_ newCommandQueue];
        NSError* err = nil;
        library_ = [device_ newLibraryWithSource:kKernelSource
                                          options:nil
                                            error:&err];
        if (!library_) {
            std::fprintf(stderr, "duma(metal): shader compile failed: %s\n",
                         err.localizedDescription.UTF8String);
            device_ = nil;
        }
    }

    id<MTLComputePipelineState> pipeline(const char* fn) {
        auto it = pipes_.find(fn);
        if (it != pipes_.end()) return it->second;
        id<MTLFunction> f = [library_ newFunctionWithName:@(fn)];
        check(f != nil, std::string("metal: kernel '") + fn + "' not found");
        NSError* err = nil;
        id<MTLComputePipelineState> p =
            [device_ newComputePipelineStateWithFunction:f error:&err];
        check(p != nil, "metal: pipeline create failed");
        pipes_[fn] = p;
        return p;
    }

    id<MTLBuffer> buffer_of(const Tensor& t) {
        auto it = bufs_.find(t.buffer().get());
        check(it != bufs_.end(), "metal: foreign buffer");
        return it->second;
    }

    // enqueue + commit + wait (synchronous semantics like the CPU backend)
    void run(id<MTLComputePipelineState> p,
             const std::vector<id<MTLBuffer>>& bufs,
             const std::vector<std::pair<const void*, size_t>>& consts,
             MTLSize grid, MTLSize tg, bool by_groups = false) {
        auto cb = [queue_ commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p];
        for (size_t i = 0; i < bufs.size(); ++i)
            [enc setBuffer:bufs[i] offset:0 atIndex:(uint32_t)i];
        for (size_t i = 0; i < consts.size(); ++i)
            [enc setBytes:consts[i].first length:consts[i].second
                 atIndex:(uint32_t)(bufs.size() + i)];
        if (by_groups)
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        else
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    id<MTLDevice>       device_  = nil;
    id<MTLLibrary>      library_ = nil;
    id<MTLCommandQueue> queue_   = nil;
    std::map<std::string, id<MTLComputePipelineState>> pipes_;
    std::map<const Buffer*, id<MTLBuffer>> bufs_;
};

void MetalBackend::dispatch(OpCode op, const std::vector<Tensor*>& ins,
                            const std::vector<float>& fargs) {
    check(ins.size() >= 1, "metal.dispatch: need tensors");
    Tensor& out = *ins.back();
    const size_t n = (size_t)out.numel();

    switch (op) {
        case OpCode::MATMUL: {
            check(ins.size() == 3, "metal matmul: (a,b,c)");
            Tensor& A = *ins[0];
            Tensor& B = *ins[1];
            check(A.is_contiguous() && B.is_contiguous() &&
                      out.is_contiguous(),
                  "metal matmul: contiguous required");
            const uint32_t M = (uint32_t)A.dim(0);
            const uint32_t K = (uint32_t)A.dim(1);
            const uint32_t N = (uint32_t)B.dim(1);
            Shape3 dims{K, N, M};
            // 32x32 输出 tile / (8x8) 线程组（dispatchThreadgroups：
            // 内核读取 threadgroup_position_in_grid）
            run(pipeline("matmul"),
                {buffer_of(A), buffer_of(B), buffer_of(out)},
                {{&dims, sizeof(dims)}},
                MTLSizeMake((N + 31) / 32, (M + 31) / 32, 1),
                MTLSizeMake(8, 8, 1), /*by_groups=*/true);
            break;
        }
        case OpCode::ADD:
        case OpCode::MUL: {
            check(ins.size() == 3, "metal add/mul: (a,b,c)");
            const char* fn = op == OpCode::ADD ? "add" : "mul";
            run(pipeline(fn),
                {buffer_of(*ins[0]), buffer_of(*ins[1]), buffer_of(out)},
                {}, MTLSizeMake(n, 1, 1), MTLSizeMake(64, 1, 1));
            break;
        }
        case OpCode::SILU: {
            run(pipeline("silu"), {buffer_of(*ins[0]), buffer_of(out)}, {},
                MTLSizeMake(n, 1, 1), MTLSizeMake(64, 1, 1));
            break;
        }
        case OpCode::SCALE: {
            check(fargs.size() == 1, "metal scale: need 1 scalar");
            run(pipeline("scale_op"), {buffer_of(*ins[0]), buffer_of(out)},
                {{fargs.data(), sizeof(float)}},
                MTLSizeMake(n, 1, 1), MTLSizeMake(64, 1, 1));
            break;
        }
        case OpCode::RMSNORM: {
            check(ins.size() == 3, "metal rmsnorm: (x,w,y)");
            Tensor& X = *ins[0];
            check(X.ndim() == 2, "metal rmsnorm: 2D x");
            const uint32_t rows = (uint32_t)X.dim(0);
            const uint32_t cols = (uint32_t)X.dim(1);
            // 每行一个 128 线程组（dispatchThreadgroups）
            run(pipeline("rmsnorm"),
                {buffer_of(X), buffer_of(*ins[1]), buffer_of(out)},
                {{&cols, sizeof(cols)}},
                MTLSizeMake(rows, 1, 1), MTLSizeMake(128, 1, 1),
                /*by_groups=*/true);
            break;
        }
        case OpCode::SOFTMAX: {
            Tensor& X = *ins[0];
            check(X.ndim() == 2, "metal softmax: 2D x");
            const uint32_t rows = (uint32_t)X.dim(0);
            const uint32_t cols = (uint32_t)X.dim(1);
            run(pipeline("softmax"), {buffer_of(X), buffer_of(out)},
                {{&cols, sizeof(cols)}},
                MTLSizeMake(rows, 1, 1), MTLSizeMake(128, 1, 1),
                /*by_groups=*/true);
            break;
        }
        case OpCode::ROPE: {
            check(ins.size() == 2 && fargs.size() == 2,
                  "metal rope: (q,y) + [theta,pos]");
            Tensor& Q = *ins[0];
            check(Q.ndim() == 2, "metal rope: 2D q");
            const uint32_t rows = (uint32_t)Q.dim(0);
            const uint32_t hd   = (uint32_t)Q.dim(1);
            check(hd % 2 == 0, "metal rope: even head_dim");
            const float tp[2] = {fargs[0], fargs[1]};
            run(pipeline("rope"), {buffer_of(Q), buffer_of(out)},
                {{tp, sizeof(tp)}, {&hd, sizeof(hd)}},
                MTLSizeMake(hd / 2, rows, 1), MTLSizeMake(16, 8, 1));
            break;
        }
        case OpCode::COPY: {
            Tensor& S = *ins[0];
            check(S.dtype() == out.dtype(),
                  "metal copy: dtype cast not supported");
            run(pipeline("copy32"), {buffer_of(S), buffer_of(out)}, {},
                MTLSizeMake(n, 1, 1), MTLSizeMake(64, 1, 1));
            break;
        }
        default: {
            // Shared storage lets CPU kernels execute directly on the same
            // memory: correctness-first fallback for the remaining ops.
            switch (op) {
                case OpCode::GEMV:           cpu::gemv(ins); break;
                case OpCode::KV_CACHE_APPEND:cpu::kv_cache_append(ins); break;
                case OpCode::TRANSPOSE_2D:   cpu::transpose_2d(ins); break;
                default:
                    check(false, "metal: unsupported op");
            }
            break;
        }
    }
}

const bool registered = [] {
    if (BackendPtr b = MetalBackend::create()) {
        (void)b;
        BackendRegistry::instance().add("metal", &MetalBackend::create);
    }
    return true;
}();

} // namespace

} // namespace duma::metal
