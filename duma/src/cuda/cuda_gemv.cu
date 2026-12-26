// duma CUDA 量化 gemv（模型权重投影走 NVIDIA GPU）。
//
// 离散显存策略（与 Metal 统一内存零拷贝不同）：
//   - register_weights：权重整体 cudaMemcpy 到显存（一次性）；
//   - gemv/gemm：x 主机->设备、内核计算、y 设备->主机（同步返回）；
//   - 注册表按 [base, base+bytes) 区间查 w 所属区域，换算设备偏移。
// 任何失败路径返回 false，调用方（ModelBase::wgemv*）回退 CPU。
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

#include <cuda_runtime.h>

#include "cuda/cuda_kernels.cuh"
#include "duma/cuda_gemv.h"

namespace duma::cuda {

namespace {

#define CU_OK(call) ((call) == cudaSuccess)

struct Region {
    const uint8_t* host;
    size_t         bytes;
    uint8_t*       dev;
};

struct Ctx {
    std::mutex          mu;
    std::vector<Region> regions;   // 已注册权重区间（host -> device 副本）
    float*              x_dev  = nullptr;  // gemv 输入 scratch
    float*              y_dev  = nullptr;  // gemv 输出 scratch（gemv2 用两段）
    size_t              x_cap  = 0;        // 元素数
    size_t              y_cap  = 0;        // 元素数（单矩阵）
    // pinned host buffer（异步 H2D 零拷贝 DMA）
    float *x_pinned     = nullptr;
    size_t x_pinned_cap = 0;
    cudaStream_t stream = nullptr;
    bool ready          = false;
    // 显存预留（scratch/KV cache/驱动开销），默认 1GB
    size_t vram_reserve_bytes = 1ull << 30;

    // 单例：进程级 GPU 上下文（设备 0）。GPU 不存在时 ready=false。
    static Ctx& instance() {
        static Ctx c;
        return c;
    }

    bool init() {
        if (ready) return true;
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) return false;
        if (cudaSetDevice(0) != cudaSuccess) return false;
        if (cudaStreamCreate(&stream) != cudaSuccess)
            return false;
        ready = true;
        return true;
    }

    // 保证 x/y scratch 容量（元素数）。失败（显存不足）返回 false。
    bool ensure_scratch(size_t x_elems, size_t y_elems) {
        if (x_cap < x_elems) {
            if (x_dev) cudaFree(x_dev);
            x_dev = nullptr;
            if (cudaMalloc(&x_dev, x_elems * sizeof(float)) != cudaSuccess)
                return false;
            x_cap = x_elems;
        }
        // pinned host buffer（异步 DMA 要求页锁定内存）
        if (x_pinned_cap < x_elems) {
            if (x_pinned)
                cudaFreeHost(x_pinned);
            x_pinned = nullptr;
            if (cudaMallocHost(&x_pinned, x_elems * sizeof(float)) != cudaSuccess)
                return false;
            x_pinned_cap = x_elems;
        }
        // y_dev 布局：y1 在前 y_elems，gemv2 时 y2 紧随其后
        const size_t need = y_elems * 2;
        if (y_cap < need) {
            if (y_dev) cudaFree(y_dev);
            y_dev = nullptr;
            if (cudaMalloc(&y_dev, need * sizeof(float)) != cudaSuccess)
                return false;
            y_cap = need;
        }
        return true;
    }

    // 查找包含 p 的注册区域；未找到返回 nullptr
    const Region* find(const void* p) const {
        for (const auto& r : regions) {
            if (p >= r.host && p < r.host + r.bytes) return &r;
        }
        return nullptr;
    }
};

constexpr int kWarp = 32;  // 量化 gemv 内核每行一个 warp

// dtype 码（lmf/quant.h）：1=f16, 8=q8_0, 9=q4_0, 10..15=q2_k..q8_k
bool dtype_supported(uint32_t dt) {
    switch (dt) {
        case 0: case 1: case 8: case 9:
        case 10: case 11: case 12: case 13: case 14: case 15:
            return true;
        default:
            return false;
    }
}

// 通用形状约束：cols 为块整数倍（K-quant 256 / 基础块 32）
bool shape_ok(uint32_t dt, uint32_t rows, uint32_t cols) {
    if (rows == 0 || cols == 0) return false;
    if (rows > 0x7ffffffu || cols > 0x7ffffffu) return false;  // grid 上限保护
    switch (dt) {
        case 10: case 11: case 12: case 13: case 14: case 15:
            return (cols & 255) == 0;   // K-quant super-block
        case 8: case 9:
            return (cols & 31) == 0;    // 基础块 32
        default:
            return true;                // f16
    }
}

// K-quant 位宽（dtype 码 -> bits）；非 2..6 返回 0
int kq_bits(uint32_t dt) {
    switch (dt) {
        case 10: return 2;
        case 11: return 3;
        case 12: return 4;
        case 13: return 5;
        case 14: return 6;
        default: return 0;
    }
}

template <int BITS>
void launch_gemv_kq(const uint8_t *wdev, const float *xdev, float *ydev, uint32_t rows,
                    uint32_t cols, cudaStream_t s) {
    k_gemv_kq<BITS><<<rows, kWarp, 0, s>>>(wdev, xdev, ydev, rows, cols);
}

template <int BITS>
void launch_gemv2_kq(const uint8_t *w1dev, const uint8_t *w2dev, const float *xdev, float *y1dev,
                     float *y2dev, uint32_t rows, uint32_t cols, cudaStream_t s) {
    k_gemv2_kq<BITS><<<rows, kWarp, 0, s>>>(w1dev, w2dev, xdev, y1dev, y2dev, rows, cols);
}

template <int BITS>
void launch_gemm_kq(const uint8_t *wdev, const float *xdev, float *ydev, int n, uint32_t rows,
                    uint32_t cols, cudaStream_t s) {
    k_gemm_kq<256, BITS><<<rows, 256, 0, s>>>(wdev, xdev, ydev, n, rows, cols);
}

// 基础块 / f16 / q8_k 的 gemv 分发
void launch_gemv_plain(uint32_t dt, const uint8_t *wdev, const float *xdev, float *ydev,
                       uint32_t rows, uint32_t cols, cudaStream_t s) {
    switch (dt) {
        case 0:
            k_gemv_f32<<<rows, kWarp, 0, s>>>(
                reinterpret_cast<const float*>(wdev), xdev, ydev, rows, cols);
            break;
        case 1:
            k_gemv_f16<<<rows, kWarp, 0, s>>>(wdev, xdev, ydev, rows, cols);
            break;
        case 8:
            k_gemv_q8_0<<<rows, kWarp, 0, s>>>(wdev, xdev, ydev, rows, cols);
            break;
        case 9:
            k_gemv_q4_0<<<rows, kWarp, 0, s>>>(wdev, xdev, ydev, rows, cols);
            break;
        case 15:
            k_gemv_q8k<<<rows, kWarp, 0, s>>>(wdev, xdev, ydev, rows, cols);
            break;
        default: break;   // 不可达（调用方已检查）
    }
}

void launch_gemm_plain(uint32_t dt, const uint8_t *wdev, const float *xdev, float *ydev, int n,
                       uint32_t rows, uint32_t cols, cudaStream_t s) {
    switch (dt) {
        case 8:
            k_gemm_q8_0<256><<<rows, 256, 0, s>>>(wdev, xdev, ydev, n, rows, cols);
            break;
        case 9:
            k_gemm_q4_0<256><<<rows, 256, 0, s>>>(wdev, xdev, ydev, n, rows, cols);
            break;
        case 15:
            k_gemm_q8k<256><<<rows, 256, 0, s>>>(wdev, xdev, ydev, n, rows, cols);
            break;
        default: break;
    }
}

} // namespace

bool gemv_supported() { return Ctx::instance().init(); }

bool dtype_ok(uint32_t dtype) { return dtype_supported(dtype); }

void set_vram_reserve(size_t bytes) {
    Ctx& c = Ctx::instance();
    std::lock_guard<std::mutex> g(c.mu);
    c.vram_reserve_bytes = bytes;
}

bool register_weights(const void* base, size_t bytes) {
    if (!base || bytes == 0) return false;
    Ctx& c = Ctx::instance();
    std::lock_guard<std::mutex> g(c.mu);
    if (!c.init()) return false;
    // 幂等：已注册（或被包含）直接成功
    for (const auto& r : c.regions)
        if (base >= r.host && base < r.host + r.bytes) return true;
    // 显存预算检查：模型本体 + 预留必须放得下
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
    if (bytes + c.vram_reserve_bytes > free_b) {
        std::fprintf(stderr,
                     "duma::cuda: register_weights: VRAM not enough "
                     "(need %zu MB + reserve %zu MB, free %zu MB), "
                     "fallback to CPU\n",
                     bytes >> 20, c.vram_reserve_bytes >> 20, free_b >> 20);
        return false;
    }
    uint8_t* dev = nullptr;
    if (cudaMalloc(&dev, bytes) != cudaSuccess) return false;
    if (cudaMemcpy(dev, base, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dev);
        return false;
    }
    c.regions.push_back({(const uint8_t*)base, bytes, dev});
    return true;
}

void unregister_weights(const void* base) {
    Ctx& c = Ctx::instance();
    std::lock_guard<std::mutex> g(c.mu);
    for (size_t i = 0; i < c.regions.size(); ++i) {
        if (c.regions[i].host == base) {
            cudaFree(c.regions[i].dev);
            c.regions.erase(c.regions.begin() + (long)i);
            return;
        }
    }
}

// w -> 设备指针（查注册区间）。调用方持锁。
static const uint8_t* dev_of(Ctx& c, const uint8_t* w, size_t span) {
    const Region* r = c.find(w);
    if (!r) return nullptr;
    if ((size_t)(w - r->host) + span > r->bytes) return nullptr;  // 越界
    return r->dev + (w - r->host);
}

// 权重行字节数（形状校验用）
static size_t row_bytes(uint32_t dt, uint32_t cols) {
    switch (dt) {
        case 0:  return (size_t)cols * 4;
        case 1:  return (size_t)cols * 2;
        case 8:  return (size_t)(cols >> 5) * 34;
        case 9:  return (size_t)(cols >> 5) * 18;
        case 10: return (size_t)(cols >> 8) * 74;
        case 11: return (size_t)(cols >> 8) * 106;
        case 12: return (size_t)(cols >> 8) * 138;
        case 13: return (size_t)(cols >> 8) * 170;
        case 14: return (size_t)(cols >> 8) * 202;
        case 15: return (size_t)(cols >> 8) * 258;
        default: return 0;
    }
}

bool gemv(uint32_t dtype, const uint8_t* w, const float* x, float* y,
          uint32_t rows, uint32_t cols) {
    if (!dtype_supported(dtype) || !shape_ok(dtype, rows, cols)) return false;
    Ctx& c = Ctx::instance();
    std::lock_guard<std::mutex> g(c.mu);
    if (!c.init()) return false;
    const uint8_t* wdev = dev_of(c, w, row_bytes(dtype, cols) * rows);
    if (!wdev) return false;
    if (!c.ensure_scratch(cols, rows)) return false;
    // H2D 到 c.stream（与 kernel 同 stream，保证顺序）
    if (!CU_OK(cudaMemcpyAsync(c.x_dev, x, (size_t)cols * sizeof(float), cudaMemcpyHostToDevice,
                               c.stream)))
        return false;
    const int bits = kq_bits(dtype);
    switch (bits) {
        case 2:
            launch_gemv_kq<2>(wdev, c.x_dev, c.y_dev, rows, cols, c.stream);
            break;
        case 3:
            launch_gemv_kq<3>(wdev, c.x_dev, c.y_dev, rows, cols, c.stream);
            break;
        case 4:
            launch_gemv_kq<4>(wdev, c.x_dev, c.y_dev, rows, cols, c.stream);
            break;
        case 5:
            launch_gemv_kq<5>(wdev, c.x_dev, c.y_dev, rows, cols, c.stream);
            break;
        case 6:
            launch_gemv_kq<6>(wdev, c.x_dev, c.y_dev, rows, cols, c.stream);
            break;
        default:
            launch_gemv_plain(dtype, wdev, c.x_dev, c.y_dev, rows, cols, c.stream);
            break;
    }
    // D2H 同步 memcpy 隐式等待 stream 上所有前置 kernel 完成
    if (!CU_OK(cudaMemcpy(y, c.y_dev, (size_t)rows * sizeof(float),
                          cudaMemcpyDeviceToHost)))
        return false;
    return true;
}

bool gemv2(uint32_t dtype, const uint8_t* w1, const uint8_t* w2,
           const float* x, float* y1, float* y2,
           uint32_t rows, uint32_t cols) {
    // 仅 K-quant 提供融合内核；其余 dtype 退化为两次 gemv
    const int bits = kq_bits(dtype);
    if (bits == 0) {
        if (!gemv(dtype, w1, x, y1, rows, cols)) return false;
        return gemv(dtype, w2, x, y2, rows, cols);
    }
    if (!shape_ok(dtype, rows, cols)) return false;
    Ctx& c = Ctx::instance();
    std::lock_guard<std::mutex> g(c.mu);
    if (!c.init()) return false;
    const size_t span = row_bytes(dtype, cols) * rows;
    const uint8_t* w1dev = dev_of(c, w1, span);
    const uint8_t* w2dev = dev_of(c, w2, span);
    if (!w1dev || !w2dev) return false;
    if (!c.ensure_scratch(cols, rows)) return false;
    if (!CU_OK(cudaMemcpyAsync(c.x_dev, x, (size_t)cols * sizeof(float), cudaMemcpyHostToDevice,
                               c.stream)))
        return false;
    float* y1dev = c.y_dev;
    float* y2dev = c.y_dev + rows;
    switch (bits) {
        case 2:
            launch_gemv2_kq<2>(w1dev, w2dev, c.x_dev, y1dev, y2dev, rows, cols, c.stream);
            break;
        case 3:
            launch_gemv2_kq<3>(w1dev, w2dev, c.x_dev, y1dev, y2dev, rows, cols, c.stream);
            break;
        case 4:
            launch_gemv2_kq<4>(w1dev, w2dev, c.x_dev, y1dev, y2dev, rows, cols, c.stream);
            break;
        case 5:
            launch_gemv2_kq<5>(w1dev, w2dev, c.x_dev, y1dev, y2dev, rows, cols, c.stream);
            break;
        case 6:
            launch_gemv2_kq<6>(w1dev, w2dev, c.x_dev, y1dev, y2dev, rows, cols, c.stream);
            break;
        default: return false;
    }
    // D2H 同步 memcpy 隐式等待 stream 上所有前置 kernel 完成
    if (!CU_OK(cudaMemcpy(y1, y1dev, (size_t)rows * sizeof(float),
                          cudaMemcpyDeviceToHost)))
        return false;
    if (!CU_OK(cudaMemcpy(y2, y2dev, (size_t)rows * sizeof(float),
                          cudaMemcpyDeviceToHost)))
        return false;
    return true;
}

bool gemm(uint32_t dtype, const uint8_t* w, const float* X, int n,
          float* Y, uint32_t rows, uint32_t cols) {
    if (n <= 0 || !dtype_supported(dtype) || !shape_ok(dtype, rows, cols))
        return false;
    // f16/f32 无批量内核：退化 n 次 gemv
    if (dtype == 1 || dtype == 0) {
        for (int t = 0; t < n; ++t)
            if (!gemv(dtype, w, X + (size_t)t * cols,
                      Y + (size_t)t * rows, rows, cols))
                return false;
        return true;
    }
    Ctx& c = Ctx::instance();
    std::lock_guard<std::mutex> g(c.mu);
    if (!c.init()) return false;
    const uint8_t* wdev = dev_of(c, w, row_bytes(dtype, cols) * rows);
    if (!wdev) return false;
    const size_t xn = (size_t)n * cols;
    const size_t yn = (size_t)n * rows;
    // 复用 x_dev/y_dev scratch：x 需 xn、y 需 yn（gemm 不用 y2 段，
    // ensure_scratch 的 2 倍冗余可接受）
    if (!c.ensure_scratch(xn, yn)) return false;
    if (!CU_OK(cudaMemcpyAsync(c.x_dev, X, xn * sizeof(float), cudaMemcpyHostToDevice, c.stream)))
        return false;
    const int bits = kq_bits(dtype);
    switch (bits) {
        case 2:
            launch_gemm_kq<2>(wdev, c.x_dev, c.y_dev, n, rows, cols, c.stream);
            break;
        case 3:
            launch_gemm_kq<3>(wdev, c.x_dev, c.y_dev, n, rows, cols, c.stream);
            break;
        case 4:
            launch_gemm_kq<4>(wdev, c.x_dev, c.y_dev, n, rows, cols, c.stream);
            break;
        case 5:
            launch_gemm_kq<5>(wdev, c.x_dev, c.y_dev, n, rows, cols, c.stream);
            break;
        case 6:
            launch_gemm_kq<6>(wdev, c.x_dev, c.y_dev, n, rows, cols, c.stream);
            break;
        default:
            launch_gemm_plain(dtype, wdev, c.x_dev, c.y_dev, n, rows, cols, c.stream);
            break;
    }
    // D2H 同步 memcpy 隐式等待 stream 上所有前置 kernel 完成
    if (!CU_OK(cudaMemcpy(Y, c.y_dev, yn * sizeof(float),
                          cudaMemcpyDeviceToHost)))
        return false;
    return true;
}

// ---- 设备端 API ----------------------------------------------------------

// gemv 设备端实现。调用方必须已持有 Ctx::mu：gemv2_dev 的非 K-quant
// 退化路径复用本函数（同一把 mutex 非递归，不得在此再加锁）。
static bool gemv_dev_locked(Ctx& c, uint32_t dtype, const uint8_t *w, const float *x_dev,
                            float *y_dev, uint32_t rows, uint32_t cols) {
    const uint8_t *wdev = dev_of(c, w, row_bytes(dtype, cols) * rows);
    if (!wdev)
        return false;
    const int bits = kq_bits(dtype);
    switch (bits) {
        case 2:
            launch_gemv_kq<2>(wdev, x_dev, y_dev, rows, cols, c.stream);
            break;
        case 3:
            launch_gemv_kq<3>(wdev, x_dev, y_dev, rows, cols, c.stream);
            break;
        case 4:
            launch_gemv_kq<4>(wdev, x_dev, y_dev, rows, cols, c.stream);
            break;
        case 5:
            launch_gemv_kq<5>(wdev, x_dev, y_dev, rows, cols, c.stream);
            break;
        case 6:
            launch_gemv_kq<6>(wdev, x_dev, y_dev, rows, cols, c.stream);
            break;
        default:
            launch_gemv_plain(dtype, wdev, x_dev, y_dev, rows, cols, c.stream);
            break;
    }
    // 检查 kernel launch 是否成功
    if (cudaGetLastError() != cudaSuccess)
        return false;
    // 同步：确保 y_dev 就绪（调用方可能立即读取）。
    // CUDA Graph 录制模式下不能同步（非法操作），跳过。
    cudaStreamCaptureStatus cap;
    if (cudaStreamIsCapturing(c.stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone)
        return true;  // 录制中，不同步
    if (!CU_OK(cudaStreamSynchronize(c.stream)))
        return false;
    return true;
}

bool gemv_dev(uint32_t dtype, const uint8_t *w, const float *x_dev, float *y_dev, uint32_t rows,
              uint32_t cols) {
    if (!dtype_supported(dtype) || !shape_ok(dtype, rows, cols))
        return false;
    Ctx& c = Ctx::instance();
    std::lock_guard<std::mutex> g(c.mu);
    if (!c.init())
        return false;
    return gemv_dev_locked(c, dtype, w, x_dev, y_dev, rows, cols);
}

bool gemv2_dev(uint32_t dtype, const uint8_t *w1, const uint8_t *w2, const float *x_dev,
               float *y1_dev, float *y2_dev, uint32_t rows, uint32_t cols) {
    if (!dtype_supported(dtype) || !shape_ok(dtype, rows, cols))
        return false;
    Ctx& c = Ctx::instance();
    std::lock_guard<std::mutex> g(c.mu);
    if (!c.init())
        return false;
    const size_t span    = row_bytes(dtype, cols) * rows;
    const uint8_t *w1dev = dev_of(c, w1, span);
    const uint8_t *w2dev = dev_of(c, w2, span);
    if (!w1dev || !w2dev)
        return false;
    const int bits = kq_bits(dtype);
    if (bits == 0) {
        // 非 K-quant（f16/q8_0/q4_0）：退化为两次 gemv。
        // 必须走已持锁的实现：gemv2_dev 已持有 Ctx::mu，再调 gemv_dev
        // 会对同一把非递归 mutex 二次加锁而死锁。
        if (!gemv_dev_locked(c, dtype, w1, x_dev, y1_dev, rows, cols))
            return false;
        return gemv_dev_locked(c, dtype, w2, x_dev, y2_dev, rows, cols);
    }
    switch (bits) {
        case 2:
            launch_gemv2_kq<2>(w1dev, w2dev, x_dev, y1_dev, y2_dev, rows, cols, c.stream);
            break;
        case 3:
            launch_gemv2_kq<3>(w1dev, w2dev, x_dev, y1_dev, y2_dev, rows, cols, c.stream);
            break;
        case 4:
            launch_gemv2_kq<4>(w1dev, w2dev, x_dev, y1_dev, y2_dev, rows, cols, c.stream);
            break;
        case 5:
            launch_gemv2_kq<5>(w1dev, w2dev, x_dev, y1_dev, y2_dev, rows, cols, c.stream);
            break;
        case 6:
            launch_gemv2_kq<6>(w1dev, w2dev, x_dev, y1_dev, y2_dev, rows, cols, c.stream);
            break;
        default:
            return false;
    }
    return true;
}

bool alloc_dev(size_t bytes, void **dev) {
    Ctx& c = Ctx::instance();
    std::lock_guard<std::mutex> g(c.mu);
    if (!c.init())
        return false;
    if (cudaMalloc(dev, bytes) != cudaSuccess)
        return false;
    return true;
}

void free_dev(void *dev) {
    if (dev)
        cudaFree(dev);
}

bool h2d(void *dev, const void *host, size_t bytes) {
    Ctx& c = Ctx::instance();
    std::lock_guard<std::mutex> g(c.mu);
    if (!c.init())
        return false;
    return CU_OK(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, c.stream));
}

bool d2h(void *host, const void *dev, size_t bytes) {
    Ctx& c = Ctx::instance();
    std::lock_guard<std::mutex> g(c.mu);
    if (!c.init())
        return false;
    // 同步 D2H：隐式等待 stream 上所有前置 kernel 完成
    return CU_OK(cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost));
}

// 供 cuda_forward.cu 获取 stream（避免跨文件访问 Ctx 私有成员）
cudaStream_t lhm_cuda_gemv_stream() {
    Ctx& c = Ctx::instance();
    if (!c.init())
        return nullptr;
    return c.stream;
}

// ---- CUDA Graph 录制/执行 ---------------------------------------------

bool graph_begin_capture() {
    Ctx& c = Ctx::instance();
    std::lock_guard<std::mutex> g(c.mu);
    if (!c.init())
        return false;
    // 同步 stream（确保录制前所有前置操作完成）
    if (cudaStreamSynchronize(c.stream) != cudaSuccess)
        return false;
    return cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
}

void *graph_end_capture() {
    Ctx& c = Ctx::instance();
    std::lock_guard<std::mutex> g(c.mu);
    if (!c.init())
        return nullptr;
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(c.stream, &graph) != cudaSuccess || !graph)
        return nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
        cudaGraphDestroy(graph);
        return nullptr;
    }
    cudaGraphDestroy(graph);  // exec 已持有引用
    return (void *)exec;
}

void graph_launch(void *graph_exec) {
    if (!graph_exec)
        return;
    Ctx& c = Ctx::instance();
    std::lock_guard<std::mutex> g(c.mu);
    if (!c.init())
        return;
    cudaGraphLaunch((cudaGraphExec_t)graph_exec, c.stream);
}

void graph_destroy(void *graph_exec) {
    if (graph_exec)
        cudaGraphExecDestroy((cudaGraphExec_t)graph_exec);
}

} // namespace duma::cuda
