// duma CUDA backend (NVIDIA GPU): cudaMalloc 显存 + compute kernels。
// 与 CPU 参考实现语义一致（f32、行主序、eps=1e-5、广播规则同 ops_cpu）。
// 离散显存无 CPU 可见性：所有 OpCode 必须有 kernel，无 CPU 回退。
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>

#include <cuda_runtime.h>

#include "cuda/cuda_kernels.cuh"
#include "duma/backend.h"
#include "duma/tensor.h"

namespace duma::cuda {

namespace {

#define CU_CHECK(call)                                                     \
    do {                                                                   \
        cudaError_t e_ = (call);                                           \
        check(e_ == cudaSuccess,                                           \
              std::string("cuda: ") + cudaGetErrorString(e_));             \
    } while (0)

constexpr int kBlock = 256;

inline unsigned grid_of(size_t n, unsigned block) {
    return (unsigned)((n + block - 1) / block);
}

class CudaBuffer final : public Buffer {
public:
    CudaBuffer(Backend* be, size_t bytes, void* dev)
        : Buffer(be, bytes, dev) {}
};

class CudaBackend final : public Backend {
public:
    const char* name() const override { return "cuda"; }

    static BackendPtr create() {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) return nullptr;
        auto b = std::shared_ptr<CudaBackend>(new CudaBackend());
        if (!b->ok_) return nullptr;
        return b;
    }

    BufferPtr alloc(size_t bytes) override {
        if (bytes == 0) bytes = 4;
        void* dev = nullptr;
        CU_CHECK(cudaMalloc(&dev, bytes));
        auto out = std::make_shared<CudaBuffer>(this, bytes, dev);
        std::lock_guard<std::mutex> g(m_);
        ptrs_[out.get()] = dev;
        return out;
    }

    void upload(Buffer& buf, const void* host, size_t bytes,
                size_t offset) override {
        check(offset + bytes <= buf.size(), "cuda.upload: out of range");
        CU_CHECK(cudaMemcpy((char*)buf.raw() + offset, host, bytes,
                            cudaMemcpyHostToDevice));
    }

    void download(const Buffer& buf, void* host, size_t bytes,
                  size_t offset) override {
        check(offset + bytes <= buf.size(), "cuda.download: out of range");
        CU_CHECK(cudaMemcpy(host, (const char*)buf.raw() + offset, bytes,
                            cudaMemcpyDeviceToHost));
    }

    void dispatch(OpCode op, const std::vector<Tensor*>& ins,
                  const std::vector<float>& fargs) override;

private:
    CudaBackend() {
        ok_ = cudaSetDevice(0) == cudaSuccess;
    }

    // Tensor 的设备数据指针（offset 已折算进 raw；Tensor::data 返回
    // buffer 基址，需要加上元素 offset）
    void* data_of(const Tensor& t) {
        return (char*)t.buffer()->raw() + t.offset() * dtype_size(t.dtype());
    }

    bool ok_ = false;
    std::mutex m_;
    std::map<const Buffer*, void*> ptrs_;  // debug 映射（raw 即设备指针）
};

void CudaBackend::dispatch(OpCode op, const std::vector<Tensor*>& ins,
                           const std::vector<float>& fargs) {
    check(ins.size() >= 1, "cuda.dispatch: need tensors");
    Tensor& out = *ins.back();
    const size_t n = (size_t)out.numel();

    switch (op) {
        case OpCode::MATMUL: {
            check(ins.size() == 3, "cuda matmul: (a,b,c)");
            Tensor& A = *ins[0];
            Tensor& B = *ins[1];
            check(A.dtype() == DType::F32 && B.dtype() == DType::F32 &&
                      out.dtype() == DType::F32,
                  "cuda matmul: f32 only");
            check(A.is_contiguous() && B.is_contiguous() &&
                      out.is_contiguous(),
                  "cuda matmul: contiguous required");
            const uint32_t M = (uint32_t)A.dim(0);
            const uint32_t K = (uint32_t)A.dim(1);
            const uint32_t N = (uint32_t)B.dim(1);
            constexpr int T = 16;
            dim3 grid((N + T - 1) / T, (M + T - 1) / T);
            dim3 block(T, T);
            k_matmul<<<grid, block>>>((const float*)data_of(A),
                                      (const float*)data_of(B),
                                      (float*)data_of(out), M, N, K);
            CU_CHECK(cudaGetLastError());
            CU_CHECK(cudaDeviceSynchronize());
            break;
        }
        case OpCode::GEMV: {
            check(ins.size() == 3, "cuda gemv: (a,x,y)");
            Tensor& A = *ins[0];
            Tensor& x = *ins[1];
            check(A.is_contiguous() && x.is_contiguous() &&
                      out.is_contiguous(),
                  "cuda gemv: contiguous required");
            const uint32_t M = (uint32_t)A.dim(0);
            const uint32_t K = (uint32_t)A.dim(1);
            k_gemv<kBlock><<<M, kBlock>>>((const float*)data_of(A),
                                          (const float*)data_of(x),
                                          (float*)data_of(out), M, K);
            CU_CHECK(cudaGetLastError());
            CU_CHECK(cudaDeviceSynchronize());
            break;
        }
        case OpCode::ADD:
        case OpCode::MUL: {
            check(ins.size() == 3, "cuda add/mul: (a,b,c)");
            Tensor& A = *ins[0];
            Tensor& B = *ins[1];
            check(A.numel() == (int64_t)n, "cuda add/mul: size mismatch");
            const int broadcast = B.numel() != (int64_t)n ? 1 : 0;
            if (broadcast) check(n % (size_t)B.numel() == 0,
                                 "cuda add/mul: bad broadcast shape");
            if (op == OpCode::ADD)
                k_add<<<grid_of(n, kBlock), kBlock>>>(
                    (const float*)data_of(A), (const float*)data_of(B),
                    (float*)data_of(out), n, (size_t)B.numel(), broadcast);
            else
                k_mul<<<grid_of(n, kBlock), kBlock>>>(
                    (const float*)data_of(A), (const float*)data_of(B),
                    (float*)data_of(out), n, (size_t)B.numel(), broadcast);
            CU_CHECK(cudaGetLastError());
            CU_CHECK(cudaDeviceSynchronize());
            break;
        }
        case OpCode::SILU: {
            check(ins.size() == 2, "cuda silu: (x,out)");
            k_silu<<<grid_of(n, kBlock), kBlock>>>(
                (const float*)data_of(*ins[0]), (float*)data_of(out), n);
            CU_CHECK(cudaGetLastError());
            CU_CHECK(cudaDeviceSynchronize());
            break;
        }
        case OpCode::SCALE: {
            check(ins.size() == 2 && fargs.size() == 1,
                  "cuda scale: (x,out) + 1 scalar");
            k_scale<<<grid_of(n, kBlock), kBlock>>>(
                (const float*)data_of(*ins[0]), (float*)data_of(out),
                fargs[0], n);
            CU_CHECK(cudaGetLastError());
            CU_CHECK(cudaDeviceSynchronize());
            break;
        }
        case OpCode::RMSNORM: {
            check(ins.size() == 3, "cuda rmsnorm: (x,w,y)");
            Tensor& X = *ins[0];
            check(X.ndim() == 2 && X.is_contiguous(),
                  "cuda rmsnorm: contiguous 2D x");
            const uint32_t rows = (uint32_t)X.dim(0);
            const uint32_t cols = (uint32_t)X.dim(1);
            k_rmsnorm<kBlock><<<rows, kBlock>>>(
                (const float*)data_of(X), (const float*)data_of(*ins[1]),
                (float*)data_of(out), cols);
            CU_CHECK(cudaGetLastError());
            CU_CHECK(cudaDeviceSynchronize());
            break;
        }
        case OpCode::SOFTMAX: {
            Tensor& X = *ins[0];
            check(X.ndim() >= 1 && X.is_contiguous(),
                  "cuda softmax: contiguous x");
            const int64_t cols = X.dim(X.ndim() - 1);
            const int64_t rows = X.numel() / cols;
            k_softmax<kBlock><<<(unsigned)rows, kBlock>>>(
                (const float*)data_of(X), (float*)data_of(out),
                (uint32_t)cols);
            CU_CHECK(cudaGetLastError());
            CU_CHECK(cudaDeviceSynchronize());
            break;
        }
        case OpCode::ROPE: {
            check(ins.size() == 2 && fargs.size() == 2,
                  "cuda rope: (q,y) + [theta,pos]");
            Tensor& Q = *ins[0];
            check(Q.ndim() == 2 && Q.is_contiguous(),
                  "cuda rope: contiguous 2D q");
            const uint32_t rows = (uint32_t)Q.dim(0);
            const uint32_t hd   = (uint32_t)Q.dim(1);
            check(hd % 2 == 0, "cuda rope: even head_dim");
            const size_t total = (size_t)rows * (hd / 2);
            k_rope<<<grid_of(total, kBlock), kBlock>>>(
                (const float*)data_of(Q), (float*)data_of(out),
                fargs[0], fargs[1], hd, total);
            CU_CHECK(cudaGetLastError());
            CU_CHECK(cudaDeviceSynchronize());
            break;
        }
        case OpCode::COPY: {
            check(ins.size() == 2, "cuda copy: (src,dst)");
            Tensor& S = *ins[0];
            check(S.numel() == out.numel() && S.is_contiguous() &&
                      out.is_contiguous(),
                  "cuda copy: contiguous same-size required");
            if (S.dtype() == out.dtype()) {
                CU_CHECK(cudaMemcpy(data_of(out), data_of(S),
                                    n * dtype_size(S.dtype()),
                                    cudaMemcpyDeviceToDevice));
            } else if (S.dtype() == DType::F32 && out.dtype() == DType::F16) {
                k_copy_f32_to_f16<<<grid_of(n, kBlock), kBlock>>>(
                    (const float*)data_of(S), (__half*)data_of(out), n);
                CU_CHECK(cudaGetLastError());
            } else {
                check(false, "cuda copy: only f32->f16 cast supported");
            }
            CU_CHECK(cudaDeviceSynchronize());
            break;
        }
        case OpCode::KV_CACHE_APPEND: {
            check(ins.size() == 5, "cuda kv_cache_append: (k,v,kc,vc,start)");
            Tensor& K  = *ins[0];
            Tensor& KC = *ins[2];
            check(K.is_contiguous() && KC.is_contiguous(),
                  "cuda kv_cache_append: contiguous required");
            check(ins[4]->dtype() == DType::I64 && ins[4]->numel() == 1,
                  "cuda kv_cache_append: start must be i64 scalar");
            const uint32_t rows = (uint32_t)K.dim(0);
            const uint32_t hd   = (uint32_t)K.dim(1);
            const size_t elems  = (size_t)rows * hd;
            k_kv_cache_append<<<grid_of(elems, kBlock), kBlock>>>(
                (const float*)data_of(K), (const float*)data_of(*ins[1]),
                (float*)data_of(KC), (float*)data_of(*ins[3]),
                (const int64_t*)data_of(*ins[4]), hd, elems);
            CU_CHECK(cudaGetLastError());
            CU_CHECK(cudaDeviceSynchronize());
            break;
        }
        case OpCode::TRANSPOSE_2D: {
            check(ins.size() == 2, "cuda transpose_2d: (src,dst)");
            Tensor& S = *ins[0];
            check(S.ndim() == 2 && S.is_contiguous() && out.is_contiguous(),
                  "cuda transpose_2d: contiguous 2D required");
            const uint32_t M = (uint32_t)S.dim(0);
            const uint32_t N = (uint32_t)S.dim(1);
            const size_t total = (size_t)M * N;
            k_transpose_2d<<<grid_of(total, kBlock), kBlock>>>(
                (const float*)data_of(S), (float*)data_of(out), M, N);
            CU_CHECK(cudaGetLastError());
            CU_CHECK(cudaDeviceSynchronize());
            break;
        }
        default:
            check(false, std::string("cuda: unsupported op '") +
                             op_name(op) + "'");
    }
}

const bool registered = [] {
    if (BackendPtr b = CudaBackend::create()) {
        (void)b;
        BackendRegistry::instance().add("cuda", &CudaBackend::create);
    }
    return true;
}();

} // namespace

} // namespace duma::cuda
