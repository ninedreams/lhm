// L0 kernel 需要的 host 侧能力（由模型类实现，kernel 不依赖模型类）。
//
// 命名带 host_ 前缀，避免与 ModelBase 的同名非虚成员函数发生意外覆盖。
#pragma once

#include "models/model_base.h"
#include "models/thread_pool.h"

namespace lhm {
namespace kernels {

struct Host {
    virtual ~Host() = default;
    virtual void host_gemv(const ModelBase::WMat& w, const float* x,
                           float* y) const = 0;
    // 行间接寻址投影（Qwen4 交织权重）：y[i] = W[perm[i]] · x
    virtual void host_gemv_perm(const ModelBase::WMat& w,
                                const int32_t* perm, int64_t rows,
                                const float* x, float* y) const = 0;
    // 行子矩阵视图（零拷贝）：W 的第 [off, off+rows) 行。MoE 专家权重
    // 按行取子矩阵时使用；量化块对齐由模型层的 rows_slice 保证。
    virtual ModelBase::WMat host_wmat_rows(const ModelBase::WMat& w,
                                           int64_t off,
                                           int64_t rows) const = 0;
    virtual void host_gemv2(const ModelBase::WMat& w1,
                            const ModelBase::WMat& w2, const float* x,
                            float* y1, float* y2) const = 0;
    virtual void host_gemm(const ModelBase::WMat& w, const float* X, int n,
                           float* Y) const = 0;
    virtual ThreadPool& host_pool() const = 0;
};

} // namespace kernels
} // namespace lhm
