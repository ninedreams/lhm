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
    virtual void host_gemv2(const ModelBase::WMat& w1,
                            const ModelBase::WMat& w2, const float* x,
                            float* y1, float* y2) const = 0;
    virtual void host_gemm(const ModelBase::WMat& w, const float* X, int n,
                           float* Y) const = 0;
    virtual ThreadPool& host_pool() const = 0;
};

} // namespace kernels
} // namespace lhm
