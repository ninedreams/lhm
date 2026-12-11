// duma - context & graph: entry point for building/executing computation.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "duma/backend.h"
#include "duma/tensor.h"

namespace duma {

// A recorded op for replay/inspection (op, tensors, scalar args).
struct GraphNode {
    OpCode                 op;
    std::vector<TensorPtr> tensors; // last entry = output
    std::vector<float>     fargs;
};

// Graph: append-only op log produced by Context. Replaying re-executes
// the recorded ops (useful for Metal pipelines and debugging).
class Graph {
public:
    void clear() { nodes_.clear(); }
    const std::vector<GraphNode>& nodes() const { return nodes_; }
    size_t size() const { return nodes_.size(); }

    // Replay all recorded ops through their tensors' backends.
    void replay() const;

    void record(OpCode op, std::vector<TensorPtr> tensors,
                std::vector<float> fargs = {});

private:
    std::vector<GraphNode> nodes_;
    // replay 复用裸指针缓冲（replay 为 const，mutable 复用；
    // 尺寸只增不减，避免每 op 一次堆分配）
    mutable std::vector<Tensor*> replay_buf_;
};

// Context: owns a backend and offers op-level convenience functions.
// Every op is dispatched eagerly; if `record` is enabled it is also
// appended to the owned Graph.
class Context {
public:
    explicit Context(const std::string& backend = "cpu");
    explicit Context(BackendPtr backend);

    Backend*    backend() const { return backend_.get(); }
    std::string backend_name() const;
    Graph&      graph() { return graph_; }

    void set_record(bool on) { record_ = on; }

    // Tensor construction -------------------------------------------------
    TensorPtr tensor(DType dt, const Shape& shape,
                     const std::string& name = "") {
        return make_tensor(backend(), dt, shape, name);
    }
    TensorPtr tensor_from(DType dt, const Shape& shape, const void* host,
                          size_t bytes, const std::string& name = "") {
        return make_tensor_from(backend(), dt, shape, host, bytes, name);
    }

    // Ops -------------------------------------------------------------------
    // 2D 转置：零拷贝规则优化——仅交换 shape/stride 生成元数据视图，
    // 不分配新 buffer、不搬运数据（消费方 matmul/gemv 支持 strided
    // 输入）。需要连续布局时再对视图调 contiguous() 走拷贝内核。
    TensorPtr transpose(const Tensor& x) {
        check(x.ndim() == 2, "ctx.transpose: 2D required");
        return x.transpose(0, 1);
    }

    TensorPtr matmul(const Tensor& a, const Tensor& b);          // (M,K)x(K,N)
    TensorPtr gemv(const Tensor& a, const Tensor& x);            // (M,K)x(K,)
    TensorPtr add(const Tensor& a, const Tensor& b);
    TensorPtr mul(const Tensor& a, const Tensor& b);
    TensorPtr silu(const Tensor& x);                              // in->new out
    TensorPtr scale(const Tensor& x, float s);
    TensorPtr rmsnorm(const Tensor& x, const Tensor& w);
    TensorPtr softmax(const Tensor& x);
    TensorPtr rope(const Tensor& q, float theta, float pos);
    void       kv_cache_append(const Tensor& k, const Tensor& v,
                               const Tensor& k_cache, const Tensor& v_cache,
                               const Tensor& start);

    // Copy `src` into a fresh tensor on this context's backend.
    TensorPtr to_backend(const Tensor& src);

private:
    TensorPtr alloc_like(const Tensor& t, const std::string& suffix);

    void dispatch(OpCode op, std::vector<TensorPtr> ts,
                  std::vector<float> fargs = {});

    BackendPtr backend_;
    Graph      graph_;
    bool       record_ = false;
    // dispatch 裸指针缓冲（复用，免每次 op 堆分配）
    std::vector<Tensor*> raw_buf_;
};

} // namespace duma
