#include "duma/graph.h"

namespace duma {

namespace {
// Ops take Tensor* (kernels may fuse in place), so views borrowed from a
// const Tensor& are re-wrapped as mutable here.
inline TensorPtr mut(const Tensor& t) {
    return std::const_pointer_cast<Tensor>(t.shared_from_this());
}
} // namespace

// Graph -------------------------------------------------------------------

void Graph::record(OpCode op, std::vector<TensorPtr> ts,
                   std::vector<float> fargs) {
    nodes_.push_back({op, std::move(ts), std::move(fargs)});
}

void Graph::replay() const {
    // replay_buf_ 为调用方（Context）持有的复用缓冲：replay 每次
    // 顺序遍历节点，尺寸只增不减，避免每 op 一次堆分配。
    for (const auto& n : nodes_) {
        replay_buf_.clear();
        replay_buf_.reserve(n.tensors.size());
        for (auto& t : n.tensors) replay_buf_.push_back(t.get());
        // Output tensor (last) decides the executing backend, matching
        // Context::dispatch semantics.
        replay_buf_.back()->backend()->dispatch(n.op, replay_buf_, n.fargs);
    }
}

// Context -----------------------------------------------------------------

Context::Context(const std::string& backend)
    : backend_(BackendRegistry::instance().create(backend)) {
    check(backend_ != nullptr, "failed to create backend '" + backend + "'");
}

Context::Context(BackendPtr backend) : backend_(std::move(backend)) {
    check(backend_ != nullptr, "null backend");
}

std::string Context::backend_name() const {
    return backend_->name();
}

TensorPtr Context::alloc_like(const Tensor& t, const std::string& suffix) {
    (void)suffix;
    return make_tensor(backend(), t.dtype(), t.shape());
}

void Context::dispatch(OpCode op, std::vector<TensorPtr> ts,
                       std::vector<float> fargs) {
    check(!ts.empty(), "dispatch: no tensors");
    // 复用成员缓冲（尺寸只增不减），免每次 op 一次堆分配
    raw_buf_.clear();
    raw_buf_.reserve(ts.size());
    for (auto& t : ts) raw_buf_.push_back(t.get());
    // Output tensor decides which backend executes.
    raw_buf_.back()->backend()->dispatch(op, raw_buf_, fargs);
    if (record_) graph_.record(op, std::move(ts), std::move(fargs));
}

TensorPtr Context::matmul(const Tensor& a, const Tensor& b) {
    check(a.ndim() == 2 && b.ndim() == 2, "ctx.matmul: 2D required");
    auto out = make_tensor(backend(), a.dtype(), {a.dim(0), b.dim(1)});
    dispatch(OpCode::MATMUL, {mut(a), mut(b), out});
    return out;
}

TensorPtr Context::gemv(const Tensor& a, const Tensor& x) {
    check(a.ndim() == 2 && x.ndim() == 1, "ctx.gemv: rank mismatch");
    auto out = make_tensor(backend(), a.dtype(), {a.dim(0)});
    dispatch(OpCode::GEMV, {mut(a), mut(x), out});
    return out;
}

TensorPtr Context::add(const Tensor& a, const Tensor& b) {
    auto out = make_tensor(backend(), a.dtype(), a.shape());
    dispatch(OpCode::ADD, {mut(a), mut(b), out});
    return out;
}

TensorPtr Context::mul(const Tensor& a, const Tensor& b) {
    auto out = make_tensor(backend(), a.dtype(), a.shape());
    dispatch(OpCode::MUL, {mut(a), mut(b), out});
    return out;
}

TensorPtr Context::silu(const Tensor& x) {
    auto out = make_tensor(backend(), x.dtype(), x.shape());
    dispatch(OpCode::SILU, {mut(x), out});
    return out;
}

TensorPtr Context::scale(const Tensor& x, float s) {
    auto out = make_tensor(backend(), x.dtype(), x.shape());
    dispatch(OpCode::SCALE, {mut(x), out}, {s});
    return out;
}

TensorPtr Context::rmsnorm(const Tensor& x, const Tensor& w) {
    auto out = make_tensor(backend(), x.dtype(), x.shape());
    dispatch(OpCode::RMSNORM, {mut(x), mut(w), out});
    return out;
}

TensorPtr Context::softmax(const Tensor& x) {
    auto out = make_tensor(backend(), x.dtype(), x.shape());
    dispatch(OpCode::SOFTMAX, {mut(x), out});
    return out;
}

TensorPtr Context::rope(const Tensor& q, float theta, float pos) {
    auto out = make_tensor(backend(), q.dtype(), q.shape());
    dispatch(OpCode::ROPE, {mut(q), out}, {theta, pos});
    return out;
}

void Context::kv_cache_append(const Tensor& k, const Tensor& v,
                              const Tensor& k_cache, const Tensor& v_cache,
                              const Tensor& start) {
    dispatch(OpCode::KV_CACHE_APPEND,
             {mut(k), mut(v), mut(k_cache), mut(v_cache), mut(start)});
}

TensorPtr Context::to_backend(const Tensor& src) {
    auto out = make_tensor(backend(), src.dtype(), src.shape());
    // Same-backend copy only in this iteration; cross-device transfer
    // arrives with the Metal backend (download -> host -> upload).
    check(src.backend() == backend(),
          "to_backend: cross-backend copy not yet supported");
    backend()->dispatch(OpCode::COPY, {const_cast<Tensor*>(&src), out.get()});
    return out;
}

} // namespace duma
