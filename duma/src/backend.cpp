#include "duma/backend.h"

#include <algorithm>

#include "duma/ops.h"
#include "duma/tensor.h"

namespace duma {

const char* op_name(OpCode op) {
    switch (op) {
        case OpCode::MATMUL:         return "matmul";
        case OpCode::GEMV:           return "gemv";
        case OpCode::ADD:            return "add";
        case OpCode::MUL:            return "mul";
        case OpCode::SILU:           return "silu";
        case OpCode::SCALE:          return "scale";
        case OpCode::RMSNORM:        return "rmsnorm";
        case OpCode::SOFTMAX:        return "softmax";
        case OpCode::ROPE:           return "rope";
        case OpCode::COPY:           return "copy";
        case OpCode::KV_CACHE_APPEND:return "kv_cache_append";
        case OpCode::TRANSPOSE_2D:   return "transpose_2d";
        case OpCode::NOOP:           return "noop";
    }
    return "?";
}

// Backend -----------------------------------------------------------------

void Backend::check_shape(const Tensor& t, const Shape& expect,
                          const std::string& what) {
    check(t.shape() == expect, what + ": shape mismatch, got [" +
          std::to_string(t.numel()) + "] elems");
}

// Registry ----------------------------------------------------------------

BackendRegistry& BackendRegistry::instance() {
    static BackendRegistry r;
    return r;
}

void BackendRegistry::add(const std::string& name, BackendFactory f) {
    factories_[name] = std::move(f);
}

bool BackendRegistry::has(const std::string& name) const {
    return factories_.count(name) != 0;
}

std::vector<std::string> BackendRegistry::names() const {
    std::vector<std::string> out;
    out.reserve(factories_.size());
    for (auto& kv : factories_) out.push_back(kv.first);
    std::sort(out.begin(), out.end());
    return out;
}

BackendPtr BackendRegistry::create(const std::string& name) const {
    auto it = factories_.find(name);
    check(it != factories_.end(),
          "unknown backend '" + name + "' (available: " +
          [&]{
              std::string s;
              for (auto& n : names()) s += n + " ";
              return s;
          }() + ")");
    return it->second();
}

std::vector<std::string> available_backends() {
    return BackendRegistry::instance().names();
}

} // namespace duma
