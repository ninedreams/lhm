// duma - backend abstraction: device memory management + op dispatch.
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>

#include "duma/buffer.h"
#include "duma/ops.h"

namespace duma {

class Tensor;

// A backend owns device memory and knows how to execute ops on it.
// Implementations: CPU, Metal, CUDA.
// 说明：本抽象（OpCode / dispatch / Graph）服务于 duma 自身的单测、
// benchmark 与 smoke；模型推理不经过 dispatch，注册表只作后端能力探测。
class Backend {
public:
    virtual ~Backend() = default;

    virtual const char* name() const = 0;

    // Device memory.
    virtual BufferPtr alloc(size_t bytes) = 0;
    // Copy host -> device / device -> host.
    virtual void upload(Buffer& buf, const void* host, size_t bytes,
                        size_t offset = 0) = 0;
    virtual void download(const Buffer& buf, void* host, size_t bytes,
                          size_t offset = 0) = 0;

    // Execute one op. `ins` are inputs (last entry is the output tensor).
    // `fargs` carries optional scalar float args (e.g. rope theta).
    virtual void dispatch(OpCode op, const std::vector<Tensor*>& ins,
                          const std::vector<float>& fargs = {}) = 0;

protected:
    // Helper for dispatch implementations.
    static void check_shape(const Tensor& t, const Shape& expect,
                            const std::string& what);
};

using BackendPtr = std::shared_ptr<Backend>;
using BackendFactory = std::function<BackendPtr()>;

// Registry: name -> factory. Backends self-register at static init.
class BackendRegistry {
public:
    static BackendRegistry& instance();

    void add(const std::string& name, BackendFactory factory);
    bool has(const std::string& name) const;
    std::vector<std::string> names() const;
    BackendPtr create(const std::string& name) const;

private:
    BackendRegistry() = default;
    std::map<std::string, BackendFactory> factories_;
};

// List of available (compiled-in) backends.
std::vector<std::string> available_backends();

} // namespace duma
