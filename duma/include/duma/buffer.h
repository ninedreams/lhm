// duma - device memory buffer owned by a backend.
#pragma once

#include <cstddef>
#include <memory>

#include "duma/types.h"

namespace duma {

class Backend;

// Raw device memory allocation. Ownership is shared: multiple tensors may
// view into the same buffer with different offsets/strides.
class Buffer {
public:
    virtual ~Buffer() = default;

    Backend* backend() const { return backend_; }
    size_t   size()    const { return size_; }   // bytes
    void*    raw()     const { return raw_; }    // host-visible for CPU backend

protected:
    Buffer(Backend* be, size_t size, void* raw)
        : backend_(be), size_(size), raw_(raw) {}

    Backend* backend_;
    size_t   size_;
    void*    raw_;
};

using BufferPtr = std::shared_ptr<Buffer>;

} // namespace duma
