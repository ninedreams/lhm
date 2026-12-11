// duma - tensor: shape/stride/dtype view over a Buffer.
#pragma once

#include <memory>
#include <string>

#include "duma/buffer.h"

namespace duma {

class Tensor;
using TensorPtr = std::shared_ptr<Tensor>;

class Tensor : public std::enable_shared_from_this<Tensor> {
public:
    Tensor() = default;

    // Metadata ------------------------------------------------------------
    const Shape&  shape()  const { return shape_; }
    int64_t       ndim()   const { return (int64_t)shape_.size(); }
    int64_t       dim(int64_t i) const;
    int64_t       numel()  const { return numel_; }
    DType         dtype()  const { return dtype_; }
    const Shape&  strides() const { return strides_; } // element strides
    size_t        offset() const { return offset_; }   // element offset

    // True if elements are laid out densely in row-major order.
    bool is_contiguous() const;

    // Memory ---------------------------------------------------------------
    const BufferPtr& buffer() const { return buf_; }
    Backend* backend() const { return buf_ ? buf_->backend() : nullptr; }

    // Element pointer assuming CPU-visible buffer.
    void* data();
    const void* data() const;

    // Typed access (CPU only, bounds-checked).
    float f32(int64_t i) const;        // flat index
    void  set_f32(int64_t i, float v);

    // Views ---------------------------------------------------------------
    TensorPtr view(const Shape& shape) const;          // same data, new shape
    TensorPtr slice(int64_t dim, int64_t start,
                    int64_t len) const;                 // view subrange of dim
    TensorPtr transpose(int64_t a, int64_t b) const;   // swap two dims
    TensorPtr contiguous(Backend* be = nullptr) const; // dense copy if needed

    // Copy from another tensor (device transfer handled by backends).
    void copy_from(const Tensor& src);

    Tensor(BufferPtr buf, Shape shape, Shape strides, size_t offset,
           DType dtype, std::string name);

private:
    BufferPtr buf_;
    Shape     shape_;
    Shape     strides_;   // in elements
    size_t    offset_ = 0; // in elements
    int64_t   numel_  = 0;
    DType     dtype_  = DType::F32;
    std::string name_;
};

// Row-major (C-order) strides for a shape.
Shape row_major_strides(const Shape& shape);

// Construction helpers. `be` may be null for host tensors (CPU backend
// is used implicitly).
TensorPtr make_tensor(Backend* be, DType dt, const Shape& shape,
                      const std::string& name = "");
TensorPtr make_tensor_from(Backend* be, DType dt, const Shape& shape,
                           const void* host_data, size_t host_bytes,
                           const std::string& name = "");

} // namespace duma
