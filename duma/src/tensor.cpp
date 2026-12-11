#include "duma/tensor.h"

#include <cstring>

#include "duma/backend.h"

namespace duma {

// Tensor -----------------------------------------------------------------

Tensor::Tensor(BufferPtr buf, Shape shape, Shape strides, size_t offset,
               DType dtype, std::string name)
    : buf_(std::move(buf)), shape_(std::move(shape)),
      strides_(std::move(strides)), offset_(offset), dtype_(dtype),
      name_(std::move(name)) {
    numel_ = num_elements(shape_);
}

int64_t Tensor::dim(int64_t i) const {
    if (i < 0) i += ndim();
    check(i >= 0 && i < ndim(), "dim index out of range: " + std::to_string(i));
    return shape_[(size_t)i];
}

bool Tensor::is_contiguous() const {
    int64_t acc = 1;
    for (int64_t i = ndim() - 1; i >= 0; --i) {
        if (shape_[(size_t)i] == 1) continue; // size-1 dims don't matter
        if (strides_[(size_t)i] != acc) return false;
        acc *= shape_[(size_t)i];
    }
    return true;
}

void* Tensor::data() {
    check(buf_ != nullptr, "tensor has no buffer");
    char* base = (char*)buf_->raw();
    check(base != nullptr,
          "buffer not host-visible; download() to a CPU tensor first");
    return base + offset_ * dtype_size(dtype_);
}

const void* Tensor::data() const {
    return const_cast<Tensor*>(this)->data();
}

float Tensor::f32(int64_t i) const {
    check(dtype_ == DType::F32, "f32() on non-f32 tensor");
    check(i >= 0 && i < numel_, "flat index out of range");
    return ((const float*)data())[i];
}

void Tensor::set_f32(int64_t i, float v) {
    check(dtype_ == DType::F32, "set_f32() on non-f32 tensor");
    check(i >= 0 && i < numel_, "flat index out of range");
    ((float*)data())[i] = v;
}

TensorPtr Tensor::view(const Shape& new_shape) const {
    check(is_contiguous(), "view() requires contiguous tensor");
    int64_t n = num_elements(new_shape);
    check(n == numel_, "view(): element count mismatch");
    auto t = std::make_shared<Tensor>(buf_, new_shape,
                                      row_major_strides(new_shape), offset_,
                                      dtype_, name_);
    return t;
}

TensorPtr Tensor::slice(int64_t d, int64_t start, int64_t len) const {
    d = d < 0 ? d + ndim() : d;
    check(d >= 0 && d < ndim(), "slice(): dim out of range");
    check(start >= 0 && start + len <= shape_[(size_t)d],
          "slice(): range out of bounds");
    Shape sh = shape_;
    Shape st = strides_;
    sh[(size_t)d] = len;
    auto t = std::make_shared<Tensor>(buf_, std::move(sh), std::move(st),
                                      offset_ + start * strides_[(size_t)d],
                                      dtype_, name_);
    return t;
}

TensorPtr Tensor::transpose(int64_t a, int64_t b) const {
    a = a < 0 ? a + ndim() : a;
    b = b < 0 ? b + ndim() : b;
    check(a >= 0 && a < ndim() && b >= 0 && b < ndim(),
          "transpose(): dim out of range");
    Shape sh = shape_;
    Shape st = strides_;
    std::swap(sh[(size_t)a], sh[(size_t)b]);
    std::swap(st[(size_t)a], st[(size_t)b]);
    auto t = std::make_shared<Tensor>(buf_, std::move(sh), std::move(st),
                                      offset_, dtype_, name_);
    return t;
}

TensorPtr Tensor::contiguous(Backend* be) const {
    if (is_contiguous()) {
        auto t = std::make_shared<Tensor>(buf_, shape_, strides_, offset_,
                                          dtype_, name_);
        return t;
    }
    // Dense copy through the backend (dense_layout handled by COPY op).
    (void)be;
    auto out = make_tensor(backend(), dtype_, shape_, name_ + ".contig");
    out->copy_from(*this);
    return out;
}

void Tensor::copy_from(const Tensor& src) {
    check(buf_ && src.buf_, "copy_from(): missing buffer");
    check(dtype_ == src.dtype_, "copy_from(): dtype mismatch");
    check(numel_ == src.numel_ && shape_ == src.shape_,
          "copy_from(): shape mismatch");
    Backend* be = buf_->backend();
    check(be == src.buf_->backend(),
          "copy_from(): cross-backend copy not supported");
    // Route through backend so devices can implement their own copy.
    be->dispatch(OpCode::COPY, {const_cast<Tensor*>(&src), this});
}

// Construction helpers ----------------------------------------------------

Shape row_major_strides(const Shape& shape) {
    Shape st(shape.size(), 1);
    for (int64_t i = (int64_t)shape.size() - 2; i >= 0; --i)
        st[(size_t)i] = st[(size_t)i + 1] * shape[(size_t)i + 1];
    return st;
}

TensorPtr make_tensor(Backend* be, DType dt, const Shape& shape,
                      const std::string& name) {
    int64_t n = num_elements(shape);
    size_t bytes = (size_t)(n < 0 ? 0 : n) * dtype_size(dt);
    auto buf = be ? be->alloc(bytes)
                  : BackendRegistry::instance().create("cpu")->alloc(bytes);
    check(buf != nullptr, "alloc failed (" + std::to_string(bytes) + " bytes)");
    return std::make_shared<Tensor>(buf, shape, row_major_strides(shape), 0,
                                    dt, name);
}

TensorPtr make_tensor_from(Backend* be, DType dt, const Shape& shape,
                           const void* host_data, size_t host_bytes,
                           const std::string& name) {
    auto t = make_tensor(be, dt, shape, name);
    size_t need = (size_t)t->numel() * dtype_size(dt);
    check(host_bytes >= need, "make_tensor_from: host buffer too small");
    t->buffer()->backend()->upload(*t->buffer(), host_data, need);
    return t;
}

} // namespace duma
