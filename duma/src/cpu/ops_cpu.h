// duma CPU kernels. All tensors must live on the CPU backend.
// Conventions: last element of `ins` is the output tensor.
#pragma once

#include <vector>

#include "duma/tensor.h"

namespace duma::cpu {

void matmul(const std::vector<Tensor*>& ins);
void gemv(const std::vector<Tensor*>& ins);
void add(const std::vector<Tensor*>& ins);
void mul(const std::vector<Tensor*>& ins);
void silu(const std::vector<Tensor*>& ins);
void gelu(const std::vector<Tensor*>& ins);
void scale(const std::vector<Tensor*>& ins, const std::vector<float>& fargs);
void rmsnorm(const std::vector<Tensor*>& ins);
void softmax(const std::vector<Tensor*>& ins);
void rope(const std::vector<Tensor*>& ins, const std::vector<float>& fargs);
void copy(const std::vector<Tensor*>& ins);
void kv_cache_append(const std::vector<Tensor*>& ins);
void transpose_2d(const std::vector<Tensor*>& ins);

} // namespace duma::cpu
