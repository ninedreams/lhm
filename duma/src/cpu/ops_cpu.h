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
void scale(const std::vector<Tensor*>& ins, const std::vector<float>& fargs);
void rmsnorm(const std::vector<Tensor*>& ins);
void softmax(const std::vector<Tensor*>& ins);
void rope(const std::vector<Tensor*>& ins, const std::vector<float>& fargs);
void copy(const std::vector<Tensor*>& ins);
void kv_cache_append(const std::vector<Tensor*>& ins);
void transpose_2d(const std::vector<Tensor*>& ins);

// ---- CPU Buffer 内存池统计（单元测试 / benchmark 用）------------
// alloc 命中池直接复用（零系统调用）；free 归还入池不真正释放。
size_t pool_reused_allocs();   // 累计命中复用次数
size_t pool_pooled_blocks();   // 当前池内空闲块数
size_t pool_pooled_bytes();    // 当前池内空闲字节总数

} // namespace duma::cpu
