// duma - Metal 量化 gemv 扩展（模型权重投影走 Apple GPU）。
//
// 零拷贝设计（Apple Silicon 统一内存）：
//   - 权重 mmap（页对齐基址）经 register_shared 包装为 MTLBuffer
//     （newBufferWithBytesNoCopy，不复制、不常驻双份）；
//   - 计算 scratch（x/y）同样走 register_shared（页对齐分配）；
//   - 内核按 CPU 指针直接访问（统一内存，指针即 GPU 地址）。
//
// 同步语义：gemv 返回时 y 已就绪（commit + waitUntilCompleted），
// CPU 可立即读取。未注册/不支持的 dtype 返回 false（调用方回退 CPU）。
#pragma once

#include <cstddef>
#include <cstdint>

namespace duma::metal {

// 编译进 Metal 后端且 GPU 可用。
bool gemv_supported();

// 注册一段共享内存（要求页对齐基址），零拷贝。幂等（重复注册同基址
// 返回 true）。失败（无 GPU / 非页对齐）返回 false。
bool register_shared(const void* page_base, size_t bytes);
// 注销（不再有内核引用后调用）。
void unregister_shared(const void* page_base);

// y (rows) = W (rows, cols, 行主序 Q4_K) @ x (cols)。
// w/x/y 必须位于已注册共享内存内。
bool gemv_q4k(const uint8_t* w, const float* x, float* y,
              uint32_t rows, uint32_t cols);
// Q6_K 版。
bool gemv_q6k(const uint8_t* w, const float* x, float* y,
              uint32_t rows, uint32_t cols);
// gate/up 融合：y1 = W1 @ x, y2 = W2 @ x（两个 Q4_K 矩阵同形状），
// 一次内核启动（省一次 dispatch 往返）。
bool gemv2_q4k(const uint8_t* w1, const uint8_t* w2, const float* x,
               float* y1, float* y2, uint32_t rows, uint32_t cols);

} // namespace duma::metal
