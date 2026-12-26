// duma - CUDA 量化 gemv 扩展（模型权重投影走 NVIDIA GPU）。
//
// 与 Metal 版（metal_gemv.h，统一内存零拷贝）不同，CUDA 为离散显存：
//   - 权重经 register_weights 一次性上传到 GPU 显存（cudaMemcpy，
//     返回内部记录的注册表项；unregister 时释放）；
//   - 每次 gemv：x 主机->设备拷贝、内核计算、y 设备->主机拷贝，
//     返回时 y 已就绪（同步语义）；
//   - w 参数传主机指针（必须位于已注册区间内），内部换算设备偏移。
//
// 不支持的 dtype / 未注册 / 无 GPU 返回 false（调用方回退 CPU），
// 与 metal_gemv 的回退语义一致。
#pragma once

#include <cstddef>
#include <cstdint>

namespace duma::cuda {

// 编译进 CUDA 后端且 GPU 可用。
bool gemv_supported();

// 该 dtype 是否有 CUDA gemv 内核（false 时 gemv 直接返回 false，调用方回退
// CPU）。上层派发前用它给出可见提示，避免"选了 -device cuda 却静默跑 CPU"。
bool dtype_ok(uint32_t dtype);

// 设置显存预留（给 scratch/KV cache/驱动开销），默认 1GB。
// 必须在 register_weights 之前调用。
void set_vram_reserve(size_t bytes);

// 注册一段权重内存（整体上传显存）。幂等（重复注册同基址返回 true）。
// 显存不足 / 无 GPU 返回 false。
bool register_weights(const void* base, size_t bytes);
// 注销（释放设备副本）。
void unregister_weights(const void* base);

// y (rows) = W @ x。W (rows, cols) 行主序，dtype 为 lmf 码：
//   1=f16, 8=q8_0, 9=q4_0, 10..15=q2_k..q8_k（w 指向已注册区间内）。
// 不支持的 dtype 返回 false。
bool gemv(uint32_t dtype, const uint8_t* w, const float* x, float* y,
          uint32_t rows, uint32_t cols);
// 融合版：y1 = W1 @ x, y2 = W2 @ x（同 dtype 同形状，一次内核往返）。
bool gemv2(uint32_t dtype, const uint8_t* w1, const uint8_t* w2,
           const float* x, float* y1, float* y2,
           uint32_t rows, uint32_t cols);
// 批量版（prefill / 投机 verify）：X (n, cols) 行主序，Y (n, rows)
// 行主序，Y[t] = W @ X[t]。反量化一次服务 n 个 token。
bool gemm(uint32_t dtype, const uint8_t* w, const float* X, int n,
          float* Y, uint32_t rows, uint32_t cols);

// ---- 设备端 API（全 forward pass：中间激活常驻显存）-------------------
// 设备端 gemv：x_dev/y_dev 均为设备指针（调用方管理），不做 H2D/D2H。
// w 仍传主机指针（查注册区间换算设备偏移）。同步语义（返回时 y_dev 就绪）。
bool gemv_dev(uint32_t dtype, const uint8_t* w, const float* x_dev,
              float* y_dev, uint32_t rows, uint32_t cols);
// 设备端融合双矩阵：y1 = W1 @ x, y2 = W2 @ x（同 dtype 同形状）。
bool gemv2_dev(uint32_t dtype, const uint8_t* w1, const uint8_t* w2,
               const float* x_dev, float* y1_dev, float* y2_dev,
               uint32_t rows, uint32_t cols);
// 分配/释放设备内存（模型层管理 KV cache / attention scratch）。
bool alloc_dev(size_t bytes, void** dev);
void free_dev(void* dev);
// 设备端 H2D / D2H（模型层控制传输时机）。
bool h2d(void* dev, const void* host, size_t bytes);
bool d2h(void* host, const void* dev, size_t bytes);

// ---- CUDA attention kernel（full attention 单 token decode）-----------
// 全部缓冲/参数（Qwen3.5 gated full attention）。与 metal::AttnArgs 同风格
// 用结构体传参，便于后续扩展字段（window/softcap/plain_norm 等）。
// 返回 false：形状非法 / kernel launch 失败（调用方须终止本次 forward）。
struct AttnArgs {
    const float* q_raw = nullptr;     // (NH, 2*HD) 每 head [q | gate]
    const float* k_raw = nullptr;     // (NK, HD)
    const float* v_raw = nullptr;     // (NK, HD)
    const float* q_norm_w = nullptr;  // (HD,) per-head RMSNorm 权重
    const float* k_norm_w = nullptr;  // (HD,)
    float*       k_cache = nullptr;   // (ctx_len, NK*HD) 常驻显存
    float*       v_cache = nullptr;   // (ctx_len, NK*HD) 常驻显存
    const float* cos_buf = nullptr;   // (half,) RoPE 预计算
    const float* sin_buf = nullptr;   // (half,)
    float*       attn_out = nullptr;  // (NH, HD) 输出
    const int*   p_dev = nullptr;     // 当前 token 绝对位置（设备内存，T = p+1）
    int   NH = 0, NK = 0, HD = 0, half = 0;
    int   max_t = 0;       // 模型 max_ctx（kernel 内作为越界防御上限）
    float scale = 0.f;     // 1/sqrt(HD)
    float rms_eps = 1e-5f;
    // 模型族差异（默认值 = Qwen3.5 gated full attention 语义）
    int   q_gate     = 1;    // q_raw 每 head 为 [q | gate]；0 = 仅 q
    int   plain_norm = 0;    // Q/K norm 用 plain w；0 = (1+w)
    int   v_norm     = 0;    // V 过无权 RMSNorm（Gemma4）
    int   write_kv   = 1;    // 0 = 只读源层 cache（YOCO 共享层）
    int   window     = 0;    // >0: 只 attend 最近 window 个位置
    float softcap    = 0.f;  // >0: score = cap*tanh(score/cap)
};
bool attention_decode(const AttnArgs& args);

// 加载期设备预检（max_t >= 1 且 CUDA 设备可用）。attention 采用 online
// softmax，共享内存为固定大小，不随 max_t 增长，因此任意上下文长度都
// 可启用设备执行；返回 false 表示参数/设备不可用。
bool attention_prepare(int max_t);

// ---- 全 forward pass 辅助 kernel（设备端指针，调用方管理 stream）----
// 获取当前 CUDA stream（模型层 kernel 需与 gemv_dev 同 stream）。
// 返回 void* 避免非 CUDA 编译单元依赖 cuda_runtime.h。
void* stream();

// RMSNorm (Gemma: x * rsqrt(mean(x^2)+eps) * (1+w))
void rmsnorm_dev(const float* x, const float* w, float* out, int n,
                 float eps);
// RMSNorm (plain: x * rsqrt(mean(x^2)+eps) * w，不带 1+；Gemma4)
void rmsnorm_plain_dev(const float* x, const float* w, float* out, int n,
                       float eps);
// x[i] *= s（in-place；layer_scalar / embedding normalizer）
void scale_dev(float* x, int n, float s);
// GeGLU: out[i] = gelu_tanh(a[i]) * b[off_b + i]（out 可与 a 同址）
void geglu_dev(const float* a, const float* b, float* out, int n,
               int64_t off_b);
// softcap: x[i] = cap*tanh(x[i]/cap)（in-place）
void softcap_dev(float* x, int n, float cap);
// Gemma4 PLE 预计算（设备端）：gemv(proj, x) → 逐层 plain rmsnorm +
// per-layer embedding 融合（u = (rmsnorm(u*inv_sqrt_h, norm_w) +
// pe_scale*pe) * 2^-0.5）。proj_w 为主机权重指针（须已注册区间）。
bool ple_prepare_dev(uint32_t dtype, const uint8_t* proj_w,
                     const float* x_dev, const float* pe_dev, float* u_dev,
                     const float* norm_w_dev, int hidden, int ple_dim,
                     int n_layers, float eps, float pe_scale,
                     float inv_sqrt_h);
// SwiGLU: out[i] = silu(gate[i]) * up[i]
void swiglu_dev(const float* gate, const float* up, float* out, int n);
// 残差: x[i] += out[i]
void residual_add_dev(float* x, const float* out, int n);
// DeltaNet 单 token recurrent step（conv1d + l2norm + delta rule + gated norm）
// 全部缓冲/参数，与 metal::DeltaNetArgs 同风格用结构体传参。
struct DeltaNetArgs {
    const float* qkv = nullptr;        // (C,) in_proj 输出，C = 2*nk*dk + nv*dv
    const float* z = nullptr;          // (nv*dv,) in_z 输出
    const float* a = nullptr;          // (nv,) in_a 输出
    const float* b = nullptr;          // (nv,) in_b 输出
    const float* conv_w = nullptr;     // (C*kw,)
    float*       conv_hist = nullptr;  // (kw-1, C) 持久，kernel 内更新
    float*       state = nullptr;      // (nv*dk*dv,) 持久，kernel 内更新
    const float* a_log = nullptr;      // (nv,)
    const float* dt_bias = nullptr;    // (nv,)
    const float* gnorm = nullptr;      // (dv,)
    float*       out = nullptr;        // (nv*dv,)
    int   nk = 0, nv = 0, dk = 0, dv = 0, kw = 0;
    float rms_eps = 1e-5f;
};
void deltanet_step_dev(const DeltaNetArgs& args);

// ---- CUDA Graph 录制/执行（decode 专用）-------------------------------
// 开始录制：后续所有 kernel launch 被捕获到 Graph（不实际执行）。
// 返回 true 表示录制开始成功。
bool graph_begin_capture();
// 结束录制：返回 cudaGraphExec_t（void*），失败返回 nullptr。
void* graph_end_capture();
// 执行已录制的 Graph（一次 API 调用替代 N 次 kernel launch）。
void graph_launch(void* graph_exec);
// 销毁 Graph
void graph_destroy(void* graph_exec);

} // namespace duma::cuda
