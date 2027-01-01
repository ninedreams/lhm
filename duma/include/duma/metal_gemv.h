// duma - Metal 量化 gemv 扩展（模型权重投影走 Apple GPU）。
//
// 零拷贝设计（Apple Silicon 统一内存）：
//   - 权重 mmap（页对齐基址）经 register_shared 包装为 MTLBuffer
//     （newBufferWithBytesNoCopy，不复制、不常驻双份）；
//   - 计算 scratch（x/y）同样走 register_shared（页对齐分配）；
//   - 内核按 CPU 指针直接访问（统一内存，指针即 GPU 地址）。
//
// 同步语义（批处理）：gemv_dtype/gemv2_dtype 只把 dispatch 编码进内部的
// pending command buffer，返回时 y 尚未保证就绪；调用方在 CPU 需要读取
// GPU 结果前（或一段连续 GPU 计算的末尾）必须调用 flush()。
// 这样连续的多次 gemv 合并为一次 commit + waitUntilCompleted，摊薄固定
// 同步开销（逐调用提交实测占比近半）。flush() 在无待提交工作时为空操作，
// 非 Metal 后端调用安全。未注册/不支持的 dtype 返回 false（回退 CPU）。
#pragma once

#include <cstddef>
#include <cstdint>

namespace duma::metal {

// 提交并等待所有已编码的 GPU 工作完成（无待提交工作时为空操作）。
void flush();

// 批处理作用域：begin_batch 期间 gemv_dtype/gemv2_dtype 只编码不提交，
// 由 flush()/end_batch() 统一提交；end_batch 后恢复同步语义。
// 图执行器在整图执行期间开启，使连续权重视图为后续 CPU 算子前的
// 挂起批处理，摊薄逐调用的 commit+wait 固定开销。
void begin_batch();
void end_batch();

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

// 按 lmf/quant dtype 码分派：1=f16，8=q8_0，9=q4_0，10..15=q2_k..q8_k。
// cols 须满足块对齐（Q8_0/Q4_0 为 32，K-quant 为 256；f16 无对齐要求），
// 未支持的 dtype / 对齐不满足时返回 false（调用方回退 CPU）。
bool gemv_dtype(uint32_t dtype, const uint8_t* w, const float* x, float* y,
                uint32_t rows, uint32_t cols);
// 同 gemv_dtype 的双矩阵融合版（y1 = W1 @ x，y2 = W2 @ x）。
bool gemv2_dtype(uint32_t dtype, const uint8_t* w1, const uint8_t* w2,
                 const float* x, float* y1, float* y2,
                 uint32_t rows, uint32_t cols);

// 批量 GEMM（prefill / batch LMHead）：Y (n, rows) = X (n, cols) @ W^T。
// X/Y 行主序（x[t] = X + t * cols，y[t] = Y + t * rows）；w/x/y 须位于
// 已注册共享内存内。仅支持 Q4_K(12) / Q6_K(14) / Q8_K(15) 且 cols % 256 == 0；
// 不支持/未注册时返回 false（调用方回退 CPU gemm）。
bool gemm_dtype(uint32_t dtype, const uint8_t* w, const float* X, float* Y,
                uint32_t rows, uint32_t cols, uint32_t n);

// 小批量多 token gemv（2 <= n <= 16）：每行权重块只读一次，在寄存器内与
// n 个 token 做点积（fp32 累加，非 half-MMA），Y (n, rows) 行主序。
// 仅支持 Q4_K(12) / Q6_K(14) 且 cols % 256 == 0；w/x/y 须已注册共享内存。
bool gemv_mt_dtype(uint32_t dtype, const uint8_t* w, const float* x,
                   float* y, uint32_t rows, uint32_t cols, uint32_t n);

// ---- 轻量逐元素/归一化算子（与 gemv 同队列，并入同一批处理）----------
// 返回 false 表示不支持/指针未就绪，调用方回退 CPU 路径。
// rmsnorm：y[r] = x[r] * rsqrt(mean(x^2)+eps) * (plus_one ? 1+w : w)，
//   x/y 须为 GPU 可访问（注册）内存；w 未注册时内部暂存一份。
bool rmsnorm(const float* x, const float* w, float* y, uint32_t rows,
             uint32_t cols, float eps, bool plus_one);
// residual_add：dst[i] += src[i]（原地）
bool residual_add(float* dst, const float* src, uint32_t n);
// swiglu：gu[i] = silu(gate[i]) * up[i]，gu 布局 [gate(0:I)|up(I:2I)]
bool swiglu(float* gu, uint32_t inter);
// swiglu_gu：gate/up 分离布局的批量版，out[i] = silu(gate[i]) * up[i]
bool swiglu_gu(const float* gate, const float* up, float* out, uint32_t n);
// scale：x[i] *= s（原地）
bool scale(float* x, uint32_t n, float s);
// geglu：out[i] = gelu_tanh(a[i]) * b[off_b + i]
bool geglu(float* out, const float* a, const float* b, uint32_t n,
           uint32_t off_b);
// axpy：overwrite ? dst[i] = s*src[i] : dst[i] += s*src[i]（GPU 侧加权
// 累加，MoE 专家输出按门控权重求和时避免 CPU 读回）。
bool axpy_scaled(float* dst, const float* src, uint32_t n, float s,
                 bool overwrite);

// ---- DFlash2 drafter 块前向算子（并入当前批处理，不触发提交）----------------
// 动态分组因果卷积：base 未注册时内部 stage_buffer 暂存；其余指针须已注册。
bool dyn_conv_fused(const float* x, const float* dyn, const float* base,
                    float* out, uint32_t n, uint32_t H, uint32_t K,
                    uint32_t groups, uint32_t G, uint32_t dyn_stride);
// per-head plain-w RMSNorm + split-half RoPE（x 原地，rope 每行 [cos|sin]）。
bool qk_norm_rope(float* x, const float* w, const float* rope, uint32_t n,
                  uint32_t nheads, uint32_t row_stride, uint32_t HD, float eps);
// DFlash2 双向块注意力（上下文环形 KV float + 块内 kb/vb，无 gate/softcap）。
bool dflash_bidir_attn(const float* q, const float* kb, const float* vb,
                       const float* kc, const float* vc, float* out,
                       uint32_t n, uint32_t NH, uint32_t NK, uint32_t HD,
                       uint32_t CAP, uint32_t KVD, int64_t ctx_base,
                       int64_t hi_ctx, int64_t pos0, int32_t WIN, float scale);

// ---- MoE 融合专家内核（Gemma4 gemma4-26b-a4b 路径）----------------------
// gate_up（Q4_K，每专家 2*inter 行，布局 [gate(inter)|up(inter)]）：
// 对 top-k 专家（row_offs[j] = 专家 j 在 gate_up 中的起始行）一次 dispatch
// 完成 gate/up 投影 + GEGLU（gelu_tanh(gate)*up），结果写 out[(j*inter)+i]。
// 要求 nk <= 16、inter > 0、cols % 256 == 0；w/x/out 须已注册共享内存。
bool moe_gate_up_geglu_q4k(const uint8_t* w, const float* x, float* out,
                           uint32_t inter, uint32_t cols,
                           const uint32_t* row_offs, uint32_t nk);
// down（Q4_0，每专家 hidden 行）：一次 dispatch 完成 top-k 专家的 down 投影
// 并按 weights[j] 加权求和写入 out[row]（覆盖写，无需预先清零）。
// xs 布局 [nk, cols]（cols = inter，即各专家激活输出）。
// 要求 nk <= 16、cols % 32 == 0；w/xs/out 须已注册共享内存。
bool moe_down_mix_q4_0(const uint8_t* w, const float* xs, float* out,
                       uint32_t hidden, uint32_t cols,
                       const uint32_t* row_offs, const float* weights,
                       uint32_t nk);

// 全 GPU MoE 流程（Gemma4 MoE）：router norm(router_scale)+gemv+softmax+
// top-k(重归一 × per_expert_scale) → 专家输入 norm(pre_norm_w) →
// gate_up(Q4_K)+GEGLU → down(Q4_0)+加权累加，全部编码进当前 GPU 批处理，
// 无 CPU 同步/flush；out 覆盖写。
// 约束：router/gate_up 为 Q4_K、down 为 Q4_0；1 <= top_k <= 16；
// 1 <= n_experts <= 1024；各 scratch 与 out/x 须为已注册共享内存。
struct MoeArgs {
    const uint8_t* router_w;
    uint32_t       router_dtype;
    const float*   router_scale;      // (hidden,)
    const float*   pre_norm_w;        // (hidden,)
    const float*   per_expert_scale;  // (n_experts,)
    const uint8_t* gate_up_w;         // Q4_K，每专家 2*inter 行
    const uint8_t* down_w;            // Q4_0，每专家 hidden 行
    const float*   x;
    float*         out;
    float*         rtmp;              // (hidden,)
    float*         logits;            // (n_experts,)
    float*         xin;               // (hidden,)
    float*         gu;                // (top_k * inter,)
    float*         topk_idx;          // (16,) 以 float 存整数
    float*         topk_w;            // (16,)
    uint32_t       hidden, inter, n_experts, top_k;
    float          eps;
};
bool moe_router_gate_up_down(const MoeArgs& a);

// ---- DeltaNetStep（线性注意力，与 gemv 同队列，并入同一批处理）----------
// 全部缓冲/参数。qkv_in 原地改写为卷积输出；dn_state/dn_conv_hist 为跨
// token 持久状态（须位于注册共享内存内才能走设备路径）。返回 false 表示
// 不可用（指针未注册、维度超限等），调用方回退 CPU 路径。
struct DeltaNetArgs {
    float*       qkv_in;        // (C,) 卷积输入，原地改写为卷积输出
    const float* z;             // (nv*dv,)
    const float* a;             // 含 a_off 的 alpha 输入
    const float* b;             // 含 b_off 的 beta 输入
    float*       out;           // (nv*dv,)
    float*       dn_state;      // (nv, dk, dv) 持久递推状态
    float*       dn_conv_hist;  // (kw-1, C) 卷积历史
    const float* conv_w;        // (C, kw)
    const float* a_log;         // (nv,)
    const float* dt_bias;       // (nv,)
    const float* gnorm;         // (dv,)
    int   nk = 0, nv = 0, dk = 0, dv = 0, kw = 0;
    float eps = 1e-5f;
    int   a_off = 0, b_off = 0;
    int   z_sigmoid = 0;        // 0 = silu（Qwen3.5），1 = sigmoid（Qwen4）
    // 批量 prefill（n>1）：各缓冲按 token 行连续布局，行跨度（元素数）
    // 为 qkv_row/z_row/a_row/b_row。n==1 时忽略（单 token 语义不变）。
    int    n = 1;
    size_t qkv_row = 0, z_row = 0, a_row = 0, b_row = 0;
};
bool deltanet_step(const DeltaNetArgs& args);

// ---- AttentionDecode（GQA 注意力，Flash-Decode 沿 T 切分在线 softmax）-----
// 全部缓冲/参数。k_cache/v_cache 为跨 token 持久状态（须注册共享内存）；
// q_norm_w/k_norm_w 为常量权重（可未注册，内部暂存）；rope_cos/sin 每步刷新，
// 内部每次调用重新拷贝到镜像缓冲。返回 false 表示不可用（指针未注册、
// 维度超限等），调用方回退 CPU 路径。
//
// KV cache 精度：设备端以 fp16 读写，`k_cache`/`v_cache` 仍为 float* 指针但
// 底层缓冲按 (max_ctx, NK*HD) 个 half 布局解释（f32 缓冲容量为其 2 倍，
// 仅用前一半），读写两侧一致，降低长上下文 KV 读带宽约一半。宿主 CPU 回退
// 路径仍按 float 解释同一缓冲，故不支持设备回退与 fp16 混用。
struct AttnArgs {
    const float* qbuf;      // (NH, HD*(q_gate?2:1))，q_gate 时每头 [q|gate]
    const float* out_gate = nullptr;  // 非空：独立输出门 (NH, HD)（Muse Glimmer）
    const float* kbuf;      // (NK, HD) 仅 write_kv
    const float* vbuf;      // (NK, HD) 仅 write_kv
    float*       out;       // (NH, HD)
    float*       k_cache;   // (max_ctx, NK*HD)
    float*       v_cache;   // (max_ctx, NK*HD)
    const float* q_norm_w;  // (HD,)
    const float* k_norm_w;  // (HD,) 仅 write_kv
    const float* rope_cos;  // (half,)
    const float* rope_sin;  // (half,)
    int   NH = 0, NK = 0, HD = 0, half = 0;
    float scale = 0.f, eps = 1e-5f, softcap = 0.f;
    int   window = 0;
    int   q_gate = 1, plain_norm = 0, v_norm = 0, write_kv = 1;
    int   ctx_pos = 0;      // 当前 token 位置（0-based）
    // 批量 prefill（n>1）：qbuf/kbuf/vbuf/out/out_gate 按 token 行连续布局，
    // 行跨度（元素数）q_row/kv_row/o_row/og_row；rope_cos/sin 每 token 前进
    // rope_stride 个 float（0 = 所有 token 共用同一表）。内核一次编排放完
    // n 个 token 的 Q 预处理 / KV 写入 / 因果注意力打分与门控输出。
    int    n = 1;
    size_t q_row = 0, kv_row = 0, o_row = 0, og_row = 0;
    size_t rope_stride = 0;
};
bool attention_decode(const AttnArgs& args);

} // namespace duma::metal
