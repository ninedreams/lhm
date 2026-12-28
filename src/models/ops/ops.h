// 通用模型算子库（后端无关的 host kernel）。
//
// 设计原则：
//   1. 所有函数是 lhm::ops 命名空间下的自由函数，参数显式传入，
//      不依赖任何模型类成员；
//   2. 与图 IR 的 typed attrs 对齐，注册式 kernel 可直接调用；
//      数学实现委托 L0 duma::ref（唯一 CPU 参考算子），本层只保留
//      形状/广播约定、线程池分片与融合策略；
//   3. 本文件只提供 host kernel；后端在启动时一次性选定，不按算子动态
//      派发：host 执行器调用这里的 CPU kernel（gemv 另经 ModelBase::wgemv
//      分到 Metal/CUDA），CUDA 设备执行器调用 duma::cuda 设备 kernel；
//   4. 新模型接入时只需 build_compute_graph 声明节点序列 + 权重映射，
//      无需重写 attention / MLP / norm 等通用 kernel；
//   5. 多线程通过调用方传入的 ThreadPool& 实现（模型持有持久线程池，
//      ops 函数不创建/销毁线程）。
#pragma once

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <vector>

#include "duma/reference_ops.h"
#include "kernels/kernel_host.h"
#include "models/model_base.h"
#include "models/thread_pool.h"

namespace lhm {
namespace ops {

// ---------------------------------------------------------------------------
// 硬上限（kernel 内部使用定长栈数组/共享内存，与 CUDA kernel 的线程数绑定）
// ---------------------------------------------------------------------------
// attention: 每 head 的 q/输出暂存为 float[kMaxHeadDim]（ops.cpp），且 CUDA
//   kernel 以 256 threads/block、1 thread/element 处理 head_dim。
constexpr int kMaxHeadDim   = 256;
// DeltaNet: q/k/state 行的暂存为 float[kMaxLinHeadDim]（ops.cpp + CUDA
//   kernel 的 __shared__ 数组）。
constexpr int kMaxLinHeadDim = 128;

// ---------------------------------------------------------------------------
// 逐元素激活
// ---------------------------------------------------------------------------

// SiLU / Swish 与 Softplus：唯一实现在 L0 duma::ref
inline float silu(float x) { return duma::ref::silu(x); }

// tanh-GELU（GeGLU 门控激活）：唯一实现在 L0 duma::ref
inline float gelu_tanh(float x) { return duma::ref::gelu_tanh(x); }

// Softplus（数值稳定版，beta=1）：x > 20 时直接线性
inline float softplus(float x) { return duma::ref::softplus(x); }

// ---------------------------------------------------------------------------
// 归一化
// ---------------------------------------------------------------------------

// RMSNorm（Gemma 风格）：out = x * rsqrt(mean(x²)+eps) * (1+w)
// 适用于 Qwen3.5 的层 norm / q_norm / k_norm / final norm。
void rmsnorm_eps(const float* x, const float* w, int n, float eps,
                 float* out);

// RMSNorm（普通风格）：out = x * rsqrt(mean(x²)+eps) * w
// 适用于 deltanet 的 gated norm（Qwen3_5RMSNormGated）。
void rmsnorm_gated(const float* x, const float* w, int n, float eps,
                   float* out);

// L2 归一化（fla 风格，eps 加在范数平方上）：out = x / sqrt(||x||² + eps)
void l2norm(const float* x, int n, float* out);

// ---------------------------------------------------------------------------
// 残差连接
// ---------------------------------------------------------------------------

// dst[i] += src[i]（in-place）
void residual_add(float* dst, const float* src, int n);

// ---------------------------------------------------------------------------
// SwiGLU MLP 激活
// ---------------------------------------------------------------------------

// gu 布局：[gate(0:I) | up(I:2I)]，原地写回 gate 段：
//   gu[i] = silu(gate[i]) * up[i]
// 多线程并行（inter >= 8192 时分片）。
void swiglu(float* gu, int64_t inter, ThreadPool& tp);

// GeGLU（tanh 版）：out[i] = gelu_tanh(a[i]) * b[off_b + i]，i < n。
// out 可与 a 同槽（MLP：gu 布局 [gate|up]，off_b = I），也可独立槽
// （Gemma4 PLE：b 为逐层 PLE 向量 u 的切片）。
void geglu(float* out, const float* a, const float* b, int64_t n,
           int64_t off_b, ThreadPool& tp);

// x[i] *= s（in-place；layer_scalar）
void scale(float* x, int64_t n, float s);

// ---------------------------------------------------------------------------
// Gemma4 PLE 预计算：u[l] = (rmsnorm(proj@x)[l] + pe_scale*pe[l]) / sqrt(2)
//   输入 x (hidden,)、pe (n_layers*ple_dim,，per-layer embedding 行)
//   输出 u (n_layers*ple_dim,)
// ---------------------------------------------------------------------------
struct PlePrepParams {
    int   hidden = 0, ple_dim = 0, n_layers = 0;
    float eps = 1e-5f;
    float pe_scale = 1.f, inv_sqrt_h = 1.f;
    const float* norm_w   = nullptr;   // (ple_dim,)
    const WeightRef* proj = nullptr;   // (n_layers*ple_dim, hidden)
};
void ple_prepare(const PlePrepParams& p, const float* x, const float* pe,
                 float* u, const kernels::Host& host);

// ---------------------------------------------------------------------------
// Qwen4 超连接（hyper-connections）
//   HcMix:  grouped RMSNorm(每流) → 低秩 down/up + silu → 逐流 sigmoid 门
//           的均值权重 → mixed = Σ_s res_s * w_s；inject_w[s] = 门值
//   HcCombine: res_s += inject_w[s] * block
// ---------------------------------------------------------------------------
struct HcParams {
    int   hidden = 0, hc = 0, low_rank = 0;
    float eps = 1e-5f;
    const float* norm_w = nullptr;      // (hidden*hc,)
    const WeightRef* down   = nullptr;  // (low_rank, hidden*hc)
    const WeightRef* up     = nullptr;  // (hidden*hc, low_rank)
    const WeightRef* inject = nullptr;  // (hc, hidden*hc)，可空
};
void hc_mix(const HcParams& p, const float* res, float* mixed,
            float* inject_w, const kernels::Host& host, ThreadPool& tp);
void hc_combine(const HcParams& p, float* res, const float* block,
                const float* inject_w, ThreadPool& tp);

// ---------------------------------------------------------------------------
// Qwen4 MoE FFN：softmax router → top-k（重归一）专家 SwiGLU 加权求和
//   + shared expert（标量 sigmoid 门）
// ---------------------------------------------------------------------------
// 全 GPU MoE 路径参数（Metal；Gemma4 语义）：从原始 x 完成 router
// norm+gemv+top-k、专家输入 norm、gate_up+GEGLU、down+加权累加，
// out 覆盖写，全程不产生 flush/CPU 读回。
struct MoeFullParams {
    const WeightRef* router    = nullptr;
    const WeightRef* gate_up   = nullptr;
    const WeightRef* down      = nullptr;
    const float* router_scale      = nullptr;  // (hidden,)
    const float* pre_norm_w        = nullptr;  // (hidden,)
    const float* per_expert_scale  = nullptr;  // (n_experts,)
    const float* x                 = nullptr;
    float*       out               = nullptr;
    int          hidden = 0, inter = 0, n_experts = 0, top_k = 0;
    float        eps = 1e-6f;
    bool         gelu_gate = false;
};
using MoeFullFn = bool (*)(const void* ctx, const MoeFullParams& p);

struct MoeParams {
    int hidden = 0, inter = 0, n_experts = 0, top_k = 0;
    const WeightRef* router    = nullptr;
    const WeightRef* gate_up   = nullptr;
    const WeightRef* gate      = nullptr;
    const WeightRef* up        = nullptr;
    const WeightRef* down      = nullptr;
    const WeightRef* sh_gate_up = nullptr;
    const WeightRef* sh_gate   = nullptr;
    const WeightRef* sh_up     = nullptr;
    const WeightRef* sh_down   = nullptr;
    const float* sh_gate_v     = nullptr;
    // ---- Gemma4 MoE 变体（全默认 = Qwen4 语义）-------------------------
    // router 输入 = rmsnorm_plain(x) * router_inv_sqrt * router_scale
    // （nullptr = 直接用 x，Qwen4）
    const float* router_scale      = nullptr;  // (H,)
    float        router_inv_sqrt   = 0.f;      // 1/sqrt(H)
    // 专家输入 = rmsnorm_plain_w(x, pre_norm_w)（nullptr = 直接用 x）
    const float* pre_norm_w        = nullptr;  // (H,)
    float        eps               = 1e-6f;
    // 每个专家输出缩放（Gemma4 router.per_expert_scale，nullptr = 无）
    const float* per_expert_scale  = nullptr;  // (E,)
    // 门控激活：false = silu（Qwen4 SwiGLU），true = gelu_tanh（Gemma4）
    bool         gelu_gate         = false;
    // 可选后端 gemv 派发回调（k_moe 注入 gemv_dispatch，让专家投影走
    // Metal/CUDA；nullptr = 走 host.host_gemv CPU 参考路径）。
    // 回调异步语义：调用后结果可能尚未就绪，CPU 读结果前须 flush
    // （moe_ffn 内部在有回调时按批调用 duma::flush_shared()）。
    // 回调本身由 L2 注入（Metal 融合实现见 kernels/fused_backend.cpp），
    // 模型层不感知具体后端。
    using GemvFn = void (*)(const void* ctx, const WeightRef& w,
                            const float* x, float* y);
    GemvFn       gemv_fn           = nullptr;
    const void*  gemv_ctx          = nullptr;
    // 可选设备端激活/加权累加回调（k_moe 在 Metal 后端注入）。返回 false
    // 表示未执行（或部分未执行前即失败），调用方 flush 后走 CPU 路径。
    using ActFn  = bool (*)(const void* ctx, float* gu, int inter, bool gelu);
    using AxpyFn = bool (*)(const void* ctx, float* dst, const float* src,
                            int n, float s, bool overwrite);
    ActFn  act_fn  = nullptr;
    AxpyFn axpy_fn = nullptr;
    // 可选融合专家内核（Metal）：一次调用完成 top-k 专家的 gate_up +
    // GELU + down + 加权累加（覆盖写 out）。返回 false 表示不支持/未执行，
    // 调用方走通用批处理或 CPU 路径。weights 已含 per_expert_scale。
    using ExpertFn = bool (*)(const void* ctx, const WeightRef& gate_up,
                              const WeightRef& down, const float* x,
                              int hidden, int inter, int K,
                              const int* expert_ids, const float* weights,
                              float* out);
    ExpertFn expert_fn = nullptr;
    // 可选全 GPU 路径（Metal）：成功后 ops::moe_ffn 直接返回。
    MoeFullFn full_fn = nullptr;
};
void moe_ffn(const MoeParams& p, const float* x, float* out,
             const kernels::Host& host, ThreadPool& tp);

// ---------------------------------------------------------------------------
// Qwen4 PLE 单层：n-gram 嵌入 → key/value → 逐流 signed-sqrt sigmoid 门 →
//   grouped RMSNorm → 膨胀因果卷积 + silu → 残差写回
//   res (hidden*hc,) 原地改写；emb (n_heads*head_dim,) 由模型侧查表填充
// ---------------------------------------------------------------------------
struct PleStepParams {
    int hidden = 0, hc = 0, kw = 0, dil = 0, head_dim = 0, n_heads = 0;
    float eps = 1e-5f;
    const WeightRef* key   = nullptr;
    const WeightRef* value = nullptr;
    const float* norm_key   = nullptr;
    const float* norm_query = nullptr;
    const float* norm_conv  = nullptr;
    const float* conv_w     = nullptr;
    float* conv_hist        = nullptr;
    int hist_len = 0;
};
void ple_step(const PleStepParams& p, float* res, const float* emb,
              const kernels::Host& host, ThreadPool& tp);

// ---------------------------------------------------------------------------
// Qwen4 QSA 稀疏注意力：稠密 path 与 attention_decode 同一套数学，额外
// 由 lightning indexer 选 cell（块池化 top-k + 不完整尾块全保留）。
// ---------------------------------------------------------------------------
struct QsaParams {
    int NH = 0, NK = 0, HD = 0, half = 0;
    float scale = 0.f, eps = 1e-5f;
    const float* q_norm_w = nullptr;
    const float* k_norm_w = nullptr;
    float* k_cache = nullptr;
    float* v_cache = nullptr;
    const WeightRef* index_qk_proj = nullptr;
    const float* index_q_norm = nullptr;
    const float* index_k_norm = nullptr;
    float* idx_k_cache = nullptr;
    int nih = 0, idm = 0, top_k = 0, ratio = 0;
};
void qsa_attn(const QsaParams& p, const float* qbuf, const float* kbuf,
              const float* vbuf, const float* x, float* out, int ctx_pos,
              const float* rope_cos, const float* rope_sin,
              const float* idx_rope_cos, const float* idx_rope_sin,
              const kernels::Host& host, ThreadPool& tp);

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------

// 计算位置 p 的 cos/sin 表（half 个频率，rot_dim 为旋转维度）。
// 结果写入 cos_out / sin_out（各 half 个 float）。
void rope_tables(int p, int half, int rot_dim, float rope_theta,
                 float* cos_out, float* sin_out);

// 对 x (HD,) 应用 partial RoPE（前 half*2 个维度旋转，其余不变）。
// cos/sin 各 half 个元素。
void rope_apply(float* x, int HD, int half, const float* cos,
                const float* sin);

// ---------------------------------------------------------------------------
// Attention Decode（GQA + per-head QK-norm + partial RoPE + KV cache +
// softmax + sigmoid gate）
//
// 参数与图 IR 的 AttnAttrs 对齐。
// qbuf: (NH, 2*HD) 每 head [q | gate]
// kbuf: (NK, HD)
// vbuf: (NK, HD)
// out:  (NH, HD)
// k_cache / v_cache: (max_ctx, NK*HD) 持久 KV cache
// ctx_pos: 当前 token 位置（0-based）
// ctx_rope_cos / ctx_rope_sin: (half,) 当前位置的 RoPE 表
// ---------------------------------------------------------------------------
struct AttnDecodeParams {
    int NH = 0;          // 注意力头数
    int NK = 0;          // KV 头数（GQA）
    int HD = 0;          // head dim
    int half = 0;        // RoPE 旋转维度 / 2
    float scale = 0.f;   // 1/sqrt(HD)
    float eps = 1e-5f;   // QK-norm eps
    const float* q_norm_w = nullptr;  // (HD,)
    const float* k_norm_w = nullptr;  // (HD,)
    float* k_cache = nullptr;         // (max_ctx, NK*HD)
    float* v_cache = nullptr;         // (max_ctx, NK*HD)
    // 模型族差异（默认值即 Qwen3.5/Qwen4 稠密语义）
    int   window   = 0;      // >0: 只 attend 最近 window 个位置
    float softcap  = 0.f;    // >0: s = cap*tanh(s/cap)
    bool  q_gate   = true;   // qbuf 每 head 为 [q|gate]
    bool  plain_norm = false;// Q/K norm 用 plain w（Gemma4）
    bool  v_norm   = false;  // V 过无权 RMSNorm（Gemma4）
    bool  write_kv = true;   // false: 只读共享 cache（YOCO）
    // 非空：逐元素输出门（NH*HD head-major），o *= sigmoid(gate)
    // （Muse Glimmer gated attention；nullptr = 无）
    const float* out_gate = nullptr;
};

void attention_decode(const AttnDecodeParams& p, const float* qbuf,
                      const float* kbuf, const float* vbuf, float* out,
                      int ctx_pos, const float* rope_cos,
                      const float* rope_sin, ThreadPool& tp);

// ---------------------------------------------------------------------------
// DeltaNet Step（深度可分离因果卷积 + silu → per-v-head recurrent gated
// delta rule → gated RMSNorm * silu(z)）
//
// 参数与图 IR 的 DeltaAttrs 对齐。
// qkv_in: (C,) 卷积输入（原地改写为卷积输出）
// z:      (nv*dv,)
// a:      (nv,)
// b:      (nv,)
// out:    (nv*dv,)
// ---------------------------------------------------------------------------
struct DeltaNetParams {
    int nk = 0;    // 线性注意力 k-head 数
    int nv = 0;    // 线性注意力 v-head 数
    int dk = 0;    // key dim
    int dv = 0;    // value dim
    int kw = 0;    // conv kernel size
    float eps = 1e-5f;
    const float* conv_w  = nullptr;  // (C, kw) 展平
    const float* a_log   = nullptr;  // (nv,)
    const float* dt_bias = nullptr;  // (nv,)
    const float* gnorm   = nullptr;  // (dv,)
    float* dn_state     = nullptr;   // (nv, dk, dv) 持久递推状态
    float* dn_conv_hist = nullptr;   // (kw-1, C) 卷积历史
    // a/b 可在同一槽内（Qwen4 单次投影输出 [beta|alpha]）
    int  a_off = 0, b_off = 0;
    bool z_sigmoid = false;          // z 门：false = silu，true = sigmoid
};

void deltanet_step(const DeltaNetParams& p, float* qkv_in, const float* z,
                   const float* a, const float* b, float* out,
                   ThreadPool& tp);

} // namespace ops
} // namespace lhm
