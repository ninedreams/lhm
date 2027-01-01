// L3 可插拔扩展算子：模型专属 fused 算子的参数结构、描述符与注册入口。
//
// L1 图 IR 只认识通用的 OpType::Extension 与 ExtensionOp 描述符；
// 单架构算子（Gemma4 PLE / Qwen4 超连接、MoE、PLE、QSA）的全部语义、
// 校验、执行函数与 dump 摘要都收敛在本文件及对应 .cpp 中。
// 新增模型架构时只需在此注册新的 ExtensionOp，不改 L1/L2 任何代码。
#pragma once

#include <string>

#include "graph/graph_ir.h"

namespace lhm {
namespace ext {

// ---- Gemma4 PLE 输入构造 --------------------------------------------------
struct PlePrepParams {
    int   hidden = 0, ple_dim = 0, n_layers = 0;
    int   rows = 1;            // 批量 prefill token 数（每 token 行连续）
    float eps        = 1e-5f;
    float pe_scale   = 1.f;    // sqrt(ple_dim)
    float inv_sqrt_h = 1.f;    // 1/sqrt(hidden)
    const float* norm_w     = nullptr;  // (ple_dim,)
    const WeightRef* proj   = nullptr;  // (n_layers*ple_dim, hidden)
};

// ---- Qwen4 超连接（HcMix / HcCombine）------------------------------------
struct HcParams {
    int hidden = 0, hc = 0, low_rank = 0;
    int rows = 1;              // 批量 prefill token 数（每 token 行连续）
    float eps = 1e-5f;
    const float* norm_w   = nullptr;    // (hidden*hc,)
    const WeightRef* down   = nullptr;  // (low_rank, hidden*hc)
    const WeightRef* up     = nullptr;  // (hidden*hc, low_rank)
    const WeightRef* inject = nullptr;  // (hc, hidden*hc)，可空
};

// ---- MoE：Qwen4 + Gemma4 变体 --------------------------------------------
struct MoeParams {
    int hidden = 0, inter = 0, n_experts = 0, top_k = 0;
    int rows = 1;              // 批量 prefill token 数（每 token 行连续）
    const WeightRef* router    = nullptr;  // (E, H)
    const WeightRef* gate_up   = nullptr;  // (E*2*I, H)，可空（分离时用 gate/up）
    const WeightRef* gate      = nullptr;  // (E*I, H)
    const WeightRef* up        = nullptr;  // (E*I, H)
    const WeightRef* down      = nullptr;  // (E*I, H) 行序（第 e 个专家占 [e*I,(e+1)*I)）
    const WeightRef* sh_gate_up = nullptr; // shared expert（可空）
    const WeightRef* sh_gate   = nullptr;
    const WeightRef* sh_up     = nullptr;
    const WeightRef* sh_down   = nullptr;  // (H, SH)
    const float* sh_gate_v     = nullptr;  // (H,) 共享专家 gate（标量门）
    // ---- Gemma4 MoE 变体（默认值保持 Qwen4 语义）----------------------
    const float* router_scale      = nullptr;  // (H,) router 输入缩放
    float        router_inv_sqrt   = 0.f;      // 1/sqrt(H)
    const float* pre_norm_w        = nullptr;  // (H,) 专家输入 plain norm 权重
    float        eps               = 1e-6f;
    const float* per_expert_scale  = nullptr;  // (E,) 每专家输出缩放
    bool         gelu_gate         = false;    // true: gelu_tanh 门控
};

// ---- Qwen4 PLE 膨胀卷积步 -------------------------------------------------
struct PleStepParams {
    int hidden = 0, hc = 0, kw = 0, dil = 0, head_dim = 0, n_heads = 0;
    int rows = 1;              // 批量 prefill token 数（按 token 顺序推进）
    float eps = 1e-5f;
    const WeightRef* key     = nullptr;  // (hc*H, n_heads*head_dim)
    const WeightRef* value   = nullptr;  // (H, n_heads*head_dim)
    const float* norm_key    = nullptr;  // (H*hc,)
    const float* norm_query  = nullptr;  // (H*hc,)
    const float* norm_conv   = nullptr;  // (H*hc,)
    const float* conv_w      = nullptr;  // (H*hc*kw,)
    float* conv_hist         = nullptr;  // (hist_len, H*hc)
    int hist_len = 0;
};

// ---- Qwen4 QSA 稀疏注意力 -------------------------------------------------
// indexer RoPE 表逐 token 刷新：L3 持有 RopePair 并在执行前更新，
// 不进 L2 ExecContext（后者只剩跨架构通用字段）。
struct RopePair {
    const float* cos = nullptr;
    const float* sin = nullptr;
};
struct QsaParams {
    int NH = 0, NK = 0, HD = 0, half = 0;
    int rows = 1;              // 批量 prefill token 数（按 token 顺序推进）
    // rows>1 时 rope 表为每 token 连续布局（stride 2*half：cos|sin）；
    // indexer rope 表同样按 token 连续（stride 2*(idm/2) = idm）。
    float scale = 0.f, eps = 1e-5f;
    const float* q_norm_w = nullptr;
    const float* k_norm_w = nullptr;
    float* k_cache = nullptr;
    float* v_cache = nullptr;
    const float* rope_cos = nullptr;
    const float* rope_sin = nullptr;
    const WeightRef* index_qk_proj = nullptr;  // (nih*idm + idm, hidden)
    const float* index_q_norm = nullptr;       // (idm,)
    const float* index_k_norm = nullptr;       // (idm,)
    float* idx_k_cache = nullptr;              // (max_ctx, idm)
    const float* idx_rope_cos = nullptr;
    const float* idx_rope_sin = nullptr;
    const RopePair* dynamic_idx_rope = nullptr;  // 运行期刷新的 indexer RoPE 表
    int nih = 0, idm = 0, top_k = 0, ratio = 0;
};

// ---- 层输入特征捕获（Muse Glimmer DFlash2 投机钩子）---------------------
// out = in（rows × elems 逐元素拷贝）：emit_stack 在指定目标层的入口把
// 残差流拷贝到持久槽位，供 spec::ModelHooks::last_layer_inputs 读取。
// forward/forward_all 每次调用前由模型清空累积缓冲，图执行后逐 token 追加。
struct CaptureParams {
    int    rows  = 1;    // 批量 prefill token 数
    int64_t elems = 0;   // 每行元素数（= hidden）
};

extern const ExtensionOp kExtCapture;

extern const ExtensionOp kExtPlePrepare;
extern const ExtensionOp kExtHcMix;
extern const ExtensionOp kExtHcCombine;
extern const ExtensionOp kExtMoeFfn;
extern const ExtensionOp kExtPleStep;
extern const ExtensionOp kExtQsaAttn;

} // namespace ext
} // namespace lhm
