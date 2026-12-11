// Qwen3.5 (Qwen3-Next lineage) —— 数值对齐 transformers
// modeling_qwen3_5.py 的实现。
//
// 真实权重路径（Qwen3.5-4B 已验证张量布局）：
//   full-attn 层（li % interval == interval-1，即 li=3,7,...,31）：
//     self_attn.{q_proj (nh*2*hd, H), k_proj (nk*hd, H), v_proj,
//                o_proj (H, nh*hd), q_norm (hd,), k_norm (hd,)}
//     q_proj 每 head 输出 [q | gate]，attn_out *= sigmoid(gate)。
//   linear-attn 层（Gated DeltaNet）：
//     linear_attn.{in_proj_qkv (2*nk*dk+nv*dv, H), in_proj_z (nv*dv, H),
//                  in_proj_a (nv, H), in_proj_b (nv, H),
//                  out_proj (H, nv*dv), conv1d (C,1,K), norm (dv,),
//                  A_log (nv,), dt_bias (nv,)}
//   MLP: mlp.{gate,up,down}_proj；norm：input/post_attention_layernorm。
//
// 关键数值细节（与 HF 一致）：
//   - RoPE：partial（head_dim * partial_rotary_factor = 64 维），rotate_half
//     风格，theta = rope_theta（1e7），q/k 先过 per-head RMSNorm。
//   - DeltaNet：q,k 过 ops::l2norm(eps 1e-6)，q *= 1/sqrt(dk)；
//     beta = sigmoid(in_proj_b)，g = -exp(A_log)*ops::softplus(a+dt_bias)；
//     S <- exp(g)*S; u = (v - S^T k)*beta; S += k u^T; o = S^T q；
//     输出 per-head gated RMSNorm：rmsnorm(o)*w*ops::silu(z)。
//   - 卷积：深度可分离因果卷积（无 bias）+ silu，只在 qkv 通道上。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "duma/graph.h"
#include "kernels/kernel_call.h"
#include "kernels/kernel_caps.h"
#include "models/ops/ops.h"
#include "src/models/qwen/qwen35.h"

#include "common/log.h"

namespace lhm {

Qwen35::Qwen35() = default;
Qwen35::~Qwen35() = default;   // graph_exec_ 在此可见完整类型

// ---------------------------------------------------------------------------
// kernels::Host：注册式 kernel 访问通用能力的唯一入口。
// 只做转发，不含任何 OpType / 后端判定；分派已收敛到 KernelTable。
// ---------------------------------------------------------------------------
void Qwen35::host_gemv(const WMat& w, const float* x, float* y) const {
    wgemv(w, x, y);
}
void Qwen35::host_gemv2(const WMat& w1, const WMat& w2, const float* x,
                        float* y1, float* y2) const {
    wgemv2(w1, w2, x, y1, y2);
}
void Qwen35::host_gemm(const WMat& w, const float* X, int n, float* Y) const {
    wgemm(w, X, n, Y);
}
ThreadPool& Qwen35::host_pool() const { return ModelBase::pool(); }

// ---------------------------------------------------------------------------
// config 解析（Qwen3.5 特有键；通用键见 Model::parse_config 默认实现）
// ---------------------------------------------------------------------------
ModelConfig Qwen35::parse_config(const LmfReader& lmf) const {
    ModelConfig c = Model::parse_config(lmf);   // 通用键
    int64_t     v = 0;
    double      d = 0;
    // partial RoPE：只旋转 head_dim * partial_rotary_factor 维
    //（显式 head_dim 键由基类默认解析读取）
    if (lmf.get_float("model.partial_rotary_factor", d))
        c.rot_factor = d;
    // hybrid linear-attention config (Qwen3-Next style keys)
    if (lmf.get_int("model.linear_attention_layer_interval", v))
        c.lin_attn_interval = (int)v;
    // 官方键名是 full_attention_interval（每个 interval 层一个 full-attn）
    if (lmf.get_int("model.full_attention_interval", v))
        c.lin_attn_interval = (int)v;
    if (lmf.get_int("model.linear_conv_kernel_dim", v))
        c.lin_conv_kernel = (int)v;
    if (lmf.get_int("model.linear_num_value_heads", v))
        c.lin_num_v_heads = (int)v;
    if (lmf.get_int("model.linear_num_key_heads", v))
        c.lin_num_k_heads = (int)v;
    if (lmf.get_int("model.linear_key_head_dim", v))
        c.lin_key_dim = (int)v;
    if (lmf.get_int("model.linear_value_head_dim", v))
        c.lin_value_dim = (int)v;
    // linear-attention 键缺失时的推导：不再静默（推导错了会以"权重尺寸
    // 不符"的形式在加载期失败，但要让用户看到根因是配置缺键）。
    if (c.lin_num_v_heads <= 0) {
        LHM_WARN("qwen35: 缺少 model.linear_num_value_heads，按 n_heads={} 推导",
                 c.n_heads);
        c.lin_num_v_heads = c.n_heads;
    }
    if (c.lin_num_k_heads <= 0) {
        LHM_WARN("qwen35: 缺少 model.linear_num_key_heads，按 "
                 "linear_num_value_heads={} 推导",
                 c.lin_num_v_heads);
        c.lin_num_k_heads = c.lin_num_v_heads;
    }
    if (c.lin_key_dim <= 0) {
        LHM_WARN("qwen35: 缺少 model.linear_key_head_dim，按 head_dim={} 推导",
                 c.head_dim);
        c.lin_key_dim = c.head_dim;
    }
    if (c.lin_value_dim <= 0) {
        LHM_WARN("qwen35: 缺少 model.linear_value_head_dim，按 head_dim={} 推导",
                 c.head_dim);
        c.lin_value_dim = c.head_dim;
    }
    if (c.lin_attn_interval <= 0) {
        LHM_WARN("qwen35: 缺少 full_attention_interval，按 4 推导");
        c.lin_attn_interval = 4;
    }
    return c;
}

// ---------------------------------------------------------------------------
// helpers（dtype 映射 / wgemv / CPU 预算等通用部分见 ModelBase）
// ---------------------------------------------------------------------------
// 通用算子（silu / softplus / rmsnorm / l2norm / attention / deltanet /
// swiglu / rope）已抽象到 lhm::ops（src/models/ops/ops.{h,cpp}）。
// 本文件通过 ops:: 前缀调用，避免与 CUDA 设备端同名函数冲突。
// ---------------------------------------------------------------------------

// weight helpers / wgemv / CPU 预算：见 ModelBase（model_base.{h,cpp}）

// ---------------------------------------------------------------------------
// init / load
// ---------------------------------------------------------------------------

// 运行时额外内存统计（字节）：weights mmap 之外的 f32 缓冲
int64_t Qwen35::runtime_memory() const {
    const auto f32bytes = [](const auto& v) -> int64_t {
        return (int64_t)v.size() * (int64_t)sizeof(float);
    };
    int64_t bytes = 0;
    for (const auto& L : layers_) {
        // mlp 权重零拷贝不计；只有 f32 向量计入
        bytes += f32bytes(L.input_ln) + f32bytes(L.post_ln);
        if (L.full_attn) {
            bytes += f32bytes(L.fa.q_norm) + f32bytes(L.fa.k_norm);
            bytes += f32bytes(L.fa.k_cache) + f32bytes(L.fa.v_cache);
        } else {
            bytes += f32bytes(L.dn.conv_w) + f32bytes(L.dn.gnorm);
            bytes += f32bytes(L.dn.a_log) + f32bytes(L.dn.dt_bias);
            bytes += f32bytes(L.dn.state) + f32bytes(L.dn.conv_hist);
        }
    }
    bytes += f32bytes(final_norm_);
    // RoPE cos/sin 缓存（按位置复用）
    bytes += f32bytes(rope_cos_) + f32bytes(rope_sin_);
    // 计算图激活槽位（页对齐堆缓冲）：decode 单 token 图 + prefill/
    // verify 批量图 + Gemm 批量尾图（懒构建，未建时为 0）
    bytes += (int64_t)decode_graph_.pool().total_elems() *
             (int64_t)sizeof(float);
    bytes += (int64_t)verify_graph_.pool().total_elems() *
             (int64_t)sizeof(float);
    bytes += (int64_t)gemm_graph_.pool().total_elems() *
             (int64_t)sizeof(float);
    return bytes;
}

bool Qwen35::init(const ModelConfig& cfg, duma::Context& ctx) {
    cfg_ = cfg;
    // 后端能力探测收敛到 KernelTable：init 期按后端名 probe 一次，
    // 之后模型/执行器只查 BackendCapability，不持有布尔开关。
    //   metal：权重投影走 Apple GPU（统一内存零拷贝，load 期注册 mmap）；
    //   cuda ：权重整体上传显存（x/y 每次经 PCIe 往返，同步语义）。
    const duma::BackendKind kind = kernels::probe(ctx.backend_name().c_str());
    const auto& cap = kernels::cap(kind);
    LHM_INFO("qwen35::init: backend={} kind={} available={} dtypes={:#x}",
             ctx.backend_name(), (int)kind, cap.available ? "true" : "false",
             cap.gemv_dtypes);
    if (cfg_.lin_num_k_heads <= 0) cfg_.lin_num_k_heads = cfg_.lin_num_v_heads;
    if (cfg_.lin_conv_kernel <= 0) cfg_.lin_conv_kernel = 4;

    // ---- 配置硬校验 ------------------------------------------------------
    // 这些约束来自 kernel 的定长暂存（ops.cpp 的 float[kMaxHeadDim] /
    // CUDA kernel 的 __shared__ 数组与 256 threads/block）与 GQA 头映射
    // （head/grp）。不校验的后果不是"报错"而是"越界写栈 + 算出垃圾"，
    // 因此必须在加载期失败。
    {
        const auto bad = [&](const std::string& why) {
            LHM_ERROR("qwen35::init: 配置非法 -> {} "
                      "(hidden={} layers={} heads={} kv_heads={} head_dim={} "
                      "inter={} vocab={} lin v={} k={} dk={} dv={} kw={})",
                      why, cfg_.hidden_size, cfg_.n_layers, cfg_.n_heads,
                      cfg_.n_kv_heads, cfg_.head_dim, cfg_.intermediate_size,
                      cfg_.vocab_size, cfg_.lin_num_v_heads,
                      cfg_.lin_num_k_heads, cfg_.lin_key_dim,
                      cfg_.lin_value_dim, cfg_.lin_conv_kernel);
            return false;
        };
        if (cfg_.hidden_size <= 0 || cfg_.n_layers <= 0 || cfg_.n_heads <= 0 ||
            cfg_.n_kv_heads <= 0 || cfg_.head_dim <= 0 ||
            cfg_.intermediate_size <= 0 || cfg_.vocab_size <= 0 ||
            cfg_.lin_attn_interval <= 0)
            return bad("hidden/layers/heads/kv_heads/head_dim/inter/vocab "
                       "必须为正");
        if (cfg_.n_heads % cfg_.n_kv_heads != 0)
            return bad("n_heads 必须是 n_kv_heads 的整数倍（GQA 分组）");
        if (cfg_.head_dim > ops::kMaxHeadDim)
            return bad("head_dim 超过 kernel 上限 " +
                       std::to_string(ops::kMaxHeadDim));
        if (cfg_.lin_num_v_heads <= 0 || cfg_.lin_num_k_heads <= 0 ||
            cfg_.lin_key_dim <= 0 || cfg_.lin_value_dim <= 0)
            return bad("linear-attention 头数/维度必须为正");
        if (cfg_.lin_num_v_heads % cfg_.lin_num_k_heads != 0)
            return bad("linear_num_value_heads 必须是 linear_num_key_heads "
                       "的整数倍");
        if (cfg_.lin_key_dim > ops::kMaxLinHeadDim ||
            cfg_.lin_value_dim > ops::kMaxLinHeadDim)
            return bad("linear key/value head_dim 超过 kernel 上限 " +
                       std::to_string(ops::kMaxLinHeadDim));
        if (cfg_.max_ctx <= 0)
            return bad("max_ctx 必须为正");
    }

    layers_.assign((size_t)cfg.n_layers, Layer{});
    const int64_t ctx_len  = cfg.max_ctx;
    const int64_t kv_dim   = (int64_t)cfg.n_kv_heads * cfg.head_dim;
    const int     nv       = cfg.lin_num_v_heads;
    const int     dk       = cfg.lin_key_dim;
    const int     dv       = cfg.lin_value_dim;
    const int     conv_dim = 2 * cfg.lin_num_k_heads * dk + nv * dv;

    for (int li = 0; li < cfg.n_layers; ++li) {
        Layer& L = layers_[(size_t)li];
        L.full_attn = ((li + 1) % cfg.lin_attn_interval) == 0;
        if (L.full_attn) {
            L.fa.k_cache.assign((size_t)(ctx_len * kv_dim), 0.f);
            L.fa.v_cache.assign((size_t)(ctx_len * kv_dim), 0.f);
        } else {
            L.dn.state.assign((size_t)nv * dk * dv, 0.f);
            L.dn.conv_hist.assign(
                (size_t)(cfg.lin_conv_kernel - 1) * conv_dim, 0.f);
        }
    }
    // 计算图在 load_weights 结束时构建（此时权重指针与持久状态才有效）
    return true;
}

// 构建 decode 计算图（L3 只 emit 层布局 IR；校验/拓扑/liveness 在 L1）
//
// 节点参数使用 per-op 类型化 attrs，图外持久状态用 StateRef 声明，
// 设备指针改为 L0 kernels::DeviceView（随执行计划在 load 期冻结）。
// 槽位布局与 golden 完全一致：finalize 不开 liveness 复用，
// 这样 CUDA Graph 录制所需的设备指针在重构前后逐位相同。
// 构建 decode 单 token 计算图 + prefill/verify 批量图（L3 只 emit 层
// 布局 IR；校验/拓扑/liveness 在 L1）。
//
// 节点参数使用 per-op 类型化 attrs，图外持久状态用 StateRef 声明，
// 设备指针改为 L0 kernels::DeviceView（随执行计划在 load 期冻结）。
// 槽位布局与 golden 完全一致：finalize 不开 liveness 复用，
// 这样 CUDA Graph 录制所需的设备指针在重构前后逐位相同。
void Qwen35::build_compute_graph() {
    const bool dev = state_.ready();

    ComputeGraph& g = decode_graph_;
    g.clear();
    dev_views_.clear();
    if (dev) g.pool().set_device_mirror(true);
    GraphBuilder b(g);
    int x = -1, fnorm = -1, logits = -1;
    emit_stack(b, /*with_lmhead=*/true, /*record_dev=*/true,
               x, fnorm, logits);

    // load 期一次性校验 + 拓扑；布局保持稳定（不开 liveness 复用），
    // 保证图 dump golden 与 CUDA 设备指针逐位不变。
    if (!b.finalize(false)) {
        LHM_ERROR("compute_graph: finalize 失败: {}", b.error());
        graph_ready_ = false;
        graph_cuda_ready_ = false;
        return;
    }
    LHM_INFO("compute_graph: finalize ok ({} 节点 / {} 槽 / 拓扑 {} / "
             "liveness 规划 {} 槽)", g.num_nodes(), g.pool().num_slots(),
             b.topo().size(), b.planned_slots());

    graph_x_slot_      = x;
    graph_logits_slot_ = logits;
    graph_ready_       = g.num_nodes() > 0;
    // 设备镜像可用 → CUDA 图执行（否则 host 执行器）
    graph_cuda_ready_ = dev && g.pool().device_mirror();
    if (dev && !graph_cuda_ready_)
        LHM_WARN("compute_graph: 设备镜像分配失败，CUDA 图执行不可用");
    LHM_INFO("compute_graph: {} nodes, {} tensor slots ({}KB), 执行后端={}",
             g.num_nodes(), g.pool().num_slots(),
             (long long)(g.pool().total_elems() * sizeof(float) / 1024),
             graph_cuda_ready_ ? "cuda"
                               : (kernels::gemv_active(duma::BackendKind::Metal)
                                      ? "metal" : "cpu"));

    // prefill/verify 批量图（层堆栈，无逐 token LMHead）：prefill 前缀
    // 递推与投机 verify 共用；随后由 Gemm 批量尾图一次算多列 logits。
    build_verify_graph();
}

// ---------------------------------------------------------------------------
// 层堆栈 emit：decode 图（with_lmhead=true，含 final RMSNorm + LMHead）
// 与 prefill/verify 图（with_lmhead=false，止于 final RMSNorm）共用同一
// 份层布局 IR；两种图只差尾部是否 emit LMHead。record_dev 时按节点下标
// 冻结 L0 设备指针视图（decode 图专用；prefill/verify 图 host 执行，
// 不绑设备视图）。
// ---------------------------------------------------------------------------
void Qwen35::emit_stack(GraphBuilder& b, bool with_lmhead, bool record_dev,
                        int& x_slot, int& fnorm_slot, int& logits_slot) {
    const ModelConfig& c = cfg_;
    const int H  = c.hidden_size;
    const int I  = c.intermediate_size;
    const int NH = c.n_heads;
    const int NK = c.n_kv_heads;
    const int HD = c.head_dim;
    const int nv = c.lin_num_v_heads;
    const int dk = c.lin_key_dim;
    const int dv = c.lin_value_dim;
    const int dv_dim = dv;  // 避免与局部 DeviceView dv 同名
    const int KW = c.lin_conv_kernel;
    const int C  = 2 * c.lin_num_k_heads * dk + nv * dv;
    const int rot_dim = std::max(8, (int)(HD * c.rot_factor)) & ~7;
    const int half    = std::min(rot_dim / 2, HD / 2);

    // 设备侧镜像（L0 状态管理器就绪时）：槽位分配设备副本，节点参数绑定
    // 设备小张量 / 持久状态指针。布局由 duma::StateManager 的命名视图给出，
    // 这里只按层索引取指针，不做任何设备内存操作。
    const bool dev = state_.ready();

    // emit：追加一个 IR 节点；record_dev 时按节点下标冻结它的 L0 设备
    // 指针视图。视图不在图 IR 里（只有诊断用 devmask），capture 内无需
    // 重绑。
    auto emit = [&](OpType op, std::vector<int> in, std::vector<int> out,
                    Attrs a, StateRef st = {},
                    kernels::DeviceView view = {}) {
        const size_t idx = b.add_node(op, std::move(in), std::move(out),
                                      std::move(a), st);
        if (record_dev) {
            if (dev_views_.size() < idx + 1) dev_views_.resize(idx + 1);
            dev_views_[idx] = view;
        }
        b.set_dev_mask(idx, kernels::dev_mask(view));
    };
    auto mat = [](const WeightRef& w, const WeightRef* w2 = nullptr) {
        return MatAttrs{&w, w2, (uint32_t)w.rows, (uint32_t)w.cols, 0};
    };

    // 输入：embedding 输出 (H,)，是图的外部输入槽。
    int x = b.alloc(H);
    b.mark_external_input(x);
    x_slot = x;

    int fa_idx = 0, dn_idx = 0;
    for (size_t li = 0; li < layers_.size(); ++li) {
        auto& L = layers_[li];

        // ---- Attention / DeltaNet ----
        int norm = b.alloc(H);
        {
            kernels::DeviceView v;
            if (dev) v.norm_w = state_.weight_input_ln((int)li);
            emit(OpType::RMSNorm, {x}, {norm},
                 NormAttrs{H, (float)c.rms_eps, L.input_ln.data()}, {}, v);
        }

        int out;
        if (L.full_attn) {
            auto& A = L.fa;
            int q = b.alloc(NH * 2 * HD);
            int k = b.alloc(NK * HD);
            int v = b.alloc(NK * HD);
            int attn_o = b.alloc(NH * HD);
            out = b.alloc(H);

            emit(OpType::Gemv, {norm}, {q}, mat(A.q_proj));
            emit(OpType::Gemv, {norm}, {k}, mat(A.k_proj));
            emit(OpType::Gemv, {norm}, {v}, mat(A.v_proj));
            {
                AttnAttrs ap;
                ap.NH = NH; ap.NK = NK; ap.HD = HD; ap.half = half;
                ap.scale = 1.f / std::sqrt((float)HD);
                ap.eps   = (float)c.rms_eps;
                ap.q_norm_w = A.q_norm.data();
                ap.k_norm_w = A.k_norm.data();
                ap.fa_layer_idx = fa_idx;
                // 持久 KV cache（跨 token 生命周期，由层持有）
                ap.k_cache = A.k_cache.data();
                ap.v_cache = A.v_cache.data();
                kernels::DeviceView dv;
                if (dev) {
                    dv.q_norm_w = state_.q_norm(fa_idx);
                    dv.k_norm_w = state_.k_norm(fa_idx);
                    dv.k_cache  = state_.k_cache(fa_idx);
                    dv.v_cache  = state_.v_cache(fa_idx);
                }
                emit(OpType::AttentionDecode, {q, k, v}, {attn_o}, ap,
                     StateRef{(uint32_t)fa_idx, StateKind::KVCache,
                              (int64_t)c.max_ctx * NK * HD}, dv);
            }
            emit(OpType::Gemv, {attn_o}, {out}, mat(A.o_proj));
            ++fa_idx;
        } else {
            auto& D = L.dn;
            int qkv = b.alloc(C);
            int z   = b.alloc(nv * dv);
            int a   = b.alloc(nv);
            int bb  = b.alloc(nv);
            int dn_out = b.alloc(nv * dv);
            out = b.alloc(H);

            emit(OpType::Gemv, {norm}, {qkv}, mat(D.in_qkv));
            emit(OpType::Gemv, {norm}, {z}, mat(D.in_z));
            emit(OpType::Gemv, {norm}, {a}, mat(D.in_a));
            emit(OpType::Gemv, {norm}, {bb}, mat(D.in_b));
            {
                DeltaAttrs dp;
                dp.nk = c.lin_num_k_heads; dp.nv = nv; dp.dk = dk;
                dp.dv = dv; dp.kw = KW;
                dp.eps = (float)c.rms_eps;
                dp.conv_w = D.conv_w.data();
                dp.a_log  = D.a_log.data();
                dp.dt_bias = D.dt_bias.data();
                dp.gnorm  = D.gnorm.data();
                dp.dn_layer_idx = dn_idx;
                // 持久递推状态（跨 token 生命周期，由层持有）
                dp.dn_state     = D.state.data();
                dp.dn_conv_hist = D.conv_hist.data();
                kernels::DeviceView dv;
                if (dev) {
                    dv.conv_w   = state_.weight_conv(dn_idx);
                    dv.a_log    = state_.weight_a_log(dn_idx);
                    dv.dt_bias  = state_.weight_dt_bias(dn_idx);
                    dv.gnorm    = state_.weight_gnorm(dn_idx);
                    dv.dn_state = state_.dn_state(dn_idx);
                    dv.dn_conv_hist = state_.dn_conv_hist(dn_idx);
                }
                emit(OpType::DeltaNetStep, {qkv, z, a, bb}, {dn_out}, dp,
                     StateRef{(uint32_t)dn_idx, StateKind::DeltaState,
                              (int64_t)nv * dk * dv_dim}, dv);
            }
            emit(OpType::Gemv, {dn_out}, {out}, mat(D.out_proj));
            ++dn_idx;
        }

        // residual
        emit(OpType::ResidualAdd, {x, out}, {x}, ElemAttrs{H});

        // ---- SwiGLU MLP ----
        int norm2 = b.alloc(H);
        int gu    = b.alloc(2 * I);
        int out2  = b.alloc(H);

        {
            kernels::DeviceView v;
            if (dev) v.norm_w = state_.weight_post_ln((int)li);
            emit(OpType::RMSNorm, {x}, {norm2},
                 NormAttrs{H, (float)c.rms_eps, L.post_ln.data()}, {}, v);
        }
        emit(OpType::Gemv2, {norm2}, {gu}, mat(L.gate_proj, &L.up_proj));
        emit(OpType::SwiGLU, {gu}, {gu}, ElemAttrs{I});
        emit(OpType::Gemv, {gu}, {out2}, mat(L.down_proj));
        emit(OpType::ResidualAdd, {x, out2}, {x}, ElemAttrs{H});
    }


    // final norm（+ decode 图的 lm_head）
    int fnorm = b.alloc(H);
    {
        kernels::DeviceView v;
        if (dev) v.norm_w = state_.weight_final_norm();
        emit(OpType::RMSNorm, {x}, {fnorm},
             NormAttrs{H, (float)c.rms_eps, final_norm_.data()}, {}, v);
    }
    if (with_lmhead) {
        const int logits = b.alloc(c.vocab_size);
        emit(OpType::LMHead, {fnorm}, {logits}, mat(lm_head_));
        logits_slot = logits;
    } else {
        logits_slot = -1;
    }
    fnorm_slot = fnorm;
}

// prefill / verify 批量图（层堆栈，无 LMHead）：与 decode 图共用
// emit_stack，止于 final RMSNorm。prefill 的前缀 token 与投机 verify
// 的每个 token 走它递推 KV cache / deltanet 状态；verify 尾部的
// (n_last, hidden) fnorm 行攒成批后由 Gemm 批量尾图（gemm_tail）一次
// 投影成 (n_last, vocab) logits。host 执行（CUDA 持久状态驻显存时
// verify_ready_ 保持 false，投机走 decode 图逐 token 路径）。
void Qwen35::build_verify_graph() {
    ComputeGraph& g = verify_graph_;
    g.clear();
    GraphBuilder b(g);
    int x = -1, fnorm = -1, logits = -1;
    emit_stack(b, /*with_lmhead=*/false, /*record_dev=*/false,
               x, fnorm, logits);
    if (!b.finalize(false)) {
        LHM_ERROR("verify_graph: finalize 失败: {}", b.error());
        verify_ready_ = false;
        return;
    }
    verify_x_slot_     = x;
    verify_fnorm_slot_ = fnorm;
    verify_ready_      = g.num_nodes() > 0;
    LHM_INFO("verify_graph: finalize ok ({} 节点 / {} 槽，prefill/verify "
             "无逐 token LMHead，尾部 logits 走 Gemm 批量尾图)",
             g.num_nodes(), g.pool().num_slots());
}

// L0 设备持久状态初始化：模型层只把逐层 host 源数据填成
// duma::StateSpec，分配/上传/清零/布局换算全部由 duma::StateManager 完成。
// 失败即整体回退 host 执行器，绝不留下「部分状态在设备」的残局。
bool Qwen35::init_device_state() {
    const ModelConfig& c = cfg_;
    const int rot_dim = std::max(8, (int)(c.head_dim * c.rot_factor)) & ~7;
    const int half = std::min(rot_dim / 2, c.head_dim / 2);

    std::vector<duma::LayerStateSource> src((size_t)c.n_layers);
    for (int li = 0; li < c.n_layers; ++li) {
        const Layer& L = layers_[(size_t)li];
        auto& o = src[(size_t)li];
        o.full_attn = L.full_attn;
        o.input_ln  = L.input_ln.data();
        o.post_ln   = L.post_ln.data();
        if (L.full_attn) {
            o.q_norm = L.fa.q_norm.data();
            o.k_norm = L.fa.k_norm.data();
        } else {
            o.conv_w   = L.dn.conv_w.data();
            o.a_log    = L.dn.a_log.data();
            o.dt_bias  = L.dn.dt_bias.data();
            o.gnorm    = L.dn.gnorm.data();
        }
    }
    duma::StateSpec spec;
    spec.n_layers   = c.n_layers;
    spec.hidden     = c.hidden_size;
    spec.n_kv_heads = c.n_kv_heads;
    spec.head_dim   = c.head_dim;
    spec.rot_half   = half;
    spec.max_ctx    = c.max_ctx;
    spec.nk = c.lin_num_k_heads;
    spec.nv = c.lin_num_v_heads;
    spec.dk = c.lin_key_dim;
    spec.dv = c.lin_value_dim;
    spec.kw = c.lin_conv_kernel;
    spec.final_norm = final_norm_.data();
    spec.layers     = src.data();

    const bool ok = state_.init(spec);
    LHM_INFO("state_manager: ready={} bytes={}MB err={}",
             ok ? "yes" : "no", (long long)(state_.bytes() >> 20),
             ok ? "-" : state_.error());
    if (ok) {
        // host 侧 rope 表按位置复用；设备副本由管理器每 token 上传。
        rope_cos_.assign((size_t)half, 0.f);
        rope_sin_.assign((size_t)half, 0.f);
    }
    return ok;
}

bool Qwen35::load_weights(const LmfReader& lmf) {
    const ModelConfig& c = cfg_;
    const int H = c.hidden_size;

    // 权重 mmap 注册/上传统一交给 KernelTable（按 probe 选中的后端）：
    // Metal 注册为 GPU 可访问共享内存（零拷贝）；CUDA 整体上传显存。
    // 失败时对应 BackendCapability 被关闭，后续 kernel 显式落回 CPU。
    LHM_DEBUG("qwen35: register weights {} MB", lmf.mmap_size() >> 20);
    if (kernels::selected() != duma::BackendKind::Cpu)
        kernels::register_weights(lmf.mmap_base(), lmf.mmap_size());

    embed_ = find_wmat(lmf, "model.embed_tokens.weight");
    if (embed_.rows == 0) return false;
    if (embed_.rows < c.vocab_size) return false;
    embed_.rows = c.vocab_size;

    lm_head_ = find_wmat(lmf, "lm_head.weight");
    if (lm_head_.rows == 0) {
        if (!c.tie_embeddings) return false;
        lm_head_ = embed_;  // tied
    }
    if (lm_head_.rows < c.vocab_size) return false;
    lm_head_.rows = c.vocab_size;

    if (!load_f32vec(lmf, "model.norm.weight", final_norm_)) return false;
    if ((int)final_norm_.size() != H) return false;

    const int hd     = c.head_dim;
    const int nk     = c.n_kv_heads;
    const int nklin  = c.lin_num_k_heads;
    const int nv     = c.lin_num_v_heads;
    const int dk     = c.lin_key_dim;
    const int dv     = c.lin_value_dim;
    const int conv_c = 2 * nklin * dk + nv * dv;

    for (int li = 0; li < c.n_layers; ++li) {
        Layer& L = layers_[(size_t)li];
        const std::string p = "model.layers." + std::to_string(li) + ".";

        if (!load_f32vec(lmf, p + "input_layernorm.weight", L.input_ln) ||
            !load_f32vec(lmf, p + "post_attention_layernorm.weight",
                         L.post_ln))
            return false;
        L.gate_proj = find_wmat(lmf, p + "mlp.gate_proj.weight");
        L.up_proj   = find_wmat(lmf, p + "mlp.up_proj.weight");
        L.down_proj = find_wmat(lmf, p + "mlp.down_proj.weight");
        if (L.gate_proj.rows == 0 || L.up_proj.rows == 0 ||
            L.down_proj.rows == 0)
            return false;
        if ((int)L.input_ln.size() != H || (int)L.post_ln.size() != H)
            return false;

        if (L.full_attn) {
            auto& A = L.fa;
            const std::string q = p + "self_attn.";
            A.q_proj = find_wmat(lmf, q + "q_proj.weight");
            A.k_proj = find_wmat(lmf, q + "k_proj.weight");
            A.v_proj = find_wmat(lmf, q + "v_proj.weight");
            A.o_proj = find_wmat(lmf, q + "o_proj.weight");
            if (A.q_proj.rows != (int64_t)c.n_heads * 2 * hd ||
                A.k_proj.rows != (int64_t)nk * hd ||
                A.v_proj.rows != (int64_t)nk * hd ||
                A.o_proj.rows != H)
                return false;
            if (!load_f32vec(lmf, q + "q_norm.weight", A.q_norm) ||
                !load_f32vec(lmf, q + "k_norm.weight", A.k_norm))
                return false;
            if ((int)A.q_norm.size() != hd || (int)A.k_norm.size() != hd)
                return false;
        } else {
            auto& D = L.dn;
            const std::string q = p + "linear_attn.";
            D.in_qkv = find_wmat(lmf, q + "in_proj_qkv.weight");
            D.in_z   = find_wmat(lmf, q + "in_proj_z.weight");
            D.in_a   = find_wmat(lmf, q + "in_proj_a.weight");
            D.in_b   = find_wmat(lmf, q + "in_proj_b.weight");
            D.out_proj = find_wmat(lmf, q + "out_proj.weight");
            if (D.in_qkv.rows != conv_c || D.in_z.rows != nv * dv ||
                D.in_a.rows != nv || D.in_b.rows != nv ||
                D.out_proj.rows != H)
                return false;
            if (!load_f32vec(lmf, q + "conv1d.weight", D.conv_w) ||
                !load_f32vec(lmf, q + "norm.weight", D.gnorm) ||
                !load_f32vec(lmf, q + "A_log", D.a_log) ||
                !load_f32vec(lmf, q + "dt_bias", D.dt_bias))
                return false;
            if ((int)D.conv_w.size() != conv_c * c.lin_conv_kernel ||
                (int)D.gnorm.size() != dv || (int)D.a_log.size() != nv ||
                (int)D.dt_bias.size() != nv)
                return false;
        }
    }
    int n_fa = 0, n_dn = 0;
    for (const auto& L : layers_) (L.full_attn ? ++n_fa : ++n_dn);
    LHM_DEBUG("qwen35::load_weights: {} layers loaded ({} full-attn, {} deltanet)",
              layers_.size(), n_fa, n_dn);

    // CUDA 图执行持久状态（KV cache / deltanet state / 设备端权重）。
    // 全部失败则整体回退 host 执行器（gemv 仍走 GPU），绝不出现
    // "模型在 GPU、部分状态在 CPU" 的分裂。
    if (kernels::gemv_active(duma::BackendKind::Cuda)) {
        if (!init_device_state())
            LHM_WARN("cuda: L0 状态管理器初始化失败，decode 图走 host 执行器");
    }
    // 计算图构建（权重与持久状态就绪后）：单 token decode 的执行模板
    build_compute_graph();
    if (graph_ready_) {
        // 按后端选择执行器：CUDA 设备镜像可用 → 设备执行器；否则
        // host 执行器（Metal 统一内存下 gemv 仍由 ModelBase 路由 GPU）
        if (graph_cuda_ready_) {
            cuda_exec_ = std::make_unique<CudaGraphExecutor>(
                *this, graph_x_slot_, graph_logits_slot_);
        }
        host_kind_   = kernels::gemv_active(duma::BackendKind::Metal)
                           ? duma::BackendKind::Metal
                           : duma::BackendKind::Cpu;
        graph_exec_ = std::make_unique<GraphExecutor>(*this, host_kind_);
        // prefill/verify 图与 Gemm 批量尾图共用 host 执行器（CUDA 持久
        // 状态驻显存时 verify_ready_ 为 false，投机走 decode 图逐 token）
        verify_exec_ = std::make_unique<GraphExecutor>(*this, host_kind_);
        gemm_exec_   = std::make_unique<GraphExecutor>(*this, host_kind_);
        // load 期冻结两套 kernel 计划并按需录制整图（执行器类在下方定义，
        // 故经这个后置函数统一调用）；缺 kernel 直接加载失败，不静默兜底。
        if (!freeze_executor_plans()) return false;
    }
    return true;
}




// RoPE cos/sin 按位置缓存：同一位置的多个
// full-attn 层只算一次 pow/cos/sin）。
void Qwen35::ensure_rope(int p, int half, int rot_dim) {
    if (rope_p_ == p && (int)rope_cos_.size() == half) return;
    rope_p_ = p;
    rope_cos_.assign((size_t)half, 0.f);
    rope_sin_.assign((size_t)half, 0.f);
    const float inv_theta_base = (float)cfg_.rope_theta;
    for (int j = 0; j < half; ++j) {
        const float inv_freq =
            std::pow(inv_theta_base, (float)-2.0 * j / (float)rot_dim);
        rope_cos_[(size_t)j] = std::cos((float)p * inv_freq);
        rope_sin_[(size_t)j] = std::sin((float)p * inv_freq);
    }
}

// ---------------------------------------------------------------------------
// 计算图执行（Executor 的 Qwen35 实现）
//
// graph/graph_ir.h 定义与后端无关的图；执行层只做三件事：
//   - load 期把整张图的节点一次性解析成 KernelTable 的函数指针数组并冻结；
//   - 运行期按下标取 plan，组装 kernels::Call 后调用（无 switch、无后端名）；
//   - kernel 返回 false 时置显式失败标记，绝不静默回退。
// ---------------------------------------------------------------------------

class Qwen35::GraphExecutor final : public Executor
{
public:
    // 后端以 Capability 的 BackendKind 传入，执行器接口不再含后端名字符串。
    GraphExecutor(Qwen35& model, duma::BackendKind kind)
        : model_(model), kind_(kind) {}

    // load 期冻结：缺 kernel 直接失败，不在 decode 时才报。
    bool plan_ready() const { return plan_.ready(); }
    bool freeze_plan(ComputeGraph& graph,
                     const std::vector<kernels::DeviceView>* views) {
        if (!plan_.build(graph, kind_, views)) {
            LHM_ERROR("compute_graph(host): kernel 计划生成失败 backend={}",
                      (int)kind_);
            return false;
        }
        return true;
    }

    void execute_node(ComputeGraph& graph, const GraphNode& node,
                      ExecContext& ctx) override
    {
        if (!plan_.ready()) return;
        const size_t idx = (size_t)(&node - graph.nodes().data());
        if (idx < plan_.size()) dispatch(graph, node, ctx, idx);
    }

    void execute_all(ComputeGraph& graph, ExecContext& ctx) override
    {
        if (!plan_.ready()) return;
        const auto& nodes = graph.nodes();
        for (size_t i = 0; i < nodes.size(); ++i)
            dispatch(graph, nodes[i], ctx, i);
    }

private:
    void dispatch(ComputeGraph& graph, const GraphNode& node,
                  ExecContext& ctx, size_t idx)
    {
        // DEBUG: 逐节点对比（仅 pos<2 时启用；pos<0 表示 capture 试运行）
        static int dbg_node_idx_cpu = 0;
        const bool dbg = (ctx.pos >= 0 && ctx.pos < 2);
        if (dbg)
            LHM_DEBUG("DBG cpu node[{:3d}] {} pos={}",
                      dbg_node_idx_cpu, op_name(node.op), ctx.pos);
        kernels::Call call;
        call.graph      = &graph;
        call.node       = &node;
        call.ctx        = &ctx;
        call.host       = &model_;
        call.dev_failed = &model_.graph_dev_failed_;
        call.max_ctx    = model_.cfg_.max_ctx;
        call.backend    = kind_;
        call.dev        = plan_.view(idx);
        if (!plan_.at(idx).fn(&call)) model_.graph_dev_failed_ = true;
        if (dbg) ++dbg_node_idx_cpu;
    }

    Qwen35&          model_;
    duma::BackendKind kind_;
    kernels::Plan    plan_;
};

// ---------------------------------------------------------------------------
// CUDA 设备执行器：读写 MemoryPlane 的设备镜像槽位
//
// prepare/finish 承担每 token 的 embedding H2D 与 logits D2H；图内 kernel
// 全部使用设备指针、位置经 pos_dev 传入，因此整张图可录制为 CUDA Graph，
// 运行时一次 launch 完成全部层（替代逐 kernel launch）。
// ---------------------------------------------------------------------------
class Qwen35::CudaGraphExecutor final : public Executor
{
public:
    CudaGraphExecutor(Qwen35& model, int x_slot, int logits_slot)
        : model_(model), x_slot_(x_slot), logits_slot_(logits_slot) {}

    ~CudaGraphExecutor() override = default;

    bool device_backed() const override { return true; }
    bool supports_graph() const override { return true; }
    // 录制句柄由 L0 状态管理器持有，执行器只按图节点冻结 kernel 计划。
    bool graph_recorded() const { return model_.state_.recorded(); }

    // load 期冻结 kernel 计划：capture 内不允许出现任何表查询。
    bool freeze_plan(ComputeGraph& graph,
                     const std::vector<kernels::DeviceView>* views) {
        const bool fresh = !plan_.ready();
        if (!plan_.build(graph, duma::BackendKind::Cuda, views)) {
            LHM_ERROR("compute_graph(cuda): kernel 计划生成失败");
            return false;
        }
        if (fresh)
            LHM_INFO("compute_graph(cuda): kernel plan frozen ({} nodes)",
                     plan_.size());
        return true;
    }

    void execute_node(ComputeGraph& graph, const GraphNode& node,
                      ExecContext& ctx) override
    {
        if (!plan_.ready()) return;
        const size_t idx = (size_t)(&node - graph.nodes().data());
        if (idx < plan_.size()) dispatch(graph, node, ctx, idx);
    }

    void execute_all(ComputeGraph& graph, ExecContext& ctx) override
    {
        if (!plan_.ready()) return;
        const auto& nodes = graph.nodes();
        for (size_t i = 0; i < nodes.size(); ++i)
            dispatch(graph, nodes[i], ctx, i);
    }

    // 输入准备：embedding（host 槽位已由 dequant_row 填好）→ 设备槽位。
    // rope/pos 的 H2D 在 graph_forward_cuda 中每 token 更新（不在图内，
    // 也不参与录制——kernel 只持有固定设备指针）。
    bool prepare(ComputeGraph& graph, ExecContext& ctx) override
    {
        duma::MemoryPlane& pool = graph.pool();
        const size_t bytes = pool.size(x_slot_) * sizeof(float);
        if (!model_.state_.upload(pool.ptr_dev(x_slot_), pool.ptr(x_slot_),
                                  bytes))
            return false;
        ctx.logits_dev = pool.ptr_dev(logits_slot_);
        return true;
    }

    // 输出回拷：设备 logits → 调用方缓冲
    bool finish(ExecContext& ctx) override
    {
        if (!ctx.logits || !ctx.logits_dev || ctx.vocab_size <= 0) return false;
        return model_.state_.download(ctx.logits, ctx.logits_dev,
                                      (size_t)ctx.vocab_size * sizeof(float));
    }

    // 录制整图：kernel 参数全部固定（权重/状态/槽位设备指针 + pos_dev）。
    // 注意 capture 会真实执行一次 kernel（含 KV/递推状态更新），因此必须
    // 在状态全零的加载期录制，录制后由调用方清零持久状态，丢弃试运行的
    // 副作用——否则第一个 token 的状态会被更新两次。
    //
    // 试运行的输入必须确定：capture 期间 kernel 真实读显存，输入槽与 rope
    // 表若是未初始化内容（可能 NaN），试运行不可复现。故先清零主机槽并
    // H2D，再上传零 rope 表与 pos=0，然后才开始录制。
    bool capture(ComputeGraph& graph) override
    {
        if (model_.state_.recorded()) return true;
        if (!freeze_plan(graph, &model_.dev_views_)) return false;
        auto& st = model_.state_;
        if (!st.rope_cos() || !st.rope_sin() || !st.position()) return false;
        duma::MemoryPlane& pool = graph.pool();
        // 试运行输入确定化（清零 host 输入槽 + 上传零输入/零 rope/pos=0）
        if (!st.prepare_trial(pool.ptr(x_slot_), pool.ptr_dev(x_slot_),
                              pool.size(x_slot_)))
            return false;
        // 试运行的 kernel 失败不得污染第一个真实 token
        model_.graph_dev_failed_ = false;
        if (!st.begin_capture()) return false;
        ExecContext ctx;
        ctx.pos          = -1;   // 试运行：跳过逐节点 DBG 日志
        ctx.rope_cos_dev = st.rope_cos();
        ctx.rope_sin_dev = st.rope_sin();
        ctx.pos_dev      = st.position();
        ctx.logits_dev   = pool.ptr_dev(logits_slot_);
        ctx.vocab_size   = model_.cfg_.vocab_size;
        execute_all(graph, ctx);
        const bool recorded = st.end_capture() != nullptr;
        model_.graph_dev_failed_ = false;
        if (!recorded)
            LHM_ERROR("cuda graph capture 失败，decode 走逐节点设备执行");
        return recorded;
    }

    void launch(ComputeGraph& graph) override
    {
        (void)graph;
        model_.state_.launch();
    }

private:
    void dispatch(ComputeGraph& graph, const GraphNode& node,
                  ExecContext& ctx, size_t idx)
    {
        // DEBUG: 逐节点对比（仅 pos<2 时启用；pos<0 表示 capture 试运行）
        static int dbg_node_idx = 0;
        const bool dbg = (ctx.pos >= 0 && ctx.pos < 2);
        if (dbg)
            LHM_DEBUG("DBG dev node[{:3d}] {} pos={}",
                      dbg_node_idx, op_name(node.op), ctx.pos);
        kernels::Call call;
        call.graph      = &graph;
        call.node       = &node;
        call.ctx        = &ctx;
        call.dev_failed = &model_.graph_dev_failed_;
        call.max_ctx    = model_.cfg_.max_ctx;
        call.backend    = duma::BackendKind::Cuda;
        call.dev        = plan_.view(idx);
        // kernel 失败置显式标记，由调用方终止本次 forward；不静默回退 CPU。
        if (!plan_.at(idx).fn(&call)) model_.graph_dev_failed_ = true;
        if (dbg) ++dbg_node_idx;
    }

    Qwen35&       model_;
    int           x_slot_;
    int           logits_slot_;
    kernels::Plan plan_;
};

// 加载期录制 decode 整图（此时权重/设备状态就绪且递推状态为零）。
// capture 会真实执行一次 kernel，录完立刻清零持久状态与 KV 第 0 行。
bool Qwen35::capture_decode_graph() {
    if (!cuda_exec_) {
        LHM_WARN("capture_decode_graph: cuda_exec_ is null");
        return false;
    }
    LHM_INFO("capture_decode_graph: starting capture ({} nodes)",
             decode_graph_.num_nodes());
    const bool recorded = cuda_exec_->capture(decode_graph_);
    state_.discard_trial();
    LHM_INFO("capture_decode_graph: recorded={}", recorded ? "yes" : "no");
    return recorded;
}

// load 期一次性冻结执行计划：capture 内只跑已冻结的 plan，不查表。
// prefill/verify 图在此一并冻结（缺 kernel 时 verify_ready_ 置 false，
// 投机/prefill 批量路径整体退回 decode 图逐 token，不静默算错）。
bool Qwen35::freeze_executor_plans() {
    if (cuda_exec_) {
        if (!cuda_exec_->freeze_plan(decode_graph_, &dev_views_)) return false;
        // 加载期录制整图（状态全零）：capture 会真实执行一次 kernel，
        // 录制后清零持久状态与 KV 第 0 行，丢弃这次试运行的副作用。
        if (!capture_decode_graph())
            LHM_WARN("compute_graph(cuda): 整图录制失败，"
                     "decode 走逐节点设备执行");
    }
    // prefill/verify 批量图：host 计划在此冻结；缺 kernel 或冻结失败时
    // verify_ready_ 置 false（prefill 前缀与投机 verify 退回 decode 图
    // 逐 token 路径，Gemv/Gemm 语义一致，不静默算错）。Gemm 批量尾图
    // 按首次 verify 的候选数懒构建（gemm_tail 内冻结）。
    if (verify_ready_ && verify_exec_ &&
        !verify_exec_->freeze_plan(verify_graph_, nullptr)) {
        LHM_WARN("verify_graph: kernel 计划生成失败，"
                 "prefill/verify 走 decode 图逐 token 路径");
        verify_ready_ = false;
    }
    return !graph_exec_ || graph_exec_->freeze_plan(decode_graph_, &dev_views_);
}

// 设备端 / host 侧的节点分派已迁至 src/kernels/ 的注册式 kernel：
// 计划由 GraphExecutor / CudaGraphExecutor 在 load 期按 KernelTable 冻结，
// 运行期只按节点下标调用函数指针；模型层不再承担 OpType 分派。

// 按图执行一次单 token decode：embedding 行反量化写入图输入槽 → 逐节点
// 执行 → LMHead 节点把 logits 写到调用方缓冲。
bool Qwen35::graph_forward(int token, int pos, float* logits) {
    const ModelConfig& c = cfg_;
    if (!graph_ready_ || !graph_exec_ || graph_x_slot_ < 0 ||
        graph_logits_slot_ < 0)
        return false;
    if (token < 0 || token >= c.vocab_size || pos < 0 || pos >= c.max_ctx)
        return false;

    // 输入：embedding 行（零拷贝行反量化）
    dequant_row(embed_, token, decode_graph_.pool().ptr(graph_x_slot_));

    // RoPE（按位置缓存）
    const int rot_dim = std::max(8, (int)(c.head_dim * c.rot_factor)) & ~7;
    const int half    = std::min(rot_dim / 2, c.head_dim / 2);
    ensure_rope(pos, half, rot_dim);

    // 持久状态已驻显存时不得在主机上继续（KV cache 主机副本已过期），
    // 由调用方显式报错，绝不静默算出错误结果。
    if (state_dev_ == StateDev::Device) return false;

    ExecContext ctx;
    ctx.token      = token;
    ctx.pos        = pos;
    ctx.rope_cos   = rope_cos_.data();
    ctx.rope_sin   = rope_sin_.data();
    ctx.logits     = logits;
    ctx.vocab_size = c.vocab_size;
    return decode_graph_.execute(*graph_exec_, ctx);
}

// 按图执行一次单 token 前向（prefill/verify 图，无 LMHead）：embedding
// 行反量化写入图输入槽 → 逐节点执行。只推进 KV cache 与递推状态；
// final RMSNorm 输出（fnorm）留在槽位，由调用方按需取走（prefill 前缀
// 丢弃，verify 尾部攒批后交 gemm_tail 一次投影）。host 执行器专用：
// 持久状态驻显存（CUDA）或 verify 图未就绪时返回 false。
bool Qwen35::graph_forward_nologits(int token, int pos) {
    const ModelConfig& c = cfg_;
    if (!verify_ready_ || !verify_exec_ || !verify_exec_->plan_ready())
        return false;
    if (token < 0 || token >= c.vocab_size || pos < 0 || pos >= c.max_ctx)
        return false;
    // 持久状态已驻显存时不得在主机上继续（KV cache 主机副本已过期），
    // 由调用方显式报错，绝不静默算出错误结果。
    if (state_dev_ == StateDev::Device) return false;

    dequant_row(embed_, token,
                verify_graph_.pool().ptr(verify_x_slot_));
    const int rot_dim = std::max(8, (int)(c.head_dim * c.rot_factor)) & ~7;
    const int half    = std::min(rot_dim / 2, c.head_dim / 2);
    ensure_rope(pos, half, rot_dim);

    ExecContext ctx;
    ctx.token      = token;
    ctx.pos        = pos;
    ctx.rope_cos   = rope_cos_.data();
    ctx.rope_sin   = rope_sin_.data();
    ctx.vocab_size = c.vocab_size;
    return verify_graph_.execute(*verify_exec_, ctx);
}

// Gemm 批量尾图（OpType::Gemm 落地）：单节点图，X (n, hidden) 行主序
// → Y (n, vocab)。容量（n 上限）按首次/增长需求懒重建并冻结 host 执行
// 计划；每次调用改写节点 attrs 的 n（候选数 k ≤ 容量）。数值与 decode
// 图 LMHead 的 gemv 逐位一致（wgemm 与 wgemv 同 dtype 分派/累加顺序，
// 见 ModelBase::wgemm），保证量化权重下 greedy argmax 验证不漂移。
bool Qwen35::gemm_tail(const float* X, int n, float* Y) {
    const ModelConfig& c = cfg_;
    if (n <= 0 || !gemm_exec_) return false;
    ComputeGraph& g = gemm_graph_;
    if (n > gemm_cap_) {
        g.clear();
        GraphBuilder b(g);
        gemm_in_slot_ = b.alloc((size_t)n * (size_t)c.hidden_size);
        b.mark_external_input(gemm_in_slot_);
        gemm_out_slot_ = b.alloc((size_t)n * (size_t)c.vocab_size);
        MatAttrs ma;
        ma.weight = &lm_head_;
        ma.rows   = (uint32_t)c.vocab_size;
        ma.cols   = (uint32_t)c.hidden_size;
        ma.n      = n;
        b.add_node(OpType::Gemm, {gemm_in_slot_}, {gemm_out_slot_}, ma);
        if (!b.finalize(false)) {
            LHM_ERROR("gemm_graph: finalize 失败: {}", b.error());
            gemm_cap_ = 0;
            return false;
        }
        if (!gemm_exec_->freeze_plan(g, nullptr)) {
            LHM_ERROR("gemm_graph: kernel 计划生成失败");
            gemm_cap_ = 0;
            return false;
        }
        gemm_cap_ = n;
        LHM_INFO("gemm_graph: 批量尾图就绪（B={}，{}x{} logits 一次算出）",
                 n, n, c.vocab_size);
    }
    // 本轮候选数可能小于容量：只改节点 attrs 的 n，执行计划不变。
    std::get<MatAttrs>(g.mutable_nodes()[0].attrs).n = n;
    std::memcpy(g.pool().ptr(gemm_in_slot_), X,
                sizeof(float) * (size_t)n * (size_t)c.hidden_size);
    ExecContext ctx;
    ctx.vocab_size = c.vocab_size;
    if (!g.execute(*gemm_exec_, ctx)) return false;
    std::memcpy(Y, g.pool().ptr(gemm_out_slot_),
                sizeof(float) * (size_t)n * (size_t)c.vocab_size);
    return true;
}

// 按图执行一次单 token decode（CUDA 设备执行器）：
//   embedding H2D → rope/pos H2D → 逐节点（或整图 CUDA Graph）→ logits D2H。
// 持久状态（KV cache / deltanet state/conv_hist）全驻显存，主机副本不再
// 参与计算（见 state_dev_ 约定）。
bool Qwen35::graph_forward_cuda(int token, int pos, float* logits) {
    const ModelConfig& c = cfg_;
    if (!graph_cuda_ready_ || !cuda_exec_) return false;
    if (token < 0 || token >= c.vocab_size || pos < 0 || pos >= c.max_ctx)
        return false;

    // 输入：embedding 行反量化（host 槽位）→ prepare 内 H2D 到设备槽位
    dequant_row(embed_, token, decode_graph_.pool().ptr(graph_x_slot_));

    // RoPE cos/sin（按位置缓存 + 每 token 更新设备副本）
    const int rot_dim = std::max(8, (int)(c.head_dim * c.rot_factor)) & ~7;
    const int half    = std::min(rot_dim / 2, c.head_dim / 2);
    ensure_rope(pos, half, rot_dim);
    // 每 token 的可变参数（rope 表 + 位置）由 L0 状态管理器上传；
    // kernel 只持有固定设备指针，因此整图可复用录制好的执行计划。
    if (!state_.begin_step(pos, rope_cos_.data(), rope_sin_.data()))
        return false;

    ExecContext ctx;
    ctx.token         = token;
    ctx.pos           = pos;
    ctx.rope_cos      = rope_cos_.data();
    ctx.rope_sin      = rope_sin_.data();
    ctx.rope_cos_dev  = state_.rope_cos();
    ctx.rope_sin_dev  = state_.rope_sin();
    ctx.pos_dev       = state_.position();
    ctx.logits        = logits;
    ctx.vocab_size    = c.vocab_size;

    // 整图在 load_weights 中已录制（含试运行副作用清理）；未录成时
    // 逐节点设备执行，语义一致。
    bool ok = true;
    if (cuda_exec_->graph_recorded()) {
        ok = cuda_exec_->prepare(decode_graph_, ctx);
        if (ok) decode_graph_.launch(*cuda_exec_);
        if (ok) ok = cuda_exec_->finish(ctx);
    } else {
        ok = decode_graph_.execute(*cuda_exec_, ctx);
    }
    state_dev_ = StateDev::Device;
    if (graph_dev_failed_) {
        graph_dev_failed_ = false;
        LHM_ERROR("compute_graph(cuda): 设备 kernel 执行失败");
        return false;
    }
    if (!ok) {
        LHM_ERROR("compute_graph(cuda): 执行/回拷失败");
        return false;
    }
    return true;
}

// 设备端递推状态清零 / KV 第 0 行清理 / 录制试运行副作用丢弃已收进
// duma::StateManager（clear_state / discard_trial）；模型层不再持有裸指针。

// ---------------------------------------------------------------------------
// forward
// ---------------------------------------------------------------------------



std::vector<float> Qwen35::forward(const std::vector<int>& tokens,
                                   int pos) {
    const ModelConfig& c = cfg_;
    std::vector<float> logits;
    if (tokens.empty()) return logits;
    if (!graph_ready_) {
        LHM_ERROR("forward: decode 计算图未构建，无法执行");
        return logits;
    }
    LHM_TRACE("qwen35::forward: {} tokens @ pos {} (path={})",
              tokens.size(), pos,
              state_.ready() ? "cuda"
                            : (kernels::gemv_active(duma::BackendKind::Metal)
                                   ? "metal" : "cpu"));

    // 唯一执行路径：按计算图逐 token 递推（prefill 与 decode 同构）。
    // CUDA 后端图内持久状态驻显存，输入输出只有 embedding H2D / logits
    // D2H；任何 kernel 失败都显式报错，不回退主机计算（主机副本已过期）。
    logits.resize((size_t)c.vocab_size);
    // prefill 图（host）：多 token prefill 时前缀 token 走无 LMHead 的
    // 层堆栈图（只推进 KV/递推状态），只有最后一个 token 过 decode 图
    // 算 logits——消除 prefill 期逐 token 的 vocab 级 LMHead 开销。
    if (tokens.size() > 1 && !state_.ready() && verify_ready_ &&
        verify_exec_ && verify_exec_->plan_ready()) {
        for (size_t ti = 0; ti + 1 < tokens.size(); ++ti) {
            const int tok = tokens[ti];
            const int p   = pos + (int)ti;
            if (p >= c.max_ctx || tok < 0 || tok >= c.vocab_size) {
                logits.clear();
                return logits;
            }
            if (!graph_forward_nologits(tok, p)) {
                LHM_ERROR("forward: token {} @pos {} prefill 图执行失败",
                          tok, p);
                logits.clear();
                return logits;
            }
        }
        const int last = tokens.back();
        const int lp   = pos + (int)tokens.size() - 1;
        if (lp >= c.max_ctx || last < 0 || last >= c.vocab_size) {
            logits.clear();
            return logits;
        }
        if (!graph_forward(last, lp, logits.data())) {
            LHM_ERROR("forward: token {} @pos {} 图执行失败", last, lp);
            logits.clear();
            return logits;
        }
        return logits;
    }
    for (size_t ti = 0; ti < tokens.size(); ++ti) {
        const int tok = tokens[ti];
        const int p   = pos + (int)ti;
        if (p >= c.max_ctx || tok < 0 || tok >= c.vocab_size) {
            logits.clear();
            return logits;
        }
        const bool ok = state_.ready()
                            ? graph_forward_cuda(tok, p, logits.data())
                            : graph_forward(tok, p, logits.data());
        if (!ok) {
            LHM_ERROR("forward: token {} @pos {} 图执行失败", tok, p);
            logits.clear();
            return logits;
        }
    }
    if (state_.ready()) state_dev_ = StateDev::Device;
    return logits;
}


// ---------------------------------------------------------------------------
// 投机解码（speculative decoding）verify 路径
//
// 逐 token 走 decode 计算图递推（与 forward 同一路径，KV/递推状态语义
// 一致），每个 token 推进后快照 deltanet 层 state + conv_hist，供验证
// 失败后 restore_state 回退。
//
// 返回 (n_last, vocab) 行主序 logits：第 t 行 = 输入前 first+t+1 个
// token 已处理位置的分布（first = n - n_last）。
// ---------------------------------------------------------------------------

void Qwen35::save_state() {
    // 惰性分配 per-layer 快照缓冲；每次 verify 前由引擎调用。
    if ((int)step_states_.size() != (int)layers_.size())
        step_states_.assign(layers_.size(), {});
    for (size_t li = 0; li < layers_.size(); ++li) {
        if (layers_[li].full_attn) continue;   // KV cache 无需回退
        const DeltaNet& D = layers_[li].dn;
        const size_t    sz = D.state.size() + D.conv_hist.size();
        auto& snaps = step_states_[li];
        if ((int)snaps.size() < spec_steps_ + 1 ||
            (!snaps.empty() && snaps[0].size() != sz))
            snaps.assign(spec_steps_ + 1, std::vector<float>(sz));
        auto& s = snaps[0];
        std::memcpy(s.data(), D.state.data(), D.state.size() * sizeof(float));
        std::memcpy(s.data() + D.state.size(), D.conv_hist.data(),
                    D.conv_hist.size() * sizeof(float));
    }
}

void Qwen35::restore_state(int accepted) {
    if (accepted < 0) accepted = 0;
    for (size_t li = 0; li < layers_.size(); ++li) {
        if (layers_[li].full_attn) continue;
        auto& snaps = step_states_[li];
        if (snaps.empty() || accepted >= (int)snaps.size()) continue;
        DeltaNet&      D = layers_[li].dn;
        const auto&    s = snaps[accepted];
        std::memcpy(D.state.data(), s.data(), D.state.size() * sizeof(float));
        std::memcpy(D.conv_hist.data(), s.data() + D.state.size(),
                    D.conv_hist.size() * sizeof(float));
    }
}

// 投机解码支持判定：由「图算子 × 后端」kernel 能力推导（KernelTable
// 是唯一派发源），不再写死布尔开关。三个前提：
//   1. 持久状态在主机——L0 状态管理器就绪（CUDA）时状态驻显存，
//      主机侧 save/restore 快照无法与设备状态共存；
//   2. prefill/verify 批量图已构建且 host 执行计划冻结；
//   3. verify 图上每个算子在 host 后端有注册 kernel 且声明
//      needs_snapshot（状态快照语义完整）。
bool Qwen35::supports_speculative() const {
    if (state_.ready()) return false;
    if (!verify_ready_ || !verify_exec_ || !verify_exec_->plan_ready())
        return false;
    const duma::KernelTable& t = duma::KernelTable::instance();
    for (const auto& nd : verify_graph_.nodes()) {
        const duma::KernelEntry* e =
            t.get(kernels::op_id(nd.op), host_kind_);
        if (!e || !e->cap.needs_snapshot) return false;
    }
    return true;
}

void Qwen35::reset_state() {
    // 递推状态 + conv 历史必须归零（回到刚加载状态）；KV cache 按
    // 位置覆写无需清。Engine::reset 每请求调用——不清会导致上一轮
    // 生成的残留 state 污染下一轮，输出逐轮劣化。
    for (size_t li = 0; li < layers_.size(); ++li) {
        if (layers_[li].full_attn) continue;
        DeltaNet& D = layers_[li].dn;
        std::fill(D.state.begin(), D.state.end(), 0.f);
        std::fill(D.conv_hist.begin(), D.conv_hist.end(), 0.f);
    }
    // CUDA 图执行时真正的运行状态在显存：设备副本同样清零，否则下一
    // 请求会继承上一请求的递推状态。
    if (state_dev_ == StateDev::Device) state_.clear_state();
}

std::vector<float> Qwen35::forward_all(const std::vector<int>& tokens,
                                       int pos, int n_last) {
    const ModelConfig& c = cfg_;
    const int n = (int)tokens.size();
    std::vector<float> logits;
    if (n <= 0 || n_last <= 0 || n_last > n) return logits;
    LHM_DEBUG("qwen35::forward_all: verify {} tokens @ pos {} (n_last={})",
              n, pos, n_last);
    for (int t = 0; t < n; ++t) {
        const int p = pos + t;
        if (p >= c.max_ctx || tokens[t] < 0 || tokens[t] >= c.vocab_size)
            return logits;
    }
    // 状态快照容量增长后记录基线（restore_state(0) 回退到此）
    if (spec_steps_ < n) spec_steps_ = n;
    save_state();

    // 每个 token 推进后快照 deltanet 状态，供 restore_state(accepted)
    // 回退（full-attn KV cache 按位置覆写无需回退）。
    const auto snap_step = [&](int t) {
        for (size_t li = 0; li < layers_.size(); ++li) {
            if (layers_[li].full_attn) continue;
            auto& snaps = step_states_[li];
            if (snaps.empty() || t + 1 >= (int)snaps.size()) continue;
            const DeltaNet& D = layers_[li].dn;
            auto& s = snaps[(size_t)t + 1];
            std::memcpy(s.data(), D.state.data(),
                        D.state.size() * sizeof(float));
            std::memcpy(s.data() + D.state.size(), D.conv_hist.data(),
                        D.conv_hist.size() * sizeof(float));
        }
    };

    // ---- 批量尾图路径（host）------------------------------------------
    // 前缀逐 token 递推（与 decode 同构，状态递推语义一致）；尾部
    // n_last 个 token 的 fnorm 行攒成 (n_last, hidden)，由 Gemm 批量
    // 尾图一次投影成 (n_last, vocab) logits（OpType::Gemm 落地）。
    if (!state_.ready() && verify_ready_ && verify_exec_ &&
        verify_exec_->plan_ready()) {
        const int   first = n - n_last;
        const int   H     = c.hidden_size;
        std::vector<float> X((size_t)n_last * (size_t)H);
        for (int t = 0; t < n; ++t) {
            if (!graph_forward_nologits(tokens[t], pos + t)) return {};
            if (t >= first)
                std::memcpy(X.data() + (size_t)(t - first) * (size_t)H,
                            verify_graph_.pool().ptr(verify_fnorm_slot_),
                            sizeof(float) * (size_t)H);
            snap_step(t);
        }
        logits.assign((size_t)n_last * (size_t)c.vocab_size, 0.f);
        if (!gemm_tail(X.data(), n_last, logits.data())) return {};
        return logits;
    }

    // ---- 回退路径（CUDA 持久状态驻显存 / verify 图未就绪）--------------
    // 逐 token 走 decode 计算图（与 forward 同一路径），只保留最后
    // n_last 个位置的 logits。
    const int first = n - n_last;
    logits.assign((size_t)n_last * (size_t)c.vocab_size, 0.f);
    std::vector<float> cur;
    for (int t = 0; t < n; ++t) {
        cur = forward({tokens[t]}, pos + t);
        if ((int)cur.size() != c.vocab_size) return {};
        if (t >= first)
            std::memcpy(logits.data() +
                            (size_t)(t - first) * (size_t)c.vocab_size,
                        cur.data(), sizeof(float) * (size_t)c.vocab_size);
        snap_step(t);
    }
    return logits;
}

// ---------------------------------------------------------------------------
// think 模式（chat 模板 + 流式过滤，模型内部特殊处理）
// ---------------------------------------------------------------------------

std::string Qwen35::build_chat_prompt(
    const std::string& user_text) const {
    // 官方 enable_thinking 语义：关闭时 assistant 段预填空 think 段，
    // 模型视思考已结束直接输出正文；开启时预填开标签，模型先输出
    // 思考再输出正文。
    constexpr const char* kThinkOpen  = "<think>";
    constexpr const char* kThinkClose = "</think>";
    std::string prompt = "<|im_start|>user\n" + user_text
                       + "<|im_end|>\n<|im_start|>assistant\n";
    prompt += think_on_ ? (std::string(kThinkOpen) + "\n")
                        : (std::string(kThinkOpen) + "\n\n" + kThinkClose
                           + "\n\n");
    return prompt;
}

namespace {

// think 段流式过滤器（think 关闭时使用）：跨 token 增量匹配。
// think 段内容整体缓冲（而非边收边丢）：闭合则丢弃；未闭合（如
// max_tokens 截断在思考中途）在 flush 时回吐，避免空响应。
class ThinkTagFilter final : public Model::StreamFilter {
public:
    std::string feed(const std::string& piece) override {
        buf_ += piece;
        std::string out;
        size_t pos = 0;
        for (;;) {
            const size_t p = in_think_ ? buf_.find(kThinkClose, pos)
                                       : buf_.find(kThinkOpen, pos);
            if (p == std::string::npos) break;
            if (!in_think_) {
                out += buf_.substr(pos, p - pos);
            } else {
                think_buf_.clear();  // think 闭合：缓冲内容整体丢弃
            }
            pos       = p + (in_think_ ? sizeof(kThinkClose) - 1
                                       : sizeof(kThinkOpen) - 1);
            in_think_ = !in_think_;
            if (!in_think_) think_buf_.clear();
        }
        constexpr size_t kTailKeep = 8;  // 最长标签 8 字节，跨 piece 匹配
        if (!in_think_) {
            const size_t safe = buf_.size() - pos > kTailKeep
                                    ? buf_.size() - pos - kTailKeep
                                    : 0;
            if (safe > 0) out += buf_.substr(pos, safe);
            buf_ = buf_.substr(pos + safe);
        } else {
            // think 内容全部缓冲（flush 未闭合时回吐），buf_ 清空
            think_buf_ += buf_.substr(pos);
            buf_.clear();
        }
        return out;
    }

    std::string flush() override {
        if (!in_think_) return std::move(buf_);
        // 未闭合 think 段（截断）：回吐缓冲的思考内容
        buf_.clear();
        return std::move(think_buf_);
    }

private:
    static constexpr const char* kThinkOpen  = "<think>";
    static constexpr const char* kThinkClose = "</think>";
    std::string buf_;
    std::string think_buf_;
    bool        in_think_ = false;
};

} // namespace

std::unique_ptr<Model::StreamFilter>
Qwen35::create_stream_filter() const {
    // think 开启时直通（思考原样输出），关闭时过滤 think 段
    if (think_on_) return Model::create_stream_filter();
    return std::make_unique<ThinkTagFilter>();
}

} // namespace lhm
