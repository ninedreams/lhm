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
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "duma/reference_ops.h"
#include "kernels/graph_exec.h"
#include "kernels/kernel_call.h"
#include "kernels/kernel_caps.h"
#include "models/ops/ops.h"
#include "src/models/qwen/qwen35.h"

#include "common/log.h"

namespace lhm {

namespace {
// L0 StateManager 只按名提供设备视图；命名与布局约定由本模型持有。
std::string sk(const char* prefix, int idx) {
    return std::string(prefix) + std::to_string(idx);
}
} // namespace

Qwen35::Qwen35() = default;
Qwen35::~Qwen35() = default;   // graph_exec_ 在此可见完整类型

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
    // Gated DeltaNet 输出门（gated RMSNorm gate）激活类型：HF 配置
    // output_gate_type（Qwen3.8-27B 显式写出 "swish"，等价 silu/缺省；
    // "sigmoid" 为 Qwen4 语义，本类当前只服务 Qwen3.5/3.8 家族）。
    std::string gate_type;
    if (lmf.get_string("model.output_gate_type", gate_type)) {
        if (gate_type == "swish" || gate_type == "silu") {
            c.lin_gate_sigmoid = false;
        } else if (gate_type == "sigmoid") {
            c.lin_gate_sigmoid = true;
        } else {
            LHM_WARN("qwen35: 未知 model.output_gate_type='{}'，按 swish/silu "
                     "处理", gate_type);
        }
    }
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
    // RoPE cos/sin 缓存（按位置复用）+ 批量 RoPE 表
    bytes += (int64_t)rope_.bytes();
    bytes += f32bytes(batch_rope_);
    // 计算图激活槽位（页对齐堆缓冲）：decode 单 token 图 + prefill/
    // verify 批量图 + 批量 prefill 图 + Gemm 批量尾图（懒构建，未建时为 0）
    bytes += (int64_t)decode_graph_.pool().total_elems() *
             (int64_t)sizeof(float);
    bytes += (int64_t)verify_graph_.pool().total_elems() *
             (int64_t)sizeof(float);
    bytes += (int64_t)batch_graph_.pool().total_elems() *
             (int64_t)sizeof(float);
    bytes += (int64_t)gemm_tail_.graph().pool().total_elems() *
             (int64_t)sizeof(float);
    return bytes;
}

int64_t Qwen35::ctx_kv_bytes_per_token(const ModelConfig& c) const {
    if (c.n_layers <= 0 || c.lin_attn_interval <= 0 ||
        c.n_kv_heads <= 0 || c.head_dim <= 0)
        return 0;
    // full-attn 层判定与 init 一致：((li + 1) % interval) == 0
    const int64_t n_full = c.n_layers / c.lin_attn_interval;
    if (n_full <= 0) return 0;
    return n_full * 2 * (int64_t)c.n_kv_heads * (int64_t)c.head_dim *
           (int64_t)sizeof(float);
}

bool Qwen35::init(const ModelConfig& cfg, const std::string& backend) {
    cfg_ = cfg;
    // 后端能力探测收敛到 KernelTable：init 期按后端名 probe 一次，
    // 之后模型/执行器只查 BackendCapability，不持有布尔开关。
    //   metal：权重投影走 Apple GPU（统一内存零拷贝，load 期注册 mmap）；
    //   cuda ：权重整体上传显存（x/y 每次经 PCIe 往返，同步语义）。
    probe_backend(backend, "qwen35");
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

    // 逐层就地默认构造（DeltaNet 持有不可拷贝的 FBuf 状态缓冲）。
    layers_.resize((size_t)cfg.n_layers);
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
    LHM_INFO("compute_graph: finalize ok ({} 节点 / {} 槽 / 拓扑 {})",
             g.num_nodes(), g.pool().num_slots(), b.topo().size());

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
                        int& x_slot, int& fnorm_slot, int& logits_slot,
                        int bn, const float* rope_batch, bool fast_batch) {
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
    // 一次推进的 token 数：bn==1 走单 token 语义（Gemv/Gemv2），bn>1 走
    // 批量（槽位按 token 行连续、投影走 Gemm）。
    const int nt = bn > 0 ? bn : 1;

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
    auto mat_batch = [&](const WeightRef& w) {
        MatAttrs m{&w, nullptr, (uint32_t)w.rows, (uint32_t)w.cols, nt};
        m.fast_batch = fast_batch;
        return m;
    };
    // 权重投影：单 token 走 Gemv（与 decode/verify 图逐位一致），批量走 Gemm。
    auto emit_proj = [&](const WeightRef& w, int in_slot, int out_slot) {
        if (nt == 1)
            emit(OpType::Gemv, {in_slot}, {out_slot}, mat(w));
        else
            emit(OpType::Gemm, {in_slot}, {out_slot}, mat_batch(w));
    };

    // 输入：embedding 输出 (H*nt,)，是图的外部输入槽。
    int x = b.alloc((size_t)H * nt);
    b.mark_external_input(x);
    x_slot = x;

    int fa_idx = 0, dn_idx = 0;
    for (size_t li = 0; li < layers_.size(); ++li) {
        auto& L = layers_[li];

        // ---- Attention / DeltaNet ----
        int norm = b.alloc((size_t)H * nt);
        {
            kernels::DeviceView v;
            if (dev) v.norm_w = state_.f32(sk("norm.input.", (int)li));
            NormAttrs na;
            na.n = H; na.eps = (float)c.rms_eps;
            na.weight = L.input_ln.data(); na.rows = nt;
            emit(OpType::RMSNorm, {x}, {norm}, na, {}, v);
        }

        int out;
        if (L.full_attn) {
            auto& A = L.fa;
            int q = b.alloc((size_t)NH * 2 * HD * nt);
            int k = b.alloc((size_t)NK * HD * nt);
            int v = b.alloc((size_t)NK * HD * nt);
            int attn_o = b.alloc((size_t)NH * HD * nt);
            out = b.alloc((size_t)H * nt);

            emit_proj(A.q_proj, norm, q);
            emit_proj(A.k_proj, norm, k);
            emit_proj(A.v_proj, norm, v);
            {
                AttnAttrs ap;
                ap.NH = NH; ap.NK = NK; ap.HD = HD; ap.half = half;
                ap.n = nt;
                if (rope_batch) {
                    ap.rope_cos = rope_batch;
                    ap.rope_sin = rope_batch + half;  // 每 token stride 2*half
                }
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
                    dv.q_norm_w = state_.f32(sk("q_norm.", fa_idx));
                    dv.k_norm_w = state_.f32(sk("k_norm.", fa_idx));
                    dv.k_cache  = state_.f32(sk("kv.k.", fa_idx));
                    dv.v_cache  = state_.f32(sk("kv.v.", fa_idx));
                }
                emit(OpType::AttentionDecode, {q, k, v}, {attn_o}, ap,
                     StateRef{(uint32_t)fa_idx, StateKind::KVCache,
                              (int64_t)c.max_ctx * NK * HD}, dv);
            }
            emit_proj(A.o_proj, attn_o, out);
            ++fa_idx;
        } else {
            auto& D = L.dn;
            int qkv = b.alloc((size_t)C * nt);
            int z   = b.alloc((size_t)nv * dv * nt);
            int a   = b.alloc((size_t)nv * nt);
            int bb  = b.alloc((size_t)nv * nt);
            int dn_out = b.alloc((size_t)nv * dv * nt);
            out = b.alloc((size_t)H * nt);

            emit_proj(D.in_qkv, norm, qkv);
            emit_proj(D.in_z, norm, z);
            emit_proj(D.in_a, norm, a);
            emit_proj(D.in_b, norm, bb);
            {
                DeltaAttrs dp;
                dp.nk = c.lin_num_k_heads; dp.nv = nv; dp.dk = dk;
                dp.dv = dv; dp.kw = KW;
                dp.n = nt;
                dp.eps = (float)c.rms_eps;
                dp.z_sigmoid = c.lin_gate_sigmoid;  // output_gate_type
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
                    dv.conv_w   = state_.f32(sk("conv.w.", dn_idx));
                    dv.a_log    = state_.f32(sk("a_log.", dn_idx));
                    dv.dt_bias  = state_.f32(sk("dt_bias.", dn_idx));
                    dv.gnorm    = state_.f32(sk("gnorm.", dn_idx));
                    dv.dn_state = state_.f32(sk("dn.state.", dn_idx));
                    dv.dn_conv_hist = state_.f32(sk("dn.hist.", dn_idx));
                }
                emit(OpType::DeltaNetStep, {qkv, z, a, bb}, {dn_out}, dp,
                     StateRef{(uint32_t)dn_idx, StateKind::DeltaState,
                              (int64_t)nv * dk * dv_dim}, dv);
            }
            emit_proj(D.out_proj, dn_out, out);
            ++dn_idx;
        }

        // residual
        emit(OpType::ResidualAdd, {x, out}, {x}, ElemAttrs{H * nt});

        // ---- SwiGLU MLP ----
        int norm2 = b.alloc((size_t)H * nt);
        {
            kernels::DeviceView v;
            if (dev) v.norm_w = state_.f32(sk("norm.post.", (int)li));
            NormAttrs na;
            na.n = H; na.eps = (float)c.rms_eps;
            na.weight = L.post_ln.data(); na.rows = nt;
            emit(OpType::RMSNorm, {x}, {norm2}, na, {}, v);
        }
        if (nt == 1) {
            // 单 token：融合 Gemv2 + 单槽 SiLU 乘积（与旧图逐位一致）
            int gu    = b.alloc(2 * I);
            int out2  = b.alloc(H);
            emit(OpType::Gemv2, {norm2}, {gu}, mat(L.gate_proj, &L.up_proj));
            emit(OpType::SwiGLU, {gu}, {gu}, ElemAttrs{I});
            emit(OpType::Gemv, {gu}, {out2}, mat(L.down_proj));
            emit(OpType::ResidualAdd, {x, out2}, {x}, ElemAttrs{H});
        } else {
            // 批量：两个 Gemm（gate/up 分槽）+ 两输入 SwiGLU
            int g    = b.alloc((size_t)I * nt);
            int u    = b.alloc((size_t)I * nt);
            int out2 = b.alloc((size_t)H * nt);
            emit(OpType::Gemm, {norm2}, {g}, mat_batch(L.gate_proj));
            emit(OpType::Gemm, {norm2}, {u}, mat_batch(L.up_proj));
            emit(OpType::SwiGLU, {g, u}, {g}, ElemAttrs{I * nt});
            emit(OpType::Gemm, {g}, {out2}, mat_batch(L.down_proj));
            emit(OpType::ResidualAdd, {x, out2}, {x}, ElemAttrs{H * nt});
        }
    }


    // final norm（+ decode 图的 lm_head）
    int fnorm = b.alloc((size_t)H * nt);
    {
        kernels::DeviceView v;
        if (dev) v.norm_w = state_.f32("norm.final");
        NormAttrs na;
        na.n = H; na.eps = (float)c.rms_eps;
        na.weight = final_norm_.data(); na.rows = nt;
        emit(OpType::RMSNorm, {x}, {fnorm}, na, {}, v);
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

// 批量 prefill 图（多 token 层栈）：与 verify 图共用 emit_stack，按
// bn=kBatchMax 构建（槽位按 token 行连续、投影走 Gemm[可 Metal half-MMA]、
// attention/deltanet 节点 attrs.n=bn 依序推进）。批量能力在图 IR + host
// 内核层实现，与模型无关；host 执行器执行（CUDA 持久状态驻显存时不启用）。
bool Qwen35::build_batch_graph(int m) {
    if (m <= 0 || m > kBatchMax || !batch_exec_) return false;
    if (batch_ready_ && batch_m_ == m) return true;
    batch_ready_ = false;
    batch_x_slot_ = -1;
    batch_fnorm_slot_ = -1;
    batch_m_ = -1;
    const ModelConfig& c = cfg_;
    const int HD = c.head_dim;
    const int rot_dim = std::max(8, (int)(HD * c.rot_factor)) & ~7;
    const int half = std::min(rot_dim / 2, HD / 2);
    if (half <= 0) return false;
    batch_rope_.assign((size_t)m * 2 * (size_t)half, 0.f);
    ComputeGraph& g = batch_graph_;
    g.clear();
    GraphBuilder b(g);
    int x = -1, fnorm = -1, logits = -1;
    emit_stack(b, /*with_lmhead=*/false, /*record_dev=*/false,
               x, fnorm, logits, m, batch_rope_.data(),
               /*fast_batch=*/true);
    if (!b.finalize(false)) {
        LHM_ERROR("batch_graph: finalize 失败 (m={}): {}", m, b.error());
        return false;
    }
    if (!batch_exec_->freeze_plan(g, nullptr)) {
        LHM_WARN("batch_graph: kernel 计划冻结失败 (m={})，"
                 "批量 prefill 走逐 token 路径", m);
        return false;
    }
    batch_x_slot_ = x;
    batch_fnorm_slot_ = fnorm;
    batch_m_ = m;
    batch_ready_ = g.num_nodes() > 0;
    LHM_INFO("batch_graph: 批量 prefill 图就绪 (m={}, {} 节点 / {} 槽)",
             m, g.num_nodes(), g.pool().num_slots());
    return batch_ready_;
}

// L0 设备持久状态初始化：模型层只把逐层 host 源数据填成
// duma::StateSpec，分配/上传/清零/布局换算全部由 duma::StateManager 完成。
// 失败即整体回退 host 执行器，绝不留下「部分状态在设备」的残局。
bool Qwen35::init_device_state() {
    const ModelConfig& c = cfg_;
    const int rot_dim = std::max(8, (int)(c.head_dim * c.rot_factor)) & ~7;
    const int half = std::min(rot_dim / 2, c.head_dim / 2);
    const int nk = c.lin_num_k_heads, nv = c.lin_num_v_heads;
    const int dk = c.lin_key_dim, dv = c.lin_value_dim;
    const int kw = c.lin_conv_kernel;
    const int conv_dim = 2 * nk * dk + nv * dv;
    const size_t kv_row = (size_t)c.n_kv_heads * c.head_dim;

    int n_full = 0, n_dn = 0;
    for (int li = 0; li < c.n_layers; ++li) {
        if (layers_[(size_t)li].full_attn) ++n_full;
        else ++n_dn;
    }

    // 按 L0 通用 StateSpec 声明命名区域；L0 不认识 KV/DeltaNet 等名词。
    duma::StateSpec spec;
    spec.max_ctx = (size_t)c.max_ctx;
    auto add = [&](const std::string& name, size_t elems,
                   const void* host_init = nullptr, bool zero = false,
                   duma::StateRole role = duma::StateRole::Data,
                   bool int32 = false) {
        spec.regions.push_back({name, elems, int32, host_init, zero, role});
    };
    int fa = 0, dn = 0;
    for (int li = 0; li < c.n_layers; ++li) {
        const Layer& L = layers_[(size_t)li];
        if (L.full_attn) {
            add(sk("kv.k.", fa), (size_t)c.max_ctx * kv_row, nullptr, true);
            add(sk("kv.v.", fa), (size_t)c.max_ctx * kv_row, nullptr, true);
            add(sk("q_norm.", fa), (size_t)c.head_dim, L.fa.q_norm.data());
            add(sk("k_norm.", fa), (size_t)c.head_dim, L.fa.k_norm.data());
            ++fa;
        } else {
            add(sk("dn.state.", dn), (size_t)nv * dk * dv, nullptr, true);
            add(sk("dn.hist.", dn), (size_t)(kw - 1) * conv_dim,
                nullptr, true);
            add(sk("conv.w.", dn), (size_t)conv_dim * kw,
                L.dn.conv_w.data());
            add(sk("a_log.", dn), (size_t)nv, L.dn.a_log.data());
            add(sk("dt_bias.", dn), (size_t)nv, L.dn.dt_bias.data());
            add(sk("gnorm.", dn), (size_t)dv, L.dn.gnorm.data());
            ++dn;
        }
        add(sk("norm.input.", li), (size_t)c.hidden_size, L.input_ln.data());
        add(sk("norm.post.", li), (size_t)c.hidden_size, L.post_ln.data());
    }
    add("norm.final", (size_t)c.hidden_size, final_norm_.data());
    add("rope.cos", (size_t)half, nullptr, true, duma::StateRole::RopeCos);
    add("rope.sin", (size_t)half, nullptr, true, duma::StateRole::RopeSin);
    add("pos", 1, nullptr, true, duma::StateRole::Position, true);
    (void)n_full; (void)n_dn;

    const bool ok = state_.init(spec);
    LHM_INFO("state_manager: ready={} bytes={}MB err={}",
             ok ? "yes" : "no", (long long)(state_.bytes() >> 20),
             ok ? "-" : state_.error());
    if (ok) {
        // host 侧 rope 表按位置复用；设备副本由管理器每 token 上传。
        rope_.configure(half, rot_dim, (float)c.rope_theta);
    }
    return ok;
}

bool Qwen35::load_weights(const LmfReader& lmf) {
    const ModelConfig& c = cfg_;
    const int H = c.hidden_size;

    // 权重 mmap 注册/上传统一交给 KernelTable（按 probe 选中的后端）：
    // Metal 注册为 GPU 可访问共享内存（零拷贝）；CUDA 整体上传显存。
    // 失败时对应 BackendCapability 被关闭，后续 kernel 显式落回 CPU。
    register_weight_mmap(lmf);

    // 内嵌 chat_template.jinja（converter 写入 asset）：带 reasoning_effort
    // 变量的模板 = Qwen3.8 官方模板，thinking 开启时需追加 reasoning
    // effort 系统段；Qwen3.5-4B 模板不含该变量，行为保持不变。
    {
        std::string tmpl;
        reasoning_effort_prompt_ =
            lmf.read_asset("chat_template.jinja", tmpl) &&
            tmpl.find("reasoning_effort") != std::string::npos;
    }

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
        // 按后端选择执行器：CUDA 设备镜像可用 → L2 设备执行器（只注入
        // L0 StateManager / 设备视图 / 失败标记，录制与回拷都在 L2）；
        // 否则 host 执行器（Metal 统一内存下 gemv 仍由 L2 分派到 GPU）。
        // 判据是能力位 device_resident && graph_capture（gemv 可用并不
        // 意味着能跑整图——Metal 就是只有 gemv、没有 capture 的情形）。
        if (graph_cuda_ready_ &&
            kernels::device_graph_active(duma::BackendKind::Cuda)) {
            cuda_exec_ = std::make_unique<kernels::DeviceGraphExecutor>(
                state_, &dev_views_, &graph_dev_failed_, graph_x_slot_,
                graph_logits_slot_, cfg_.max_ctx, cfg_.vocab_size);
        } else if (graph_cuda_ready_) {
            LHM_WARN("cuda: 设备镜像就绪但能力位 device_resident/graph_capture "
                     "不全，decode 图走 host 执行器");
        }
        host_kind_ = select_host_kind();
        graph_exec_ = std::make_unique<kernels::HostGraphExecutor>(
                std::cref(*this), host_kind_, cfg_.max_ctx, &graph_dev_failed_);
        // prefill/verify 图与 Gemm 批量尾图共用 host 执行器（CUDA 持久
        // 状态驻显存时 verify_ready_ 为 false，投机走 decode 图逐 token）
        verify_exec_ = std::make_unique<kernels::HostGraphExecutor>(
                std::cref(*this), host_kind_, cfg_.max_ctx, &graph_dev_failed_);
        // 批量 prefill 图共用 host 执行器（与 verify 图同后端选择）
        batch_exec_ = std::make_unique<kernels::HostGraphExecutor>(
                std::cref(*this), host_kind_, cfg_.max_ctx, &graph_dev_failed_);
        gemm_tail_.configure(lm_head_, cfg_.hidden_size, cfg_.vocab_size,
                             0.f, 1.f,
                             std::make_unique<kernels::HostGraphExecutor>(
                                 std::cref(*this), host_kind_, cfg_.max_ctx,
                                 &graph_dev_failed_),
                             "qwen35", true);
        // load 期冻结两套 kernel 计划并按需录制整图（执行器类在下方定义，
        // 故经这个后置函数统一调用）；缺 kernel 直接加载失败，不静默兜底。
        if (!freeze_executor_plans()) return false;
    }
    if (host_kind_ == duma::BackendKind::Metal && graph_ready_) {
        // Metal 统一内存：先把 lmf 顺序预读到页缓存（受物理内存余量
        // 保护），再做一次 warmup forward 编译 Metal pipeline 并触页，
        // 把首次读盘/建管线的冷启动成本从首 prompt prefill 前移到
        // 加载阶段。warmup 推进的递推状态在末尾复位，不影响真实请求。
        const uint64_t prefetched = lmf.prefetch_page_cache();
        const auto t0 = std::chrono::steady_clock::now();
        const int warm_tok = c.vocab_size > 1 ? 1 : 0;
        (void)forward(std::vector<int>{warm_tok}, 0);
        reset_state();
        LHM_INFO("qwen35: metal warmup forward {:.1f} ms (prefetch {} MB)",
                 std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0).count(),
                 prefetched >> 20);
    }
    return true;
}




// RoPE cos/sin 按位置缓存：同一位置的多个
// full-attn 层只算一次 pow/cos/sin）。
void Qwen35::ensure_rope(int p) {
    const int rot_dim = std::max(8, (int)(cfg_.head_dim * cfg_.rot_factor)) & ~7;
    const int half    = std::min(rot_dim / 2, cfg_.head_dim / 2);
    rope_.configure(half, rot_dim, (float)cfg_.rope_theta);
    rope_.ensure(p);
}

// ---------------------------------------------------------------------------
// 计算图执行（Executor 的 Qwen35 实现）
//
// graph/graph_ir.h 定义与后端无关的图；执行层只做三件事：
//   - load 期把整张图的节点一次性解析成 KernelTable 的函数指针数组并冻结；
//   - 运行期按下标取 plan，组装 kernels::Call 后调用（无 switch、无后端名）；
//   - kernel 返回 false 时置显式失败标记，绝不静默回退。
// ---------------------------------------------------------------------------

// 加载期录制 decode 整图（此时权重/设备状态就绪且递推状态为零）。
// capture 会真实执行一次 kernel，录完立刻清零持久状态与 KV 第 0 行。
bool Qwen35::capture_decode_graph() {
    if (!cuda_exec_) {
        LHM_WARN("capture_decode_graph: cuda_exec_ is null");
        return false;
    }
    const ModelConfig& c = cfg_;
    const size_t kv_row = (size_t)c.n_kv_heads * c.head_dim;
    std::vector<duma::StateZeroSpan> spans;
    int fa = 0, dn = 0;
    for (const auto& L : layers_) {
        if (L.full_attn) {
            spans.push_back({sk("kv.k.", fa), 0, kv_row});
            spans.push_back({sk("kv.v.", fa), 0, kv_row});
            ++fa;
        } else {
            spans.push_back({sk("dn.state.", dn), 0, 0});
            spans.push_back({sk("dn.hist.", dn), 0, 0});
            ++dn;
        }
    }
    return capture_and_discard(*cuda_exec_, decode_graph_, state_, spans,
                               "qwen35");
}

// load 期一次性冻结执行计划：capture 内只跑已冻结的 plan，不查表。
// prefill/verify 图在此一并冻结（缺 kernel 时 verify_ready_ 置 false，
// 投机/prefill 批量路径整体退回 decode 图逐 token，不静默算错）。
bool Qwen35::freeze_executor_plans() {
    if (cuda_exec_) {
        if (!cuda_exec_->freeze_plan(decode_graph_)) return false;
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
    // 批量 prefill 图按实际组大小 m 懒构建/冻结（见 build_batch_graph）。
    return !graph_exec_ || graph_exec_->freeze_plan(decode_graph_, &dev_views_);
}

// 设备端 / host 侧的节点分派已迁至 src/kernels/ 的注册式 kernel：
// 计划由 HostGraphExecutor / DeviceGraphExecutor 在 load 期按 KernelTable 冻结，
// 运行期只按节点下标调用函数指针；模型层不再承担 OpType 分派。

// 按图执行一次单 token decode：embedding 行反量化写入图输入槽 → 逐节点
// 执行 → LMHead 节点把 logits 写到调用方缓冲。
// （多模态 prefill 注入状态机由 ModelBase 统一提供，见 model_base.cpp）
bool Qwen35::graph_forward(int token, int pos, float* logits,
                           const float* emb_override) {
    const ModelConfig& c = cfg_;
    if (!graph_ready_ || !graph_exec_ || graph_x_slot_ < 0 ||
        graph_logits_slot_ < 0)
        return false;
    if (token < 0 || token >= c.vocab_size || pos < 0 || pos >= c.max_ctx)
        return false;

    // 输入：embedding 行（零拷贝行反量化）；多模态注入覆盖为预计算向量
    dequant_row(embed_, token, decode_graph_.pool().ptr(graph_x_slot_));
    if (emb_override)
        std::memcpy(decode_graph_.pool().ptr(graph_x_slot_), emb_override,
                    sizeof(float) * (size_t)c.hidden_size);

    // RoPE（按位置缓存）
    ensure_rope(pos);

    // 持久状态已驻显存时不得在主机上继续（KV cache 主机副本已过期），
    // 由调用方显式报错，绝不静默算出错误结果。
    if (state_dev_ == StateDev::Device) return false;

    ExecContext ctx;
    ctx.token      = token;
    ctx.pos        = pos;
    ctx.rope_cos   = rope_.cos();
    ctx.rope_sin   = rope_.sin();
    ctx.logits     = logits;
    ctx.vocab_size = c.vocab_size;
    return decode_graph_.execute(*graph_exec_, ctx);
}

// 按图执行一次单 token 前向（prefill/verify 图，无 LMHead）：embedding
// 行反量化写入图输入槽 → 逐节点执行。只推进 KV cache 与递推状态；
// final RMSNorm 输出（fnorm）留在槽位，由调用方按需取走（prefill 前缀
// 丢弃，verify 尾部攒批后交 gemm_tail 一次投影）。host 执行器专用：
// 持久状态驻显存（CUDA）或 verify 图未就绪时返回 false。
bool Qwen35::graph_forward_nologits(int token, int pos,
                                    const float* emb_override) {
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
    // 多模态注入：prefill 前缀 token 的输入向量替换为预计算 embedding
    if (emb_override)
        std::memcpy(verify_graph_.pool().ptr(verify_x_slot_),
                    emb_override, sizeof(float) * (size_t)c.hidden_size);
    ensure_rope(pos);

    ExecContext ctx;
    ctx.token      = token;
    ctx.pos        = pos;
    ctx.rope_cos   = rope_.cos();
    ctx.rope_sin   = rope_.sin();
    ctx.vocab_size = c.vocab_size;
    return verify_graph_.execute(*verify_exec_, ctx);
}

// Gemm 批量尾图（OpType::Gemm 落地）：单节点图，X (n, hidden) 行主序
// → Y (n, vocab)。容量（n 上限）按首次/增长需求懒重建并冻结 host 执行
// 计划；每次调用改写节点 attrs 的 n（候选数 k ≤ 容量）。数值与 decode
// 图 LMHead 的 gemv 逐位一致（wgemm 与 wgemv 同 dtype 分派/累加顺序，
// 见 ModelBase::wgemm），保证量化权重下 greedy argmax 验证不漂移。
bool Qwen35::gemm_tail(const float* X, int n, float* Y) {
    return gemm_tail_.run(X, n, Y);
}

// ---------------------------------------------------------------------------
// 批量 prefill 图执行（P2：图 IR 驱动的多 token 层栈）
//
// 与逐 token 图（emit_stack，bn=1）共用同一份层布局；bn=kBatchMax 时
// 槽位按 token 行连续、投影走 Gemm（Metal 可走 half-MMA 快速路径）、
// attention/deltanet 节点 attrs.n=bn 依序推进。批量能力在图 IR + host
// 内核层实现，模型层只负责填输入与逐 token RoPE 表。
// ---------------------------------------------------------------------------
bool Qwen35::graph_forward_batch(const std::vector<int>& tokens, int t0,
                                 int m, int pos, const float* const* ov) {
    if (!batch_exec_) return false;
    if (!build_batch_graph(m)) return false;
    const ModelConfig& c = cfg_;
    const int H = c.hidden_size;
    // 输入：embedding 行（CPU 反量化 / 多模态注入覆盖写入批量图输入槽）
    float* xp = batch_graph_.pool().ptr(batch_x_slot_);
    if (!xp) return false;
    for (int t = 0; t < m; ++t) {
        float* dst = xp + (size_t)t * H;
        if (ov && ov[t])
            std::memcpy(dst, ov[t], sizeof(float) * (size_t)H);
        else
            dequant_row(embed_, tokens[(size_t)t0 + t], dst);
    }
    // 每 token 的 RoPE 表（batch_rope_ 布局 [t][cos(half)|sin(half)]）
    const int HD = c.head_dim;
    const int rot_dim = std::max(8, (int)(HD * c.rot_factor)) & ~7;
    const int half = std::min(rot_dim / 2, HD / 2);
    for (int t = 0; t < m; ++t) {
        float* rc = batch_rope_.data() + (size_t)t * 2 * (size_t)half;
        float* rs = rc + half;
        for (int j = 0; j < half; ++j)
            duma::ref::rope_angles((float)(pos + t), j, rot_dim,
                                   (float)c.rope_theta, rc[j], rs[j]);
    }
    ExecContext ctx;
    ctx.pos = pos;
    return batch_graph_.execute(*batch_exec_, ctx);
}

// 按图执行一次单 token decode（CUDA 设备执行器）：
//   embedding H2D → rope/pos H2D → 逐节点（或整图 CUDA Graph）→ logits D2H。
// 持久状态（KV cache / deltanet state/conv_hist）全驻显存，主机副本不再
// 参与计算（见 state_dev_ 约定）。
bool Qwen35::graph_forward_cuda(int token, int pos, float* logits,
                                const float* emb_override) {
    const ModelConfig& c = cfg_;
    if (!graph_cuda_ready_ || !cuda_exec_) return false;
    if (token < 0 || token >= c.vocab_size || pos < 0 || pos >= c.max_ctx)
        return false;

    // 输入：embedding 行反量化（host 槽位）→ prepare 内 H2D 到设备槽位
    dequant_row(embed_, token, decode_graph_.pool().ptr(graph_x_slot_));
    // 多模态注入（host 槽位覆盖后走同一 H2D 路径，设备逻辑零改动）
    if (emb_override)
        std::memcpy(decode_graph_.pool().ptr(graph_x_slot_),
                    emb_override, sizeof(float) * (size_t)c.hidden_size);

    // RoPE cos/sin（按位置缓存 + 每 token 更新设备副本）
    ensure_rope(pos);
    // 每 token 的可变参数（rope 表 + 位置）由 L0 状态管理器上传；
    // kernel 只持有固定设备指针，因此整图可复用录制好的执行计划。
    const size_t half = rope_.bytes() / (2 * sizeof(float));
    if (!state_.begin_step({{"rope.cos", rope_.cos(), half},
                            {"rope.sin", rope_.sin(), half}}, pos))
        return false;

    ExecContext ctx;
    ctx.token         = token;
    ctx.pos           = pos;
    ctx.rope_cos      = rope_.cos();
    ctx.rope_sin      = rope_.sin();
    ctx.rope_cos_dev  = state_.f32("rope.cos");
    ctx.rope_sin_dev  = state_.f32("rope.sin");
    ctx.pos_dev       = state_.i32("pos");
    ctx.logits        = logits;
    ctx.vocab_size    = c.vocab_size;

    // 整图在 load_weights 中已录制（含试运行副作用清理）；未录成时
    // 逐节点设备执行，语义一致。
    bool ok = true;
    if (cuda_exec_->recorded()) {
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
    LHM_TRACE("qwen35::forward: {} tokens @ pos {} (path={})",
              tokens.size(), pos,
              state_.ready() ? "cuda"
                            : (kernels::gemv_active(duma::BackendKind::Metal)
                                   ? "metal" : "cpu"));

    // 唯一执行路径：按计算图逐 token 递推（prefill 与 decode 同构）。
    // CUDA 后端图内持久状态驻显存，输入输出只有 embedding H2D / logits
    // D2H；任何 kernel 失败都显式报错，不回退主机计算（主机副本已过期）。
    // 多模态注入状态复位（span 相对本次 tokens 下标）
    reset_emb_cursor();
    const bool has_emb = !pending_emb_.empty();
    // 批量 prefill：前缀 token 按组走批量层栈图（投影走 Gemm，Metal 可走
    // half-MMA 快速路径摊薄权重读取），末 token 仍走 decode 图算 logits。
    // 越界/未启用时走原路径。前缀 < 8 token 时不启用：短 prefill 收益有限，
    // 且 half MMA 的 fp16 舍入（~1e-3 logits 级）不达 golden 的严格数值
    // 契约（短序列保持原 fp32 图路径的逐位一致语义）。批量图按实际组大小
    // m 懒构建（graph_forward_batch 内），故此处以 batch_exec_ 是否存在判据。
    constexpr size_t kBatchMinPrefix = 8;
    if (batch_exec_ && tokens.size() > kBatchMinPrefix && !state_.ready()) {
        const int n = (int)tokens.size();
        bool in_range = true;
        for (int i = 0; i < n; ++i) {
            const int tok = tokens[(size_t)i];
            if (tok < 0 || tok >= c.vocab_size || pos + i >= c.max_ctx) {
                in_range = false;
                break;
            }
        }
        if (in_range) {
            const int prefix = n - 1;
            // 先按首组大小尝试建批量图；建图失败（不支持/计划冻结失败）
            // 时整段回退逐 token 路径，不推进任何状态。
            if (build_batch_graph(std::min(kBatchMax, prefix))) {
                for (int t0 = 0; t0 < prefix; t0 += kBatchMax) {
                    const int m = std::min(kBatchMax, prefix - t0);
                    const float* ovs[kBatchMax];
                    for (int i = 0; i < m; ++i)
                        ovs[i] = has_emb ? emb_row_for(t0 + i) : nullptr;
                    if (!graph_forward_batch(tokens, t0, m, pos + t0, ovs)) {
                        LHM_ERROR("qwen35::forward: 批量 prefill 失败 @pos {}",
                                  pos + t0);
                        return {};
                    }
                }
                std::vector<float> out((size_t)c.vocab_size);
                const float* ov = has_emb ? emb_row_for(n - 1) : nullptr;
                if (!graph_forward(tokens.back(), pos + n - 1, out.data(),
                                   ov)) {
                    LHM_ERROR("qwen35::forward: token {} @pos {} 图执行失败",
                              tokens.back(), pos + n - 1);
                    return {};
                }
                if (has_emb && !input_embeddings_consumed("qwen35")) return {};
                return out;
            }
        }
    }
    // prefill 图（host）：多 token prefill 时前缀 token 走无 LMHead 的
    // 层堆栈图（只推进 KV/递推状态），只有最后一个 token 过 decode 图
    // 算 logits——消除 prefill 期逐 token 的 vocab 级 LMHead 开销。
    const bool use_verify_prefix =
        tokens.size() > 1 && !state_.ready() && verify_ready_ &&
        verify_exec_ && verify_exec_->plan_ready();
    std::vector<float> logits = forward_tokens(
        tokens, pos, "qwen35", [&](int tok, int p, float* out) {
            if (p >= c.max_ctx || tok < 0 || tok >= c.vocab_size)
                return false;
            const int ti = p - pos;
            const float* ov = has_emb ? emb_row_for(ti) : nullptr;
            if (use_verify_prefix && !out)
                return graph_forward_nologits(tok, p, ov);
            const bool ok = state_.ready()
                                ? graph_forward_cuda(tok, p, out, ov)
                                : graph_forward(tok, p, out, ov);
            if (ok && state_.ready()) state_dev_ = StateDev::Device;
            return ok;
        });
    if (logits.empty()) return logits;
    // 注入 span 必须全部命中（否则 prompt 与 span 不符，显式失败）
    if (has_emb && !input_embeddings_consumed("qwen35")) return {};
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
//      snapshot_safe（状态快照语义完整；默认 false，漏声明即不支持）。
bool Qwen35::supports_speculative() const {
    if (state_.ready()) return false;
    if (!verify_ready_ || !verify_exec_ || !verify_exec_->plan_ready())
        return false;
    return snapshot_safe_all(verify_graph_, host_kind_);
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
    if (state_dev_ == StateDev::Device) {
        std::vector<std::string> names;
        int idx = 0;
        for (const auto& L : layers_) {
            if (L.full_attn) continue;
            names.push_back(sk("dn.state.", idx));
            names.push_back(sk("dn.hist.", idx));
            ++idx;
        }
        // 名字与 StateSpec 不一致时这里是唯一能暴露的地方：不清就会
        // 让下一请求继承上一请求的递推状态。
        if (!state_.clear_state(names))
            LHM_ERROR("qwen35::reset_state: 设备递推状态清零失败（{}）",
                      state_.error());
    }
}

std::vector<float> Qwen35::forward_all(const std::vector<int>& tokens,
                                       int pos, int n_last) {
    const ModelConfig& c = cfg_;
    const int n = (int)tokens.size();
    std::vector<float> logits;
    // 基线快照必须在任何 token 推进之前记录：本函数所有失败路径
    // （token 越界 / 图执行失败 / 尾图失败）都返回空，引擎据此调用
    // restore_state(0) 回退。若延迟到参数校验之后才 snapshot，越界
    // 提前 return 时 snaps[0] 仍是上一轮的旧基线，回退反而会把当前
    // 正确状态污染成历史状态。前置后所有 return 路径的基线一致。
    if (spec_steps_ < n) spec_steps_ = n;
    save_state();
    if (n <= 0 || n_last <= 0 || n_last > n) return logits;
    LHM_DEBUG("qwen35::forward_all: verify {} tokens @ pos {} (n_last={})",
              n, pos, n_last);
    for (int t = 0; t < n; ++t) {
        const int p = pos + t;
        if (p >= c.max_ctx || tokens[t] < 0 || tokens[t] >= c.vocab_size)
            return logits;
    }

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
    // Qwen3.8 官方模板：thinking 开启时在 system 段追加 reasoning effort
    // 指令（reasoning_effort 缺省 xhigh，与模板 default('xhigh') 一致）；
    // 关闭 thinking 时不追加（模板只有 enable_thinking 为真才生成该段）。
    constexpr const char* kReasoningEffortXhigh =
        "Reasoning effort is set to xhigh. Please think carefully through "
        "the task, validate key assumptions, consider plausible "
        "alternatives, and prioritize correctness, consistency, and "
        "clarity in the final answer.";
    std::string prompt;
    if (think_on_ && reasoning_effort_prompt_) {
        prompt += "<|im_start|>system\n";
        prompt += kReasoningEffortXhigh;
        prompt += "<|im_end|>\n";
    }
    prompt += "<|im_start|>user\n" + user_text
            + "<|im_end|>\n<|im_start|>assistant\n";
    prompt += think_on_ ? (std::string(kThinkOpen) + "\n")
                        : (std::string(kThinkOpen) + "\n\n" + kThinkClose
                           + "\n\n");
    return prompt;
}

std::unique_ptr<Model::StreamFilter>
Qwen35::create_stream_filter() const {
    // think 开启时直通（思考原样输出），关闭时过滤 think 段
    if (think_on_) return Model::create_stream_filter();
    return Model::make_think_tag_filter(false);
}

} // namespace lhm
