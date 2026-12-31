// L2 后端能力实现：权重投影路由 + 模型 fused 算子用到的设备加速实现。
//
// 本文件是「模型层不出现后端符号」的承压点：Metal / CUDA 的具体 API 只在
// 这里和 kernels_host.cpp / kernels_cuda.cpp 出现。L3 通过
// kernels/fused_backend.h 的中性接口使用，不感知后端名。
#include "kernels/fused_backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <string>
#include <vector>

#include "common/log.h"
#include "duma/cuda_gemv.h"
#include "duma/kernel_table.h"
#include "duma/memory_plane.h"
#include "duma/metal_gemv.h"
#include "duma/reference_ops.h"
#include "models/ops/ops.h"
#include "quant/quant.h"

namespace lhm {
namespace kernels {
namespace {

const char* backend_name(duma::BackendKind bk) {
    switch (bk) {
        case duma::BackendKind::Metal: return "metal";
        case duma::BackendKind::Cuda:  return "cuda";
        default:                       return "cpu";
    }
}

std::string dtype_name(uint32_t dt) {
    if (dt == 0) return "f32";
    if (dt == 1) return "f16";
    if (dt == 5) return "bf16";
    if ((dt >= 8 && dt <= 15) || dt == 16)
        return lhm::quant::name(static_cast<lhm::quant::Type>(dt));
    return "dtype" + std::to_string(dt);
}

void warn_gemv_fallback(duma::BackendKind bk, uint32_t dtype,
                        const char* why) {
    static std::atomic<uint64_t> warned[4];
    const size_t i = static_cast<size_t>(bk);
    if (i >= 4 || dtype >= 64) return;
    const uint64_t bit = 1ull << dtype;
    if (warned[i].load(std::memory_order_relaxed) & bit) return;
    if (warned[i].fetch_or(bit, std::memory_order_relaxed) & bit) return;
    LHM_WARN("backend={} 无 {} 的 gemv 设备内核（{}）：该权重回退 CPU 参考"
             "路径，数值一致但吞吐下降",
             backend_name(bk), dtype_name(dtype), why);
}

// ---- Metal MoE 融合实现 ---------------------------------------------------
// MoE 每 token 的最大流量在专家权重上，全部落 CPU 参考路径会毁掉吞吐；
// 这里把 gate_up+GEGLU、down+加权累加、router+top-k 编进同一 GPU 批处理。
bool moe_act_metal(const void*, float* gu, int inter, bool gelu) {
    if (gelu)
        return duma::metal::geglu(gu, gu, gu, (uint32_t)inter,
                                  (uint32_t)inter);
    return duma::metal::swiglu(gu, (uint32_t)inter);
}

bool moe_axpy_metal(const void*, float* dst, const float* src, int n,
                    float s, bool overwrite) {
    return duma::metal::axpy_scaled(dst, src, (uint32_t)n, s, overwrite);
}

// 融合专家内核（Gemma4 q4_k gate_up + q4_0 down）：一次 gate_up+GEGLU
// dispatch + 一次 down+加权累加 dispatch；dtype/维度不满足返回 false。
bool moe_expert_metal(const void*, const WeightRef& gate_up,
                      const WeightRef& down, const float* x, int hidden,
                      int inter, int K, const int* ids, const float* weights,
                      float* out) {
    if (K < 1 || K > 16 || hidden <= 0 || inter <= 0) return false;
    if (gate_up.dtype != 12 || down.dtype != 9) return false;  // q4_k/q4_0
    if (gate_up.cols != hidden || down.cols != inter) return false;
    uint32_t offs_gu[16], offs_dn[16];
    for (int j = 0; j < K; ++j) {
        const int64_t e = ids[j];
        if (e < 0) return false;
        const int64_t og = e * 2 * (int64_t)inter;
        const int64_t od = e * (int64_t)hidden;
        if (og + 2 * (int64_t)inter > gate_up.rows) return false;
        if (od + (int64_t)hidden > down.rows) return false;
        if (og > 0xffffffffll || od > 0xffffffffll) return false;
        offs_gu[j] = (uint32_t)og;
        offs_dn[j] = (uint32_t)od;
    }
    static thread_local duma::SharedBuffer gu;
    gu.assign((size_t)K * (size_t)inter, 0.f);
    if (!duma::metal::moe_gate_up_geglu_q4k(
            gate_up.data, x, gu.data(), (uint32_t)inter,
            (uint32_t)gate_up.cols, offs_gu, (uint32_t)K))
        return false;
    if (!duma::metal::moe_down_mix_q4_0(
            down.data, gu.data(), out, (uint32_t)hidden,
            (uint32_t)down.cols, offs_dn, weights, (uint32_t)K))
        return false;
    return true;
}

// 全 GPU MoE 路径（Metal）：router norm+gemv+top-k、专家 norm、
// gate_up+GEGLU、down+加权累加全部编码进当前 GPU 批处理，无 flush。
// scratch 用共享内存缓冲并 thread_local 复用。
bool moe_full_metal(const void*, const ops::MoeFullParams& p) {
    if (!p.gelu_gate || p.hidden <= 0 || p.inter <= 0) return false;
    if (p.n_experts <= 0 || p.n_experts > 1024 || p.top_k < 1 ||
        p.top_k > 16)
        return false;
    if (p.router->dtype != 12 || p.gate_up->dtype != 12 ||
        p.down->dtype != 9)
        return false;   // router/gate_up=q4_k, down=q4_0
    if (p.router->cols != p.hidden || p.router->rows != p.n_experts)
        return false;
    if (p.gate_up->cols != p.hidden || p.down->cols != p.inter) return false;
    if ((int64_t)p.n_experts * 2 * (int64_t)p.inter > p.gate_up->rows)
        return false;
    if ((int64_t)p.n_experts * (int64_t)p.hidden > p.down->rows) return false;
    static thread_local duma::SharedBuffer rtmp, logits, xin, gu, idx, wts;
    rtmp.assign((size_t)p.hidden, 0.f);
    logits.assign((size_t)p.n_experts, 0.f);
    xin.assign((size_t)p.hidden, 0.f);
    gu.assign((size_t)p.top_k * (size_t)p.inter, 0.f);
    idx.assign(16, 0.f);
    wts.assign(16, 0.f);
    duma::metal::MoeArgs a;
    a.router_w = p.router->data;
    a.router_dtype = p.router->dtype;
    a.router_scale = p.router_scale;
    a.pre_norm_w = p.pre_norm_w;
    a.per_expert_scale = p.per_expert_scale;
    a.gate_up_w = p.gate_up->data;
    a.down_w = p.down->data;
    a.x = p.x;
    a.out = p.out;
    a.rtmp = rtmp.data();
    a.logits = logits.data();
    a.xin = xin.data();
    a.gu = gu.data();
    a.topk_idx = idx.data();
    a.topk_w = wts.data();
    a.hidden = (uint32_t)p.hidden;
    a.inter = (uint32_t)p.inter;
    a.n_experts = (uint32_t)p.n_experts;
    a.top_k = (uint32_t)p.top_k;
    a.eps = p.eps;
    return duma::metal::moe_router_gate_up_down(a);
}

}  // namespace

// ---- 中性接口 -------------------------------------------------------------
void note_backend_dtype(duma::BackendKind bk, uint32_t dtype) {
    if (bk == duma::BackendKind::Cpu) return;
    const duma::KernelTable& t = duma::KernelTable::instance();
    if (!t.gemv_available(bk, dtype))
        warn_gemv_fallback(bk, dtype, "后端能力表 gemv_dtypes 未声明");
    else if (bk == duma::BackendKind::Cuda && !duma::cuda::dtype_ok(dtype))
        warn_gemv_fallback(bk, dtype, "CUDA 内核未实现该 dtype");
}

bool gemv_dispatch(const Call& c, const WeightRef& w, const float* x,
                   float* y) {
    const duma::KernelTable& t = duma::KernelTable::instance();
    const duma::BackendKind bk = c.backend;
    note_backend_dtype(bk, w.dtype);
    if (bk == duma::BackendKind::Cuda &&
        t.gemv_available(bk, w.dtype) &&
        duma::cuda::gemv(w.dtype, w.data, x, y,
                         (uint32_t)w.rows, (uint32_t)w.cols))
        return true;
    if (bk == duma::BackendKind::Metal &&
        t.gemv_available(bk, w.dtype) &&
        w.rows <= 0xffffffff && w.cols <= 0xffffffff &&
        duma::metal::gemv_dtype(w.dtype, w.data, x, y,
                                (uint32_t)w.rows, (uint32_t)w.cols))
        return true;
    duma::flush_shared();         // CPU 读输入前先等挂起的 GPU 写完成
    c.host->host_gemv(w, x, y);   // CPU 参考路径
    return true;
}

bool ple_prepare_device(uint32_t dtype, const void* proj_w, const void* x_dev,
                        const void* pe_dev, void* u_dev,
                        const float* norm_w_dev, int hidden, int ple_dim,
                        int n_layers, float eps, float pe_scale,
                        float inv_sqrt_h) {
    return duma::cuda::ple_prepare_dev(
        dtype, static_cast<const uint8_t*>(proj_w),
        static_cast<const float*>(x_dev), static_cast<const float*>(pe_dev),
        static_cast<float*>(u_dev), norm_w_dev, hidden, ple_dim, n_layers,
        eps, pe_scale, inv_sqrt_h);
}

void bind_moe_accel(duma::BackendKind bk, ops::MoeParams& mp) {
    if (bk != duma::BackendKind::Metal) return;
    mp.act_fn    = moe_act_metal;
    mp.axpy_fn   = moe_axpy_metal;
    mp.expert_fn = moe_expert_metal;
    mp.full_fn   = moe_full_metal;
}

// ---- 批量 prefill（hybrid 层栈）设备实现 ---------------------------------
// 与逐 token 图逐层数学一致：输入 RMSNorm（plus_one=true）→ 批量 GEMM
// 投影 → 逐 token attention / deltanet（顺序执行，KV cache / 递推状态
// 语义不变）→ 残差 → post norm → 批量 gate/up + swiglu_gu + down → 残差
// → final RMSNorm。整组命令编码进一次 begin_batch/end_batch。
namespace {

// Q4_K / Q6_K / Q8_K（gemm_kq 支持的全部 dtype），列宽须为 GEMM tile 整倍数。
bool kq_gemm_dtype_ok(const BatchGemmWeight& w) {
    if (w.data == nullptr || w.rows <= 0 || w.cols <= 0) return false;
    if (w.dtype != 12 && w.dtype != 14 && w.dtype != 15) return false;
    return (w.cols & 255) == 0;
}

}  // namespace

struct BatchPrefillOp {
    BatchPrefillDesc              desc;
    std::vector<BatchLayerDesc>   layers;
    duma::SharedBuffer b_x_, b_n1_, b_n2_, b_out_, b_act_, b_gate_, b_up_;
    duma::SharedBuffer b_q_, b_k_, b_v_, b_o_, b_qkv_;
    duma::SharedBuffer b_z_, b_a_, b_b_, b_dn_, b_fnorm_;
    std::vector<float> b_rope_;
};

BatchPrefillOp* batch_prefill_create(const BatchPrefillDesc& d) {
    if (!duma::metal::gemv_supported()) return nullptr;
    const int H = d.hidden_size, I = d.intermediate_size;
    const int NH = d.n_heads, NK = d.n_kv_heads, HD = d.head_dim;
    const int nv = d.lin_num_v_heads, nklin = d.lin_num_k_heads;
    const int dk = d.lin_key_dim, dv = d.lin_value_dim;
    if (H <= 0 || I <= 0 || d.n_layers <= 0 || d.layers == nullptr)
        return nullptr;
    if (HD <= 0 || (HD % 32) != 0 || HD > 512) return nullptr;
    if (NH <= 0 || NK <= 0 || (NH % NK) != 0) return nullptr;
    if (dk <= 0 || dk > 128 || dv <= 0 || dv > 128) return nullptr;
    if (nv <= 0 || nklin <= 0 || (nv % nklin) != 0) return nullptr;
    for (int li = 0; li < d.n_layers; ++li) {
        const BatchLayerDesc& L = d.layers[li];
        if (!kq_gemm_dtype_ok(L.gate_proj) || !kq_gemm_dtype_ok(L.up_proj) ||
            !kq_gemm_dtype_ok(L.down_proj))
            return nullptr;
        if (L.full_attn) {
            if (!kq_gemm_dtype_ok(L.q_proj) || !kq_gemm_dtype_ok(L.k_proj) ||
                !kq_gemm_dtype_ok(L.v_proj) || !kq_gemm_dtype_ok(L.o_proj))
                return nullptr;
            if (L.q_norm == nullptr || L.k_norm == nullptr ||
                L.k_cache == nullptr || L.v_cache == nullptr)
                return nullptr;
        } else {
            if (!kq_gemm_dtype_ok(L.in_qkv) || !kq_gemm_dtype_ok(L.in_z) ||
                !kq_gemm_dtype_ok(L.in_a) || !kq_gemm_dtype_ok(L.in_b) ||
                !kq_gemm_dtype_ok(L.out_proj))
                return nullptr;
            if (L.dn_state == nullptr || L.dn_conv_hist == nullptr ||
                L.conv_w == nullptr || L.a_log == nullptr ||
                L.dt_bias == nullptr || L.gnorm == nullptr)
                return nullptr;
        }
        if (L.input_ln == nullptr || L.post_ln == nullptr) return nullptr;
    }
    if (d.final_norm == nullptr) return nullptr;

    auto* op = new BatchPrefillOp();
    op->desc = d;
    op->layers.assign(d.layers, d.layers + d.n_layers);
    op->desc.layers = nullptr;   // 副本在 op->layers，避免悬空指针语义混淆
    const int C = 2 * nklin * dk + nv * dv;
    const size_t nb = (size_t)kBatchPrefillMaxTokens;
    op->b_x_.assign(nb * (size_t)H);
    op->b_n1_.assign(nb * (size_t)H);
    op->b_n2_.assign(nb * (size_t)H);
    op->b_out_.assign(nb * (size_t)H);
    op->b_fnorm_.assign(nb * (size_t)H);
    op->b_gate_.assign(nb * (size_t)I);
    op->b_up_.assign(nb * (size_t)I);
    op->b_act_.assign(nb * (size_t)I);
    op->b_q_.assign(nb * (size_t)NH * 2 * (size_t)HD);
    op->b_k_.assign(nb * (size_t)NK * (size_t)HD);
    op->b_v_.assign(nb * (size_t)NK * (size_t)HD);
    op->b_o_.assign(nb * (size_t)NH * (size_t)HD);
    op->b_qkv_.assign(nb * (size_t)C);
    op->b_z_.assign(nb * (size_t)nv * (size_t)dv);
    op->b_a_.assign(nb * (size_t)nv);
    op->b_b_.assign(nb * (size_t)nv);
    op->b_dn_.assign(nb * (size_t)nv * (size_t)dv);
    const int rot_dim =
        std::max(8, (int)((double)HD * d.rot_factor)) & ~7;
    const int half = std::min(rot_dim / 2, HD / 2);
    if (half <= 0) {
        delete op;
        return nullptr;
    }
    op->b_rope_.assign(nb * 2 * (size_t)half, 0.f);

    // 自检：编译 gemm_kq 管线并验证共享内存注册（失败禁用批量路径）
    const BatchGemmWeight& w0 = op->layers[0].gate_proj;
    if (w0.cols > (int64_t)H) {
        delete op;
        return nullptr;
    }
    const bool ok = duma::metal::gemm_dtype(
        w0.dtype, static_cast<const uint8_t*>(w0.data),
        op->b_n1_.data(), op->b_gate_.data(),
        (uint32_t)w0.rows, (uint32_t)w0.cols, 1);
    if (ok) duma::metal::flush();
    if (!ok) {
        delete op;
        return nullptr;
    }
    return op;
}

void batch_prefill_destroy(BatchPrefillOp* op) { delete op; }

float* batch_prefill_input(BatchPrefillOp* op) {
    return op ? op->b_x_.data() : nullptr;
}

const float* batch_prefill_out(const BatchPrefillOp* op) {
    return op ? op->b_fnorm_.data() : nullptr;
}

int64_t batch_prefill_scratch_bytes(const BatchPrefillOp* op) {
    if (!op) return 0;
    const int64_t elems =
        (int64_t)op->b_x_.size() + (int64_t)op->b_n1_.size() +
        (int64_t)op->b_n2_.size() + (int64_t)op->b_out_.size() +
        (int64_t)op->b_act_.size() + (int64_t)op->b_gate_.size() +
        (int64_t)op->b_up_.size() + (int64_t)op->b_q_.size() +
        (int64_t)op->b_k_.size() + (int64_t)op->b_v_.size() +
        (int64_t)op->b_o_.size() + (int64_t)op->b_qkv_.size() +
        (int64_t)op->b_z_.size() + (int64_t)op->b_a_.size() +
        (int64_t)op->b_b_.size() + (int64_t)op->b_dn_.size() +
        (int64_t)op->b_fnorm_.size();
    return elems * (int64_t)sizeof(float) +
           (int64_t)op->b_rope_.size() * (int64_t)sizeof(float);
}

bool batch_prefill_run(BatchPrefillOp* op, int m, int pos) {
    if (!op || m <= 0 || m > kBatchPrefillMaxTokens || pos < 0) return false;
    const BatchPrefillDesc& d = op->desc;
    const int H = d.hidden_size, I = d.intermediate_size;
    const int NH = d.n_heads, NK = d.n_kv_heads, HD = d.head_dim;
    const int nv = d.lin_num_v_heads, nklin = d.lin_num_k_heads;
    const int dk = d.lin_key_dim, dv = d.lin_value_dim;
    const int KW = d.lin_conv_kernel;
    const int C = 2 * nklin * dk + nv * dv;
    const int rot_dim =
        std::max(8, (int)((double)HD * d.rot_factor)) & ~7;
    const int half = std::min(rot_dim / 2, HD / 2);
    if (half <= 0) return false;
    const uint32_t M = (uint32_t)m;
    const float eps = (float)d.rms_eps;
    const float scale = 1.f / std::sqrt((float)HD);
    float* xp = op->b_x_.data();

    // 逐 token RoPE 表（独立指针 → attention_decode 的 rope 镜像互不覆盖）
    for (int t = 0; t < m; ++t) {
        float* rc = op->b_rope_.data() + (size_t)t * 2 * half;
        float* rs = rc + half;
        for (int j = 0; j < half; ++j)
            duma::ref::rope_angles((float)(pos + t), j, rot_dim,
                                   (float)d.rope_theta, rc[j], rs[j]);
    }

#define BCHECK(x)                                                         \
    do {                                                                  \
        if (!(x)) {                                                       \
            duma::metal::end_batch();                                     \
            return false;                                                 \
        }                                                                 \
    } while (0)

    duma::metal::begin_batch();
    auto gemm = [&](const BatchGemmWeight& W, const float* X, float* Y) {
        if (W.rows <= 0 || W.cols <= 0) return false;
        return duma::metal::gemm_dtype(
            W.dtype, static_cast<const uint8_t*>(W.data), X, Y,
            (uint32_t)W.rows, (uint32_t)W.cols, M);
    };
    for (int li = 0; li < (int)op->layers.size(); ++li) {
        const BatchLayerDesc& L = op->layers[(size_t)li];
        BCHECK(duma::metal::rmsnorm(xp, L.input_ln, op->b_n1_.data(), M,
                                    (uint32_t)H, eps, /*plus_one=*/true));
        if (L.full_attn) {
            BCHECK(gemm(L.q_proj, op->b_n1_.data(), op->b_q_.data()));
            BCHECK(gemm(L.k_proj, op->b_n1_.data(), op->b_k_.data()));
            BCHECK(gemm(L.v_proj, op->b_n1_.data(), op->b_v_.data()));
            const size_t qrow = (size_t)NH * 2 * HD;
            const size_t kvrow = (size_t)NK * HD;
            const size_t orow = (size_t)NH * HD;
            for (int t = 0; t < m; ++t) {
                duma::metal::AttnArgs a;
                a.qbuf = op->b_q_.data() + (size_t)t * qrow;
                a.kbuf = op->b_k_.data() + (size_t)t * kvrow;
                a.vbuf = op->b_v_.data() + (size_t)t * kvrow;
                a.out = op->b_o_.data() + (size_t)t * orow;
                a.k_cache = L.k_cache;
                a.v_cache = L.v_cache;
                a.q_norm_w = L.q_norm;
                a.k_norm_w = L.k_norm;
                a.rope_cos = op->b_rope_.data() + (size_t)t * 2 * half;
                a.rope_sin = a.rope_cos + half;
                a.NH = NH;
                a.NK = NK;
                a.HD = HD;
                a.half = half;
                a.scale = scale;
                a.eps = eps;
                a.q_gate = 1;
                a.plain_norm = 0;
                a.v_norm = 0;
                a.write_kv = 1;
                a.ctx_pos = pos + t;
                BCHECK(duma::metal::attention_decode(a));
            }
            BCHECK(gemm(L.o_proj, op->b_o_.data(), op->b_out_.data()));
        } else {
            BCHECK(gemm(L.in_qkv, op->b_n1_.data(), op->b_qkv_.data()));
            BCHECK(gemm(L.in_z, op->b_n1_.data(), op->b_z_.data()));
            BCHECK(gemm(L.in_a, op->b_n1_.data(), op->b_a_.data()));
            BCHECK(gemm(L.in_b, op->b_n1_.data(), op->b_b_.data()));
            for (int t = 0; t < m; ++t) {
                duma::metal::DeltaNetArgs a;
                a.qkv_in = op->b_qkv_.data() + (size_t)t * C;
                a.z = op->b_z_.data() + (size_t)t * (size_t)nv * dv;
                a.a = op->b_a_.data() + (size_t)t * nv;
                a.b = op->b_b_.data() + (size_t)t * nv;
                a.out = op->b_dn_.data() + (size_t)t * (size_t)nv * dv;
                a.dn_state = L.dn_state;
                a.dn_conv_hist = L.dn_conv_hist;
                a.conv_w = L.conv_w;
                a.a_log = L.a_log;
                a.dt_bias = L.dt_bias;
                a.gnorm = L.gnorm;
                a.nk = nklin;
                a.nv = nv;
                a.dk = dk;
                a.dv = dv;
                a.kw = KW;
                a.eps = eps;
                a.a_off = 0;
                a.b_off = 0;
                a.z_sigmoid = d.lin_gate_sigmoid ? 1 : 0;
                BCHECK(duma::metal::deltanet_step(a));
            }
            BCHECK(gemm(L.out_proj, op->b_dn_.data(), op->b_out_.data()));
        }
        BCHECK(duma::metal::residual_add(xp, op->b_out_.data(),
                                         M * (uint32_t)H));
        BCHECK(duma::metal::rmsnorm(xp, L.post_ln, op->b_n2_.data(), M,
                                    (uint32_t)H, eps, true));
        BCHECK(gemm(L.gate_proj, op->b_n2_.data(), op->b_gate_.data()));
        BCHECK(gemm(L.up_proj, op->b_n2_.data(), op->b_up_.data()));
        BCHECK(duma::metal::swiglu_gu(op->b_gate_.data(), op->b_up_.data(),
                                      op->b_act_.data(), M * (uint32_t)I));
        BCHECK(gemm(L.down_proj, op->b_act_.data(), op->b_out_.data()));
        BCHECK(duma::metal::residual_add(xp, op->b_out_.data(),
                                         M * (uint32_t)H));
    }
    BCHECK(duma::metal::rmsnorm(xp, d.final_norm, op->b_fnorm_.data(), M,
                                (uint32_t)H, eps, true));
    duma::metal::end_batch();
#undef BCHECK
    return true;
}

}  // namespace kernels
}  // namespace lhm
