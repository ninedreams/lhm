// 通用模型算子库 —— CPU host kernel 实现。
//
// 数学实现已唯一化到 L0 duma::ref（duma/include/duma/reference_ops.h），
// 与 duma/src/cpu/ops_cpu.cpp 的 OpCode 参考 kernel 同源，作为跨后端数值
// golden。本文件只保留：形状/别名约定、调用方传入的 ThreadPool 分片、以及
// 模型级 fused kernel（attention_decode / deltanet_step）的组合逻辑。
#include "models/ops/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace lhm {
namespace ops {

// ---------------------------------------------------------------------------
// 归一化 / 残差 / SwiGLU / RoPE：薄封装，数学全在 duma::ref
// ---------------------------------------------------------------------------

void rmsnorm_eps(const float* x, const float* w, int n, float eps,
                 float* out) {
    duma::ref::rmsnorm_eps(x, w, n, eps, out);
}

void rmsnorm_gated(const float* x, const float* w, int n, float eps,
                   float* out) {
    duma::ref::rmsnorm_gated(x, w, n, eps, out);
}

void l2norm(const float* x, int n, float* out) {
    duma::ref::l2norm_row(x, n, out);
}

void residual_add(float* dst, const float* src, int n) {
    duma::ref::residual_add(dst, src, n);
}

void swiglu(float* gu, int64_t inter, ThreadPool& tp) {
    // gu 布局：[gate(0:I) | up(I:2I)]，原地写回 gate 段
    // inter < 8192 时串行（线程调度开销 > 收益）
    if (inter < 8192) {
        duma::ref::swiglu_chunk(gu, inter, 0, inter);
        return;
    }
    tp.parallel_chunks((int)std::min<int64_t>(tp.num_workers(), inter),
                       inter, [&](int64_t d0, int64_t d1) {
                           duma::ref::swiglu_chunk(gu, inter, d0, d1);
                       });
}

void rope_tables(int p, int half, int rot_dim, float rope_theta,
                 float* cos_out, float* sin_out) {
    duma::ref::rope_tables(p, half, rot_dim, rope_theta, cos_out, sin_out);
}

void rope_apply(float* x, int HD, int half, const float* cos,
                const float* sin) {
    (void)HD;
    duma::ref::rope_apply(x, half, cos, sin);
}

// ---------------------------------------------------------------------------
// Attention Decode
// ---------------------------------------------------------------------------

void attention_decode(const AttnDecodeParams& p, const float* qbuf,
                      const float* kbuf, const float* vbuf, float* out,
                      int ctx_pos, const float* rope_cos,
                      const float* rope_sin, ThreadPool& tp) {
    const int NH = p.NH, NK = p.NK, HD = p.HD, half = p.half;
    const int grp = NH / NK;
    const int T = ctx_pos + 1;
    const int64_t kvstride = (int64_t)NK * HD;

    // k/v 入 cache（k 过 k_norm + rope；v 原样）
    float* kc = p.k_cache + (size_t)ctx_pos * kvstride;
    float* vc = p.v_cache + (size_t)ctx_pos * kvstride;
    for (int j = 0; j < NK; ++j) {
        rmsnorm_eps(kbuf + (size_t)j * HD, p.k_norm_w, HD, p.eps,
                    kc + (size_t)j * HD);
        std::memcpy(vc + (size_t)j * HD, vbuf + (size_t)j * HD,
                    sizeof(float) * (size_t)HD);
        rope_apply(kc + (size_t)j * HD, HD, half, rope_cos, rope_sin);
    }

    // attention（causal：只看 [0, pos]）：NH 个 head 相互独立，逐 head 并行
    tp.parallel_chunks((int)std::min<int64_t>(tp.num_workers(), NH),
                       NH, [&](int64_t i0, int64_t i1) {
        static thread_local std::vector<float> scores;
        if (scores.size() < (size_t)T) scores.resize((size_t)T);
        for (int64_t i = i0; i < i1; ++i) {
            const int gidx = (int)i / grp;
            float qh[kMaxHeadDim];  // HD <= kMaxHeadDim（init 校验）
            rmsnorm_eps(qbuf + (size_t)i * 2 * HD, p.q_norm_w, HD, p.eps,
                        qh);
            const float* gate = qbuf + (size_t)i * 2 * HD + HD;
            rope_apply(qh, HD, half, rope_cos, rope_sin);
            const float* Krow = p.k_cache + (size_t)gidx * HD;
            const float* Vrow = p.v_cache + (size_t)gidx * HD;
            for (int t = 0; t < T; ++t)
                scores[(size_t)t] =
                    dot_f32(qh, Krow + (size_t)t * kvstride, HD) * p.scale;
            // softmax 与 L0 参考 kernel 同源（duma::ref::softmax_row）
            duma::ref::softmax_row(scores.data(), T, scores.data());
            // o = Σ probs * v ; * sigmoid(gate)
            float oh[kMaxHeadDim];
            for (int d = 0; d < HD; ++d) oh[d] = 0.f;
            for (int t = 0; t < T; ++t) {
                const float wgt = scores[(size_t)t];
                if (wgt <= 0.f) continue;
                const float* vt = Vrow + (size_t)t * kvstride;
                for (int d = 0; d < HD; ++d) oh[d] += wgt * vt[d];
            }
            for (int d = 0; d < HD; ++d)
                out[(size_t)i * HD + d] = oh[d] / (1.f + std::exp(-gate[d]));
        }
    });
}

// ---------------------------------------------------------------------------
// DeltaNet Step
// ---------------------------------------------------------------------------

void deltanet_step(const DeltaNetParams& p, float* qkv_in, const float* z,
                   const float* a, const float* b, float* out,
                   ThreadPool& tp) {
    const int nklin = p.nk, nv = p.nv, dk = p.dk, dv = p.dv, KW = p.kw;
    const int C = 2 * nklin * dk + nv * dv;
    const int rep = nv / nklin;

    // 深度可分离因果卷积 + silu（无 bias）
    {
        // 先保存卷积输入（更新历史要用原始输入）
        std::vector<float> cur(C);
        std::memcpy(cur.data(), qkv_in, sizeof(float) * (size_t)C);
        float* hist = p.dn_conv_hist;
        const int hist_rows = KW - 1;
        for (int ch = 0; ch < C; ++ch) {
            float acc = 0.f;
            for (int j = 0; j < hist_rows; ++j)
                acc += p.conv_w[(size_t)ch * KW + j] * hist[(size_t)j * C + ch];
            acc += p.conv_w[(size_t)ch * KW + KW - 1] * cur[(size_t)ch];
            qkv_in[(size_t)ch] = silu(acc);
        }
        // shift 历史：丢最老，append 当前输入
        for (int j = 0; j + 1 < hist_rows; ++j)
            std::memcpy(hist + (size_t)j * C, hist + (size_t)(j + 1) * C,
                        sizeof(float) * (size_t)C);
        if (hist_rows > 0)
            std::memcpy(hist + (size_t)(hist_rows - 1) * C, cur.data(),
                        sizeof(float) * (size_t)C);
    }

    const float* q = qkv_in;                   // (nklin*dk)
    const float* k = qkv_in + nklin * dk;      // (nklin*dk)
    const float* v = qkv_in + 2 * nklin * dk;  // (nv*dv)
    float* S = p.dn_state;                     // (nv, dk, dv)
    const float qscale = 1.f / std::sqrt((float)dk);

    // 每 v-head 一步 recurrent gated delta rule：nv 个 v-head 相互独立
    tp.parallel_chunks((int)std::min<int64_t>(tp.num_workers(), nv),
                       nv, [&](int64_t i0, int64_t i1) {
        for (int64_t ii = i0; ii < i1; ++ii) {
            const int i = (int)ii;
            const int kh = i / rep;
            float qh[kMaxLinHeadDim], khv[kMaxLinHeadDim];  // dk <= kMaxLinHeadDim
            l2norm(q + (size_t)kh * dk, dk, qh);
            l2norm(k + (size_t)kh * dk, dk, khv);
            for (int d = 0; d < dk; ++d) qh[d] *= qscale;

            const float beta = 1.f / (1.f + std::exp(-b[(size_t)i]));
            const float g = -std::exp(p.a_log[(size_t)i]) *
                            softplus(a[(size_t)i] + p.dt_bias[(size_t)i]);

            float* Si = S + (size_t)i * dk * dv;
            const float* vi = v + (size_t)i * dv;
            const float decay = std::exp(g);
            // HF 顺序：先 S <- decay*S，再 u = (v - S^T k)*beta，S += k u^T
            for (int e = 0; e < dk; ++e) {
                float* row = Si + (size_t)e * dv;
                for (int d = 0; d < dv; ++d) row[d] *= decay;
            }
            float u[kMaxLinHeadDim];  // dv <= kMaxLinHeadDim
            for (int d = 0; d < dv; ++d) {
                float acc = 0.f;
                for (int e = 0; e < dk; ++e)
                    acc += Si[(size_t)e * dv + d] * khv[e];
                u[d] = (vi[d] - acc) * beta;
            }
            for (int e = 0; e < dk; ++e) {
                float* row = Si + (size_t)e * dv;
                const float ke = khv[e];
                for (int d = 0; d < dv; ++d) row[d] += ke * u[d];
            }
            // gated rmsnorm：rmsnorm(o_h) * w * silu(z_h)
            float oh[kMaxLinHeadDim];
            for (int d = 0; d < dv; ++d) {
                float acc = 0.f;
                for (int e = 0; e < dk; ++e)
                    acc += Si[(size_t)e * dv + d] * qh[e];
                oh[d] = acc;
            }
            float* oi = out + (size_t)i * dv;
            rmsnorm_gated(oh, p.gnorm, dv, p.eps, oi);
            for (int d = 0; d < dv; ++d)
                oi[d] *= silu(z[(size_t)i * dv + d]);
        }
    });
}

} // namespace ops
} // namespace lhm
