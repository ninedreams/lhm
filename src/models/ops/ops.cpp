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
    const int qstride = HD * (p.q_gate ? 2 : 1);
    // 可见窗口：[lo, T)
    const int lo = p.window > 0 ? std::max(0, T - p.window) : 0;
    const int len = T - lo;

    // k/v 入 cache（k 过 k_norm + rope；v 原样或过无权 RMSNorm）
    if (p.write_kv) {
        float* kc = p.k_cache + (size_t)ctx_pos * kvstride;
        float* vc = p.v_cache + (size_t)ctx_pos * kvstride;
        for (int j = 0; j < NK; ++j) {
            float* kj = kc + (size_t)j * HD;
            const float* kin = kbuf + (size_t)j * HD;
            if (p.plain_norm)
                duma::ref::rmsnorm_gated(kin, p.k_norm_w, HD, p.eps, kj);
            else
                rmsnorm_eps(kin, p.k_norm_w, HD, p.eps, kj);
            const float* vj = vbuf + (size_t)j * HD;
            float* vj_out = vc + (size_t)j * HD;
            if (p.v_norm)
                duma::ref::rmsnorm_plain(vj, HD, p.eps, vj_out);
            else
                std::memcpy(vj_out, vj, sizeof(float) * (size_t)HD);
            rope_apply(kj, HD, half, rope_cos, rope_sin);
        }
    }

    // attention（causal：只看 [lo, pos]）：NH 个 head 相互独立，逐 head 并行
    tp.parallel_chunks((int)std::min<int64_t>(tp.num_workers(), NH),
                       NH, [&](int64_t i0, int64_t i1) {
        static thread_local std::vector<float> scores, qh, oh;
        scores.assign((size_t)len, 0.f);
        qh.assign((size_t)HD, 0.f);
        oh.assign((size_t)HD, 0.f);
        for (int64_t i = i0; i < i1; ++i) {
            const int gidx = (int)i / grp;
            const float* qsrc = qbuf + (size_t)i * qstride;
            if (p.plain_norm)
                duma::ref::rmsnorm_gated(qsrc, p.q_norm_w, HD, p.eps,
                                         qh.data());
            else
                rmsnorm_eps(qsrc, p.q_norm_w, HD, p.eps, qh.data());
            rope_apply(qh.data(), HD, half, rope_cos, rope_sin);
            const float* Krow = p.k_cache + (size_t)gidx * HD;
            const float* Vrow = p.v_cache + (size_t)gidx * HD;
            for (int t = lo; t < T; ++t) {
                float sc = dot_f32(qh.data(),
                                   Krow + (size_t)t * kvstride, HD) * p.scale;
                sc = duma::ref::softcap(sc, p.softcap);
                scores[(size_t)(t - lo)] = sc;
            }
            // softmax 与 L0 参考 kernel 同源（duma::ref::softmax_row）
            duma::ref::softmax_row(scores.data(), len, scores.data());
            // o = Σ probs * v
            std::fill(oh.begin(), oh.end(), 0.f);
            for (int t = lo; t < T; ++t) {
                const float wgt = scores[(size_t)(t - lo)];
                if (wgt <= 0.f) continue;
                const float* vt = Vrow + (size_t)t * kvstride;
                for (int d = 0; d < HD; ++d) oh[(size_t)d] += wgt * vt[d];
            }
            float* oi = out + (size_t)i * HD;
            if (p.q_gate) {
                // gated attention：o *= sigmoid(gate)
                const float* gate = qsrc + HD;
                for (int d = 0; d < HD; ++d)
                    oi[d] = oh[(size_t)d] / duma::ref::sigmoid_denom(gate[d]);
            } else if (p.out_gate) {
                // Muse Glimmer：独立 gate 投影的 sigmoid 输出门
                const float* gate = p.out_gate + (size_t)i * HD;
                for (int d = 0; d < HD; ++d)
                    oi[d] = oh[(size_t)d] / duma::ref::sigmoid_denom(gate[d]);
            } else {
                std::memcpy(oi, oh.data(), sizeof(float) * (size_t)HD);
            }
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

            const float beta =
                duma::ref::sigmoid(b[(size_t)p.b_off + i]);
            const float g = -std::exp(p.a_log[(size_t)i]) *
                            softplus(a[(size_t)p.a_off + i] +
                                     p.dt_bias[(size_t)i]);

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
            const float* zi = z + (size_t)i * dv;
            for (int d = 0; d < dv; ++d) {
                const float zv = zi[d];
                oi[d] *= p.z_sigmoid ? duma::ref::sigmoid(zv)
                                     : silu(zv);
            }
        }
    });
}


// ---------------------------------------------------------------------------
// GeGLU / Scale（Gemma4）
// ---------------------------------------------------------------------------

void geglu(float* out, const float* a, const float* b, int64_t n,
           int64_t off_b, ThreadPool& tp) {
    tp.parallel_chunks((int)std::min<int64_t>(tp.num_workers(), 8), n,
                       [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i)
            out[i] = gelu_tanh(a[i]) * b[off_b + i];
    });
}

void scale(float* x, int64_t n, float s) {
    for (int64_t i = 0; i < n; ++i) x[i] *= s;
}

// ---------------------------------------------------------------------------
// Gemma4 PLE 预计算
// ---------------------------------------------------------------------------

void ple_prepare(const PlePrepParams& p, const float* x, const float* pe,
                 float* u, const kernels::Host& host) {
    host.host_gemv(*p.proj, x, u);
    // per-layer：rmsnorm(plain) 后与 per-layer embedding 融合
    const float inv_sqrt2 = 0.70710678118654752f;
    for (int l = 0; l < p.n_layers; ++l) {
        float* ul = u + (size_t)l * p.ple_dim;
        std::vector<float> tmp((size_t)p.ple_dim);
        for (int i = 0; i < p.ple_dim; ++i) tmp[(size_t)i] = ul[i] * p.inv_sqrt_h;
        duma::ref::rmsnorm_gated(tmp.data(), p.norm_w, p.ple_dim, p.eps, ul);
        const float* pel = pe + (size_t)l * p.ple_dim;
        for (int i = 0; i < p.ple_dim; ++i)
            ul[i] = (ul[i] + p.pe_scale * pel[i]) * inv_sqrt2;
    }
}

// ---------------------------------------------------------------------------
// Qwen4：超连接
// ---------------------------------------------------------------------------

void hc_mix(const HcParams& p, const float* res, float* mixed,
            float* inject_w, const kernels::Host& host, ThreadPool& tp) {
    const int H = p.hidden, hc = p.hc;
    const int64_t hh = (int64_t)H * hc;
    const float inv_hc = 1.f / (float)hc;
    // grouped RMSNorm：逐流归一（每流在 hidden 上），(1+w) gamma；
    // 流块布局 res[s*H + i]（llama.cpp [n_embd, hc] 内存序）
    std::vector<float> xn((size_t)hh);
    for (int s = 0; s < hc; ++s) {
        const float* xs = res + (size_t)s * H;
        float* xo = xn.data() + (size_t)s * H;
        float ss = 0.f;
        for (int i = 0; i < H; ++i) ss += xs[i] * xs[i];
        const float inv = 1.f / std::sqrt(ss / (float)H + p.eps);
        const float* w = p.norm_w + (size_t)s * H;
        for (int i = 0; i < H; ++i) xo[i] = xs[i] * inv * (1.f + w[i]);
    }

    std::vector<float> lo((size_t)p.low_rank);
    host.host_gemv(*p.down, xn.data(), lo.data());
    for (auto& v : lo) v = silu(v * inv_hc);
    std::vector<float> gate((size_t)hh);
    host.host_gemv(*p.up, lo.data(), gate.data());

    tp.parallel_chunks((int)std::min<int64_t>(tp.num_workers(), 8), H,
                       [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) {
            float acc = 0.f;
            for (int s = 0; s < hc; ++s) {
                const int64_t id = (int64_t)s * H + i;
                acc += xn[(size_t)id] /
                       duma::ref::sigmoid_denom(gate[(size_t)id]);
            }
            mixed[i] = acc * inv_hc;
        }
    });
    if (inject_w == nullptr) return;
    if (p.inject != nullptr) {
        std::vector<float> inj((size_t)p.hc);
        host.host_gemv(*p.inject, xn.data(), inj.data());
        for (int s2 = 0; s2 < p.hc; ++s2)
            inject_w[s2] =
                2.f / duma::ref::sigmoid_denom(inj[(size_t)s2] * inv_hc);
    } else {
        for (int s2 = 0; s2 < p.hc; ++s2) inject_w[s2] = 1.f;
    }
}

void hc_combine(const HcParams& p, float* res, const float* block,
                const float* inject_w, ThreadPool& tp) {
    const int H = p.hidden, hc = p.hc;
    tp.parallel_chunks((int)std::min<int64_t>(tp.num_workers(), 8), H,
                       [&](int64_t i0, int64_t i1) {
        for (int s = 0; s < hc; ++s) {
            float* rs = res + (size_t)s * H;
            const float w = inject_w[s];
            for (int64_t i = i0; i < i1; ++i) rs[i] += block[i] * w;
        }
    });
}

// ---------------------------------------------------------------------------
// Qwen4：MoE FFN
// ---------------------------------------------------------------------------

void moe_ffn(const MoeParams& p, const float* x, float* out,
             const kernels::Host& host, ThreadPool& tp) {
    const int E = p.n_experts;
    const int K = std::min(p.top_k, E);
    const int64_t I = p.inter;

    // 全 GPU 路径（Metal）：router+top-k+专家门控+down 加权累加一次编排，
    // 无 CPU 往返/无 flush；成功后整层 MoE 结束（Gemma4 无 shared 分支）。
    if (p.full_fn != nullptr && p.router != nullptr && p.gate_up != nullptr &&
        p.down != nullptr && p.router_scale != nullptr &&
        p.pre_norm_w != nullptr && p.per_expert_scale != nullptr &&
        p.gelu_gate && p.sh_down == nullptr && K <= 16) {
        MoeFullParams fp;
        fp.router = p.router;
        fp.gate_up = p.gate_up;
        fp.down = p.down;
        fp.router_scale = p.router_scale;
        fp.pre_norm_w = p.pre_norm_w;
        fp.per_expert_scale = p.per_expert_scale;
        fp.x = x;
        fp.out = out;
        fp.hidden = p.hidden;
        fp.inter = (int)I;
        fp.n_experts = E;
        fp.top_k = K;
        fp.eps = p.eps;
        fp.gelu_gate = p.gelu_gate;
        if (p.full_fn(p.gemv_ctx, fp)) return;
    }

    // 上面的全 GPU 路径失败（或无该路径）时，下面立刻会在 CPU 上读取 x /
    // 写临时缓冲：先排空挂起的 Metal 批处理，保证输入已被 GPU 写好。
    duma::flush_shared();

    // Gemma4：router 输入先过无权重 RMSNorm * 1/sqrt(H) * router.scale
    //（Qwen4 router_scale == nullptr，直接用 x）。
    // rtmp/probs 用 FBuf：注册 Metal 共享内存，router 投影可走后端 gemv。
    static thread_local FBuf rtmp, probs;
    const float* rinput = x;
    if (p.router_scale != nullptr) {
        rtmp.assign((size_t)p.hidden, 0.f);
        duma::ref::rmsnorm_plain(x, p.hidden, p.eps, rtmp.data());
        for (int i = 0; i < p.hidden; ++i)
            rtmp[(size_t)i] *= p.router_inv_sqrt * p.router_scale[i];
        rinput = rtmp.data();
    }
    probs.assign((size_t)E, 0.f);
    if (p.gemv_fn != nullptr) {
        p.gemv_fn(p.gemv_ctx, *p.router, rinput, probs.data());
        duma::flush_shared();   // CPU 读 router 输出前等 GPU 完成
    } else {
        host.host_gemv(*p.router, rinput, probs.data());
    }
    duma::ref::softmax_row(probs.data(), E, probs.data());

    std::vector<int> order((size_t)E);
    for (int i = 0; i < E; ++i) order[(size_t)i] = i;
    std::partial_sort(order.begin(), order.begin() + K, order.end(),
                      [&](int a, int b) {
                          return probs[(size_t)a] > probs[(size_t)b];
                      });
    float wsum = 0.f;
    for (int j = 0; j < K; ++j) wsum += probs[(size_t)order[(size_t)j]];
    if (wsum <= 0.f) wsum = 1.f;

    // 专家输入先过 plain RMSNorm(x, pre_norm_w)（无 = 直接用 x）。
    // xin 用 FBuf：页对齐并注册 Metal 共享内存，供 GPU gemv 直接读。
    static thread_local FBuf xin;
    const float* ex_in = x;
    if (p.pre_norm_w != nullptr) {
        xin.assign((size_t)p.hidden, 0.f);
        duma::ref::rmsnorm_gated(x, p.pre_norm_w, p.hidden, p.eps, xin.data());
        ex_in = xin.data();
    }

    // 专家 down_proj 每专家行数 = down.rows / n_experts（真实 HF 为 H，
    // 即 (n_expert, H, ffn) 布局；不能按 ffn 切行）
    const int64_t dn_rows = p.down->rows / E;
    const bool batch_cb = p.gemv_fn != nullptr && p.gate_up != nullptr;

    // 融合专家路径（Metal）：K <= 16 且 gelu_gate 时一次完成 gate_up +
    // GELU + down + 加权累加，整层 MoE 只剩 router 处的 1 次 flush。
    bool experts_done = false;
    if (p.expert_fn != nullptr && p.gate_up != nullptr && p.down != nullptr &&
        p.gelu_gate && K <= 16) {
        int ids[16];
        float wts[16];
        for (int j = 0; j < K; ++j) {
            const int e = order[(size_t)j];
            ids[j] = e;
            float w = probs[(size_t)e] / wsum;
            if (p.per_expert_scale != nullptr)
                w *= p.per_expert_scale[e];
            wts[j] = w;
        }
        experts_done = p.expert_fn(p.gemv_ctx, *p.gate_up, *p.down, ex_in,
                                   p.hidden, (int)I, K, ids, wts, out);
    }

    if (experts_done) {
        // out 已由 GPU 融合内核覆盖写（挂起在批处理中，无需 flush）
    } else if (batch_cb) {
        // 后端批处理：K 个专家的 gate_up 投影连续编码，Metal 下激活与加权
        // 累加也在 GPU 上完成（act_fn / axpy_fn），整层 MoE 无 CPU 往返、
        // 不产生 flush；回调不可用时 flush 后回退 CPU 路径。
        static thread_local FBuf gu_all, eo_all;
        const size_t gu_e = (size_t)2 * I;
        gu_all.assign((size_t)K * gu_e, 0.f);
        for (int j = 0; j < K; ++j) {
            const int e = order[(size_t)j];
            const WeightRef ww =
                host.host_wmat_rows(*p.gate_up, (int64_t)e * 2 * I, 2 * I);
            p.gemv_fn(p.gemv_ctx, ww, ex_in,
                      gu_all.data() + (size_t)j * gu_e);
        }
        bool act_gpu = false;
        if (p.act_fn != nullptr) {
            act_gpu = true;
            for (int j = 0; j < K; ++j) {
                if (!p.act_fn(p.gemv_ctx, gu_all.data() + (size_t)j * gu_e,
                              (int)I, p.gelu_gate)) {
                    act_gpu = false;
                    break;
                }
            }
        }
        if (!act_gpu) {
            duma::flush_shared();   // CPU 读 gate_up 结果前等 GPU 完成
            for (int j = 0; j < K; ++j) {
                float* gu = gu_all.data() + (size_t)j * gu_e;
                if (p.gelu_gate) {
                    for (int64_t i = 0; i < I; ++i)
                        gu[i] = duma::ref::gelu_tanh(gu[i]) * gu[I + i];
                } else {
                    duma::ref::swiglu_chunk(gu, I, 0, I);
                }
            }
        }
        eo_all.assign((size_t)K * (size_t)p.hidden, 0.f);
        for (int j = 0; j < K; ++j) {
            const int e = order[(size_t)j];
            const WeightRef ww =
                host.host_wmat_rows(*p.down, (int64_t)e * dn_rows, dn_rows);
            p.gemv_fn(p.gemv_ctx, ww, gu_all.data() + (size_t)j * gu_e,
                      eo_all.data() + (size_t)j * (size_t)p.hidden);
        }
        bool acc_gpu = false;
        if (p.axpy_fn != nullptr) {
            acc_gpu = true;
            for (int j = 0; j < K; ++j) {
                const int e = order[(size_t)j];
                float w = probs[(size_t)e] / wsum;
                if (p.per_expert_scale != nullptr)
                    w *= p.per_expert_scale[e];
                if (!p.axpy_fn(p.gemv_ctx, out,
                               eo_all.data() + (size_t)j * (size_t)p.hidden,
                               p.hidden, w, j == 0)) {
                    acc_gpu = false;
                    break;
                }
            }
        }
        if (!acc_gpu) {
            duma::flush_shared();   // CPU 读 down 结果前等 GPU 完成
            std::fill(out, out + p.hidden, 0.f);
            for (int j = 0; j < K; ++j) {
                const int e = order[(size_t)j];
                float w = probs[(size_t)e] / wsum;
                if (p.per_expert_scale != nullptr)
                    w *= p.per_expert_scale[e];
                const float* eo =
                    eo_all.data() + (size_t)j * (size_t)p.hidden;
                for (int i = 0; i < p.hidden; ++i) out[i] += w * eo[i];
            }
        }
    } else {
        std::fill(out, out + p.hidden, 0.f);
        std::vector<float> gu((size_t)2 * I), eout((size_t)p.hidden);
        for (int j = 0; j < K; ++j) {
            const int e = order[(size_t)j];
            float w = probs[(size_t)e] / wsum;
            if (p.per_expert_scale != nullptr)
                w *= p.per_expert_scale[e];
            std::fill(gu.begin(), gu.end(), 0.f);
            if (p.gate_up != nullptr) {
                host.host_gemv(
                    host.host_wmat_rows(*p.gate_up, (int64_t)e * 2 * I, 2 * I),
                    ex_in, gu.data());
            } else {
                host.host_gemv2(host.host_wmat_rows(*p.gate, (int64_t)e * I, I),
                                host.host_wmat_rows(*p.up, (int64_t)e * I, I),
                                ex_in, gu.data(), gu.data() + I);
            }
            if (p.gelu_gate) {
                for (int64_t i = 0; i < I; ++i)
                    gu[(size_t)i] =
                        duma::ref::gelu_tanh(gu[(size_t)i]) * gu[(size_t)(I + i)];
            } else {
                duma::ref::swiglu_chunk(gu.data(), I, 0, I);
            }
            std::fill(eout.begin(), eout.end(), 0.f);
            host.host_gemv(host.host_wmat_rows(*p.down, (int64_t)e * dn_rows,
                                               dn_rows),
                           gu.data(), eout.data());
            for (int i = 0; i < p.hidden; ++i) out[i] += w * eout[(size_t)i];
        }
    }

    // shared expert：SwiGLU 输出乘 sigmoid(shared_expert_gate · x)
    // （Gemma4 的共享分支是独立 dense MLP + 独立 norm，不走这里）
    if (p.sh_down != nullptr) {
        const int64_t SH = p.sh_gate_up != nullptr ? p.sh_gate_up->rows / 2
                                                   : p.sh_gate->rows;
        std::vector<float> sgu((size_t)2 * SH, 0.f);
        if (p.sh_gate_up != nullptr) {
            host.host_gemv(*p.sh_gate_up, x, sgu.data());
        } else {
            host.host_gemv2(*p.sh_gate, *p.sh_up, x, sgu.data(),
                            sgu.data() + SH);
        }
        duma::ref::swiglu_chunk(sgu.data(), SH, 0, SH);
        std::vector<float> sout((size_t)p.hidden, 0.f);
        host.host_gemv(*p.sh_down, sgu.data(), sout.data());
        float gsc = dot_f32(p.sh_gate_v, x, p.hidden);
        gsc = duma::ref::sigmoid(gsc);
        tp.parallel_chunks((int)std::min<int64_t>(tp.num_workers(), 8),
                           p.hidden, [&](int64_t i0, int64_t i1) {
                               for (int64_t i = i0; i < i1; ++i)
                                   out[i] += sout[(size_t)i] * gsc;
                           });
    }
}

// ---------------------------------------------------------------------------
// Qwen4：PLE 单层
// ---------------------------------------------------------------------------

void ple_step(const PleStepParams& q, float* res, const float* emb,
              const kernels::Host& host, ThreadPool& tp) {
    const int H = q.hidden, hc = q.hc;
    const int64_t CH = (int64_t)H * hc;
    const float inv_sqrt_h = 1.f / std::sqrt((float)H);
    const float eps = q.eps;

    // 流块布局：流 s 的 hidden 段为 [s*H, (s+1)*H)
    std::vector<float> key((size_t)CH, 0.f), val((size_t)H, 0.f);
    host.host_gemv(*q.key, emb, key.data());
    host.host_gemv(*q.value, emb, val.data());

    std::vector<float> gated((size_t)CH, 0.f), nbuf((size_t)CH, 0.f);
    std::vector<float> kn((size_t)H), qn((size_t)H);
    for (int s = 0; s < hc; ++s) {
        const float* ks = key.data() + (size_t)s * H;
        const float* rs = res + (size_t)s * H;
        float ss = 0.f;
        for (int i = 0; i < H; ++i) ss += ks[i] * ks[i];
        const float invk = 1.f / std::sqrt(ss / (float)H + eps);
        for (int i = 0; i < H; ++i)
            kn[(size_t)i] = ks[i] * invk * q.norm_key[(size_t)s * H + i];
        ss = 0.f;
        for (int i = 0; i < H; ++i) ss += rs[i] * rs[i];
        const float invq = 1.f / std::sqrt(ss / (float)H + eps);
        for (int i = 0; i < H; ++i)
            qn[(size_t)i] = rs[i] * invq * q.norm_query[(size_t)s * H + i];
        float dot = 0.f;
        for (int i = 0; i < H; ++i) dot += kn[(size_t)i] * qn[(size_t)i];
        dot *= inv_sqrt_h;
        const float mag = std::sqrt(std::max(std::fabs(dot), 1e-6f));
        const float gate = duma::ref::sigmoid(dot > 0.f ? mag : -mag);
        for (int i = 0; i < H; ++i)
            gated[(size_t)s * H + i] = val[(size_t)i] * gate;
    }

    // grouped RMSNorm(norm_conv) + 膨胀深度可分离因果卷积 + silu
    for (int s = 0; s < hc; ++s) {
        const float* gs = gated.data() + (size_t)s * H;
        float ss = 0.f;
        for (int i = 0; i < H; ++i) ss += gs[i] * gs[i];
        const float inv = 1.f / std::sqrt(ss / (float)H + eps);
        for (int i = 0; i < H; ++i)
            nbuf[(size_t)s * H + i] =
                gs[i] * inv * q.norm_conv[(size_t)s * H + i];
    }
    const int kw = q.kw, dil = q.dil, hist_len = q.hist_len;
    tp.parallel_chunks((int)std::min<int64_t>(tp.num_workers(), 8), CH,
                       [&](int64_t c0, int64_t c1) {
        for (int64_t chd = c0; chd < c1; ++chd) {
            float acc = 0.f;
            for (int kk = 0; kk < kw; ++kk) {
                const int off = (kw - 1 - kk) * dil;
                const int row = hist_len - off;
                const float xv = row == hist_len
                                     ? nbuf[(size_t)chd]
                                     : q.conv_hist[(size_t)row * CH + chd];
                acc += q.conv_w[(size_t)chd * kw + kk] * xv;
            }
            // llama.cpp build_ple：res = hidden + gated + silu(conv)
            res[chd] += gated[(size_t)chd] + silu(acc);
        }
    });
    // 历史右移 1 行，append 当前输入
    if (hist_len > 0) {
        std::memmove(q.conv_hist, q.conv_hist + CH,
                     (size_t)(hist_len - 1) * (size_t)CH * sizeof(float));
        std::memcpy(q.conv_hist + (size_t)(hist_len - 1) * CH, nbuf.data(),
                    (size_t)CH * sizeof(float));
    }
}

// ---------------------------------------------------------------------------
// Qwen4：QSA 稀疏注意力
// ---------------------------------------------------------------------------

void qsa_attn(const QsaParams& p, const float* qbuf, const float* kbuf,
              const float* vbuf, const float* x, float* out, int ctx_pos,
              const float* rope_cos, const float* rope_sin,
              const float* idx_rope_cos, const float* idx_rope_sin,
              const kernels::Host& host, ThreadPool& tp) {
    const int NH = p.NH, NK = p.NK, HD = p.HD, half = p.half;
    const int grp = NH / NK;
    const int n_cells = ctx_pos + 1;
    const int64_t kvstride = (int64_t)NK * HD;

    // 主 attention 的 KV 写入（q/k norm 是 (1+w) 语义，同 Qwen3.5/Qwen4）
    float* kc = p.k_cache + (size_t)ctx_pos * kvstride;
    float* vc = p.v_cache + (size_t)ctx_pos * kvstride;
    for (int j = 0; j < NK; ++j) {
        float* kj = kc + (size_t)j * HD;
        rmsnorm_eps(kbuf + (size_t)j * HD, p.k_norm_w, HD, p.eps, kj);
        std::memcpy(vc + (size_t)j * HD, vbuf + (size_t)j * HD,
                    sizeof(float) * (size_t)HD);
        rope_apply(kj, HD, half, rope_cos, rope_sin);
    }

    // indexer：q(heads*idm + k 部分一体) 投影 → norm + rope → idx k cache
    const int nih = p.nih, idm = p.idm;
    const int ihalf = idm / 2;
    std::vector<float> ik((size_t)nih * idm + idm, 0.f);
    host.host_gemv(*p.index_qk_proj, x, ik.data());
    for (int h = 0; h < nih; ++h) {
        float* qh = ik.data() + (size_t)h * idm;
        rmsnorm_eps(qh, p.index_q_norm, idm, p.eps, qh);
        rope_apply(qh, idm, ihalf, idx_rope_cos, idx_rope_sin);
    }
    float* ikv = ik.data() + (size_t)nih * idm;
    rmsnorm_eps(ikv, p.index_k_norm, idm, p.eps, ikv);
    rope_apply(ikv, idm, ihalf, idx_rope_cos, idx_rope_sin);
    std::memcpy(p.idx_k_cache + (size_t)ctx_pos * idm, ikv,
                (size_t)idm * sizeof(float));

    // 块打分 + top-k 选择
    const int ratio = p.ratio > 0 ? p.ratio : 1;
    std::vector<int> sel;
    const int n_pool = ratio > 1 ? n_cells / ratio : 0;
    if (n_pool <= 0) {
        for (int t = 0; t < n_cells; ++t) sel.push_back(t);
    } else {
        std::vector<float> pscore((size_t)n_pool, 0.f);
        const float qscale = 1.f / std::sqrt((float)idm);
        const float inv = 1.f / (float)ratio;
        for (int b = 0; b < n_pool; ++b) {
            float s = 0.f;
            for (int h = 0; h < nih; ++h) {
                const float* qh = ik.data() + (size_t)h * idm;
                float dsum = 0.f;
                for (int mm = 0; mm < ratio; ++mm) {
                    const float* kk =
                        p.idx_k_cache + (size_t)(b * ratio + mm) * idm;
                    const float d = dot_f32(qh, kk, idm);
                    dsum += d > 0.f ? d : 0.f;   // lightning: relu
                }
                s += qscale * dsum * inv;
            }
            pscore[(size_t)b] = s;
        }
        const int k_blocks = std::min(n_pool, std::max(1, p.top_k / ratio));
        std::vector<int> order((size_t)n_pool);
        for (int i = 0; i < n_pool; ++i) order[(size_t)i] = i;
        std::partial_sort(order.begin(), order.begin() + k_blocks, order.end(),
                          [&](int a, int b) {
                              return pscore[(size_t)a] > pscore[(size_t)b];
                          });
        for (int j = 0; j < k_blocks; ++j) {
            const int b = order[(size_t)j];
            for (int mm = 0; mm < ratio; ++mm) sel.push_back(b * ratio + mm);
        }
        for (int t = n_pool * ratio; t < n_cells; ++t) sel.push_back(t);
        std::sort(sel.begin(), sel.end());
    }

    const float qstride = (float)0;   // 占位，避免误用
    (void)qstride;
    tp.parallel_chunks((int)std::min<int64_t>(tp.num_workers(), NH),
                       NH, [&](int64_t i0, int64_t i1) {
        static thread_local std::vector<float> scores, qh, oh;
        scores.assign(sel.size(), 0.f);
        qh.assign((size_t)HD, 0.f);
        oh.assign((size_t)HD, 0.f);
        for (int64_t i = i0; i < i1; ++i) {
            const int kvh = (int)i / grp;
            const float* qsrc = qbuf + (size_t)i * 2 * HD;
            rmsnorm_eps(qsrc, p.q_norm_w, HD, p.eps, qh.data());
            rope_apply(qh.data(), HD, half, rope_cos, rope_sin);
            for (size_t j = 0; j < sel.size(); ++j) {
                const float* k =
                    p.k_cache + (size_t)sel[j] * kvstride + (size_t)kvh * HD;
                scores[j] = dot_f32(qh.data(), k, HD) * p.scale;
            }
            duma::ref::softmax_row(scores.data(), (int64_t)scores.size(),
                                   scores.data());
            std::fill(oh.begin(), oh.end(), 0.f);
            for (size_t j = 0; j < sel.size(); ++j) {
                const float* v =
                    p.v_cache + (size_t)sel[j] * kvstride + (size_t)kvh * HD;
                const float w = scores[j];
                for (int d = 0; d < HD; ++d) oh[(size_t)d] += w * v[d];
            }
            const float* gate = qsrc + HD;
            float* oi = out + (size_t)i * HD;
            for (int d = 0; d < HD; ++d)
                oi[d] = oh[(size_t)d] / duma::ref::sigmoid_denom(gate[d]);
        }
    });
}

} // namespace ops
} // namespace lhm
