// Gemma4 多模态实现：视觉塔（Gemma4VisionModel）/ 音频塔
// （Gemma4AudioModel）/ 图像·音频·视频预处理。数值语义对齐 HF
// transformers modeling_gemma4.py，见 gemma4_mm.h 的结构说明。
#include "models/gemma/gemma4_mm.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "common/log.h"
#include "duma/reference_ops.h"

namespace lhm {

namespace {

constexpr double kPi = 3.14159265358979323846;

// 激活/门控数学统一委托 L0 duma::ref（数学同源门禁）。
inline float gelu_tanh_f(float x) { return duma::ref::gelu_tanh(x); }
inline float silu_f(float x) { return duma::ref::silu(x); }
inline float sigmoid_f(float x) { return duma::ref::sigmoid(x); }
inline float clampf(float v, float lo, float hi) {
    return std::min(hi, std::max(lo, v));
}

// Gemma RMSNorm：x * (mean(x^2)+eps)^-0.5 （可选乘权重 w），f32 计算。
void rms_norm_row(const float* x, const float* w, int n, float eps, float* y) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    const float inv = (float)(1.0 / std::sqrt(ss / (double)n + (double)eps));
    if (w) {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
    }
}

// 512 点 radix-2 实数 FFT，输出 257 个频点幅度（未归一化，np.rfft 语义）。
void rfft_mag512(const float* in, std::vector<float>& mag) {
    constexpr int N = 512;
    float re[N], im[N];
    for (int i = 0; i < N; ++i) {
        re[i] = in[i];
        im[i] = 0.f;
    }
    for (int i = 1, j = 0; i < N; ++i) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (int len = 2; len <= N; len <<= 1) {
        const int half = len >> 1;
        const double ang = -2.0 * kPi / len;
        for (int i = 0; i < N; i += len) {
            for (int k = 0; k < half; ++k) {
                const double wk = ang * k;
                const float wr = (float)std::cos(wk);
                const float wi = (float)std::sin(wk);
                const int a = i + k, b = a + half;
                const float tr = re[b] * wr - im[b] * wi;
                const float ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
    }
    mag.resize(N / 2 + 1);
    for (int k = 0; k <= N / 2; ++k)
        mag[(size_t)k] = std::sqrt(re[k] * re[k] + im[k] * im[k]);
}

// HTK mel 滤波器组（norm=None）：[num_freq_bins, num_mel]。
void build_mel_filters(int num_freq_bins, int num_mel, int sr,
                       float min_hz, float max_hz, std::vector<float>& filt) {
    auto hz2mel = [](double f) {
        return 2595.0 * std::log10(1.0 + f / 700.0);
    };
    auto mel2hz = [](double m) {
        // 700*(10^(m/2595)-1) = 700*(e^(m/2595*ln10)-1)，避免 std::pow
        constexpr double kLn10 = 2.30258509299404568402;
        return 700.0 * (std::exp(m / 2595.0 * kLn10) - 1.0);
    };
    const double mel_min = hz2mel(min_hz), mel_max = hz2mel(max_hz);
    std::vector<double> pts((size_t)num_mel + 2);
    for (int i = 0; i < num_mel + 2; ++i)
        pts[(size_t)i] =
            mel2hz(mel_min + (mel_max - mel_min) * i / (num_mel + 1));
    std::vector<double> fmel((size_t)num_freq_bins);
    for (int j = 0; j < num_freq_bins; ++j) {
        const double hz =
            (double)j * ((double)sr / 2.0) / (double)(num_freq_bins - 1);
        fmel[(size_t)j] = hz2mel(hz);
    }
    filt.assign((size_t)num_freq_bins * (size_t)num_mel, 0.f);
    for (int m = 0; m < num_mel; ++m) {
        const double l = pts[(size_t)m], c = pts[(size_t)m + 1],
                     r = pts[(size_t)m + 2];
        const double d0 = c - l, d1 = r - c;
        for (int j = 0; j < num_freq_bins; ++j) {
            const double v = fmel[(size_t)j];
            const double lo = d0 > 0 ? (v - l) / d0 : 0.0;
            const double hi = d1 > 0 ? (r - v) / d1 : 0.0;
            const double w = std::max(0.0, std::min(lo, hi));
            filt[(size_t)j * (size_t)num_mel + (size_t)m] = (float)w;
        }
    }
}

// 16k mono PCM -> log-mel [T, feat]（Gemma4AudioFeatureExtractor 语义：
// 半因果左补 frame_len/2 零、周期 Hann 窗、512 点 rfft、HTK mel、
// log(mel + mel_floor)）；不做 pad_to_multiple_of（等价裁剪尾托 padding）。
void extract_mel(const std::vector<float>& pcm, int feat, int frame_len,
                 int hop, int fft, int sr, float mel_floor, float min_hz,
                 float max_hz, float in_scale, std::vector<float>& mel_out,
                 int& T) {
    const int L = (int)pcm.size();
    const int pad_left = frame_len / 2;
    const int usable = L + pad_left - (frame_len + 1);
    T = usable >= 0 ? usable / hop + 1 : 0;
    mel_out.assign((size_t)T * (size_t)feat, 0.f);
    if (T <= 0) return;
    std::vector<float> win((size_t)frame_len);
    for (int n = 0; n < frame_len; ++n)
        win[(size_t)n] =
            0.5f - 0.5f * (float)std::cos(2.0 * kPi * n / frame_len);
    std::vector<float> filt;
    build_mel_filters(fft / 2 + 1, feat, sr, min_hz, max_hz, filt);
    std::vector<float> frame((size_t)fft, 0.f);
    std::vector<float> mag;
    for (int t = 0; t < T; ++t) {
        std::fill(frame.begin(), frame.end(), 0.f);
        for (int n = 0; n < frame_len; ++n) {
            const int idx = t * hop + n - pad_left;
            const float v =
                (idx >= 0 && idx < L) ? pcm[(size_t)idx] * in_scale : 0.f;
            frame[(size_t)n] = v * win[(size_t)n];
        }
        rfft_mag512(frame.data(), mag);
        const int nbins = fft / 2 + 1;
        for (int m = 0; m < feat; ++m) {
            double acc = 0.0;
            for (int j = 0; j < nbins; ++j)
                acc += (double)mag[(size_t)j] *
                       (double)filt[(size_t)j * (size_t)feat + (size_t)m];
            mel_out[(size_t)t * (size_t)feat + (size_t)m] =
                (float)std::log((float)acc + mel_floor);
        }
    }
}

// 3×3 stride2 pad1 卷积（音频子采样）：输入 (Cin,H,W) -> 输出 (Cout,Ho,Wo)
void conv2d_s2p1(const float* in, int Cin, int H, int W, const float* w,
                 int Cout, std::vector<float>& out, int& Ho, int& Wo) {
    Ho = (H + 1) / 2;
    Wo = (W + 1) / 2;
    out.assign((size_t)Cout * (size_t)Ho * (size_t)Wo, 0.f);
    for (int oc = 0; oc < Cout; ++oc) {
        for (int y = 0; y < Ho; ++y) {
            for (int x = 0; x < Wo; ++x) {
                double acc = 0.0;
                for (int ic = 0; ic < Cin; ++ic) {
                    const float* ip = in + ((size_t)ic * (size_t)H) * (size_t)W;
                    const float* wp =
                        w + ((size_t)oc * (size_t)Cin + (size_t)ic) * 9;
                    for (int ky = 0; ky < 3; ++ky) {
                        const int iy = y * 2 - 1 + ky;
                        if (iy < 0 || iy >= H) continue;
                        for (int kx = 0; kx < 3; ++kx) {
                            const int ix = x * 2 - 1 + kx;
                            if (ix < 0 || ix >= W) continue;
                            acc += (double)ip[(size_t)iy * (size_t)W + (size_t)ix] *
                                   (double)wp[ky * 3 + kx];
                        }
                    }
                }
                out[((size_t)oc * (size_t)Ho + (size_t)y) * (size_t)Wo +
                    (size_t)x] = (float)acc;
            }
        }
    }
}

// 通道维 LayerNorm（无 bias，权重 w）+ ReLU（原地，布局 (C,H,W)）
void ln_relu_chw(std::vector<float>& x, int C, int H, int W,
                 const std::vector<float>& w) {
    const double eps = 1e-6;
    for (int h = 0; h < H; ++h) {
        for (int wi = 0; wi < W; ++wi) {
            double mean = 0.0;
            for (int c = 0; c < C; ++c)
                mean += x[((size_t)c * (size_t)H + (size_t)h) * (size_t)W +
                          (size_t)wi];
            mean /= C;
            double var = 0.0;
            for (int c = 0; c < C; ++c) {
                const double d =
                    x[((size_t)c * (size_t)H + (size_t)h) * (size_t)W +
                      (size_t)wi] - mean;
                var += d * d;
            }
            var /= C;
            const double inv = 1.0 / std::sqrt(var + eps);
            for (int c = 0; c < C; ++c) {
                const size_t idx =
                    ((size_t)c * (size_t)H + (size_t)h) * (size_t)W +
                    (size_t)wi;
                const float v =
                    (float)(((double)x[idx] - mean) * inv) *
                    (c < (int)w.size() ? w[(size_t)c] : 1.f);
                x[idx] = v > 0.f ? v : 0.f;
            }
        }
    }
}

} // namespace
// ---------------------------------------------------------------------------
// 图像预处理规划（对齐 HF get_aspect_ratio_preserving_size）
// ---------------------------------------------------------------------------
Gemma4::MM::ImagePlan Gemma4::MM::plan_image(int w, int h,
                                              int max_soft_tokens) const {
    ImagePlan p;
    if (w <= 0 || h <= 0 || max_soft_tokens <= 0) return p;
    const int patch = vcfg.patch, pool = vcfg.pooling;
    if (patch <= 0 || pool <= 0) return p;
    const int side_mult = pool * patch;
    const double max_patches = (double)max_soft_tokens * pool * pool;
    const double target_px = max_patches * patch * patch;
    const double total_px = (double)w * (double)h;
    if (total_px <= 0) return p;
    const double factor = std::sqrt(target_px / total_px);
    int th = (int)std::floor(factor * h / side_mult) * side_mult;
    int tw = (int)std::floor(factor * w / side_mult) * side_mult;
    const int max_side = (int)(max_patches / (pool * pool)) * side_mult;
    if (th == 0 && tw == 0) return p;          // 无法对齐
    if (th == 0) {
        th = side_mult;
        tw = std::min((int)(std::floor((double)w / h)) * side_mult, max_side);
        if (tw <= 0) tw = side_mult;
    } else if (tw == 0) {
        tw = side_mult;
        th = std::min((int)(std::floor((double)h / w)) * side_mult, max_side);
        if (th <= 0) th = side_mult;
    }
    if ((double)th * (double)tw > target_px) return p;   // 超预算拒绝
    p.w = tw;
    p.h = th;
    p.ph = th / patch;
    p.pw = tw / patch;
    if (p.ph % pool != 0 || p.pw % pool != 0) return p;
    p.tokens = (p.ph / pool) * (p.pw / pool);
    return p;
}

// ---------------------------------------------------------------------------
// 权重加载辅助
// ---------------------------------------------------------------------------
Gemma4::MM::Clipped Gemma4::MM::load_clipped(const LmfReader& lmf,
                                              const Gemma4& host,
                                              const std::string& base) {
    Clipped c;
    c.w = host.find_wmat(lmf, base + ".linear.weight");
    if (c.w.rows == 0) c.w = host.find_wmat(lmf, base + ".weight");
    std::vector<float> v;
    if (host.load_f32vec(lmf, base + ".input_min", v) && !v.empty()) {
        c.in_min = v[0]; c.has_clip = true;
    }
    if (host.load_f32vec(lmf, base + ".input_max", v) && !v.empty())
        c.in_max = v[0];
    if (host.load_f32vec(lmf, base + ".output_min", v) && !v.empty())
        c.out_min = v[0];
    if (host.load_f32vec(lmf, base + ".output_max", v) && !v.empty())
        c.out_max = v[0];
    return c;
}

bool Gemma4::MM::gemm_clipped(const Gemma4& host, const Clipped& c,
                              const float* X, int T, std::vector<float>& Y) {
    const int out = (int)c.w.rows, in = (int)c.w.cols;
    if (out <= 0 || in <= 0 || T <= 0) return false;
    Y.resize((size_t)T * (size_t)out);
    std::vector<float> tmp;
    const float* Xin = X;
    if (c.has_clip) {
        tmp.resize((size_t)T * (size_t)in);
        for (size_t i = 0; i < tmp.size(); ++i)
            tmp[i] = clampf(X[i], c.in_min, c.in_max);
        Xin = tmp.data();
    }
    host.wgemm(c.w, Xin, T, Y.data());
    if (c.has_clip)
        for (auto& v : Y) v = clampf(v, c.out_min, c.out_max);
    return true;
}

// ---------------------------------------------------------------------------
// 配置解析（lmf KV：vision.* / audio.* / image.* / video.* / audio_fe.*）
// ---------------------------------------------------------------------------
void Gemma4::MM::parse_config(const LmfReader& lmf, int text_hidden_in) {
    auto gi = [&](const char* k, int def) {
        int64_t v = 0;
        return lmf.get_int(k, v) ? (int)v : def;
    };
    auto gf = [&](const char* k, float def) {
        double d = 0;
        return lmf.get_float(k, d) ? (float)d : def;
    };
    int64_t v = 0;
    has_vision = lmf.get_int("vision.hidden_size", v) && v > 0;
    has_audio  = lmf.get_int("audio.hidden_size", v) && v > 0;
    text_hidden = text_hidden_in;

    // ---- 视觉塔 ----
    vcfg.hidden    = gi("vision.hidden_size", 768);
    vcfg.layers    = gi("vision.num_hidden_layers", 16);
    vcfg.heads     = gi("vision.num_attention_heads", 12);
    vcfg.kv_heads  = gi("vision.num_key_value_heads", vcfg.heads);
    vcfg.inter     = gi("vision.intermediate_size", 3072);
    vcfg.head_dim  = gi("vision.head_dim", 64);
    vcfg.patch     = gi("vision.patch_size", 16);
    vcfg.pooling   = gi("vision.pooling_kernel_size", 3);
    vcfg.pos_size  = gi("vision.position_embedding_size", 10240);
    vcfg.rope_theta = gf("vision.rope_theta", 100.0f);
    vcfg.rms_eps   = gf("vision.rms_norm_eps", 1e-6f);
    vcfg.standardize = gi("vision.standardize", 0) != 0;
    vcfg.max_soft_tokens = gi("image.max_soft_tokens", 280);
    vcfg.video_max_soft_tokens = gi("video.max_soft_tokens", 70);
    vcfg.video_num_frames = gi("video.num_frames", 32);
    vcfg.out_hidden = text_hidden;

    // ---- 音频塔 ----
    acfg.hidden    = gi("audio.hidden_size", 1024);
    acfg.layers    = gi("audio.num_hidden_layers", 12);
    acfg.heads     = gi("audio.num_attention_heads", 8);
    acfg.out_dims  = gi("audio.output_proj_dims", text_hidden);
    acfg.conv_kernel = gi("audio.conv_kernel_size", 5);
    acfg.chunk     = gi("audio.attention_chunk_size", 12);
    acfg.ctx_left  = gi("audio.attention_context_left", 13);
    acfg.ctx_right = gi("audio.attention_context_right", 0);
    acfg.logit_cap = gf("audio.attention_logit_cap", 50.0f);
    acfg.residual_weight = gf("audio.residual_weight", 0.5f);
    acfg.rms_eps   = gf("audio.rms_norm_eps", 1e-6f);
    acfg.ms_per_token = gi("audio.ms_per_token", 40);
    acfg.seq_length = gi("audio.seq_length", 750);
    acfg.feat      = gi("audio_fe.feature_size", 128);
    acfg.sr        = gi("audio_fe.sampling_rate", 16000);
    acfg.frame_len = gi("audio_fe.frame_length", 320);
    acfg.hop       = gi("audio_fe.hop_length", 160);
    acfg.fft       = gi("audio_fe.fft_length", 512);
    acfg.mel_floor = gf("audio_fe.mel_floor", 1e-3f);
    acfg.min_freq  = gf("audio_fe.min_frequency", 0.f);
    acfg.max_freq  = gf("audio_fe.max_frequency", 8000.f);
    acfg.preemph   = gf("audio_fe.preemphasis", 0.f);
    acfg.in_scale  = gf("audio_fe.input_scale_factor", 1.f);
    acfg.dither    = gf("audio_fe.dither", 0.f);
}

// ---------------------------------------------------------------------------
// 权重加载
// ---------------------------------------------------------------------------
bool Gemma4::MM::load_weights(const LmfReader& lmf, const Gemma4& host) {
    if (has_vision) {
        patch_w = host.find_wmat(
            lmf, "vision_tower.patch_embedder.input_proj.weight");
        if (patch_w.rows == 0) {
            LHM_ERROR("gemma4:mm: 缺少 vision_tower.patch_embedder.input_proj.weight");
            return false;
        }
        if (!host.load_f32vec(
                lmf, "vision_tower.patch_embedder.position_embedding_table",
                pos_table) ||
            pos_table.empty()) {
            LHM_ERROR("gemma4:mm: 缺少 vision position_embedding_table");
            return false;
        }
        if (vcfg.standardize) {
            host.load_f32vec(lmf, "vision_tower.std_bias", std_bias);
            host.load_f32vec(lmf, "vision_tower.std_scale", std_scale);
        }
        vl.resize((size_t)vcfg.layers);
        for (int i = 0; i < vcfg.layers; ++i) {
            VLayer& L = vl[(size_t)i];
            const std::string p =
                "vision_tower.encoder.layers." + std::to_string(i) + ".";
            L.q = load_clipped(lmf, host, p + "self_attn.q_proj");
            L.k = load_clipped(lmf, host, p + "self_attn.k_proj");
            L.v = load_clipped(lmf, host, p + "self_attn.v_proj");
            L.o = load_clipped(lmf, host, p + "self_attn.o_proj");
            L.gate = load_clipped(lmf, host, p + "mlp.gate_proj");
            L.up = load_clipped(lmf, host, p + "mlp.up_proj");
            L.down = load_clipped(lmf, host, p + "mlp.down_proj");
            if (L.q.w.rows == 0 || L.k.w.rows == 0 || L.v.w.rows == 0 ||
                L.o.w.rows == 0 || L.gate.w.rows == 0 || L.up.w.rows == 0 ||
                L.down.w.rows == 0) {
                LHM_ERROR("gemma4:mm: vision 层 {} 权重缺失", i);
                return false;
            }
            const bool ok =
                host.load_f32vec(lmf, p + "self_attn.q_norm.weight",
                                 L.q_norm) &&
                host.load_f32vec(lmf, p + "self_attn.k_norm.weight",
                                 L.k_norm) &&
                host.load_f32vec(lmf, p + "input_layernorm.weight",
                                 L.in_ln) &&
                host.load_f32vec(lmf, p + "post_attention_layernorm.weight",
                                 L.post_attn_ln) &&
                host.load_f32vec(lmf, p + "pre_feedforward_layernorm.weight",
                                 L.pre_ff_ln) &&
                host.load_f32vec(lmf, p + "post_feedforward_layernorm.weight",
                                 L.post_ff_ln);
            if (!ok) {
                LHM_ERROR("gemma4:mm: vision 层 {} norm 权重缺失", i);
                return false;
            }
        }
        embed_vision = host.find_wmat(
            lmf, "embed_vision.embedding_projection.weight");
        if (embed_vision.rows == 0) {
            LHM_ERROR("gemma4:mm: 缺少 embed_vision.embedding_projection.weight");
            return false;
        }
    }
    if (has_audio) {
        const std::string ap = "audio_tower.";
        const std::string sp = ap + "subsample_conv_projection.";
        const bool okc =
            host.load_f32vec(lmf, sp + "layer0.conv.weight", conv0_w) &&
            host.load_f32vec(lmf, sp + "layer0.norm.weight", conv0_n) &&
            host.load_f32vec(lmf, sp + "layer1.conv.weight", conv1_w) &&
            host.load_f32vec(lmf, sp + "layer1.norm.weight", conv1_n);
        (void)okc;
        audio_in_proj = host.find_wmat(
            lmf, sp + "input_proj_linear.weight");
        if (audio_in_proj.rows == 0 || conv0_w.empty() || conv1_w.empty()) {
            LHM_ERROR("gemma4:mm: 音频子采样卷积/投影权重缺失");
            return false;
        }
        // 通道数由 conv norm 长度推导（subsampling_conv_channels 数组）
        acfg.conv_ch0 = (int)conv0_n.size();
        acfg.conv_ch1 = (int)conv1_n.size();
        if (acfg.conv_ch0 <= 0 || acfg.conv_ch1 <= 0) {
            LHM_ERROR("gemma4:mm: 音频 conv norm 形状非法 ({} / {})",
                      acfg.conv_ch0, acfg.conv_ch1);
            return false;
        }
        al.resize((size_t)acfg.layers);
        for (int i = 0; i < acfg.layers; ++i) {
            ALayer& A = al[(size_t)i];
            const std::string p =
                ap + "layers." + std::to_string(i) + ".";
            A.ff1_a = load_clipped(lmf, host, p + "feed_forward1.ffw_layer_1");
            A.ff1_b = load_clipped(lmf, host, p + "feed_forward1.ffw_layer_2");
            A.ff2_a = load_clipped(lmf, host, p + "feed_forward2.ffw_layer_1");
            A.ff2_b = load_clipped(lmf, host, p + "feed_forward2.ffw_layer_2");
            A.q = load_clipped(lmf, host, p + "self_attn.q_proj");
            A.k = load_clipped(lmf, host, p + "self_attn.k_proj");
            A.v = load_clipped(lmf, host, p + "self_attn.v_proj");
            A.post = load_clipped(lmf, host, p + "self_attn.post");
            A.lc_start = load_clipped(lmf, host, p + "lconv1d.linear_start");
            A.lc_end = load_clipped(lmf, host, p + "lconv1d.linear_end");
            A.rel_k = host.find_wmat(
                lmf, p + "self_attn.relative_k_proj.weight");
            if (A.q.w.rows == 0 || A.k.w.rows == 0 || A.v.w.rows == 0 ||
                A.post.w.rows == 0 || A.ff1_a.w.rows == 0 ||
                A.ff1_b.w.rows == 0 || A.ff2_a.w.rows == 0 ||
                A.ff2_b.w.rows == 0 || A.lc_start.w.rows == 0 ||
                A.lc_end.w.rows == 0 || A.rel_k.rows == 0) {
                LHM_ERROR("gemma4:mm: audio 层 {} 线性权重缺失", i);
                return false;
            }
            const bool ok =
                host.load_f32vec(lmf, p + "self_attn.per_dim_scale",
                                 A.per_dim_scale) &&
                host.load_f32vec(lmf, p + "feed_forward1.pre_layer_norm.weight",
                                 A.ff1_pre) &&
                host.load_f32vec(lmf, p + "feed_forward1.post_layer_norm.weight",
                                 A.ff1_post) &&
                host.load_f32vec(lmf, p + "feed_forward2.pre_layer_norm.weight",
                                 A.ff2_pre) &&
                host.load_f32vec(lmf, p + "feed_forward2.post_layer_norm.weight",
                                 A.ff2_post) &&
                host.load_f32vec(lmf, p + "norm_pre_attn.weight", A.norm_pre) &&
                host.load_f32vec(lmf, p + "norm_post_attn.weight", A.norm_post) &&
                host.load_f32vec(lmf, p + "norm_out.weight", A.norm_out) &&
                host.load_f32vec(lmf, p + "lconv1d.pre_layer_norm.weight",
                                 A.lc_pre) &&
                host.load_f32vec(lmf, p + "lconv1d.conv_norm.weight",
                                 A.lc_norm) &&
                host.load_f32vec(lmf, p + "lconv1d.depthwise_conv1d.weight",
                                 A.depth_conv);
            if (!ok) {
                LHM_ERROR("gemma4:mm: audio 层 {} norm/scale 权重缺失", i);
                return false;
            }
        }
        audio_out_proj = host.find_wmat(lmf, ap + "output_proj.weight");
        const bool okb =
            host.load_f32vec(lmf, ap + "output_proj.bias", audio_out_bias);
        embed_audio = host.find_wmat(
            lmf, "embed_audio.embedding_projection.weight");
        if (audio_out_proj.rows == 0 || !okb || embed_audio.rows == 0) {
            LHM_ERROR("gemma4:mm: audio output_proj / embed_audio 权重缺失");
            return false;
        }
        // 相对位置编码表：上下文长/2+1 个位置（sin|cos 拼接）
        const int ctx_size = acfg.chunk + acfg.ctx_left - 1 + acfg.ctx_right;
        const int n_pos = ctx_size / 2 + 1;
        const int h2 = acfg.hidden / 2;
        rel_pos.assign((size_t)n_pos * acfg.hidden, 0.f);
        const double log_inc =
            std::log(10000.0) / std::max(h2 - 1, 1);
        std::vector<double> inv((size_t)h2);
        for (int k = 0; k < h2; ++k)
            inv[(size_t)k] = 1.0 / std::exp(log_inc * (double)k);
        for (int t = 0; t < n_pos; ++t) {
            const double pos = (double)(ctx_size / 2 - t);
            for (int k = 0; k < h2; ++k) {
                const double ang = pos * inv[(size_t)k];
                rel_pos[(size_t)t * acfg.hidden + (size_t)k] =
                    (float)std::sin(ang);
                rel_pos[(size_t)t * acfg.hidden + (size_t)(h2 + k)] =
                    (float)std::cos(ang);
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// 视觉塔前向：单帧/单图 -> (tokens, text_hidden)
// ---------------------------------------------------------------------------
bool Gemma4::MM::encode_single_image(const media::Image& img,
                                     int max_soft_tokens,
                                     std::vector<float>& out,
                                     const Gemma4& host) const {
    out.clear();
    if (!has_vision) return false;
    const ImagePlan plan = plan_image(img.w, img.h, max_soft_tokens);
    if (plan.tokens <= 0) return false;
    const int W = plan.w, H = plan.h, ph = plan.ph, pw = plan.pw;
    const int P = vcfg.patch;
    const int hidden = vcfg.hidden;
    const int T = ph * pw;
    const int nh = vcfg.heads, nkv = vcfg.kv_heads, hd = vcfg.head_dim;

    // ---- 1) uint8 RGB -> CHW float [0,1] + bicubic 抗锯齿 resize ----
    std::vector<float> chw((size_t)3 * img.w * img.h, 0.f);
    for (int y = 0; y < img.h; ++y) {
        const uint8_t* row = img.rgb.data() + (size_t)y * img.w * 3;
        for (int x = 0; x < img.w; ++x) {
            for (int c = 0; c < 3; ++c)
                chw[((size_t)c * img.h + y) * img.w + x] =
                    (float)row[(size_t)x * 3 + c] / 255.f;
        }
    }
    std::vector<float> resized;
    media::resize_bicubic_antialias(chw.data(), img.w, img.h, 3, W, H,
                                    resized);

    // ---- 2) patchify：(ph*pw, 3*P*P)，布局 (ry, rx, c) 并 2*(x-0.5) ----
    const int pdim = 3 * P * P;
    std::vector<float> patches((size_t)T * pdim);
    for (int py = 0; py < ph; ++py) {
        for (int px = 0; px < pw; ++px) {
            float* dst = patches.data() + ((size_t)py * pw + px) * pdim;
            int idx = 0;
            for (int ry = 0; ry < P; ++ry) {
                const int iy = py * P + ry;
                for (int rx = 0; rx < P; ++rx) {
                    const int ix = px * P + rx;
                    for (int c = 0; c < 3; ++c) {
                        const float v =
                            resized[((size_t)c * H + iy) * W + ix];
                        dst[idx++] = 2.f * (v - 0.5f);
                    }
                }
            }
        }
    }
    if (patch_w.rows != hidden || patch_w.cols != pdim) return false;
    std::vector<float> x((size_t)T * hidden);
    host.wgemm(patch_w, patches.data(), T, x.data());

    // ---- 3) 加性 2D 位置编码（table[0][x] + table[1][y]）----
    for (int py = 0; py < ph; ++py) {
        for (int px = 0; px < pw; ++px) {
            float* hrow = x.data() + ((size_t)py * pw + px) * hidden;
            const float* ex =
                pos_table.data() + ((size_t)0 * vcfg.pos_size + px) * hidden;
            const float* ey =
                pos_table.data() + ((size_t)1 * vcfg.pos_size + py) * hidden;
            for (int d = 0; d < hidden; ++d) hrow[d] += ex[d] + ey[d];
        }
    }

    // 轴向 2D RoPE 频率：nfreq = hd/4（spatial_dim = hd/2）
    const int nfreq = hd / 4;
    std::vector<float> inv_f((size_t)nfreq);
    for (int k = 0; k < nfreq; ++k)
        inv_f[(size_t)k] = duma::ref::rope_freq(k, hd / 2, vcfg.rope_theta);
    // 每个 token 的 x/y 轴 cos/sin
    std::vector<float> cx((size_t)T * nfreq), sx((size_t)T * nfreq);
    std::vector<float> cy((size_t)T * nfreq), sy((size_t)T * nfreq);
    for (int t = 0; t < T; ++t) {
        const int py = t / pw, px = t % pw;
        for (int k = 0; k < nfreq; ++k) {
            const float ax = (float)px * inv_f[(size_t)k];
            const float ay = (float)py * inv_f[(size_t)k];
            cx[(size_t)t * nfreq + k] = std::cos(ax);
            sx[(size_t)t * nfreq + k] = std::sin(ax);
            cy[(size_t)t * nfreq + k] = std::cos(ay);
            sy[(size_t)t * nfreq + k] = std::sin(ay);
        }
    }
    auto rope_head = [&](float* vec, const float* cxp, const float* sxp,
                         const float* cyp, const float* syp) {
        const int half = hd / 4;    // 16
        const int block = hd / 2;   // 32
        for (int b = 0; b < 2; ++b) {
            const float* c = b == 0 ? cxp : cyp;
            const float* s = b == 0 ? sxp : syp;
            float* blk = vec + b * block;
            for (int d = 0; d < half; ++d) {
                const float a = blk[d], e = blk[d + half];
                const float co = c[d], si = s[d];
                blk[d]        = a * co - e * si;
                blk[d + half] = e * co + a * si;
            }
        }
    };

    std::vector<float> normed((size_t)T * hidden);
    std::vector<float> q, k, v, o, attn, gate, up, down;
    for (int li = 0; li < vcfg.layers; ++li) {
        const VLayer& L = vl[(size_t)li];
        for (int t = 0; t < T; ++t)
            rms_norm_row(x.data() + (size_t)t * hidden, L.in_ln.data(),
                         hidden, vcfg.rms_eps,
                         normed.data() + (size_t)t * hidden);
        if (!gemm_clipped(host, L.q, normed.data(), T, q)) return false;
        if (!gemm_clipped(host, L.k, normed.data(), T, k)) return false;
        if (!gemm_clipped(host, L.v, normed.data(), T, v)) return false;
        if ((int)q.size() != T * nh * hd || (int)k.size() != T * nkv * hd)
            return false;
        // q/k 带权 RMSNorm + 轴向 RoPE；v 无权 RMSNorm
        host.parallel_for((int64_t)T, 32, [&](int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                const float* cxp = cx.data() + t * nfreq;
                const float* sxp = sx.data() + t * nfreq;
                const float* cyp = cy.data() + t * nfreq;
                const float* syp = sy.data() + t * nfreq;
                for (int h = 0; h < nh; ++h) {
                    float* qh = q.data() + t * (nh * hd) + (size_t)h * hd;
                    rms_norm_row(qh, L.q_norm.data(), hd, vcfg.rms_eps, qh);
                    rope_head(qh, cxp, sxp, cyp, syp);
                }
                for (int h = 0; h < nkv; ++h) {
                    float* kh = k.data() + t * (nkv * hd) + (size_t)h * hd;
                    rms_norm_row(kh, L.k_norm.data(), hd, vcfg.rms_eps, kh);
                    rope_head(kh, cxp, sxp, cyp, syp);
                    float* vh = v.data() + t * (nkv * hd) + (size_t)h * hd;
                    rms_norm_row(vh, nullptr, hd, vcfg.rms_eps, vh);
                }
            }
        });
        // 全注意力（双向，无因果；scale = 1.0）
        attn.assign((size_t)T * nh * hd, 0.f);
        for (int h = 0; h < nh; ++h) {
            const int kvh = (nkv == nh) ? h : (h / (nh / nkv));
            host.parallel_for((int64_t)T, 16, [&](int64_t q0, int64_t q1) {
                std::vector<float> sr;
                for (int64_t i = q0; i < q1; ++i) {
                    const float* qi = q.data() + i * (nh * hd) + h * hd;
                    sr.resize((size_t)T);
                    float mx = -1e30f;
                    for (int t = 0; t < T; ++t) {
                        const float* kj =
                            k.data() + (size_t)t * (nkv * hd) + kvh * hd;
                        const float s = dot_f32(qi, kj, hd);
                        sr[(size_t)t] = s;
                        if (s > mx) mx = s;
                    }
                    double sum = 0.0;
                    for (int t = 0; t < T; ++t) {
                        const float e = std::exp(sr[(size_t)t] - mx);
                        sr[(size_t)t] = e;
                        sum += e;
                    }
                    const float inv = (float)(1.0 / sum);
                    float* oi = attn.data() + i * (nh * hd) + h * hd;
                    for (int d = 0; d < hd; ++d) oi[d] = 0.f;
                    for (int t = 0; t < T; ++t) {
                        const float p = sr[(size_t)t] * inv;
                        const float* vj =
                            v.data() + (size_t)t * (nkv * hd) + kvh * hd;
                        for (int d = 0; d < hd; ++d) oi[d] += p * vj[d];
                    }
                }
            });
        }
        if (!gemm_clipped(host, L.o, attn.data(), T, o)) return false;
        for (int t = 0; t < T; ++t)
            rms_norm_row(o.data() + (size_t)t * hidden, L.post_attn_ln.data(),
                         hidden, vcfg.rms_eps,
                         o.data() + (size_t)t * hidden);
        for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];
        // MLP: pre_ff_ln -> gelu_tanh(gate)*up -> down -> post_ff_ln -> +x
        for (int t = 0; t < T; ++t)
            rms_norm_row(x.data() + (size_t)t * hidden, L.pre_ff_ln.data(),
                         hidden, vcfg.rms_eps,
                         normed.data() + (size_t)t * hidden);
        if (!gemm_clipped(host, L.gate, normed.data(), T, gate)) return false;
        if (!gemm_clipped(host, L.up, normed.data(), T, up)) return false;
        if (gate.size() != up.size()) return false;
        for (size_t i = 0; i < gate.size(); ++i)
            gate[i] = gelu_tanh_f(gate[i]) * up[i];
        if (!gemm_clipped(host, L.down, gate.data(), T, down)) return false;
        for (int t = 0; t < T; ++t)
            rms_norm_row(down.data() + (size_t)t * hidden,
                         L.post_ff_ln.data(), hidden, vcfg.rms_eps,
                         down.data() + (size_t)t * hidden);
        for (size_t i = 0; i < x.size(); ++i) x[i] += down[i];
    }

    // ---- 4) pooler：3×3 平均池化 + sqrt(hidden)（f32 缩放）----
    const int pool = vcfg.pooling;
    const int ph3 = ph / pool, pw3 = pw / pool;
    const int ntok = ph3 * pw3;
    std::vector<float> pooled((size_t)ntok * hidden, 0.f);
    const float root = std::sqrt((float)hidden);
    const float inv_denom = 1.f / (float)(pool * pool);
    for (int y3 = 0; y3 < ph3; ++y3) {
        for (int x3 = 0; x3 < pw3; ++x3) {
            float* dst = pooled.data() + ((size_t)y3 * pw3 + x3) * hidden;
            for (int dy = 0; dy < pool; ++dy) {
                for (int dx = 0; dx < pool; ++dx) {
                    const int st =
                        (y3 * pool + dy) * pw + (x3 * pool + dx);
                    const float* sp = x.data() + (size_t)st * hidden;
                    for (int d = 0; d < hidden; ++d) dst[d] += sp[d];
                }
            }
            for (int d = 0; d < hidden; ++d)
                dst[d] = dst[d] * inv_denom * root;
        }
    }
    if (vcfg.standardize && std_bias.size() == (size_t)hidden &&
        std_scale.size() == (size_t)hidden) {
        for (size_t i = 0; i < pooled.size(); ++i) {
            const int d = (int)(i % (size_t)hidden);
            pooled[i] = (pooled[i] - std_bias[(size_t)d]) * std_scale[(size_t)d];
        }
    }
    // ---- 5) embed_vision：无权 RMSNorm + 投影 -> text hidden ----
    if (embed_vision.rows != text_hidden || embed_vision.cols != hidden)
        return false;
    for (int t = 0; t < ntok; ++t)
        rms_norm_row(pooled.data() + (size_t)t * hidden, nullptr, hidden,
                     vcfg.rms_eps, pooled.data() + (size_t)t * hidden);
    out.resize((size_t)ntok * (size_t)text_hidden);
    host.wgemm(embed_vision, pooled.data(), ntok, out.data());
    return true;
}

// ---------------------------------------------------------------------------
// 媒体 token 计数（与 encode 输出严格一致）
// ---------------------------------------------------------------------------
int Gemma4::MM::image_token_count(const media::Image& img) const {
    if (!has_vision) return -1;
    return plan_image(img.w, img.h, vcfg.max_soft_tokens).tokens;
}

int Gemma4::MM::audio_token_count(const media::Audio& a) const {
    if (!has_audio) return -1;
    long long L = (long long)a.pcm_mono.size();
    if (a.sample_rate > 0 && a.sample_rate != acfg.sr)
        L = (L * acfg.sr) / a.sample_rate;
    const int pad_left = acfg.frame_len / 2;
    const long long num = L + pad_left - (acfg.frame_len + 1);
    if (num < 0) return 0;
    const int T = (int)(num / acfg.hop) + 1;
    const int H0 = (T + 1) / 2;
    const int H1 = (H0 + 1) / 2;
    return H1;
}

int Gemma4::MM::video_token_count(const media::Video& v) const {
    if (!has_vision || v.frames.empty()) return -1;
    const media::Image& f = v.frames[0];
    const int per = plan_image(f.w, f.h, vcfg.video_max_soft_tokens).tokens;
    if (per <= 0) return -1;
    int nf = (int)v.frames.size();
    if (nf > vcfg.video_num_frames) nf = vcfg.video_num_frames;
    return nf * per;
}

// 视频：按 num_frames 上限均匀抽帧，逐帧走视觉塔后拼接
bool Gemma4::MM::encode_video(const media::Video& v, std::vector<float>& out,
                              const Gemma4& host) const {
    out.clear();
    if (!has_vision || v.frames.empty()) return false;
    const int nf_total = (int)v.frames.size();
    const int nf = std::min(nf_total, vcfg.video_num_frames);
    std::vector<int> idx;
    idx.reserve((size_t)nf);
    for (int i = 0; i < nf; ++i) {
        const int fi =
            (nf == nf_total)
                ? i
                : (int)std::lround((double)i * (double)(nf_total - 1) /
                                   (double)std::max(nf - 1, 1));
        idx.push_back(fi);
    }
    for (int fi : idx) {
        std::vector<float> femb;
        if (!encode_single_image(v.frames[(size_t)fi],
                                 vcfg.video_max_soft_tokens, femb, host))
            return false;
        out.insert(out.end(), femb.begin(), femb.end());
    }
    return true;
}

bool Gemma4::MM::encode_image(const media::Image& img,
                              std::vector<float>& out,
                              const Gemma4& host) const {
    return encode_single_image(img, vcfg.max_soft_tokens, out, host);
}

// ---------------------------------------------------------------------------
// 音频塔前向：16k mono -> (tokens, text_hidden)
// ---------------------------------------------------------------------------
bool Gemma4::MM::encode_audio(const media::Audio& a, std::vector<float>& out,
                              const Gemma4& host) const {
    out.clear();
    if (!has_audio) return false;
    // 统一到特征采样率（16k）
    std::vector<float> pcm;
    if (a.sample_rate > 0 && a.sample_rate != acfg.sr)
        media::resample_pcm(a.pcm_mono, a.sample_rate, acfg.sr, pcm);
    else
        pcm = a.pcm_mono;
    if (pcm.empty()) return false;

    // 1) log-mel 特征 (T, feat)
    std::vector<float> mel;
    int T = 0;
    extract_mel(pcm, acfg.feat, acfg.frame_len, acfg.hop, acfg.fft, acfg.sr,
                acfg.mel_floor, acfg.min_freq, acfg.max_freq, acfg.in_scale,
                mel, T);
    if (T <= 0) return false;

    // 2) 子采样卷积投影：(1,1,T,feat) -> layer0 -> layer1 -> (H1, 1024)
    std::vector<float> h0, h1;
    int H0 = 0, W0 = 0, H1 = 0, W1 = 0;
    conv2d_s2p1(mel.data(), 1, T, acfg.feat, conv0_w.data(), acfg.conv_ch0,
                h0, H0, W0);
    ln_relu_chw(h0, acfg.conv_ch0, H0, W0, conv0_n);
    conv2d_s2p1(h0.data(), acfg.conv_ch0, H0, W0, conv1_w.data(),
                acfg.conv_ch1, h1, H1, W1);
    ln_relu_chw(h1, acfg.conv_ch1, H1, W1, conv1_n);
    if (H1 <= 0) return false;
    const int pdim = W1 * acfg.conv_ch1;
    std::vector<float> pin((size_t)H1 * pdim);
    for (int y = 0; y < H1; ++y) {
        float* dst = pin.data() + (size_t)y * pdim;
        for (int x = 0; x < W1; ++x)
            for (int c = 0; c < acfg.conv_ch1; ++c)
                dst[(size_t)x * acfg.conv_ch1 + c] =
                    h1[((size_t)c * H1 + (size_t)y) * W1 + x];
    }
    const int hidden = acfg.hidden;
    if (audio_in_proj.rows != hidden || audio_in_proj.cols != pdim)
        return false;
    std::vector<float> h((size_t)H1 * hidden);
    host.wgemm(audio_in_proj, pin.data(), H1, h.data());

    // 3) 音频层（chunked local attention + rel pos bias / light conv1d）
    const int nh = acfg.heads, hd = hidden / nh;
    const int chunk = acfg.chunk;
    const int ctx = chunk + acfg.ctx_left - 1 + acfg.ctx_right;
    const int max_past = acfg.ctx_left - 1;
    const int n_pos = ctx / 2 + 1;
    const float cap = acfg.logit_cap;
    const float q_scale =
        (float)(1.0 / std::sqrt((double)hd) / std::log(2.0));
    const float k_scale =
        (float)(std::log(2.718281828459045 + 1.0) / std::log(2.0));
    const float gc = 1e10f;

    auto rms_tokens = [&](std::vector<float>& x, const std::vector<float>& w) {
        for (int t = 0; t < H1; ++t)
            rms_norm_row(x.data() + (size_t)t * hidden, w.data(), hidden,
                         acfg.rms_eps, x.data() + (size_t)t * hidden);
    };
    auto clamp_tokens = [&](std::vector<float>& x) {
        for (auto& e : x) e = clampf(e, -gc, gc);
    };

    std::vector<float> q, k, v, attn, post;
    for (int li = 0; li < acfg.layers; ++li) {
        const ALayer& L = al[(size_t)li];
        // feed_forward：clamp -> pre_norm -> ff1 -> silu -> ff2 -> clamp
        // -> post_norm -> *residual_weight + residual
        auto feed_forward = [&](const Clipped& a1, const Clipped& a2,
                                const std::vector<float>& pre,
                                const std::vector<float>& postn) -> bool {
            std::vector<float> r = h;
            clamp_tokens(h);
            rms_tokens(h, pre);
            std::vector<float> f1, f2;
            if (!gemm_clipped(host, a1, h.data(), H1, f1)) return false;
            for (auto& e : f1) e = silu_f(e);
            if (!gemm_clipped(host, a2, f1.data(), H1, f2)) return false;
            clamp_tokens(f2);
            rms_tokens(f2, postn);
            const float rw = acfg.residual_weight;
            for (size_t i = 0; i < h.size(); ++i)
                h[i] = r[i] + f2[i] * rw;
            return true;
        };
        if (!feed_forward(L.ff1_a, L.ff1_b, L.ff1_pre, L.ff1_post))
            return false;
        std::vector<float> residual = h;

        // attention：clamp -> norm_pre -> q/k/v -> chunked local attention
        clamp_tokens(h);
        rms_tokens(h, L.norm_pre);
        if (!gemm_clipped(host, L.q, h.data(), H1, q)) return false;
        if (!gemm_clipped(host, L.k, h.data(), H1, k)) return false;
        if (!gemm_clipped(host, L.v, h.data(), H1, v)) return false;
        for (int t = 0; t < H1; ++t) {
            for (int hh = 0; hh < nh; ++hh) {
                float* qp = q.data() + (size_t)t * hidden + (size_t)hh * hd;
                float* kp = k.data() + (size_t)t * hidden + (size_t)hh * hd;
                for (int d = 0; d < hd; ++d) {
                    const float sp = duma::ref::softplus(
                        L.per_dim_scale[(size_t)d]);
                    qp[d] *= q_scale * sp;
                    kp[d] *= k_scale;
                }
            }
        }
        // 相对位置 key：rel_pos (n_pos, hidden) @ rel_k^T -> (n_pos, hidden)
        std::vector<float> rk((size_t)n_pos * hidden);
        if (L.rel_k.rows != hidden || L.rel_k.cols != hidden) return false;
        host.wgemm(L.rel_k, rel_pos.data(), n_pos, rk.data());

        attn.assign((size_t)H1 * hidden, 0.f);
        const int nb = (H1 + chunk - 1) / chunk;
        for (int hh = 0; hh < nh; ++hh) {
            for (int b = 0; b < nb; ++b) {
                std::vector<float> sc((size_t)ctx);
                for (int i = 0; i < chunk; ++i) {
                    const int t = b * chunk + i;
                    if (t >= H1) break;
                    const float* qp =
                        q.data() + (size_t)t * hidden + (size_t)hh * hd;
                    float mx = -1e30f;
                    for (int j = 0; j < ctx; ++j) {
                        const int g = b * chunk - max_past + j;
                        float ac = 0.f;
                        if (g >= 0 && g < H1) {
                            const float* kp =
                                k.data() + (size_t)g * hidden + (size_t)hh * hd;
                            ac = dot_f32(qp, kp, hd);
                        }
                        // rel_shift：y[i][j] = flat[i*ctx+j]（行宽 ctx+1）
                        const int kflat = i * ctx + j;
                        const int rrow = kflat / (ctx + 1);
                        const int rcol = kflat % (ctx + 1);
                        float bd = 0.f;
                        if (rcol < n_pos) {
                            (void)rrow;
                            const float* rp = rk.data() +
                                              (size_t)rcol * hidden +
                                              (size_t)hh * hd;
                            bd = dot_f32(qp, rp, hd);
                        }
                        float w = duma::ref::softcap(ac + bd, cap);
                        // 因果 + 局部窗：HF 滑窗语义 dist=q-k ∈ [0, left-1)
                        // （left=ctx_left-1=max_past，即允许 key ∈
                        // [t-max_past+1, t]）
                        if (g < 0 || g > t || g >= H1 ||
                            (t - g) >= max_past)
                            w = -1e9f;
                        sc[(size_t)j] = w;
                        if (w > mx) mx = w;
                    }
                    double sum = 0.0;
                    for (int j = 0; j < ctx; ++j) {
                        sc[(size_t)j] = std::exp(sc[(size_t)j] - mx);
                        sum += sc[(size_t)j];
                    }
                    const float inv = (float)(1.0 / sum);
                    float* op =
                        attn.data() + (size_t)t * hidden + (size_t)hh * hd;
                    for (int d = 0; d < hd; ++d) op[d] = 0.f;
                    for (int j = 0; j < ctx; ++j) {
                        const int g = b * chunk - max_past + j;
                        if (g < 0 || g >= H1) continue;
                        const float p = sc[(size_t)j] * inv;
                        const float* vp =
                            v.data() + (size_t)g * hidden + (size_t)hh * hd;
                        for (int d = 0; d < hd; ++d) op[d] += p * vp[d];
                    }
                }
            }
        }
        if (!gemm_clipped(host, L.post, attn.data(), H1, post)) return false;
        clamp_tokens(post);
        rms_tokens(post, L.norm_post);
        for (size_t i = 0; i < h.size(); ++i) h[i] = residual[i] + post[i];

        // light conv1d
        {
            std::vector<float> r = h;
            rms_tokens(h, L.lc_pre);
            std::vector<float> ls;
            if (!gemm_clipped(host, L.lc_start, h.data(), H1, ls))
                return false;
            std::vector<float> g((size_t)H1 * hidden);
            for (int t = 0; t < H1; ++t) {
                const float* aa = ls.data() + (size_t)t * 2 * hidden;
                for (int d = 0; d < hidden; ++d)
                    g[(size_t)t * hidden + d] =
                        aa[d] * sigmoid_f(aa[d + hidden]);
            }
            const int K = acfg.conv_kernel;
            std::vector<float> c((size_t)H1 * hidden);
            for (int t = 0; t < H1; ++t) {
                float* dst = c.data() + (size_t)t * hidden;
                for (int d = 0; d < hidden; ++d) {
                    const float* w =
                        L.depth_conv.data() + (size_t)d * K;
                    double acc = 0.0;
                    for (int kk = 0; kk < K; ++kk) {
                        const int idx = t - (K - 1) + kk;
                        if (idx < 0) continue;
                        acc += (double)w[kk] *
                               g[(size_t)idx * hidden + d];
                    }
                    dst[d] = (float)acc;
                }
            }
            clamp_tokens(c);
            rms_tokens(c, L.lc_norm);
            for (auto& e : c) e = silu_f(e);
            std::vector<float> le;
            if (!gemm_clipped(host, L.lc_end, c.data(), H1, le))
                return false;
            for (size_t i = 0; i < h.size(); ++i) h[i] = r[i] + le[i];
        }
        if (!feed_forward(L.ff2_a, L.ff2_b, L.ff2_pre, L.ff2_post))
            return false;
        clamp_tokens(h);
        rms_tokens(h, L.norm_out);
    }

    // 4) output_proj(+bias) → embed_audio（无权 RMSNorm + 线性投影）
    if (audio_out_proj.rows != acfg.out_dims ||
        audio_out_proj.cols != hidden)
        return false;
    std::vector<float> o((size_t)H1 * acfg.out_dims);
    host.wgemm(audio_out_proj, h.data(), H1, o.data());
    if (audio_out_bias.size() == (size_t)acfg.out_dims) {
        for (int t = 0; t < H1; ++t)
            for (int d = 0; d < acfg.out_dims; ++d)
                o[(size_t)t * acfg.out_dims + d] +=
                    audio_out_bias[(size_t)d];
    }
    for (int t = 0; t < H1; ++t)
        rms_norm_row(o.data() + (size_t)t * acfg.out_dims, nullptr,
                     acfg.out_dims, acfg.rms_eps,
                     o.data() + (size_t)t * acfg.out_dims);
    if (embed_audio.rows != text_hidden || embed_audio.cols != acfg.out_dims)
        return false;
    out.resize((size_t)H1 * text_hidden);
    host.wgemm(embed_audio, o.data(), H1, out.data());
    return true;
}

} // namespace lhm
