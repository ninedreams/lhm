// Muse Glimmer 1.5 多模态实现（视觉塔 / 预处理 / 视频 prompt 展开）。
// 数值语义与 HF transformers muse_glimmer 对齐，详见 muse_glimmer_mm.h。
#include "models/muse-glimmer/muse_glimmer_mm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "common/log.h"
#include "duma/reference_ops.h"

namespace lhm {

namespace {

inline float gelu_erf_f(float x) { return duma::ref::gelu_erf(x); }

void layernorm_row(const float* x, const float* w, const float* b, int n,
                   float eps, float* y) {
    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += (double)x[i];
    mean /= (double)n;
    double var = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = (double)x[i] - mean;
        var += d * d;
    }
    var /= (double)n;
    const float inv = (float)(1.0 / std::sqrt(var + (double)eps));
    for (int i = 0; i < n; ++i)
        y[i] = ((float)((double)x[i] - mean) * inv) * w[i] + b[i];
}

// HF smart_resize（Muse Glimmer 图像/视频处理器）：
// 在 merged-token 预算 max_tokens 下选取最贴近原始宽高比的整数
// (patches_h, patches_w)（单位 factor = patch_size*merge_size 像素）。
void smart_resize_muse(int w, int h, int factor, int max_tokens,
                       int& out_w, int& out_h) {
    if (factor <= 0) factor = 1;
    if (max_tokens <= 0) max_tokens = 1;
    double ideal_h = (double)h / (double)factor;
    double ideal_w = (double)w / (double)factor;
    const double ratio = ideal_h > 0.0 ? ideal_w / ideal_h : 1.0;
    if (ideal_h * ideal_w > (double)max_tokens) {
        ideal_h = std::sqrt((double)max_tokens / ratio);
        ideal_w = ideal_h * ratio;
    }
    const double hf = std::floor(ideal_h), hc = std::ceil(ideal_h);
    const double wf = std::floor(ideal_w), wc = std::ceil(ideal_w);
    const double hs[2] = {hf, hc};
    const double ws[2] = {wf, wc};
    double best_h = 0.0, best_w = 0.0;
    double best_err = 1e300;
    bool found = false;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            const double ph = hs[a], pw = ws[b];
            if (ph < 1.0 || pw < 1.0) continue;
            if (ph * pw > (double)max_tokens) continue;
            const double err = std::fabs(ph / pw - (double)h / (double)w);
            if (!found || err < best_err) {
                found = true;
                best_err = err;
                best_h = ph;
                best_w = pw;
            }
        }
    }
    if (!found) {
        best_h = std::max(1.0, std::nearbyint(ideal_h));
        best_w = std::max(1.0, std::nearbyint(ideal_w));
    }
    out_h = (int)best_h * factor;
    out_w = (int)best_w * factor;
}

// 一维 bilinear（align_corners=False, padding zeros）taps/weight。
void axis_taps(float src, int side, int& t0, int& t1, float& w0, float& w1) {
    const float fl = std::floor(src);
    t0 = (int)fl;
    t1 = t0 + 1;
    const float frac = src - fl;
    w0 = 1.f - frac;
    w1 = frac;
    if (t0 < 0 || t0 >= side) w0 = 0.f;
    if (t1 < 0 || t1 >= side) w1 = 0.f;
    t0 = std::min(side - 1, std::max(0, t0));
    t1 = std::min(side - 1, std::max(0, t1));
    if (w0 == 0.f) t0 = 0;
    if (w1 == 0.f) t1 = 0;
}

} // namespace

// ---------------------------------------------------------------------------
// 配置解析
// ---------------------------------------------------------------------------
void MuseGlimmer::MM::parse_config(const LmfReader& lmf, int text_hidden_in) {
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
    text_hidden = text_hidden_in;

    VCfg c{};
    c.hidden = gi("vision.hidden_size", 1536);
    c.layers = gi("vision.num_hidden_layers", 50);
    c.heads = gi("vision.num_attention_heads", 16);
    c.inter = gi("vision.intermediate_size", 8960);
    c.patch = gi("vision.patch_size", 14);
    c.temporal = gi("vision.patch_temporal", 2);
    c.merge = gi("vision.merge_size", 2);
    c.pos_h = gi("vision.pos_emb_height", 32);
    c.pos_w = gi("vision.pos_emb_width", 32);
    c.ln_eps = gf("vision.layer_norm_eps", 1e-5f);
    c.rope_theta = gf("vision.rope_theta", 10000.f);
    c.text_rms_eps = gf("model.rms_norm_eps", 1e-5f);
    c.out_hidden = gi("model.out_hidden_size", c.merge * c.merge * c.hidden);
    c.adapter_hidden = gi("model.projector_hidden_size", 4096);
    c.image_max_tokens = gi("image.max_image_tokens", 4096);
    c.video_max_frame_tokens = gi("video.max_video_frame_tokens", 256);
    c.video_num_frames = gi("video.num_frames", 600);
    c.video_fps = gf("video.fps", 2.0f);
    // 本地视频帧上限保护：全量 600 帧（最大 15 万视觉 token）在 CPU
    // 视觉塔上不可行；默认夹到 32 帧（16 个 temporal 组），可由 lmf KV
    // vision.video_max_frames 覆盖（<=0 表示不夹）。
    const int local_cap = gi("vision.video_max_frames", 32);
    if (local_cap > 0 && c.video_num_frames > local_cap)
        c.video_num_frames = local_cap;
    if (c.heads > 0) c.head_dim = c.hidden / c.heads;
    c.window_patches = c.pos_h;   // window_size(=pos_h*patch)/patch
    c.layer_types.assign((size_t)c.layers, "window_attention");
    for (const auto& kv : lmf.kv()) {
        if (kv.key == "vision.layer_types" &&
            (int)kv.as.size() == c.layers) {
            c.layer_types = kv.as;
            break;
        }
    }
    if ((int)c.layer_types.size() != c.layers) {
        c.layer_types.assign((size_t)c.layers, "window_attention");
        for (int i = 0; i < c.layers; ++i)
            if ((i + 1) % 4 == 0 || i == c.layers - 1)
                c.layer_types[(size_t)i] = "full_attention";
    }

    // processor_config.json 资产：image_mean/std、最大 token 预算等
    std::string ppath;
    if (lmf.read_asset("processor_config.json", ppath)) {
        try {
            const nlohmann::json j = nlohmann::json::parse(ppath);
            if (j.contains("image_processor") &&
                j["image_processor"].is_object()) {
                const auto& ip = j["image_processor"];
                if (ip.contains("max_image_tokens") &&
                    ip["max_image_tokens"].is_number_integer())
                    c.image_max_tokens = ip["max_image_tokens"].get<int>();
                auto read3 = [&](const char* key, float dst[3]) {
                    if (!ip.contains(key) || !ip[key].is_array() ||
                        ip[key].size() != 3)
                        return;
                    for (int i = 0; i < 3; ++i)
                        if (ip[key][(size_t)i].is_number())
                            dst[i] = ip[key][(size_t)i].get<float>();
                };
                read3("image_mean", c.mean);
                read3("image_std", c.stdv);
            }
            if (j.contains("video_processor") &&
                j["video_processor"].is_object()) {
                const auto& vp = j["video_processor"];
                if (vp.contains("max_video_frame_tokens") &&
                    vp["max_video_frame_tokens"].is_number_integer())
                    c.video_max_frame_tokens =
                        vp["max_video_frame_tokens"].get<int>();
                if (vp.contains("num_frames") &&
                    vp["num_frames"].is_number_integer())
                    c.video_num_frames = vp["num_frames"].get<int>();
                if (vp.contains("fps") && vp["fps"].is_number())
                    c.video_fps = vp["fps"].get<float>();
                if (vp.contains("temporal_patch_size") &&
                    vp["temporal_patch_size"].is_number_integer())
                    c.temporal =
                        vp["temporal_patch_size"].get<int>();
                if (local_cap > 0 &&
                    c.video_num_frames > local_cap)
                    c.video_num_frames = local_cap;
            }
        } catch (const std::exception&) {
            // 解析失败保留 KV / 默认值
        }
    }
    vcfg = c;
}

// ---------------------------------------------------------------------------
// 权重加载
// ---------------------------------------------------------------------------
bool MuseGlimmer::MM::load_weights(const LmfReader& lmf,
                                   const MuseGlimmer& host) {
    if (!has_vision) return true;
    const VCfg& c = vcfg;
    auto grab = [&](const char* wname, WMat& w, const char* bname,
                    std::vector<float>& b, int want_rows) -> bool {
        w = host.find_wmat(lmf, wname);
        if (w.rows != want_rows) {
            LHM_ERROR("muse_glimmer::mm: missing/bad {} ({}x{}, want rows "
                      "{})", wname, w.rows, w.cols, want_rows);
            return false;
        }
        if (!host.load_f32vec(lmf, bname, b) ||
            (int)b.size() != want_rows) {
            LHM_ERROR("muse_glimmer::mm: missing/bad {}", bname);
            return false;
        }
        return true;
    };
    patch_w = host.find_wmat(
        lmf, "vision_tower.patch_embedder.patch_embedding.weight");
    const int patch_dim = c.temporal * 3 * c.patch * c.patch;
    if (patch_w.rows != c.hidden || patch_w.cols != patch_dim) {
        LHM_ERROR("muse_glimmer::mm: patch_embedding 尺寸不符 ({}x{}, 期望 "
                  "{}x{})", patch_w.rows, patch_w.cols, c.hidden, patch_dim);
        return false;
    }
    if (!host.load_f32vec(
            lmf, "vision_tower.patch_embedder.position_embedding_table.weight",
            pos_table) ||
        (int)pos_table.size() != c.pos_h * c.pos_w * c.hidden) {
        LHM_ERROR("muse_glimmer::mm: position_embedding_table 缺失/尺寸不符");
        return false;
    }
    if (!host.load_f32vec(lmf, "vision_tower.ln_pre.weight", ln_pre_w) ||
        !host.load_f32vec(lmf, "vision_tower.ln_pre.bias", ln_pre_b) ||
        !host.load_f32vec(lmf, "vision_tower.ln_post.weight", ln_post_w) ||
        !host.load_f32vec(lmf, "vision_tower.ln_post.bias", ln_post_b) ||
        (int)ln_pre_w.size() != c.hidden ||
        (int)ln_pre_b.size() != c.hidden ||
        (int)ln_post_w.size() != c.hidden ||
        (int)ln_post_b.size() != c.hidden) {
        LHM_ERROR("muse_glimmer::mm: ln_pre/ln_post 缺失/尺寸不符");
        return false;
    }
    layers.resize((size_t)c.layers);
    for (int i = 0; i < c.layers; ++i) {
        VLayer& L = layers[(size_t)i];
        const std::string p =
            "vision_tower.layers." + std::to_string(i) + ".";
        if (!grab((p + "attn.q_proj.weight").c_str(), L.q,
                  (p + "attn.q_proj.bias").c_str(), L.qb, c.hidden) ||
            !grab((p + "attn.k_proj.weight").c_str(), L.k,
                  (p + "attn.k_proj.bias").c_str(), L.kb, c.hidden) ||
            !grab((p + "attn.v_proj.weight").c_str(), L.v,
                  (p + "attn.v_proj.bias").c_str(), L.vb, c.hidden) ||
            !grab((p + "attn.proj.weight").c_str(), L.proj,
                  (p + "attn.proj.bias").c_str(), L.projb, c.hidden) ||
            !grab((p + "mlp.fc1.weight").c_str(), L.fc1,
                  (p + "mlp.fc1.bias").c_str(), L.fc1b, c.inter) ||
            !grab((p + "mlp.fc2.weight").c_str(), L.fc2,
                  (p + "mlp.fc2.bias").c_str(), L.fc2b, c.hidden)) {
            LHM_ERROR("muse_glimmer::mm: vision 层 {} 投影权重缺失/尺寸不符",
                      i);
            return false;
        }
        if (L.q.cols != c.hidden || L.k.cols != c.hidden ||
            L.v.cols != c.hidden || L.proj.cols != c.hidden ||
            L.fc1.cols != c.hidden || L.fc2.cols != c.inter) {
            LHM_ERROR("muse_glimmer::mm: vision 层 {} 投影列维不符", i);
            return false;
        }
        if (!host.load_f32vec(lmf, p + "norm1.weight", L.norm1_w) ||
            !host.load_f32vec(lmf, p + "norm1.bias", L.norm1_b) ||
            !host.load_f32vec(lmf, p + "norm2.weight", L.norm2_w) ||
            !host.load_f32vec(lmf, p + "norm2.bias", L.norm2_b) ||
            (int)L.norm1_w.size() != c.hidden ||
            (int)L.norm1_b.size() != c.hidden ||
            (int)L.norm2_w.size() != c.hidden ||
            (int)L.norm2_b.size() != c.hidden) {
            LHM_ERROR("muse_glimmer::mm: vision 层 {} norm 缺失/尺寸不符", i);
            return false;
        }
    }
    adapter_fc1 = host.find_wmat(lmf, "vision_adapter.fc1.weight");
    adapter_fc2 = host.find_wmat(lmf, "vision_adapter.fc2.weight");
    projection = host.find_wmat(lmf, "vision_projection.weight");
    if (adapter_fc1.rows != c.adapter_hidden ||
        adapter_fc1.cols != c.out_hidden ||
        adapter_fc2.rows != c.adapter_hidden ||
        adapter_fc2.cols != c.adapter_hidden ||
        projection.rows != text_hidden ||
        projection.cols != c.adapter_hidden) {
        LHM_ERROR("muse_glimmer::mm: adapter/projection 尺寸不符 "
                  "(fc1 {}x{} fc2 {}x{} proj {}x{}, 期望 {}x{} / {}x{} / "
                  "{}x{})",
                  adapter_fc1.rows, adapter_fc1.cols, adapter_fc2.rows,
                  adapter_fc2.cols, projection.rows, projection.cols,
                  c.adapter_hidden, c.out_hidden, c.adapter_hidden,
                  c.adapter_hidden, text_hidden, c.adapter_hidden);
        return false;
    }
    if ((int)c.layer_types.size() != c.layers) {
        LHM_ERROR("muse_glimmer::mm: layer_types 数量与层数不符");
        return false;
    }
    LHM_INFO("muse_glimmer::mm: vision tower ready (hidden={} layers={} "
             "heads={} hd={} inter={} patch={} temporal={} merge={} "
             "pos={}x{} out_hidden={} adapter={} text_hidden={} "
             "image_max_tokens={} video_frame_tokens={} video_frames={})",
             c.hidden, c.layers, c.heads, c.head_dim, c.inter, c.patch,
             c.temporal, c.merge, c.pos_h, c.pos_w, c.out_hidden,
             c.adapter_hidden, text_hidden, c.image_max_tokens,
             c.video_max_frame_tokens, c.video_num_frames);
    return true;
}

// ---------------------------------------------------------------------------
// 规划 / token 计数
// ---------------------------------------------------------------------------
MuseGlimmer::MM::ImagePlan MuseGlimmer::MM::plan_image(int w, int h) const {
    ImagePlan p;
    if (w <= 0 || h <= 0 || vcfg.patch <= 0 || vcfg.merge <= 0) return p;
    const int factor = vcfg.patch * vcfg.merge;
    smart_resize_muse(w, h, factor, vcfg.image_max_tokens, p.W, p.H);
    if (p.W <= 0 || p.H <= 0) return p;
    p.ph = p.H / vcfg.patch;
    p.pw = p.W / vcfg.patch;
    p.tokens = (p.ph / vcfg.merge) * (p.pw / vcfg.merge);
    return p;
}

bool MuseGlimmer::MM::plan_video(const media::Video& video,
                                 VideoPlan& p) const {
    p = VideoPlan{};
    const int total = (int)video.frames.size();
    if (total <= 0 || vcfg.patch <= 0 || vcfg.merge <= 0) return false;
    const int w = video.frames[0].w, h = video.frames[0].h;
    if (w <= 0 || h <= 0) return false;
    const int tp = std::max(1, vcfg.temporal);
    const double src_fps = video.fps > 0.0 ? video.fps : 24.0;
    int n = (int)((double)total * (double)vcfg.video_fps / src_fps);
    n = std::min(n, vcfg.video_num_frames);
    n = std::min(n, total);
    n = std::max(tp, (n / tp) * tp);
    n = std::min(n, total);
    if (n <= 0) return false;
    p.idx.resize((size_t)n);
    for (int i = 0; i < n; ++i)
        p.idx[(size_t)i] =
            (n == 1) ? 0
                     : (int)(((int64_t)i * (int64_t)(total - 1)) /
                             (int64_t)(n - 1));
    p.grid_t = (n + tp - 1) / tp;
    p.group_ts.resize((size_t)p.grid_t);
    for (int g = 0; g < p.grid_t; ++g) {
        const int si = std::min(2 * g, n - 1);
        p.group_ts[(size_t)g] = (double)p.idx[(size_t)si] / src_fps;
    }
    const int factor = vcfg.patch * vcfg.merge;
    smart_resize_muse(w, h, factor, vcfg.video_max_frame_tokens, p.W, p.H);
    if (p.W <= 0 || p.H <= 0) return false;
    p.ph = p.H / vcfg.patch;
    p.pw = p.W / vcfg.patch;
    p.tokens_per_group = (p.ph / vcfg.merge) * (p.pw / vcfg.merge);
    p.tokens = p.grid_t * p.tokens_per_group;
    return p.tokens > 0;
}

int MuseGlimmer::MM::image_token_count(const media::Image& img) const {
    if (!has_vision) return -1;
    const ImagePlan p = plan_image(img.w, img.h);
    return p.tokens > 0 ? p.tokens : -1;
}

int MuseGlimmer::MM::video_token_count(const media::Video& video) const {
    if (!has_vision) return -1;
    VideoPlan p;
    if (!plan_video(video, p)) return -1;
    return p.tokens;
}

bool MuseGlimmer::MM::build_video_prompt(const media::Video& video,
                                         MediaPrompt& out) const {
    out = MediaPrompt{};
    VideoPlan p;
    if (!plan_video(video, p)) return false;
    std::string s = "<|vid_start|>";
    char buf[64];
    for (int g = 0; g < p.grid_t; ++g) {
        std::snprintf(buf, sizeof(buf), "Time: %.1fs",
                      p.group_ts[(size_t)g]);
        s += buf;
        for (int t = 0; t < p.tokens_per_group; ++t) s += "<|video|>";
        s += (g + 1 < p.grid_t) ? "<|vid_frame_separator|>" : "<|vid_end|>";
        out.spans.push_back(
            MediaEmbSpan{"<|video|>", p.tokens_per_group,
                         g * p.tokens_per_group});
    }
    out.text = std::move(s);
    return true;
}

// ---------------------------------------------------------------------------
// 视觉编码
// ---------------------------------------------------------------------------
bool MuseGlimmer::MM::encode_frames(const std::vector<media::Image>& frames,
                                    int grid_t, int W, int H, int ph, int pw,
                                    std::vector<float>& out,
                                    const MuseGlimmer& host) const {
    const auto t_start = std::chrono::steady_clock::now();
    out.clear();
    const VCfg& c = vcfg;
    const int hidden = c.hidden;
    const int nh = c.heads;
    const int hd = c.head_dim;
    const int P = c.patch;
    const int Tp = c.temporal;
    const int ng = grid_t * Tp;
    if (grid_t <= 0 || (int)frames.size() < ng || W <= 0 || H <= 0 ||
        ph * P != H || pw * P != W)
        return false;
    if (c.pos_h != c.pos_w || c.pos_h <= 0) {
        LHM_ERROR("muse_glimmer::mm: pos_emb_height({}) != pos_emb_width({})"
                  "，非方形位置表不支持", c.pos_h, c.pos_w);
        return false;
    }
    const int T = grid_t * ph * pw;

    // ---- 1) resize(Lanczos antialias) + normalize --------------------
    auto to_chw = [&](const media::Image& img, std::vector<float>& chw,
                      std::vector<float>& resized) {
        chw.assign((size_t)3 * (size_t)img.w * (size_t)img.h, 0.f);
        for (int y = 0; y < img.h; ++y) {
            const uint8_t* row = img.rgb.data() + (size_t)y * img.w * 3;
            for (int x = 0; x < img.w; ++x)
                for (int cc = 0; cc < 3; ++cc)
                    chw[((size_t)cc * img.h + y) * img.w + x] =
                        (float)row[(size_t)x * 3 + cc] / 255.f;
        }
        media::resize_lanczos_antialias(chw.data(), img.w, img.h, 3, W, H,
                                        resized);
        // 对齐 torchvision uint8 输出：clamp + 四舍五入回 [0,1] 再归一化
        const size_t np = (size_t)W * H;
        for (int cc = 0; cc < 3; ++cc) {
            float* pl = resized.data() + (size_t)cc * np;
            for (size_t i = 0; i < np; ++i) {
                float v = std::min(1.f, std::max(0.f, pl[i]));
                v = (float)std::lround(v * 255.f) / 255.f;
                pl[i] = (v - c.mean[cc]) /
                        (c.stdv[cc] != 0.f ? c.stdv[cc] : 1.f);
            }
        }
    };
    std::vector<std::vector<float>> chw_frames((size_t)ng);
    std::vector<float> scratch_chw, scratch_resized;
    for (int i = 0; i < ng; ++i) {
        to_chw(frames[(size_t)i], scratch_chw, scratch_resized);
        chw_frames[(size_t)i] = scratch_resized;
    }

    // ---- 2) patchify：布局 (temporal, channel, patch, patch) ----------
    const int in_dim = Tp * 3 * P * P;
    std::vector<float> X((size_t)T * (size_t)in_dim);
    for (int g = 0; g < grid_t; ++g) {
        for (int py = 0; py < ph; ++py) {
            for (int px = 0; px < pw; ++px) {
                const size_t row =
                    (size_t)((g * ph + py) * pw + px) * (size_t)in_dim;
                int idx = 0;
                for (int t = 0; t < Tp; ++t) {
                    const float* fr = chw_frames[(size_t)(g * Tp + t)].data();
                    for (int cc = 0; cc < 3; ++cc) {
                        const float* plane = fr + (size_t)cc * W * H;
                        for (int dy = 0; dy < P; ++dy) {
                            const float* srow =
                                plane + (size_t)(py * P + dy) * W + px * P;
                            std::memcpy(X.data() + row + idx, srow,
                                        sizeof(float) * (size_t)P);
                            idx += P;
                        }
                    }
                }
            }
        }
    }

    // ---- 3) patch embedding + 加性位置编码 -----------------------------
    std::vector<float> x((size_t)T * (size_t)hidden);
    host.wgemm(patch_w, X.data(), T, x.data());
    // 单帧网格的位置编码（bilinear align_corners=False, padding zeros，
    // 复刻 get_vision_interpolation_indices_and_weights(grid_thw[:,[0,2,1]])）
    const int side = c.pos_h;
    const int frame_tok = ph * pw;
    std::vector<float> pos_frame((size_t)frame_tok * (size_t)hidden);
    host.parallel_for(frame_tok, 1, [&](int64_t p0, int64_t p1) {
        for (int64_t n = p0; n < p1; ++n) {
            const int row = (int)n / ph;   // helper 语义：widths = ph
            const int col = (int)n % ph;
            const float src_r = ((float)row + 0.5f) * (float)side /
                                    (float)pw - 0.5f;
            const float src_c = ((float)col + 0.5f) * (float)side /
                                    (float)ph - 0.5f;
            int tr0, tr1, tc0, tc1;
            float wr0, wr1, wc0, wc1;
            axis_taps(src_r, side, tr0, tr1, wr0, wr1);
            axis_taps(src_c, side, tc0, tc1, wc0, wc1);
            const float* t00 =
                pos_table.data() + (size_t)(tr0 * side + tc0) * hidden;
            const float* t01 =
                pos_table.data() + (size_t)(tr0 * side + tc1) * hidden;
            const float* t10 =
                pos_table.data() + (size_t)(tr1 * side + tc0) * hidden;
            const float* t11 =
                pos_table.data() + (size_t)(tr1 * side + tc1) * hidden;
            float* dst = pos_frame.data() + (size_t)n * hidden;
            const float a00 = wr0 * wc0, a01 = wr0 * wc1;
            const float a10 = wr1 * wc0, a11 = wr1 * wc1;
            for (int d = 0; d < hidden; ++d)
                dst[d] = a00 * t00[d] + a01 * t01[d] + a10 * t10[d] +
                         a11 * t11[d];
        }
    });
    host.parallel_for((int64_t)T, 32, [&](int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
            const int p = (int)(t % frame_tok);
            float* rowx = x.data() + (size_t)t * hidden;
            const float* pe = pos_frame.data() + (size_t)p * hidden;
            for (int d = 0; d < hidden; ++d) rowx[d] += pe[d];
        }
    });

    // ---- 4) ln_pre（x -> x_norm，保留 x 布局用于窗口重排）-------------
    std::vector<float> xr((size_t)T * (size_t)hidden);
    host.parallel_for((int64_t)T, 32, [&](int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t)
            layernorm_row(x.data() + (size_t)t * hidden, ln_pre_w.data(),
                          ln_pre_b.data(), hidden, c.ln_eps,
                          xr.data() + (size_t)t * hidden);
    });
    x.clear();
    x.shrink_to_fit();

    // ---- 5) window index / segments（spatial_merge_size = 1）----------
    struct Seg {
        int start;
        int len;
    };
    std::vector<int> win_idx;
    win_idx.reserve((size_t)T);
    std::vector<Seg> win_segs, full_segs;
    const int wp = c.window_patches;
    for (int g = 0; g < grid_t; ++g) {
        const int base = g * ph * pw;
        full_segs.push_back({base, ph * pw});
        const int nwh = (ph + wp - 1) / wp;
        const int nww = (pw + wp - 1) / wp;
        for (int wy = 0; wy < nwh; ++wy) {
            for (int wx = 0; wx < nww; ++wx) {
                const int start = (int)win_idx.size();
                for (int ry = 0; ry < wp; ++ry) {
                    const int y = wy * wp + ry;
                    if (y >= ph) break;
                    for (int rx = 0; rx < wp; ++rx) {
                        const int xx = wx * wp + rx;
                        if (xx >= pw) break;
                        win_idx.push_back(base + y * pw + xx);
                    }
                }
                const int len = (int)win_idx.size() - start;
                if (len > 0) win_segs.push_back({start, len});
            }
        }
    }
    // xw = xr[window_index]
    std::vector<float> xw((size_t)T * (size_t)hidden);
    host.parallel_for((int64_t)T, 32, [&](int64_t t0, int64_t t1) {
        for (int64_t w = t0; w < t1; ++w)
            std::memcpy(xw.data() + (size_t)w * hidden,
                        xr.data() + (size_t)win_idx[(size_t)w] * hidden,
                        sizeof(float) * (size_t)hidden);
    });
    // xr 保留到第 8 步逆窗口重排 + ln_post 写回（不能再提前释放）。

    // ---- 6) 视觉 axial 2D RoPE 表（按 window 顺序逐 token）-------------
    const int half = hd / 2;       // 48
    const int nfreq = hd / 4;      // 24
    if (hd % 4 != 0) {
        LHM_ERROR("muse_glimmer::mm: head_dim {} 不是 4 的倍数", hd);
        return false;
    }
    std::vector<float> inv_freq((size_t)nfreq);
    for (int k = 0; k < nfreq; ++k)
        inv_freq[(size_t)k] = duma::ref::rope_freq(k, half, c.rope_theta);
    std::vector<float> rope_cos((size_t)T * (size_t)half);
    std::vector<float> rope_sin((size_t)T * (size_t)half);
    host.parallel_for((int64_t)T, 32, [&](int64_t w0, int64_t w1) {
        for (int64_t w = w0; w < w1; ++w) {
            const int orig = win_idx[(size_t)w];
            const int within = orig % frame_tok;
            const int h_idx = within / pw;
            const int w_idx = within % pw;
            const float cw = (float)(w_idx + 1);
            const float ch = (float)(h_idx + 1);
            float* co = rope_cos.data() + (size_t)w * half;
            float* si = rope_sin.data() + (size_t)w * half;
            for (int k = 0; k < nfreq; ++k) {
                const float aw = cw * inv_freq[(size_t)k];
                const float ah = ch * inv_freq[(size_t)k];
                co[k] = std::cos(aw);
                si[k] = std::sin(aw);
                co[nfreq + k] = std::cos(ah);
                si[nfreq + k] = std::sin(ah);
            }
        }
    });

    // ---- 7) vision blocks ---------------------------------------------
    std::vector<float> normed((size_t)T * hidden);
    std::vector<float> q((size_t)T * hidden), k((size_t)T * hidden),
        v((size_t)T * hidden), attn((size_t)T * hidden),
        proj((size_t)T * hidden), f1((size_t)T * c.inter),
        f2((size_t)T * hidden);
    const float attn_scale = 1.f / std::sqrt((float)hd);

    for (int bi = 0; bi < c.layers; ++bi) {
        const VLayer& L = layers[(size_t)bi];
        const bool is_window =
            c.layer_types[(size_t)bi].find("window") != std::string::npos;
        const std::vector<Seg>& segs = is_window ? win_segs : full_segs;

        // norm1 + q/k/v 投影 + bias
        host.parallel_for((int64_t)T, 32, [&](int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t)
                layernorm_row(xw.data() + (size_t)t * hidden,
                              L.norm1_w.data(), L.norm1_b.data(), hidden,
                              c.ln_eps, normed.data() + (size_t)t * hidden);
        });
        host.wgemm(L.q, normed.data(), T, q.data());
        host.wgemm(L.k, normed.data(), T, k.data());
        host.wgemm(L.v, normed.data(), T, v.data());
        host.parallel_for((int64_t)T, 16, [&](int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                float* qr = q.data() + (size_t)t * hidden;
                float* kr = k.data() + (size_t)t * hidden;
                float* vr = v.data() + (size_t)t * hidden;
                for (int d = 0; d < hidden; ++d) {
                    qr[d] += L.qb[(size_t)d];
                    kr[d] += L.kb[(size_t)d];
                    vr[d] += L.vb[(size_t)d];
                }
                // axial RoPE（整 head 旋转：前 half 与后 half 成对）
                const float* co = rope_cos.data() + (size_t)t * half;
                const float* si = rope_sin.data() + (size_t)t * half;
                for (int hh = 0; hh < nh; ++hh) {
                    for (int part = 0; part < 2; ++part) {
                        float* base = (part == 0 ? qr : kr) + hh * hd;
                        for (int d = 0; d < half; ++d) {
                            const float x0 = base[d], x1 = base[d + half];
                            const float cc = co[d], ss = si[d];
                            base[d] = x0 * cc - x1 * ss;
                            base[d + half] = x1 * cc + x0 * ss;
                        }
                    }
                }
            }
        });

        // attention（每段内部双向全注意力，无因果；任务 = 段 × head）
        std::fill(attn.begin(), attn.end(), 0.f);
        const int64_t ntasks = (int64_t)segs.size() * nh;
        host.parallel_for(ntasks, 1, [&](int64_t task0, int64_t task1) {
            std::vector<float> sc;
            for (int64_t task = task0; task < task1; ++task) {
                const int si_idx = (int)(task / nh);
                const int hh = (int)(task % nh);
                const Seg& s = segs[(size_t)si_idx];
                if (s.len <= 0) continue;
                if ((int)sc.size() < s.len) sc.resize((size_t)s.len);
                for (int i = 0; i < s.len; ++i) {
                    const int ti = s.start + i;
                    const float* qv =
                        q.data() + (size_t)ti * hidden + hh * hd;
                    for (int j = 0; j < s.len; ++j) {
                        const int tj = s.start + j;
                        const float* kv =
                            k.data() + (size_t)tj * hidden + hh * hd;
                        sc[(size_t)j] = dot_f32(qv, kv, hd) * attn_scale;
                    }
                    duma::ref::softmax_row<double>(sc.data(), s.len,
                                                   sc.data());
                    float o[256];
                    std::memset(o, 0, sizeof(float) * (size_t)hd);
                    for (int j = 0; j < s.len; ++j) {
                        const float wgt = sc[(size_t)j];
                        const float* vv = v.data() +
                                          (size_t)(s.start + j) * hidden +
                                          hh * hd;
                        for (int d = 0; d < hd; ++d) o[d] += wgt * vv[d];
                    }
                    float* dst =
                        attn.data() + (size_t)ti * hidden + hh * hd;
                    std::memcpy(dst, o, sizeof(float) * (size_t)hd);
                }
            }
        });

        // proj + bias + 残差
        host.wgemm(L.proj, attn.data(), T, proj.data());
        host.parallel_for((int64_t)T * hidden, 4096,
                          [&](int64_t r0, int64_t r1) {
                              for (int64_t r = r0; r < r1; ++r) {
                                  const int d = (int)(r % hidden);
                                  xw[(size_t)r] +=
                                      proj[(size_t)r] + L.projb[(size_t)d];
                              }
                          });

        // norm2 + MLP（fc1 -> gelu(erf) -> fc2）+ 残差
        host.parallel_for((int64_t)T, 32, [&](int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t)
                layernorm_row(xw.data() + (size_t)t * hidden,
                              L.norm2_w.data(), L.norm2_b.data(), hidden,
                              c.ln_eps, normed.data() + (size_t)t * hidden);
        });
        host.wgemm(L.fc1, normed.data(), T, f1.data());
        host.parallel_for((int64_t)T, 16, [&](int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                float* r1 = f1.data() + (size_t)t * c.inter;
                for (int d = 0; d < c.inter; ++d)
                    r1[d] = gelu_erf_f(r1[d] + L.fc1b[(size_t)d]);
            }
        });
        host.wgemm(L.fc2, f1.data(), T, f2.data());
        host.parallel_for((int64_t)T * hidden, 4096,
                          [&](int64_t r0, int64_t r1) {
                              for (int64_t r = r0; r < r1; ++r) {
                                  const int d = (int)(r % hidden);
                                  xw[(size_t)r] +=
                                      f2[(size_t)r] + L.fc2b[(size_t)d];
                              }
                          });
    }

    // ---- 8) 逆窗口重排 + ln_post + pixel_shuffle ----------------------
    host.parallel_for((int64_t)T, 32, [&](int64_t w0, int64_t w1) {
        for (int64_t w = w0; w < w1; ++w) {
            const int orig = win_idx[(size_t)w];
            layernorm_row(xw.data() + (size_t)w * hidden, ln_post_w.data(),
                          ln_post_b.data(), hidden, c.ln_eps,
                          xr.data() + (size_t)orig * hidden);
        }
    });
    xw.clear();
    xw.shrink_to_fit();
    const int mg = c.merge;
    const int oph = ph / mg, opw = pw / mg;
    const int ntok = grid_t * oph * opw;
    const int merged_dim = mg * mg * hidden;
    if (ntok <= 0 || merged_dim != c.out_hidden) {
        LHM_ERROR("muse_glimmer::mm: pixel_shuffle 尺寸不符 (ntok={}, "
                  "merged_dim={}, out_hidden={})", ntok, merged_dim,
                  c.out_hidden);
        return false;
    }
    std::vector<float> merged((size_t)ntok * (size_t)merged_dim);
    host.parallel_for((int64_t)ntok, 4, [&](int64_t o0, int64_t o1) {
        const int f2 = mg * mg;
        for (int64_t o = o0; o < o1; ++o) {
            const int bx = (int)(o % opw);
            const int by = (int)((o / opw) % oph);
            const int g = (int)(o / (opw * oph));
            float* dst = merged.data() + (size_t)o * merged_dim;
            // HF：view(-1, f*f, dim).permute(0,2,1).reshape(-1, dim*f*f)
            // → 合并向量布局为通道外层 [c][dy*m+dx]，而非像素外层。
            for (int dy = 0; dy < mg; ++dy) {
                for (int dx = 0; dx < mg; ++dx) {
                    const int p = (g * ph + by * mg + dy) * pw +
                                  bx * mg + dx;
                    const int k = dy * mg + dx;
                    const float* src =
                        xr.data() + (size_t)p * hidden;
                    for (int cc = 0; cc < hidden; ++cc)
                        dst[(size_t)cc * f2 + k] = src[cc];
                }
            }
        }
    });
    xr.clear();
    xr.shrink_to_fit();

    // ---- 9) adapter + projection + 无权重 RMSNorm ---------------------
    std::vector<float> h1((size_t)ntok * (size_t)c.adapter_hidden);
    std::vector<float> h2((size_t)ntok * (size_t)c.adapter_hidden);
    host.wgemm(adapter_fc1, merged.data(), ntok, h1.data());
    for (float& val : h1) val = gelu_erf_f(val);
    host.wgemm(adapter_fc2, h1.data(), ntok, h2.data());
    for (float& val : h2) val = gelu_erf_f(val);
    out.resize((size_t)ntok * (size_t)text_hidden);
    host.wgemm(projection, h2.data(), ntok, out.data());
    const float eps = c.text_rms_eps;
    host.parallel_for((int64_t)ntok, 8, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            float* row = out.data() + (size_t)r * text_hidden;
            double ss = 0.0;
            for (int d = 0; d < text_hidden; ++d)
                ss += (double)row[d] * (double)row[d];
            const float inv =
                (float)(1.0 / std::sqrt(ss / (double)text_hidden +
                                        (double)eps));
            for (int d = 0; d < text_hidden; ++d) row[d] *= inv;
        }
    });
    for (size_t i = 0; i < out.size(); ++i) {
        if (!std::isfinite(out[i])) {
            LHM_ERROR("muse_glimmer::mm: vision encode produced non-finite "
                      "value at element {}", i);
            out.clear();
            return false;
        }
    }
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t_start)
                          .count();
    LHM_INFO("muse_glimmer::mm: vision encode {} temporal-group(s) "
             "{}x{} ({}x{} patches) -> {} patches, {} tokens, {:.0f} ms",
             grid_t, W, H, ph, pw, T, ntok, ms);
    return true;
}

bool MuseGlimmer::MM::encode_image(const media::Image& img,
                                   std::vector<float>& out,
                                   const MuseGlimmer& host) const {
    out.clear();
    if (!has_vision) return false;
    const ImagePlan p = plan_image(img.w, img.h);
    if (p.tokens <= 0) return false;
    const int tp = std::max(1, vcfg.temporal);
    std::vector<media::Image> frames;
    frames.reserve((size_t)tp);
    for (int i = 0; i < tp; ++i) frames.push_back(img);
    return encode_frames(frames, 1, p.W, p.H, p.ph, p.pw, out, host);
}

bool MuseGlimmer::MM::encode_video(const media::Video& video,
                                   std::vector<float>& out,
                                   const MuseGlimmer& host) const {
    out.clear();
    if (!has_vision || video.frames.empty()) return false;
    VideoPlan p;
    if (!plan_video(video, p)) return false;
    const int tp = std::max(1, vcfg.temporal);
    const int need = p.grid_t * tp;
    std::vector<media::Image> frames;
    frames.reserve((size_t)need);
    for (int i = 0; i < need; ++i) {
        const int si = std::min(i, (int)p.idx.size() - 1);
        frames.push_back(video.frames[(size_t)p.idx[(size_t)si]]);
    }
    LHM_INFO("muse_glimmer::mm: video {} frames (fps={:.2f}) -> sample {} "
             "({} groups) -> resize {}x{} ({} tokens)",
             video.frames.size(), video.fps, p.idx.size(), p.grid_t, p.W,
             p.H, p.tokens);
    return encode_frames(frames, p.grid_t, p.W, p.H, p.ph, p.pw, out, host);
}

} // namespace lhm
