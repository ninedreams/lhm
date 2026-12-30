// Qwen3.5-VL 视觉塔实现（结构见 qwen35_vl.h 声明）。
//
// 为什么视觉塔不入 duma 图：
//   1. 视觉塔是每轮一次性的 prefill 前置计算（图片编码一次进
//      KV），不在逐 token 热路径，图化收益≈0；
//   2. 入图需要新增 OpType（conv3d / 2D attention / spatial
//      merge），牵动 KernelTable 9+ 注册点与 CUDA/Metal golden，
//      风险远大于收益；
//   3. 输出只经 set_input_embeddings 进入文本栈，文本图与既有
//      golden/CI 逐位不变。
// 计算全部走 ModelBase::wgemm（patches × cols 批量）+ parallel_for。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>

#include <nlohmann/json.hpp>

#include "common/log.h"
#include "duma/reference_ops.h"
#include "media/media.h"
#include "models/qwen/qwen35_vl.h"

namespace lhm {

namespace {

// 解析 lmf 内嵌的 JSON 配置资产：解析失败显式告警并返回空对象
// （调用方回退默认值，不让异常穿出 load_weights）。
nlohmann::json parse_asset_json(const char* name, const std::string& text) {
    try {
        return nlohmann::json::parse(text);
    } catch (const std::exception& e) {
        LHM_WARN("qwen35_vl: {} parse failed ({}), using defaults", name,
                 e.what());
        return nlohmann::json{};
    }
}

// 从 JSON 对象取 3 元 float 数组（缺键 / 形状不符 / 非数返回 false）。
bool json_float3(const nlohmann::json& j, const char* key, float dst[3]) {
    if (!j.is_object() || !j.contains(key)) return false;
    const auto& a = j.at(key);
    if (!a.is_array() || a.size() != 3) return false;
    for (int i = 0; i < 3; ++i) {
        if (!a[(size_t)i].is_number()) return false;
        dst[i] = a[(size_t)i].get<float>();
    }
    return true;
}

// 从 JSON 对象取正数（缺键 / 非数 / <=0 返回 0）。
double json_positive(const nlohmann::json& j, const char* key) {
    if (!j.is_object() || !j.contains(key)) return 0;
    const auto& v = j.at(key);
    if (!v.is_number()) return 0;
    const double d = v.get<double>();
    return d > 0 ? d : 0;
}

} // namespace

// ---------------------------------------------------------------------------
// 配置解析
// ---------------------------------------------------------------------------
ModelConfig Qwen35VL::parse_config(const LmfReader& lmf) const {
    // 视觉超参从 lmf KV "vision.*"（safetensors2lmf 把 config.json
    // 的 vision_config 展平写入；键名对齐 Qwen3.5-4B 实测 config）。
    ModelConfig cfg = Qwen35::parse_config(lmf);
    int64_t     v   = 0;
    if (lmf.get_int("vision.hidden_size", v) && v > 0) {
        cfg.vision_hidden = (int)v;   // >0 即视觉变体（Engine 不用此
                                      // 判定：arch 名即判定）
    }
    if (lmf.get_int("vision.depth", v)) cfg.vision_depth = (int)v;
    if (lmf.get_int("vision.num_heads", v)) cfg.vision_heads = (int)v;
    if (lmf.get_int("vision.intermediate_size", v))
        cfg.vision_inter = (int)v;
    if (lmf.get_int("vision.out_hidden_size", v) && v > 0)
        cfg.vision_out_hidden = (int)v;
    if (lmf.get_int("vision.patch_size", v) && v > 0)
        cfg.vision_patch = (int)v;
    if (lmf.get_int("vision.temporal_patch_size", v) && v > 0)
        cfg.vision_temporal = (int)v;
    // 键名兼容：Qwen3.5 是 vision.spatial_merge_size
    if (lmf.get_int("vision.spatial_merge_size", v) && v > 0)
        cfg.vision_merge = (int)v;
    else if (lmf.get_int("vision.merge_size", v) && v > 0)
        cfg.vision_merge = (int)v;
    if (lmf.get_int("vision.num_position_embeddings", v) && v > 0)
        cfg.vision_max_pos = (int)v;
    // 预处理像素预算（preprocessor size.shortest_edge / longest_edge
    // 由 converter 写入；vision.* 兜底）
    if (lmf.get_int("vision.min_pixels", v))
        cfg.vision_min_pixels = (int)v;
    if (lmf.get_int("vision.max_pixels", v))
        cfg.vision_max_pixels = (int)v;
    // 视频本地预算（可配置覆盖；缺键保留 ModelConfig 默认 1024 / 32）
    if (lmf.get_int("vision.video_max_tokens", v) && v > 0)
        cfg.vision_video_max_tokens = (int)v;
    if (lmf.get_int("vision.video_max_frames", v) && v > 0)
        cfg.vision_video_max_frames = (int)v;
    return cfg;
}

bool Qwen35VL::init(const ModelConfig& cfg, const std::string& backend) {
    // 视觉塔配置从 cfg_（parse_config 结果）取：Engine load 时先
    // parse_config 再 init，配置链路同文本栈。
    if (!Qwen35::init(cfg, backend)) return false;
    // -multimodal=false：不初始化视觉塔（后续 load_weights 同样跳过
    // visual.* 权重，省视觉参数内存；文本栈与纯文本模型完全一致）
    mm_enabled_ = cfg.multimodal;
    if (!mm_enabled_) {
        LHM_INFO("qwen35_vl: multimodal disabled, skip vision tower "
                 "(text-only mode)");
        return true;
    }
    // 默认值 = Qwen3.5-4B 实测（config.json vision_config）
    vcfg_.hidden     = cfg.vision_hidden > 0 ? cfg.vision_hidden : 1024;
    vcfg_.depth      = cfg.vision_depth > 0 ? cfg.vision_depth : 24;
    vcfg_.num_heads  = cfg.vision_heads > 0 ? cfg.vision_heads : 16;
    vcfg_.inter      = cfg.vision_inter > 0 ? cfg.vision_inter : 4096;
    vcfg_.out_hidden = cfg.vision_out_hidden > 0 ? cfg.vision_out_hidden
                                                 : 2560;
    vcfg_.patch      = cfg.vision_patch > 0 ? cfg.vision_patch : 16;
    vcfg_.temporal   = cfg.vision_temporal > 0 ? cfg.vision_temporal : 2;
    vcfg_.merge      = cfg.vision_merge > 0 ? cfg.vision_merge : 2;
    vcfg_.max_pos    = cfg.vision_max_pos > 0 ? cfg.vision_max_pos : 2304;
    // 预处理像素预算：preprocessor size.shortest_edge/longest_edge
    //（Qwen3.5-4B 实测 65536 / 16777216），再按 pos_embed 表上限
    // clamp：max_pixels = max_pos * patch^2（patch 网格不得超表）
    vcfg_.min_pixels = cfg.vision_min_pixels > 0 ? cfg.vision_min_pixels
                                                 : 65536;
    const int pos_cap = vcfg_.max_pos * vcfg_.patch * vcfg_.patch;
    int       want_max =
        cfg.vision_max_pixels > 0 ? cfg.vision_max_pixels : pos_cap;
    vcfg_.max_pixels = std::min(want_max, pos_cap);
    // 视频本地计算预算（KV 可配；<=0 用默认）
    vcfg_.v_tok_max = cfg.vision_video_max_tokens > 0
                          ? cfg.vision_video_max_tokens
                          : 1024;
    vcfg_.v_frames_max = cfg.vision_video_max_frames > 0
                             ? cfg.vision_video_max_frames
                             : 32;
    if (vcfg_.hidden % vcfg_.num_heads != 0) {
        LHM_ERROR("qwen35_vl: vision hidden {} not divisible by heads {}",
                  vcfg_.hidden, vcfg_.num_heads);
        return false;
    }
    // merger 输出必须等于文本 hidden（注入文本栈的 embedding 维度）
    if (vcfg_.out_hidden != cfg.hidden_size) {
        LHM_ERROR("qwen35_vl: vision out_hidden {} != text hidden {}",
                  vcfg_.out_hidden, cfg.hidden_size);
        return false;
    }
    vblocks_.resize((size_t)vcfg_.depth);
    return true;
}

bool Qwen35VL::load_weights(const LmfReader& lmf) {
    if (!Qwen35::load_weights(lmf)) return false;
    // -multimodal=false：不加载 visual.* 权重（视觉张量留在 lmf 里
    // 不读，mmap 不常驻，省视觉参数内存）
    if (!mm_enabled_) return true;

    // ---- preprocessor 配置（asset preprocessor_config.json）-----------
    // 用 nlohmann::json 解析 image_mean / image_std（缺失 / 解析失败时
    // 保持 VisionCfg 默认 CLIP 值）。
    std::string ppc;
    if (lmf.read_asset("preprocessor_config.json", ppc)) {
        const nlohmann::json pj =
            parse_asset_json("preprocessor_config.json", ppc);
        float m[3], s[3];
        if (json_float3(pj, "image_mean", m)) {
            vcfg_.mean[0] = m[0];
            vcfg_.mean[1] = m[1];
            vcfg_.mean[2] = m[2];
        }
        if (json_float3(pj, "image_std", s)) {
            vcfg_.stdv[0] = s[0];
            vcfg_.stdv[1] = s[1];
            vcfg_.stdv[2] = s[2];
        }
    } else {
        LHM_WARN("qwen35_vl: no preprocessor_config.json asset, use "
                 "default CLIP mean/std");
    }

    // ---- video_preprocessor_config.json：视频像素预算 + 抽帧参数 -------
    // 语义对齐 HF Qwen3VLVideoProcessor：size.shortest_edge/longest_edge
    // 是「全部帧合计」的像素预算（t_bar*h_bar*w_bar），fps/min_frames/
    // max_frames 是抽帧参数（Qwen3.5-4B 实测只有 size：shortest_edge=
    // 4096, longest_edge=25165824，fps/帧数走类默认 2/4/768）。
    std::string vppc;
    if (lmf.read_asset("video_preprocessor_config.json", vppc)) {
        const nlohmann::json vj =
            parse_asset_json("video_preprocessor_config.json", vppc);
        // size.* 优先取嵌套 "size" 对象，兼容顶层平铺写法
        const nlohmann::json vsize =
            (vj.is_object() && vj.contains("size") &&
             vj.at("size").is_object())
                ? vj.at("size")
                : vj;
        const double se = json_positive(vsize, "shortest_edge");
        const double le = json_positive(vsize, "longest_edge");
        if (se > 0) vcfg_.v_min_pixels = (int)se;
        if (le > 0) vcfg_.v_max_pixels = (int)le;
        const double fps = json_positive(vj, "fps");
        if (fps > 0) vcfg_.v_fps = (float)fps;
        const double minf = json_positive(vj, "min_frames");
        if (minf > 0) vcfg_.v_min_frames = (int)minf;
        const double maxf = json_positive(vj, "max_frames");
        if (maxf > 0) vcfg_.v_max_frames = (int)maxf;
        LHM_INFO("qwen35_vl: video preprocessor pixels [{}..{}] "
                 "fps={} frames [{}..{}]",
                 vcfg_.v_min_pixels, vcfg_.v_max_pixels,
                 (double)vcfg_.v_fps, vcfg_.v_min_frames,
                 vcfg_.v_max_frames);
    } else {
        LHM_INFO("qwen35_vl: no video_preprocessor_config.json asset, "
                 "video uses image pixel budget + default fps/frames");
    }
    // 未配置视频像素预算：回退图像预算（作为「总」预算，保守）
    if (vcfg_.v_max_pixels <= 0) vcfg_.v_max_pixels = vcfg_.max_pixels;
    if (vcfg_.v_min_pixels <= 0) vcfg_.v_min_pixels = vcfg_.min_pixels;

    // 视觉权重（safetensors2lmf 已把 "model.visual.*" 重命名为
    // "visual.*"；全部权重名/形状对齐 Qwen3.5-4B 实测 safetensors）。
    // 逐块加载辅助：WMat + bias（vector）必须同时存在
    auto grab = [&](const char* wname, WMat& w, const char* bname,
                    std::vector<float>& b, int want_rows) -> bool {
        w = find_wmat(lmf, wname);
        if (w.rows == 0 || w.rows != want_rows) {
            LHM_ERROR("qwen35_vl: missing/bad {}", wname);
            return false;
        }
        if (!load_f32vec(lmf, bname, b) || (int)b.size() != want_rows) {
            LHM_ERROR("qwen35_vl: missing/bad {}", bname);
            return false;
        }
        return true;
    };
    patch_w_ = find_wmat(lmf, "visual.patch_embed.proj.weight");
    if (patch_w_.rows != vcfg_.hidden) {
        LHM_ERROR("qwen35_vl: missing/bad visual.patch_embed.proj.weight");
        return false;
    }
    if (!load_f32vec(lmf, "visual.patch_embed.proj.bias", patch_b_) ||
        (int)patch_b_.size() != vcfg_.hidden) {
        LHM_ERROR("qwen35_vl: missing/bad visual.patch_embed.proj.bias");
        return false;
    }
    // pos_embed：[num_position_embeddings, hidden] 加性位置表
    if (!load_f32vec(lmf, "visual.pos_embed.weight", pos_embed_) ||
        (int)pos_embed_.size() !=
            vcfg_.max_pos * vcfg_.hidden) {
        LHM_ERROR("qwen35_vl: missing/bad visual.pos_embed.weight");
        return false;
    }
    for (int i = 0; i < vcfg_.depth; ++i) {
        VBlock& b = vblocks_[(size_t)i];
        const std::string p = "visual.blocks." + std::to_string(i) + ".";
        if (!grab((p + "attn.qkv.weight").c_str(), b.qkv,
                  (p + "attn.qkv.bias").c_str(), b.qkv_b,
                  3 * vcfg_.hidden))
            return false;
        if (!grab((p + "attn.proj.weight").c_str(), b.proj,
                  (p + "attn.proj.bias").c_str(), b.proj_b, vcfg_.hidden))
            return false;
        if (!grab((p + "mlp.linear_fc1.weight").c_str(), b.fc1,
                  (p + "mlp.linear_fc1.bias").c_str(), b.fc1_b,
                  vcfg_.inter))
            return false;
        if (!grab((p + "mlp.linear_fc2.weight").c_str(), b.fc2,
                  (p + "mlp.linear_fc2.bias").c_str(), b.fc2_b,
                  vcfg_.hidden))
            return false;
        if (!load_f32vec(lmf, p + "norm1.weight", b.norm1_w) ||
            !load_f32vec(lmf, p + "norm1.bias", b.norm1_b) ||
            !load_f32vec(lmf, p + "norm2.weight", b.norm2_w) ||
            !load_f32vec(lmf, p + "norm2.bias", b.norm2_b) ||
            (int)b.norm1_w.size() != vcfg_.hidden ||
            (int)b.norm1_b.size() != vcfg_.hidden ||
            (int)b.norm2_w.size() != vcfg_.hidden ||
            (int)b.norm2_b.size() != vcfg_.hidden) {
            LHM_ERROR("qwen35_vl: missing/bad {}norm*", p);
            return false;
        }
    }
    // merger：norm -> mg*mg*hidden 拼接 -> linear_fc1 -> gelu_tanh ->
    // linear_fc2 -> out_hidden（=文本 hidden）。
    // fc1 输出维随模型不同（Qwen3.5-4B = vision intermediate_size 4096，
    // Qwen3.8-27B = 2*out_hidden 4608），必须由权重形状推导而不是假设
    // vcfg_.inter；fc2 输入维必须与 fc1 输出维一致。
    m_fc1_ = find_wmat(lmf, "visual.merger.linear_fc1.weight");
    if (m_fc1_.rows <= 0 ||
        m_fc1_.cols != (int64_t)vcfg_.merge * vcfg_.merge * vcfg_.hidden ||
        !load_f32vec(lmf, "visual.merger.linear_fc1.bias", m_fc1_b_) ||
        (int64_t)m_fc1_b_.size() != m_fc1_.rows) {
        LHM_ERROR("qwen35_vl: missing/bad visual.merger.linear_fc1");
        return false;
    }
    if (!grab("visual.merger.linear_fc2.weight", m_fc2_,
              "visual.merger.linear_fc2.bias", m_fc2_b_,
              vcfg_.out_hidden) ||
        m_fc2_.cols != m_fc1_.rows) {
        LHM_ERROR("qwen35_vl: missing/bad visual.merger.linear_fc2");
        return false;
    }
    if (!load_f32vec(lmf, "visual.merger.norm.weight", m_norm_w_) ||
        !load_f32vec(lmf, "visual.merger.norm.bias", m_norm_b_) ||
        (int)m_norm_w_.size() != vcfg_.hidden ||
        (int)m_norm_b_.size() != vcfg_.hidden) {
        LHM_ERROR("qwen35_vl: missing/bad visual.merger.norm");
        return false;
    }
    LHM_INFO("qwen35_vl: vision tower ready (hidden={} depth={} heads={} "
             "patch={} temporal={} merge={} out_hidden={} max_pos={})",
             vcfg_.hidden, vcfg_.depth, vcfg_.num_heads, vcfg_.patch,
             vcfg_.temporal, vcfg_.merge, vcfg_.out_hidden, vcfg_.max_pos);
    return true;
}

// ---------------------------------------------------------------------------
// 多模态能力接口（L2 通用接口的 L3 实现）
// ---------------------------------------------------------------------------
// 视频 smart_resize（对齐 HF Qwen3VLVideoProcessor.smart_resize）：
// 像素预算按「补齐 temporal 后的全部帧合计」计算：
//   t_bar * h_bar * w_bar 超上限等比缩小、不足下限等比放大。
static void video_smart_resize(int num_frames, int& w, int& h,
                               int temporal_factor, int factor,
                               int min_pixels, int max_pixels) {
    if (factor < 1) factor = 1;
    if (temporal_factor < 1) temporal_factor = 1;
    const int64_t t_bar =
        (int64_t)((num_frames + temporal_factor - 1) / temporal_factor) *
        temporal_factor;
    int64_t h_bar = (int64_t)std::llround((double)h / factor) * factor;
    int64_t w_bar = (int64_t)std::llround((double)w / factor) * factor;
    h_bar = std::max<int64_t>(h_bar, factor);
    w_bar = std::max<int64_t>(w_bar, factor);
    const double orig = (double)num_frames * (double)h * (double)w;
    if (orig <= 0.0) return;
    const double total = (double)t_bar * (double)h_bar * (double)w_bar;
    if (total > (double)max_pixels) {
        const double beta = std::sqrt(orig / (double)max_pixels);
        const int64_t hb =
            (int64_t)std::floor((double)h / beta / factor) * factor;
        const int64_t wb =
            (int64_t)std::floor((double)w / beta / factor) * factor;
        h_bar = std::max<int64_t>(factor, hb);
        w_bar = std::max<int64_t>(factor, wb);
    } else if (total < (double)min_pixels) {
        const double beta = std::sqrt((double)min_pixels / orig);
        const int64_t hb =
            (int64_t)std::ceil((double)h * beta / factor) * factor;
        const int64_t wb =
            (int64_t)std::ceil((double)w * beta / factor) * factor;
        h_bar = std::max<int64_t>(factor, hb);
        w_bar = std::max<int64_t>(factor, wb);
    }
    h = (int)h_bar;
    w = (int)w_bar;
}

// 视频本地计算预算保护（非模型约束，可经 lmf KV vision.video_max_tokens
// / vision.video_max_frames 配置，见 VisionCfg::v_tok_max / v_frames_max）：
// 官方视频预算是「全片 24M 像素 ≈ 24k token」（GPU 场景）；本地视觉塔
// 是 f32 CPU 批量 gemm，按官方预算跑 1080p/10 帧要数十分钟。默认把
// 全片 token 夹到 1024（约 1.8 张图的信息量），帧数夹到 32。
bool Qwen35VL::plan_video(const media::Video& video,
                          VideoPlan& plan) const {
    plan = VideoPlan{};
    const int total = (int)video.frames.size();
    if (total <= 0) return false;
    int w = video.frames[0].w, h = video.frames[0].h;
    if (w <= 0 || h <= 0) return false;
    const int f = vcfg_.patch * vcfg_.merge;
    // 1) 抽帧（对齐 HF Qwen3VLVideoProcessor.sample_frames）：
    //    n = clamp(int(total / fps * target_fps), min_frames, max_frames)
    //    n = min(n, total)；下标 = round(linspace(0, total-1, n))
    const double src_fps = video.fps > 0 ? video.fps : 24.0;
    int n = (int)((double)total / src_fps * (double)vcfg_.v_fps);
    n = std::max(n, vcfg_.v_min_frames);
    n = std::min(n, vcfg_.v_max_frames);
    n = std::min(n, total);
    n = std::min(n, std::max(1, vcfg_.v_frames_max));
    if (n <= 0) return false;
    plan.idx.resize((size_t)n);
    for (int i = 0; i < n; ++i)
        plan.idx[(size_t)i] =
            (n == 1) ? 0
                     : (int)std::lround((double)i * (double)(total - 1) /
                                        (double)(n - 1));
    // 2) 像素预算：官方总预算与本地 token 上限取小后做 smart_resize
    const int     temporal = vcfg_.temporal > 0 ? vcfg_.temporal : 1;
    const int64_t tok_cap_px =
        (int64_t)std::max(1, vcfg_.v_tok_max) * temporal * f * f;
    int64_t max_px = vcfg_.v_max_pixels;
    if (max_px <= 0 || max_px > tok_cap_px) max_px = tok_cap_px;
    if (max_px > (1ll << 30)) max_px = 1ll << 30;
    video_smart_resize(n, w, h, temporal, f, vcfg_.v_min_pixels,
                       (int)max_px);
    if (w <= 0 || h <= 0) return false;
    const int t_pad = ((n + temporal - 1) / temporal) * temporal;
    plan.W = w;
    plan.H = h;
    plan.nt = t_pad / temporal;
    plan.tokens = plan.nt * (h / f) * (w / f);
    return plan.tokens > 0;
}

int Qwen35VL::media_token_count(const media::ContentPart& part) const {
    using K = media::ContentPart::Kind;
    // 视觉塔未加载（-multimodal=false）：显式不支持，Engine 据此报错
    if (!mm_enabled_) return -1;
    // factor = patch*merge（Qwen-VL smart resize 对齐因子；smart_resize
    // 保证输出为 factor 整数倍，token 数即 (H/f)*(W/f)）
    const int f = vcfg_.patch * vcfg_.merge;
    if (part.kind == K::Image) {
        int w = part.image().w, h = part.image().h;
        if (w <= 0 || h <= 0) return -1;
        media::smart_resize(w, h, f, vcfg_.min_pixels, vcfg_.max_pixels);
        return (h / f) * (w / f);
    }
    if (part.kind == K::Video) {
        VideoPlan plan;
        if (!plan_video(part.video(), plan)) return -1;
        return plan.tokens;
    }
    return -1;   // audio：Qwen3.5-VL 只覆盖视觉塔，显式不支持
}

std::string Qwen35VL::media_placeholder(
    media::ContentPart::Kind kind) const {
    // Qwen3.5 实测 tokenizer.json 的 special token
    //（id：image_pad=248056 / video_pad=248057）
    if (kind == media::ContentPart::Kind::Image) return "<|image_pad|>";
    if (kind == media::ContentPart::Kind::Video) return "<|video_pad|>";
    return {};
}

std::string Qwen35VL::media_span_prefix(
    media::ContentPart::Kind kind) const {
    if (kind == media::ContentPart::Kind::Image ||
        kind == media::ContentPart::Kind::Video)
        return "<|vision_start|>";   // id 248053
    return {};
}

std::string Qwen35VL::media_span_suffix(
    media::ContentPart::Kind kind) const {
    if (kind == media::ContentPart::Kind::Image ||
        kind == media::ContentPart::Kind::Video)
        return "<|vision_end|>";     // id 248054
    return {};
}

// ---------------------------------------------------------------------------
// 编码管线：帧序列 -> (tokens, hidden)
// ---------------------------------------------------------------------------
// LayerNorm（带 bias，eps 1e-6）
static void layer_norm(const float* x, const float* w, const float* b,
                       int n, float* out) {
    double mean = 0;
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= n;
    double var = 0;
    for (int i = 0; i < n; ++i) var += (x[i] - mean) * (x[i] - mean);
    var /= n;
    const float inv = 1.f / std::sqrt((float)var + 1e-6f);
    for (int i = 0; i < n; ++i)
        out[i] = ((x[i] - (float)mean) * inv) * w[i] + b[i];
}

// 精确 GELU（erf 版）唯一实现在 duma::ref::gelu_erf：Qwen3_5VisionPatchMerger
// 内部固定用 nn.GELU() 默认近似（erf），与 block MLP 的
// config.hidden_act=gelu_pytorch_tanh 不同，合并处不能复用 tanh 近似。
// gelu_pytorch_tanh（vision_config.hidden_act 实测值）。
// 唯一实现在 L0 duma::ref::gelu_tanh（与文本栈 GeGLU 共用同一份常数，
// 避免视觉塔与文本栈的 tanh 近似常数漂移）；下面直接用 ref 的版本。

bool Qwen35VL::build_pos_grid(int ph, int pw,
                               std::vector<float>& pe_grid) const {
    // 位置编码：表是 (side x side, hidden) 的方形可学习网格（
    // side = sqrt(num_position_embeddings)，Qwen3.8-27B = 48），
    // 按 bilinear + align_corners=True 插值到实际 (ph, pw) 网格
    //（对齐 HF get_vision_interpolation_indices_and_weights：src =
    // idx * (side-1) / (size-1)，tap 越界按边界 clamp）。
    const int side = (int)std::lround(std::sqrt((double)vcfg_.max_pos));
    if (side <= 0 || side * side != vcfg_.max_pos) {
        LHM_ERROR("qwen35_vl: pos_embed num_position_embeddings {} is not "
                  "a perfect square", vcfg_.max_pos);
        return false;
    }
    pe_grid.assign((size_t)ph * pw * (size_t)vcfg_.hidden, 0.f);
    parallel_for((int64_t)ph, 1, [&](int64_t y0, int64_t y1) {
        for (int64_t py = y0; py < y1; ++py) {
            const float sy = ph > 1
                ? (float)py * (float)(side - 1) / (float)(ph - 1) : 0.f;
            const int   y_lo = (int)std::floor(sy);
            const int   y0i  = std::min(std::max(y_lo, 0), side - 1);
            const int   y1i  = std::min(y_lo + 1, side - 1);
            const float wy   = sy - (float)y_lo;
            for (int px = 0; px < pw; ++px) {
                const float sx = pw > 1
                    ? (float)px * (float)(side - 1) / (float)(pw - 1) : 0.f;
                const int   x_lo = (int)std::floor(sx);
                const int   x0i  = std::min(std::max(x_lo, 0), side - 1);
                const int   x1i  = std::min(x_lo + 1, side - 1);
                const float wx   = sx - (float)x_lo;
                const float* t00 = pos_embed_.data() +
                    (size_t)(y0i * side + x0i) * (size_t)vcfg_.hidden;
                const float* t01 = pos_embed_.data() +
                    (size_t)(y0i * side + x1i) * (size_t)vcfg_.hidden;
                const float* t10 = pos_embed_.data() +
                    (size_t)(y1i * side + x0i) * (size_t)vcfg_.hidden;
                const float* t11 = pos_embed_.data() +
                    (size_t)(y1i * side + x1i) * (size_t)vcfg_.hidden;
                float* dst = pe_grid.data() +
                    (size_t)(py * pw + px) * (size_t)vcfg_.hidden;
                const float w00 = (1 - wy) * (1 - wx);
                const float w01 = (1 - wy) * wx;
                const float w10 = wy * (1 - wx);
                const float w11 = wy * wx;
                for (int j = 0; j < vcfg_.hidden; ++j)
                    dst[j] = w00 * t00[j] + w01 * t01[j] +
                             w10 * t10[j] + w11 * t11[j];
            }
        }
    });

    return true;
}

bool Qwen35VL::patchify_frames(const std::vector<media::Image>& frames,
                               int W, int H, int& ph, int& pw, int& nt,
                               std::vector<float>& x) const {
    // ---- 帧预处理：resize + normalize + 补齐 temporal 倍数 --------------
    std::vector<std::vector<float>> chw;   // 每帧 (3*W*H)
    chw.reserve(frames.size() + vcfg_.temporal);
    std::vector<uint8_t> resized;
    for (const auto& img : frames) {
        media::resize_bilinear(img.rgb.data(), img.w, img.h, W, H, resized);
        std::vector<float> plane;
        media::normalize_chw(resized.data(), W, H, vcfg_.mean, vcfg_.stdv,
                             plane);
        chw.push_back(std::move(plane));
    }
    while ((int)chw.size() % vcfg_.temporal != 0)
        chw.push_back(chw.back());   // 复制尾帧补时间对

    // ---- patchify：Conv3d(k=(temporal,patch,patch)) 等价展平 gemm ------
    const int pt = vcfg_.patch;
    ph = H / pt;
    pw = W / pt;
    nt = (int)chw.size() / vcfg_.temporal;
    const int n_patch = nt * ph * pw;
    const int in_dim  = 3 * vcfg_.temporal * pt * pt;
    // 输入布局按 (C, T, H, W) 展平（已按真实权重验证）
    std::vector<float> X((size_t)n_patch * (size_t)in_dim);
    for (int s = 0; s < nt; ++s) {
        for (int py = 0; py < ph; ++py) {
            for (int px = 0; px < pw; ++px) {
                const size_t row =
                    (size_t)((s * ph + py) * pw + px) * (size_t)in_dim;
                for (int c = 0; c < 3; ++c) {
                    for (int t = 0; t < vcfg_.temporal; ++t) {
                        const float* src = chw[(size_t)(s * vcfg_.temporal + t)]
                                .data() + (size_t)c * (size_t)(W * H);
                        float* dst = X.data() + row +
                                     (size_t)(c * vcfg_.temporal * pt * pt +
                                              t * pt * pt);
                        for (int dy = 0; dy < pt; ++dy) {
                            const float* srow =
                                src + (size_t)(py * pt + dy) * W +
                                (size_t)(px * pt);
                            std::memcpy(dst + (size_t)dy * pt, srow,
                                        sizeof(float) * (size_t)pt);
                        }
                    }
                }
            }
        }
    }
    std::vector<float> pe_grid;
    if (!build_pos_grid(ph, pw, pe_grid)) return false;
    x.assign((size_t)n_patch * (size_t)vcfg_.hidden, 0.f);
    wgemm(patch_w_, X.data(), n_patch, x.data());
    parallel_for(n_patch, 64, [&](int64_t r0, int64_t r1) {
        for (int64_t i = r0; i < r1; ++i) {
            // Conv3d + bias + 插值位置编码（槽内网格 row-major 位置）
            const int g = (int)(i % (ph * pw));
            const float* pe = pe_grid.data() +
                              (size_t)g * (size_t)vcfg_.hidden;
            float* row = x.data() + (size_t)i * (size_t)vcfg_.hidden;
            for (int j = 0; j < vcfg_.hidden; ++j)
                row[j] += patch_b_[j] + pe[j];
        }
    });
    return true;
}

void Qwen35VL::run_vision_blocks(std::vector<float>& x, int ph, int pw,
                                 int nt) const {
    const int n_patch = nt * ph * pw;
    // ---- 视觉塔 blocks ------------------------------------------------
    const int  hidden = vcfg_.hidden;
    const int  hd     = hidden / vcfg_.num_heads;
    // 视觉 axial 2D RoPE（对齐 HF Qwen3_5VisionRotaryEmbedding）：
    // 每 head 全维旋转；频率组长度 hd/4，角度向量按 [row*inv, col*inv]
    // 拼成长度 hd/2，apply 时按 rotate_half 成对旋转 (d, d + hd/2)。
    const int rd = hd / 2;
    const int rq = hd / 4;
    std::vector<float> v_inv((size_t)rq);
    for (int j = 0; j < rq; ++j)
        v_inv[(size_t)j] = duma::ref::rope_freq(j, rd, 10000.f);
    std::vector<float> rope_cos((size_t)n_patch * (size_t)rd);
    std::vector<float> rope_sin((size_t)n_patch * (size_t)rd);
    for (int64_t i = 0; i < n_patch; ++i) {
        const int g   = (int)(i % (ph * pw));
        const int row = g / pw, col = g % pw;
        float* c = rope_cos.data() + (size_t)i * rd;
        float* s = rope_sin.data() + (size_t)i * rd;
        for (int d = 0; d < rd; ++d) {
            const float ang = (d < rq)
                ? (float)row * v_inv[(size_t)d]
                : (float)col * v_inv[(size_t)(d - rq)];
            c[d] = std::cos(ang);
            s[d] = std::sin(ang);
        }
    }
    std::vector<float> normed((size_t)n_patch * (size_t)hidden);
    std::vector<float> qkv((size_t)n_patch * (size_t)(3 * hidden));
    std::vector<float> att((size_t)n_patch * (size_t)hidden);
    std::vector<float> proj((size_t)n_patch * (size_t)hidden);
    std::vector<float> f1((size_t)n_patch * (size_t)vcfg_.inter);
    std::vector<float> f2((size_t)n_patch * (size_t)hidden);
    // softmax 打分缓冲（每 head 一份，避免线程竞争）
    std::vector<float> scores((size_t)n_patch * (size_t)vcfg_.num_heads);

    for (int bi = 0; bi < vcfg_.depth; ++bi) {
        const VBlock& b = vblocks_[(size_t)bi];
        // norm1（LayerNorm，逐 patch）
        parallel_for(n_patch, 64, [&](int64_t r0, int64_t r1) {
            for (int64_t i = r0; i < r1; ++i)
                layer_norm(x.data() + (size_t)i * hidden, b.norm1_w.data(),
                           b.norm1_b.data(), hidden,
                           normed.data() + (size_t)i * hidden);
        });
        // qkv 投影（批量 gemm：所有 patch 一次）+ bias + 视觉 RoPE（q/k）
        wgemm(b.qkv, normed.data(), n_patch, qkv.data());
        parallel_for(n_patch, 64, [&](int64_t r0, int64_t r1) {
            for (int64_t i = r0; i < r1; ++i) {
                float* row = qkv.data() +
                             (size_t)i * (size_t)(3 * hidden);
                for (int j = 0; j < 3 * hidden; ++j) row[j] += b.qkv_b[j];
                const float* c = rope_cos.data() + (size_t)i * rd;
                const float* s = rope_sin.data() + (size_t)i * rd;
                for (int hh = 0; hh < vcfg_.num_heads; ++hh) {
                    for (int part = 0; part < 2; ++part) {   // q, k
                        float* v = row +
                            (size_t)(part * hidden + hh * hd);
                        for (int d = 0; d < rd; ++d) {
                            const float x0 = v[d], x1 = v[d + rd];
                            const float co = c[d], si = s[d];
                            v[d]      = x0 * co - x1 * si;
                            v[d + rd] = x1 * co + x0 * si;
                        }
                    }
                }
            }
        });
        // 注意力（scale = 1/sqrt(hd)）：每个时间槽单独一段（cu_seqlens
        // 按帧切分，视频多帧不跨帧互相注意）
        const float scale = 1.f / std::sqrt((float)hd);
        const int frame_patches = ph * pw;
        parallel_for(vcfg_.num_heads, 1, [&](int64_t h0, int64_t h1) {
            for (int64_t hh = h0; hh < h1; ++hh) {
                float* sc = scores.data() + (size_t)hh * (size_t)n_patch;
                for (int64_t i = 0; i < n_patch; ++i) {
                    const int64_t j0 =
                        (i / frame_patches) * (int64_t)frame_patches;
                    const int64_t j1 = j0 + frame_patches;
                    const float* q = qkv.data() +
                                     (size_t)i * (size_t)(3 * hidden) +
                                     (size_t)(hh * hd);
                    for (int64_t j = j0; j < j1; ++j) {
                        const float* k = qkv.data() +
                                         (size_t)j * (size_t)(3 * hidden) +
                                         (size_t)(hidden + hh * hd);
                        sc[(size_t)j] = dot_f32(q, k, hd) * scale;
                    }
                    // softmax 走 L0 唯一实现；累加仍用 double（视觉塔
                    // patch 数大，历史上就是 double 求和，保持零漂移）
                    duma::ref::softmax_row<double>(
                        sc + j0, (int64_t)frame_patches, sc + j0);
                    float* o = att.data() + (size_t)i * (size_t)hidden +
                               (size_t)(hh * hd);
                    for (int d = 0; d < hd; ++d) o[d] = 0;
                    for (int64_t j = j0; j < j1; ++j) {
                        const float  w  = sc[(size_t)j];
                        const float* v  = qkv.data() +
                                          (size_t)j * (size_t)(3 * hidden) +
                                          (size_t)(2 * hidden + hh * hd);
                        for (int d = 0; d < hd; ++d) o[d] += w * v[d];
                    }
                }
            }
        });
        // proj + bias + 残差
        wgemm(b.proj, att.data(), n_patch, proj.data());
        parallel_for(n_patch, 64, [&](int64_t r0, int64_t r1) {
            for (int64_t i = r0; i < r1; ++i) {
                float* row = proj.data() + (size_t)i * (size_t)hidden;
                for (int j = 0; j < hidden; ++j) row[j] += b.proj_b[j];
            }
        });
        parallel_for(n_patch * (int64_t)hidden, 4096,
                     [&](int64_t r0, int64_t r1) {
                         for (int64_t r = r0; r < r1; ++r) x[(size_t)r] +=
                             proj[(size_t)r];
                     });
        // norm2 + MLP（fc1 -> gelu_tanh -> fc2，均带 bias）+ 残差
        parallel_for(n_patch, 64, [&](int64_t r0, int64_t r1) {
            for (int64_t i = r0; i < r1; ++i)
                layer_norm(x.data() + (size_t)i * hidden, b.norm2_w.data(),
                           b.norm2_b.data(), hidden,
                           normed.data() + (size_t)i * hidden);
        });
        wgemm(b.fc1, normed.data(), n_patch, f1.data());
        parallel_for(n_patch, 256, [&](int64_t r0, int64_t r1) {
            for (int64_t i = r0; i < r1; ++i) {
                float* row = f1.data() + (size_t)i * (size_t)vcfg_.inter;
                for (int j = 0; j < vcfg_.inter; ++j)
                    row[j] = duma::ref::gelu_tanh(row[j] + b.fc1_b[j]);
            }
        });
        wgemm(b.fc2, f1.data(), n_patch, f2.data());
        parallel_for(n_patch, 64, [&](int64_t r0, int64_t r1) {
            for (int64_t i = r0; i < r1; ++i) {
                float* row = f2.data() + (size_t)i * (size_t)hidden;
                for (int j = 0; j < hidden; ++j) row[j] += b.fc2_b[j];
            }
        });
        // MLP 残差：x = x + mlp(norm2(x))（与 HF vision block 对齐）
        parallel_for(n_patch * (int64_t)hidden, 4096,
                     [&](int64_t r0, int64_t r1) {
                         for (int64_t r = r0; r < r1; ++r) x[(size_t)r] +=
                             f2[(size_t)r];
                     });
    }

}

void Qwen35VL::run_merger(const std::vector<float>& x, int ph, int pw,
                          int nt, std::vector<float>& out) const {
    // ---- merger：norm -> mg*mg 空间拼接 -> linear_fc1(+bias) -> gelu(erf)
    //      -> linear_fc2(+bias) -> (tokens, out_hidden=文本 hidden) -------
    const int hidden = vcfg_.hidden;
    const int mg  = vcfg_.merge;
    const int oph = ph / mg, opw = pw / mg;
    const int n_tok = nt * oph * opw;
    const int oh  = vcfg_.out_hidden;
    out.assign((size_t)n_tok * (size_t)oh, 0.f);
    // h1 行数取 merger fc1 实际输出维（vcfg_.inter 仅用于 vision block
    // MLP，不代表 merger 隐藏维：Qwen3.8-27B 为 4608 != 4304）
    std::vector<float> merged((size_t)mg * mg * (size_t)hidden);
    std::vector<float> lnout((size_t)hidden);
    const int mh = (int)m_fc1_.rows;
    std::vector<float> h1((size_t)mh);
    for (int s = 0; s < nt; ++s) {
        for (int oy = 0; oy < oph; ++oy) {
            for (int ox = 0; ox < opw; ++ox) {
                float* dst = out.data() +
                             (size_t)((s * oph + oy) * opw + ox) * oh;
                // 每轮清零：不读未初始化内存（防御，mg=2 时全覆盖）
                std::fill(merged.begin(), merged.end(), 0.f);
                // mg*mg patch 拼接（行主序 (dy,dx)），逐 patch norm
                for (int dy = 0; dy < mg; ++dy) {
                    for (int dx = 0; dx < mg; ++dx) {
                        const int pi = (s * ph + oy * mg + dy) * pw +
                                       ox * mg + dx;
                        layer_norm(x.data() + (size_t)pi * hidden,
                                   m_norm_w_.data(), m_norm_b_.data(),
                                   hidden, lnout.data());
                        std::memcpy(merged.data() +
                                        (size_t)((dy * mg + dx) * hidden),
                                    lnout.data(), sizeof(float) * hidden);
                    }
                }
                // linear_fc1 (mh, mg*mg*hidden) -> gelu(erf)
                wgemv(m_fc1_, merged.data(), h1.data());
                for (int j = 0; j < mh; ++j)
                    h1[(size_t)j] =
                        duma::ref::gelu_erf(h1[(size_t)j] + m_fc1_b_[(size_t)j]);
                // linear_fc2 (out_hidden, mh) -> 文本 hidden
                wgemv(m_fc2_, h1.data(), dst);
                for (int j = 0; j < oh; ++j)
                    dst[(size_t)j] += m_fc2_b_[(size_t)j];
            }
        }
    }
}

bool Qwen35VL::encode_frames(const std::vector<media::Image>& frames,
                             std::vector<float>& out,
                             int min_px, int max_px,
                             int fixed_w, int fixed_h) {
    if (frames.empty()) return false;
    const auto t0 = std::chrono::steady_clock::now();
    const int  f  = vcfg_.patch * vcfg_.merge;
    int        W  = frames[0].w, H = frames[0].h;
    if (W <= 0 || H <= 0) return false;
    // 视频路径：尺寸由 plan_video 按「全部帧合计」预算算好，直接采用
    if (fixed_w > 0 && fixed_h > 0) {
        W = fixed_w;
        H = fixed_h;
    } else {
        media::smart_resize(W, H, f, min_px, max_px);
    }
    int                ph = 0, pw = 0, nt = 0;
    std::vector<float> x;
    if (!patchify_frames(frames, W, H, ph, pw, nt, x)) return false;
    run_vision_blocks(x, ph, pw, nt);
    run_merger(x, ph, pw, nt, out);
    // 输出有限性校验：NaN/Inf 注入前缀会污染 KV 并让后续逐 token
    // 发散，必须在进入文本栈之前显式失败。
    for (size_t i = 0; i < out.size(); ++i) {
        if (!std::isfinite(out[i])) {
            LHM_ERROR("qwen35_vl: vision encode produced non-finite value "
                      "at element {}", i);
            out.clear();
            return false;
        }
    }
    const int n_patch = nt * ph * pw;
    const int n_tok = (int)out.size() / std::max(1, vcfg_.out_hidden);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    LHM_INFO("qwen35_vl: vision encode {} frames {}x{} -> {} patches, "
             "{} tokens, {:.0f} ms",
             frames.size(), W, H, n_patch, n_tok, ms);
    return true;
}

// ---------------------------------------------------------------------------
// 媒体 -> hidden embedding（Engine::chat(parts) 调用；vec[i] 与 parts[i]
// 一一对应，token 数 = media_token_count(parts[i])）
// ---------------------------------------------------------------------------
bool Qwen35VL::encode_media(const std::vector<media::ContentPart>& parts,
                            std::vector<std::vector<float>>& out) {
    // 视觉塔未加载（-multimodal=false）：无编码路径（正常调用链
    // 不会走到这里——media_token_count 已返回 -1，防御性兜底）
    if (!mm_enabled_) return false;
    out.assign(parts.size(), {});
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto& p = parts[i];
        if (p.kind == media::ContentPart::Kind::Image) {
            if (!encode_frames({p.image()}, out[i],
                               vcfg_.min_pixels, vcfg_.max_pixels))
                return false;
            continue;
        }
        if (p.kind == media::ContentPart::Kind::Video) {
            // 抽帧 + 全片总像素预算（与 media_token_count 同一份规划）
            VideoPlan plan;
            if (!plan_video(p.video(), plan)) {
                LHM_ERROR("qwen35_vl: encode_media: video plan failed "
                          "({} frames, {}x{})",
                          p.video().frames.size(), p.video().frames[0].w,
                          p.video().frames[0].h);
                return false;
            }
            std::vector<media::Image> sampled;
            sampled.reserve(plan.idx.size());
            for (int fi : plan.idx)
                sampled.push_back(p.video().frames[(size_t)fi]);
            LHM_INFO("qwen35_vl: video {} frames (fps={:.2f}) -> sample {} "
                     "-> resize {}x{} ({} tokens)",
                     p.video().frames.size(), p.video().fps, plan.idx.size(),
                     plan.W, plan.H, plan.tokens);
            if (!encode_frames(sampled, out[i], vcfg_.v_min_pixels,
                               vcfg_.v_max_pixels, plan.W, plan.H))
                return false;
            continue;
        }
        // audio 等：media_token_count 已在 Engine 层显式拒绝，这里
        // 防御性报错（不静默产出空向量）
        LHM_ERROR("qwen35_vl: encode_media: unsupported media kind");
        return false;
    }
    // 形状校验：encode 输出 token 数必须与 media_token_count 一致
    for (size_t i = 0; i < parts.size(); ++i) {
        const int want = media_token_count(parts[i]);
        if ((int)out[i].size() != want * cfg_.hidden_size) {
            LHM_ERROR("qwen35_vl: encode_media: part {} 输出 {} floats，"
                      "期望 {} tokens x hidden {}",
                      i, out[i].size(), want, cfg_.hidden_size);
            return false;
        }
    }
    return true;
}

} // namespace lhm
