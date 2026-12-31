// Muse Glimmer 1.5 多模态子模块（视觉塔 + 图像/视频预处理 + prompt 展开）。
//
// 结构/数值语义对齐 HF transformers `models/muse_glimmer/`：
//   MuseGlimmerVisionModel：
//     patch_embedder：Linear(patch_temporal*3*patch^2 -> hidden, no bias)
//       + learned position_embedding_table[pos_h*pos_w, hidden]（bilinear
//       align_corners=False、padding zeros 重采样到 (w,h) 网格；
//       注意 HF 传入 grid_thw[:,[0,2,1]]，按 helper 语义逐字复刻）
//     ln_pre(LayerNorm, eps=layer_norm_eps)
//     window 重排（pos_emb_height*patch 像素窗口 -> 32x32 patch 窗口，
//       按 window-major 顺序执行 blocks，最后逆序还原）
//     50 层 encoder：LayerNorm -> q/k/v(+bias) -> axial 2D RoPE（整 head 旋转，
//       inv_freq 长度 24，角度布局 [w+1 轴 24 | h+1 轴 24] 再复制一份）
//       -> window/full attention（scale=1/sqrt(head_dim)）-> proj(+bias) ->
//       残差；LayerNorm -> fc1(+bias) -> gelu(erf) -> fc2(+bias) -> 残差
//     ln_post(LayerNorm) -> pixel_shuffle merge^2（2x2 块内 (dy,dx) 行主序
//       取 patch，合并向量按 HF permute(0,2,1) 布局：通道外层 [c][dy,dx]）
//   vision_adapter：fc1(out_hidden -> projector_hidden, no bias) -> gelu(erf)
//       -> fc2(projector_hidden -> projector_hidden, no bias) -> gelu(erf)
//   vision_projection：Linear(projector_hidden -> text_hidden, no bias)
//   perception_emb_norm：无权重 RMSNorm（eps = text rms_norm_eps）
//
// 权重命名（converter 归一化后）：
//   vision_tower.patch_embedder.patch_embedding.weight
//   vision_tower.patch_embedder.position_embedding_table.weight
//   vision_tower.ln_pre.{weight,bias} / ln_post.{weight,bias}
//   vision_tower.layers.N.{norm1,norm2}.{weight,bias}
//   vision_tower.layers.N.attn.{q_proj,k_proj,v_proj,proj}.{weight,bias}
//   vision_tower.layers.N.mlp.{fc1,fc2}.{weight,bias}
//   vision_adapter.fc1.weight / vision_adapter.fc2.weight
//   vision_projection.weight
//
// 文本 prompt 协议（HF processor）：
//   图片：<|image_start|> + <|patch|> × tokens + <|image_end|>
//   视频：<|vid_start|> + Σ_g ["Time: {ts:.1f}s" + <|video|> × tokens_per_group
//           + (<|vid_frame_separator|> 或 <|vid_end|>)]
//   音频：Muse Glimmer 1.5 无音频塔，显式不支持。
#pragma once

#include <string>
#include <vector>

#include "media/media.h"
#include "models/muse-glimmer/muse_glimmer15.h"

namespace lhm {

struct MuseGlimmer::MM {
    struct VCfg {
        int   hidden = 1536, layers = 50, heads = 16, inter = 8960;
        int   head_dim = 96;
        int   patch = 14, temporal = 2, merge = 2;
        int   pos_h = 32, pos_w = 32;
        int   out_hidden = 6144;      // merge^2 * hidden（adapter 输入）
        int   adapter_hidden = 4096;  // projector_hidden_size
        float ln_eps = 1e-5f;
        float rope_theta = 10000.f;
        float text_rms_eps = 1e-5f;
        int   window_patches = 32;    // pos_emb_height * patch / patch
        int   image_max_tokens = 4096;
        int   video_max_frame_tokens = 256;
        int   video_num_frames = 600; // 处理器上限（再夹本地保护上限）
        float video_fps = 2.0f;
        float mean[3] = {0.5f, 0.5f, 0.5f};
        float stdv[3] = {0.5f, 0.5f, 0.5f};
        std::vector<std::string> layer_types;   // 每层 window/full
    };

    struct VLayer {
        WMat q, k, v, proj;
        WMat fc1, fc2;
        std::vector<float> qb, kb, vb, projb, fc1b, fc2b;
        std::vector<float> norm1_w, norm1_b, norm2_w, norm2_b;
    };

    struct ImagePlan {
        int W = 0, H = 0;
        int ph = 0, pw = 0;
        int tokens = 0;
    };

    struct VideoPlan {
        std::vector<int>    idx;        // 采样帧在 video.frames 中的下标
        std::vector<double> group_ts;   // 每个 temporal 组的帧时间戳（秒）
        int W = 0, H = 0, ph = 0, pw = 0;
        int grid_t = 0;
        int tokens_per_group = 0;
        int tokens = 0;
    };

    VCfg  vcfg;
    bool  has_vision = false;
    int   text_hidden = 0;

    // ---- 权重 ----
    WMat               patch_w;
    std::vector<float> pos_table;   // [pos_h*pos_w, hidden]
    std::vector<float> ln_pre_w, ln_pre_b, ln_post_w, ln_post_b;
    std::vector<VLayer> layers;
    WMat               adapter_fc1;  // (adapter_hidden, out_hidden)
    WMat               adapter_fc2;  // (adapter_hidden, adapter_hidden)
    WMat               projection;   // (text_hidden, adapter_hidden)

    void parse_config(const LmfReader& lmf, int text_hidden_in);
    bool load_weights(const LmfReader& lmf, const MuseGlimmer& host);

    ImagePlan plan_image(int w, int h) const;
    bool      plan_video(const media::Video& video, VideoPlan& plan) const;
    int       image_token_count(const media::Image& img) const;
    int       video_token_count(const media::Video& video) const;
    bool      build_video_prompt(const media::Video& video,
                                 MediaPrompt& out) const;

    bool encode_image(const media::Image& img, std::vector<float>& out,
                      const MuseGlimmer& host) const;
    bool encode_video(const media::Video& video, std::vector<float>& out,
                      const MuseGlimmer& host) const;

private:
    bool encode_frames(const std::vector<media::Image>& frames, int grid_t,
                       int W, int H, int ph, int pw,
                       std::vector<float>& out,
                       const MuseGlimmer& host) const;
};

} // namespace lhm
