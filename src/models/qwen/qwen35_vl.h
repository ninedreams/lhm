// Qwen3.5-VL：Qwen3.5 的视觉塔（arch "qwen35_vl"）。
// 结构按 Qwen3.5-4B 实测权重对齐（2026-12-19，权重名/形状来自
// ~/.cache/modelscope 的 model.visual.* safetensors；数值语义重建
// 自 HF Qwen3-VL 建模范式，真实模型端到端实测见
// docs/walkthrough/qwen35_vl_walkthrough.md）。
//   visual.patch_embed.proj : Conv3d(3 -> hidden, k=(temporal,patch,patch),
//                                    stride 同) + bias
//   visual.pos_embed        : [num_position_embeddings, hidden] 加性位置
//                             表（row-major patch 索引；**无 M-RoPE**）
//   visual.blocks.N         : norm1(LayerNorm) -> qkv(+bias) ->
//                             num_heads 全注意力 -> proj(+bias) -> 残差；
//                             norm2 -> mlp.linear_fc1(+bias) ->
//                             gelu_pytorch_tanh -> mlp.linear_fc2(+bias)
//                             -> 残差
//   visual.merger           : norm(LayerNorm) -> 2x2 空间合并
//                             （4*hidden 拼接）-> linear_fc1(+bias) ->
//                             gelu_tanh -> linear_fc2(+bias)
//                             -> (tokens, out_hidden=文本 hidden)
//   占位模板： <|vision_start|> + <|image_pad|>/<|video_pad|> × N +
//             <|vision_end|>
// 计算路径：视觉塔不入 duma 图——每轮一次性的 prefill 前置计算，不在
// 逐 token 热路径；全部走 ModelBase::wgemm 批量计算。输出经
// set_input_embeddings 注入文本栈，文本图零改动。
#pragma once

#include <string>
#include <vector>

#include "models/model.h"
#include "models/qwen/qwen35.h"

namespace lhm {

class Qwen35VL final : public Qwen35 {
public:
    // 视觉超参：lmf KV "vision.*"（safetensors2lmf 从 vision_config
    // 展平）+ preprocessor_config.json asset
    ModelConfig parse_config(const LmfReader& lmf) const override;
    bool init(const ModelConfig& cfg, const std::string& backend) override;
    bool load_weights(const LmfReader& lmf) override;

    // ---- 多模态能力（L2 通用接口的 L3 实现）--------------------------
    // 由 -multimodal（ModelConfig::multimodal）决定：false 时视觉塔
    // 不加载，能力入口整体关闭（文本栈照常工作）
    bool supports_multimodal() const override { return mm_enabled_; }
    // 只支持图片/视频（视觉塔）；音频无编码器，显式不支持
    bool supports_media(media::ContentPart::Kind kind) const override {
        return mm_enabled_ && (kind == media::ContentPart::Kind::Image ||
                               kind == media::ContentPart::Kind::Video);
    }
    // 图片：(H/32)*(W/32)（smart_resize 后，32 = patch 16 × merge 2）；
    // 视频：时间槽数 × 上式；音频：-1（Qwen3.5-VL 无音频塔）
    int media_token_count(const media::ContentPart& part) const override;
    std::string media_placeholder(
        media::ContentPart::Kind kind) const override;
    // <|vision_start|> / <|vision_end|> 包夹
    std::string media_span_prefix(
        media::ContentPart::Kind) const override;
    std::string media_span_suffix(
        media::ContentPart::Kind) const override;
    bool encode_media(const std::vector<media::ContentPart>& parts,
                      std::vector<std::vector<float>>& out) override;

private:
    struct VisionCfg {
        int    hidden      = 1024;   // vision.hidden_size
        int    depth       = 24;     // vision.depth
        int    num_heads   = 16;     // vision.num_heads
        int    inter       = 4096;   // vision.intermediate_size
        int    out_hidden  = 2560;   // vision.out_hidden_size（=文本 hidden）
        int    patch       = 16;     // vision.patch_size
        int    temporal    = 2;      // vision.temporal_patch_size
        int    merge       = 2;      // vision.spatial_merge_size
        int    max_pos     = 2304;   // vision.num_position_embeddings
        int    min_pixels  = 65536;  // preprocessor size.shortest_edge
        int    max_pixels  = 589824; // clamp: max_pos * patch^2
        // 视频帧像素预算（video_preprocessor_config.json size.*）；
        // 0 = 未配置，回退到图像 min/max_pixels
        int    v_min_pixels = 0;
        int    v_max_pixels = 0;
        float  mean[3]     = {0.5f, 0.5f, 0.5f};
        float  stdv[3]     = {0.5f, 0.5f, 0.5f};
    };
    struct VBlock {
        WMat               qkv;   // (3*hidden, hidden) + bias
        WMat               proj;  // (hidden, hidden) + bias
        WMat               fc1;   // (inter, hidden) + bias
        WMat               fc2;   // (hidden, inter) + bias
        std::vector<float> qkv_b, proj_b, fc1_b, fc2_b;
        std::vector<float> norm1_w, norm1_b;   // LayerNorm (hidden,)
        std::vector<float> norm2_w, norm2_b;
    };

    // 多模态加载开关（init 时从 cfg.multimodal 取）
    bool                mm_enabled_ = false;
    VisionCfg           vcfg_{};
    WMat                patch_w_;    // (hidden, 3*temporal*patch*patch)
    std::vector<float>  patch_b_;    // (hidden,)
    std::vector<float>  pos_embed_;  // max_pos * hidden（f32 行主序）
    std::vector<VBlock> vblocks_;
    // merger
    WMat                m_fc1_;      // (inter, 4*hidden)
    WMat                m_fc2_;      // (out_hidden, inter)
    std::vector<float>  m_fc1_b_, m_fc2_b_;
    std::vector<float>  m_norm_w_, m_norm_b_;

    // 预处理 + patchify + 视觉塔 + merger：输入已解码帧序列（尺寸
    // 一致），输出 (tokens, out_hidden) 行主序。失败返回 false。
    // min_px/max_px：像素预算（图像用 min_pixels/max_pixels，视频用
    // v_min_pixels/v_max_pixels，0 时回退图像值）。
    bool encode_frames(const std::vector<media::Image>& frames,
                       std::vector<float>& out,
                       int min_px, int max_px);
};

} // namespace lhm
