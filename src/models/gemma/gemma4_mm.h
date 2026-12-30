// Gemma4 多模态子模块（视觉塔 + 音频塔 + 媒体预处理）。
//
// 结构/数值语义对齐 HF transformers `modeling_gemma4.py`（本地参考
// .tmp_ref/modeling_gemma4.py）：
//   视觉塔 Gemma4VisionModel：
//     patch_embedder：Linear(3*16*16 -> 768)（输入先 2*(x-0.5)）+
//       2D 加性位置表 position_embedding_table[2, 10240, 768]（x/y 各查
//       一行相加，padding 清零）
//     encoder：16 层 Gemma4VisionEncoderLayer：
//       input_layernorm(RMSNorm) → attention（q/k/v 过 ClippableLinear，
//       q/k 过带权 RMSNorm、v 过无权 RMSNorm，轴向 2D RoPE，scale=1.0，
//       全注意力双向无因果）→ post_attention_layernorm → 残差
//       → pre_feedforward_layernorm → MLP（gate/up/down ClippableLinear，
//       gelu_pytorch_tanh）→ post_feedforward_layernorm → 残差
//     pooler：按 patch 位置 3×3 平均池化 + 乘 sqrt(hidden)；输出长度 =
//       max_patches//9（图像 280 / 视频帧 70）
//     embed_vision：RMSNorm(无权) → Linear(768 -> text_hidden)
//   音频塔 Gemma4AudioModel：
//     特征：16k mono，320/160 Hann 窗 + 512 点 FFT，128 维 HTK mel
//       （norm=None），log(mel + 1e-3)（半因果左补 160 样本）
//     subsample_conv_projection：两层 Conv2d(3×3,s2,p1)+LayerNorm+ReLU
//       （1→128, 128→32）→ 展平 (32*32=1024) → Linear(1024 -> 1024)
//     rel_pos_enc：半因果上下文 24，位置 12..0，sin/cos 拼接 [13, 1024]
//     12 层 Gemma4AudioLayer：
//       feed_forward1（pre/post RMSNorm + 2×ClippableLinear + silu，
//         post_layer_scale=0.5 残差）
//       norm_pre_attn → attention（分块局部注意力 chunk=12、左上下文 12、
//         右 0（因果窗），q*head_dim^-0.5/ln2*softplus(per_dim_scale)、
//         k*ln(1+e)/ln2，relative_k_proj 相对位置偏置 + rel_shift，
//         softcap=50 tanh，无效位置 -1e9 掩码）→ norm_post_attn → 残差
//       lconv1d：norm → linear_start(2048) → glu → 深度因果卷积(k=5)
//         → norm → silu → linear_end(1024) → 残差
//       feed_forward2
//       norm_out
//     output_proj：Linear(1024 -> 1536) + bias
//     embed_audio：RMSNorm(无权) → Linear(1536 -> text_hidden)
//
// 权重从 lmf 零拷贝加载（vision_tower./audio_tower./embed_vision./
// embed_audio. 命名空间）；ClippableLinear 的 input_min/max、
// output_min/max 标量按 use_clipped_linears 语义参与前向剪裁。
//
// 视觉/音频塔都在 prefill 前置一次 CPU 批量计算（ModelBase::wgemm），
// 不入文本计算图；输出经 set_input_embeddings 注入文本栈。
#pragma once

#include <vector>

#include "media/media.h"
#include "models/gemma/gemma4.h"

namespace lhm {

struct Gemma4::MM {
    // 带输入/输出剪裁的线性层（Gemma4ClippableLinear）
    struct Clipped {
        WMat  w;   // (out, in)
        float in_min  = -3.4e38f, in_max  = 3.4e38f;
        float out_min = -3.4e38f, out_max = 3.4e38f;
        bool  has_clip = false;
    };

    struct VisionCfg {
        int   hidden = 768, layers = 16, heads = 12, kv_heads = 12;
        int   inter = 3072, head_dim = 64, patch = 16, pooling = 3;
        int   pos_size = 10240;
        float rope_theta = 100.0f, rms_eps = 1e-6f;
        bool  standardize = false;
        int   max_soft_tokens = 280;        // 图像 soft token 预算
        int   video_max_soft_tokens = 70;   // 每帧视频 soft token 预算
        int   video_num_frames = 32;
        int   out_hidden = 0;               // text hidden（embed_vision 输出）
    };

    struct VLayer {
        Clipped q, k, v, o;
        Clipped gate, up, down;
        std::vector<float> q_norm, k_norm;
        std::vector<float> in_ln, post_attn_ln, pre_ff_ln, post_ff_ln;
    };

    struct AudioCfg {
        int   hidden = 1024, layers = 12, heads = 8, out_dims = 1536;
        int   conv_kernel = 5;
        int   chunk = 12, ctx_left = 13, ctx_right = 0;
        int   conv_ch0 = 128, conv_ch1 = 32;
        float logit_cap = 50.0f, residual_weight = 0.5f, rms_eps = 1e-6f;
        int   ms_per_token = 40;
        int   seq_length = 750;   // 单段音频 soft token 上限（参考）
        // 特征提取器
        int   feat = 128, sr = 16000, frame_len = 320, hop = 160, fft = 512;
        float mel_floor = 1e-3f, min_freq = 0.f, max_freq = 8000.f;
        float preemph = 0.f, in_scale = 1.f, dither = 0.f;
    };

    struct ALayer {
        Clipped ff1_a, ff1_b, ff2_a, ff2_b;
        std::vector<float> ff1_pre, ff1_post, ff2_pre, ff2_post;
        Clipped q, k, v, post;
        WMat    rel_k;    // (heads*head_dim, hidden)
        std::vector<float> per_dim_scale;
        std::vector<float> norm_pre, norm_post, norm_out;
        Clipped lc_start, lc_end;
        std::vector<float> depth_conv;   // [hidden * conv_kernel]
        std::vector<float> lc_pre, lc_norm;
    };

    // ---- 配置 -----------------------------------------------------------
    VisionCfg vcfg;
    AudioCfg  acfg;
    bool      has_vision = false;
    bool      has_audio  = false;
    int       text_hidden = 0;

    // ---- 视觉权重 -------------------------------------------------------
    WMat               patch_w;      // (hidden, 3*patch*patch)
    std::vector<float> pos_table;    // [2 * pos_size * hidden]
    std::vector<float> std_bias;     // standardize（可选）
    std::vector<float> std_scale;
    std::vector<VLayer> vl;
    WMat               embed_vision; // (text_hidden, vision_hidden)

    // ---- 音频权重 -------------------------------------------------------
    std::vector<float> conv0_w, conv0_n;  // conv0 (ch0, 1, 3, 3), norm (ch0)
    std::vector<float> conv1_w, conv1_n;  // conv1 (ch1, ch0, 3, 3), norm (ch1)
    WMat               audio_in_proj;     // (hidden, (ch0/4)*ch1)
    std::vector<ALayer> al;
    WMat               audio_out_proj;    // (out_dims, hidden)
    std::vector<float> audio_out_bias;    // (out_dims)
    WMat               embed_audio;       // (text_hidden, out_dims)
    std::vector<float> rel_pos;           // (ctx/2+1, hidden) 预计算

    // ---- 接口 -----------------------------------------------------------
    // 从 lmf KV 读取 vision.* / audio.* / image.* / video.* / audio_fe.*
    void parse_config(const LmfReader& lmf, int text_hidden_in);
    // 加载多模态权重（仅加载 lmf 中实际存在的塔）
    bool load_weights(const LmfReader& lmf, const Gemma4& host);

    // 媒体能力 / 预处理
    int  image_token_count(const media::Image& img) const;
    int  audio_token_count(const media::Audio& a) const;
    int  video_token_count(const media::Video& v) const;
    bool encode_image(const media::Image& img, std::vector<float>& out,
                      const Gemma4& host) const;
    bool encode_audio(const media::Audio& a, std::vector<float>& out,
                      const Gemma4& host) const;
    bool encode_video(const media::Video& v, std::vector<float>& out,
                      const Gemma4& host) const;

    // 图像预处理规划：给原图 (w,h) 与 soft token 预算，返回对齐后的
    // 目标尺寸与 token 数（与 HF get_aspect_ratio_preserving_size 一致）
    struct ImagePlan {
        int w = 0, h = 0;      // resize 后尺寸
        int ph = 0, pw = 0;    // patch 网格
        int tokens = 0;        // 池化后 soft token 数
    };
    ImagePlan plan_image(int w, int h, int max_soft_tokens) const;

    // 加载辅助（对齐 safetensors2lmf 落盘命名）
    static Clipped load_clipped(const LmfReader& lmf, const Gemma4& host,
                                const std::string& base);
    // 带剪裁线性：Y(T×out) = clamp(clamp(X) @ W^T)
    static bool gemm_clipped(const Gemma4& host, const Clipped& c,
                             const float* X, int T, std::vector<float>& Y);

    // 单帧/单图编码：预处理 → patch embed → ViT → pool → embed_vision
    bool encode_single_image(const media::Image& img, int max_soft_tokens,
                             std::vector<float>& out,
                             const Gemma4& host) const;
};

} // namespace lhm
