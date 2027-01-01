#!/usr/bin/env python3
"""Build tiny Muse Glimmer 1.5 .lmf fixtures (结构忠实，随机权重).

文本栈覆盖 Muse Glimmer 的全部数值分支（crop 到 tiny 尺寸）：
  - layer_types [Local, Local, Local, Global]：sliding 层 RoPE + sliding_window，
    full 层 NoPE（恒等表）+ 全局因果注意力；
  - Q/K plain-w RMSNorm（q_norm = qk_scale_factor 常数向量、k_norm = ones）；
  - gated attention：self_attn.gate_proj → sigmoid 乘 attention 输出；
  - (1+w) 层内 norm（input / post_attention / pre_feedforward /
    post_feedforward，post norm 使用 post_norm_eps=1e-8）；
  - embd 无权重 RMSNorm、final plain norm、独立 lm_head（tie=false）、
    output_multiplier + final_logit_softcapping；
  - SwiGLU MLP。

多模态变体 tiny_muse_glimmer_mm.lmf 追加 tiny 视觉塔：
  - patch_embedder（Linear + 可学习位置表 bilinear 重采样）、ln_pre；
  - window/full 混合 50 层结构（tiny 2 层：window + full），轴向 2D RoPE；
  - ln_post → pixel_shuffle（merge=2，通道外层布局）→ vision_adapter（2 层
    gelu）→ vision_projection → 无权重 RMSNorm；
  - vision_adapter / vision_projection 为顶层命名空间。

Usage: make_tiny_muse_glimmer.py <out_dir>
Outputs: <out_dir>/tokenizer.json, <out_dir>/tiny_muse_glimmer.lmf,
         <out_dir>/tiny_muse_glimmer_mm.lmf
"""
import os
import struct
import sys

from make_tiny_gemma4 import LmfWriter, write_tokenizer

H = 32             # hidden
NH = 4             # query heads
NK = 1             # kv heads (GQA 4:1)
HD = 8             # head_dim
I = 48             # intermediate_size
V = 32             # vocab
CTX = 32           # max_position_embeddings
LAYERS = 4
SW = 4             # sliding_window
ROPE_THETA = 10000.0
QK_SCALE = 3.87
POST_NORM_EPS = 1e-8
OUTPUT_MULTIPLIER = 0.19611613513818404
FINAL_SOFTCAP = 20.0
LAYER_TYPES = ["sliding_attention"] * 3 + ["full_attention"]

# ---- 多模态塔尺寸（tiny）----
VH = 16            # vision hidden
VHEADS = 2
VHD = 8            # head_dim = VH // VHEADS
VINTER = 24
VPATCH = 2
VTEMPORAL = 2
VMERGE = 2
VPOS = 4           # pos_emb_height/width；窗口 = VPOS 个 patch 边长
VLAYERS = 2
VLAYER_TYPES = ["window_attention", "full_attention"]
VOUT = VMERGE * VMERGE * VH       # adapter 输入 = 64
VPROJ = 12                        # projector_hidden_size
IMAGE_MAX_TOKENS = 16
VIDEO_FRAME_TOKENS = 16
VIDEO_FRAMES = 8
VIDEO_FPS = 2.0


def write_text_stack(w, before_tensors=None):
    """文本栈（与原 tiny_muse_glimmer.lmf 完全一致；固定种子逐字节可复现）。

    before_tensors: 可选回调，在文本 KV 之后、首个张量之前调用，用于追加
    多模态 KV（lmf 要求全部 KV 先于资产/张量）。
    """
    seed = 20261227

    def rnd(scale=0.5):
        nonlocal seed
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        return (((seed >> 8) & 0xFFFF) / 65535.0 - 0.5) * 2 * scale

    def tensor(rows, cols, scale=0.5):
        n = rows * cols
        return struct.pack("<%df" % n, *[rnd(scale) for _ in range(n)])

    def vec(n, scale=0.5):
        return struct.pack("<%df" % n, *[rnd(scale) for _ in range(n)])

    w.add_kv("arch", "muse_glimmer")
    w.add_kv("model.model_type", "muse_glimmer_text")
    w.add_kv("model.hidden_size", H)
    w.add_kv("model.num_hidden_layers", LAYERS)
    w.add_kv("model.num_attention_heads", NH)
    w.add_kv("model.num_key_value_heads", NK)
    w.add_kv("model.head_dim", HD)
    w.add_kv("model.intermediate_size", I)
    w.add_kv("model.vocab_size", V)
    w.add_kv("model.max_position_embeddings", CTX)
    w.add_kv("model.rms_norm_eps", 1e-5)
    w.add_kv("model.post_norm_eps", POST_NORM_EPS)
    w.add_kv("model.rope_theta", ROPE_THETA)
    w.add_kv("model.sliding_window", SW)
    w.add_kv("model.qk_scale_factor", QK_SCALE)
    w.add_kv("model.output_multiplier", OUTPUT_MULTIPLIER)
    w.add_kv("model.final_logit_softcapping", FINAL_SOFTCAP)
    w.add_kv("model.tie_word_embeddings", 0)
    w.add_kv("model.layer_types", LAYER_TYPES)
    if before_tensors is not None:
        before_tensors(w)

    # 全局张量
    w.add_tensor("model.embed_tokens.weight", [V, H], tensor(V, H))
    w.add_tensor("lm_head.weight", [V, H], tensor(V, H))
    w.add_tensor("model.norm.weight", [H], vec(H))

    for li in range(LAYERS):
        p = "model.layers.%d." % li
        # 四个层内 norm（HF 原始权重，(1+w) 语义在模型图内处理）
        w.add_tensor(p + "input_layernorm.weight", [H], vec(H))
        w.add_tensor(p + "post_attention_layernorm.weight", [H], vec(H))
        w.add_tensor(p + "pre_feedforward_layernorm.weight", [H], vec(H))
        w.add_tensor(p + "post_feedforward_layernorm.weight", [H], vec(H))
        # attention 投影 + 输出门
        sa = p + "self_attn."
        w.add_tensor(sa + "q_proj.weight", [NH * HD, H], tensor(NH * HD, H))
        w.add_tensor(sa + "k_proj.weight", [NK * HD, H], tensor(NK * HD, H))
        w.add_tensor(sa + "v_proj.weight", [NK * HD, H], tensor(NK * HD, H))
        w.add_tensor(sa + "o_proj.weight", [H, NH * HD], tensor(H, NH * HD))
        w.add_tensor(sa + "gate_proj.weight", [NH * HD, H],
                     tensor(NH * HD, H))
        # QK-norm（转换器合成：q_norm = qk_scale_factor, k_norm = ones）
        w.add_tensor(sa + "q_norm.weight", [HD],
                     struct.pack("<%df" % HD, *([QK_SCALE] * HD)))
        w.add_tensor(sa + "k_norm.weight", [HD],
                     struct.pack("<%df" % HD, *([1.0] * HD)))
        # SwiGLU MLP
        w.add_tensor(p + "mlp.gate_proj.weight", [I, H], tensor(I, H))
        w.add_tensor(p + "mlp.up_proj.weight", [I, H], tensor(I, H))
        w.add_tensor(p + "mlp.down_proj.weight", [H, I], tensor(H, I))


def add_multimodal_kvs(w):
    """追加多模态 KV（视觉配置 + 顶层超参 + 预处理预算）。"""
    w.add_kv("vision.hidden_size", VH)
    w.add_kv("vision.num_hidden_layers", VLAYERS)
    w.add_kv("vision.num_attention_heads", VHEADS)
    w.add_kv("vision.intermediate_size", VINTER)
    w.add_kv("vision.head_dim", VHD)
    w.add_kv("vision.patch_size", VPATCH)
    w.add_kv("vision.patch_temporal", VTEMPORAL)
    w.add_kv("vision.merge_size", VMERGE)
    w.add_kv("vision.pos_emb_height", VPOS)
    w.add_kv("vision.pos_emb_width", VPOS)
    w.add_kv("vision.layer_norm_eps", 1e-5)
    w.add_kv("vision.rope_theta", 10000.0)
    w.add_kv("vision.layer_types", VLAYER_TYPES)
    w.add_kv("model.out_hidden_size", VOUT)
    w.add_kv("model.projector_hidden_size", VPROJ)
    w.add_kv("image.max_image_tokens", IMAGE_MAX_TOKENS)
    w.add_kv("video.max_video_frame_tokens", VIDEO_FRAME_TOKENS)
    w.add_kv("video.num_frames", VIDEO_FRAMES)
    w.add_kv("video.fps", VIDEO_FPS)
    w.add_kv("video.temporal_patch_size", VTEMPORAL)


def add_multimodal(w):
    """追加 tiny 视觉塔权重。"""
    seed = 314159265

    def rnd(scale=0.35):
        nonlocal seed
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        return (((seed >> 8) & 0xFFFF) / 65535.0 - 0.5) * 2 * scale

    def t(name, dims, scale=0.35):
        n = 1
        for d in dims:
            n *= d
        w.add_tensor(name, dims,
                     struct.pack("<%df" % n, *[rnd(scale) for _ in range(n)]))

    t("vision_tower.patch_embedder.patch_embedding.weight",
      [VH, VTEMPORAL * 3 * VPATCH * VPATCH], 0.25)
    t("vision_tower.patch_embedder.position_embedding_table.weight",
      [VPOS * VPOS, VH], 0.2)
    t("vision_tower.ln_pre.weight", [VH], 0.1)
    t("vision_tower.ln_pre.bias", [VH], 0.1)
    t("vision_tower.ln_post.weight", [VH], 0.1)
    t("vision_tower.ln_post.bias", [VH], 0.1)
    for li in range(VLAYERS):
        p = "vision_tower.layers.%d." % li
        for name in ("attn.q_proj", "attn.k_proj", "attn.v_proj",
                     "attn.proj"):
            t(p + name + ".weight", [VH, VH], 0.25)
            t(p + name + ".bias", [VH], 0.1)
        t(p + "mlp.fc1.weight", [VINTER, VH], 0.25)
        t(p + "mlp.fc1.bias", [VINTER], 0.1)
        t(p + "mlp.fc2.weight", [VH, VINTER], 0.25)
        t(p + "mlp.fc2.bias", [VH], 0.1)
        for n in ("norm1", "norm2"):
            t(p + n + ".weight", [VH], 0.1)
            t(p + n + ".bias", [VH], 0.1)
    t("vision_adapter.fc1.weight", [VPROJ, VOUT], 0.25)
    t("vision_adapter.fc2.weight", [VPROJ, VPROJ], 0.25)
    t("vision_projection.weight", [H, VPROJ], 0.25)


def add_assistant_kvs(w):
    """DFlash2 drafter（DFlash2DraftModel）超参（assistant.* KV）。

    约定与 tools/safetensors2lmf -assistant 展平一致：特征 = 目标层
    target_layers[i] 的输出（模型侧捕获层 i+1，size == num_hidden_layers）。
    """
    w.add_kv("assistant.arch", "dflash2")
    w.add_kv("assistant.hidden_size", AH)
    w.add_kv("assistant.num_hidden_layers", ALAYERS)
    w.add_kv("assistant.num_attention_heads", AHEADS)
    w.add_kv("assistant.num_key_value_heads", AKVHEADS)
    w.add_kv("assistant.head_dim", AHD)
    w.add_kv("assistant.intermediate_size", AINTER)
    w.add_kv("assistant.vocab_size", V)
    w.add_kv("assistant.block_size", ABLOCK)
    w.add_kv("assistant.mask_token_id", AMASK)
    w.add_kv("assistant.selector_top_k", ATOPK)
    w.add_kv("assistant.selector_rank", ARANK)
    w.add_kv("assistant.conv_kernel_size", ACONVK)
    w.add_kv("assistant.conv_group_size", ACONVG)
    w.add_kv("assistant.sliding_window", AWIN)
    w.add_kv("assistant.input_embedding_scale", 1.0)
    w.add_kv("assistant.rms_norm_eps", 1e-5)
    w.add_kv("assistant.rope_theta", 10000.0)
    w.add_kv("assistant.target_layers", ATARGET_LAYERS)


def add_assistant_weights(w):
    """DFlash2 drafter 权重（assistant.* 前缀，随机固定种子）。

    无自有 embed/lm_head（块输入用目标 embedding，logits 用目标 lm_head）；
    fc 融合各目标层特征；动态分组因果卷积 + 双码本 selector。
    """
    seed = 271828182

    def rnd(scale=0.35):
        nonlocal seed
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        return (((seed >> 8) & 0xFFFF) / 65535.0 - 0.5) * 2 * scale

    def t(name, dims, scale=0.35):
        n = 1
        for d in dims:
            n *= d
        w.add_tensor(name, dims,
                     struct.pack("<%df" % n, *[rnd(scale) for _ in range(n)]))

    t("assistant.fc.weight", [AH, len(ATARGET_LAYERS) * H])
    t("assistant.hidden_norm.weight", [AH], 0.1)
    t("assistant.norm.weight", [AH], 0.1)
    t("assistant.selector.hidden_projection.weight", [ARANK, AH], 0.2)
    t("assistant.selector.predecessor_codebook.weight", [V, ARANK], 0.2)
    t("assistant.selector.successor_codebook.weight", [V, ARANK], 0.2)
    groups = AH // ACONVG
    for li in range(ALAYERS):
        p = "assistant.layers.%d." % li
        t(p + "input_layernorm.weight", [AH], 0.1)
        t(p + "post_attention_layernorm.weight", [AH], 0.1)
        t(p + "self_attn.q_proj.weight", [AHEADS * AHD, AH])
        t(p + "self_attn.k_proj.weight", [AKVHEADS * AHD, AH])
        t(p + "self_attn.v_proj.weight", [AKVHEADS * AHD, AH])
        t(p + "self_attn.o_proj.weight", [AH, AHEADS * AHD])
        t(p + "self_attn.q_norm.weight", [AHD], 0.1)
        t(p + "self_attn.k_norm.weight", [AHD], 0.1)
        t(p + "mlp.gate_proj.weight", [AINTER, AH])
        t(p + "mlp.up_proj.weight", [AINTER, AH])
        t(p + "mlp.down_proj.weight", [AH, AINTER])
        for cv in ("attention_conv", "mlp_conv"):
            t(p + cv + ".base_kernel", [2, ACONVK, AH], 0.2)
            t(p + cv + ".kernel_projection.weight",
              [2 * ACONVK * groups, AH], 0.2)


# ---- DFlash2 drafter（DFlash2DraftModel）尺寸（tiny）----
AH = 16                    # drafter hidden
ALAYERS = 2
AHEADS = 2
AKVHEADS = 1               # GQA 2:1
AHD = 8                    # head_dim（AH // AHEADS）
AINTER = 24
ABLOCK = 4                 # 训练分块大小（每轮最多 3 个候选）
AMASK = V - 2              # MASK token id（tiny 词表内）
ATOPK = 2                  # selector top-k
ARANK = 4                  # 双码本秩
ACONVK = 2                 # 动态卷积核
ACONVG = 8                 # 分组卷积组宽（AH % ACONVG == 0）
AWIN = 8                   # 双向窗口（> ABLOCK）
ATARGET_LAYERS = [0, 2]    # 特征 = 目标层输出（捕获层 1/3，size == ALAYERS）


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    tok_path = os.path.join(out, "tokenizer.json")
    write_tokenizer(tok_path)
    with open(tok_path, "rb") as f:
        tok_blob = f.read()

    w = LmfWriter(os.path.join(out, "tiny_muse_glimmer.lmf"))
    w.add_asset("tokenizer.json", tok_blob)
    write_text_stack(w)
    w.close()

    # 多模态变体：同文本栈 + tiny 视觉塔
    wm = LmfWriter(os.path.join(out, "tiny_muse_glimmer_mm.lmf"))
    wm.add_asset("tokenizer.json", tok_blob)
    write_text_stack(wm, before_tensors=add_multimodal_kvs)
    add_multimodal(wm)
    wm.close()

    # DFlash2 drafter 变体：同文本栈 + tiny assistant（-spec_type dflash2）
    ws = LmfWriter(os.path.join(out, "tiny_muse_glimmer_spec.lmf"))
    ws.add_asset("tokenizer.json", tok_blob)
    write_text_stack(ws, before_tensors=add_assistant_kvs)
    add_assistant_weights(ws)
    ws.close()
    print("wrote", os.path.join(out, "tiny_muse_glimmer.lmf"),
          "and", os.path.join(out, "tiny_muse_glimmer_mm.lmf"),
          "and", os.path.join(out, "tiny_muse_glimmer_spec.lmf"))


if __name__ == "__main__":
    main()
