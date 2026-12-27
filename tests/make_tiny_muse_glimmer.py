#!/usr/bin/env python3
"""Build a tiny Muse Glimmer 1.5 text .lmf fixture (结构忠实，随机权重).

覆盖 Muse Glimmer 文本栈的全部数值分支（crop 到 tiny 尺寸）：
  - layer_types [Local, Local, Local, Global]：sliding 层 RoPE + sliding_window，
    full 层 NoPE（恒等表）+ 全局因果注意力；
  - Q/K plain-w RMSNorm（q_norm = qk_scale_factor 常数向量、k_norm = ones）；
  - gated attention：self_attn.gate_proj → sigmoid 乘 attention 输出；
  - (1+w) 层内 norm（input / post_attention / pre_feedforward /
    post_feedforward，post norm 使用 post_norm_eps=1e-8）；
  - embd 无权重 RMSNorm、final plain norm、独立 lm_head（tie=false）、
    output_multiplier + final_logit_softcapping；
  - SwiGLU MLP。

Usage: make_tiny_muse_glimmer.py <out_dir>
Outputs: <out_dir>/tokenizer.json, <out_dir>/tiny_muse_glimmer.lmf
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


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    tok_path = os.path.join(out, "tokenizer.json")
    write_tokenizer(tok_path)
    with open(tok_path, "rb") as f:
        tok_blob = f.read()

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

    w = LmfWriter(os.path.join(out, "tiny_muse_glimmer.lmf"))
    w.add_asset("tokenizer.json", tok_blob)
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

    w.close()
    print("wrote", os.path.join(out, "tiny_muse_glimmer.lmf"))


if __name__ == "__main__":
    main()
