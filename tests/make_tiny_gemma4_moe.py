#!/usr/bin/env python3
"""Build a tiny Gemma4 26B-A4B-style .lmf fixture (随机权重).

结构与 gemma4-26b-a4b-it 对齐（crop 到 tiny 尺寸）：
  - MoE 块：每层 shared dense MLP + router（softmax top-k + 重归一 +
    rmsnorm(h)*H^-0.5*router.scale + per_expert_scale）+ gelu_tanh 门控专家
  - attention_k_eq_v：full 层无 v_proj，V 复用 K 投影
  - full 层 kv heads 少于 sliding 层（num_global_key_value_heads）
  - 混合层 head_dim（sliding=head_dim / full=global_head_dim）
  - 无 PLE（hidden_size_per_layer_input=0）

Usage: make_tiny_gemma4_moe.py <out_dir>
Outputs: <out_dir>/tokenizer.json, <out_dir>/tiny_gemma4_moe.lmf
"""
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_tiny_gemma4 import LmfWriter, write_tokenizer

H = 32
NH = 4
NK_S = 2           # sliding 层 kv heads
NK_F = 1           # full 层 kv heads（num_global_key_value_heads）
HD_S = 8           # sliding 层 head_dim
HD_F = 16          # full 层 global_head_dim
I = 24             # dense (shared) intermediate
IE = 16            # moe_intermediate_size
E = 4              # num_experts
TOP_K = 2          # top_k_experts
V = 32
LAYERS = 2
CTX = 32
SW = 4
LAYER_TYPES = ["sliding_attention", "full_attention"]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    tok_path = os.path.join(out, "tokenizer.json")
    write_tokenizer(tok_path)
    with open(tok_path, "rb") as f:
        tok_blob = f.read()

    seed = 20261226

    def rnd(scale=0.5):
        nonlocal seed
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        return (((seed >> 8) & 0xFFFF) / 65535.0 - 0.5) * 2 * scale

    def tensor(*dims_and_scale):
        dims = dims_and_scale[:-1] if isinstance(dims_and_scale[-1], float) \
            else dims_and_scale
        scale = dims_and_scale[-1] if isinstance(dims_and_scale[-1], float) \
            else 0.5
        n = 1
        for d in dims:
            n *= d
        return struct.pack("<%df" % n, *[rnd(scale) for _ in range(n)])

    w = LmfWriter(os.path.join(out, "tiny_gemma4_moe.lmf"))
    w.add_asset("tokenizer.json", tok_blob)
    w.add_kv("arch", "gemma4")
    w.add_kv("model.model_type", "gemma4_text")
    w.add_kv("model.hidden_size", H)
    w.add_kv("model.num_hidden_layers", LAYERS)
    w.add_kv("model.num_attention_heads", NH)
    w.add_kv("model.num_key_value_heads", NK_S)
    w.add_kv("model.num_global_key_value_heads", NK_F)
    w.add_kv("model.head_dim", HD_S)
    w.add_kv("model.global_head_dim", HD_F)
    w.add_kv("model.intermediate_size", I)
    w.add_kv("model.vocab_size", V)
    w.add_kv("model.max_position_embeddings", CTX)
    w.add_kv("model.rms_norm_eps", 1e-6)
    w.add_kv("model.rope_theta", 1000000.0)
    w.add_kv("model.rope_local_theta", 10000.0)
    w.add_kv("model.partial_rotary_factor", 0.5)
    w.add_kv("model.sliding_window", SW)
    w.add_kv("model.num_kv_shared_layers", 0)
    w.add_kv("model.use_double_wide_mlp", 0)
    w.add_kv("model.hidden_size_per_layer_input", 0)
    w.add_kv("model.vocab_size_per_layer_input", 0)
    w.add_kv("model.attention_k_eq_v", 1)
    w.add_kv("model.enable_moe_block", 1)
    w.add_kv("model.num_experts", E)
    w.add_kv("model.top_k_experts", TOP_K)
    w.add_kv("model.moe_intermediate_size", IE)
    w.add_kv("model.attn_logit_softcapping", 0.0)
    w.add_kv("model.final_logit_softcapping", 30.0)
    w.add_kv("model.tie_word_embeddings", 1)
    w.add_kv("model.layer_types", LAYER_TYPES)

    w.add_tensor("model.embed_tokens.weight", [V, H], tensor(V, H))
    w.add_tensor("model.norm.weight", [H], tensor(H, 0.2))

    for li in range(LAYERS):
        full = LAYER_TYPES[li].startswith("full")
        hd = HD_F if full else HD_S
        nk = NK_F if full else NK_S
        p = "model.layers.%d." % li
        for n in ("input_layernorm", "post_attention_layernorm",
                  "pre_feedforward_layernorm", "post_feedforward_layernorm",
                  "pre_feedforward_layernorm_2",
                  "post_feedforward_layernorm_1",
                  "post_feedforward_layernorm_2"):
            w.add_tensor(p + n + ".weight", [H], tensor(H, 0.2))
        q = p + "self_attn."
        w.add_tensor(q + "q_proj.weight", [NH * hd, H], tensor(NH * hd, H, 0.2))
        w.add_tensor(q + "o_proj.weight", [H, NH * hd], tensor(H, NH * hd, 0.2))
        w.add_tensor(q + "q_norm.weight", [hd], tensor(hd, 0.2))
        w.add_tensor(q + "k_proj.weight", [nk * hd, H], tensor(nk * hd, H, 0.2))
        w.add_tensor(q + "k_norm.weight", [hd], tensor(hd, 0.2))
        if not full:  # attention_k_eq_v：full 层无 v_proj
            w.add_tensor(q + "v_proj.weight", [nk * hd, H],
                         tensor(nk * hd, H, 0.2))
        # shared dense MLP
        w.add_tensor(p + "mlp.gate_proj.weight", [I, H], tensor(I, H, 0.2))
        w.add_tensor(p + "mlp.up_proj.weight", [I, H], tensor(I, H, 0.2))
        w.add_tensor(p + "mlp.down_proj.weight", [H, I], tensor(H, I, 0.2))
        # MoE 块
        w.add_tensor(p + "router.proj.weight", [E, H], tensor(E, H, 0.2))
        w.add_tensor(p + "router.scale", [H], tensor(H, 0.2))
        w.add_tensor(p + "router.per_expert_scale", [E],
                     struct.pack("<%df" % E, *[0.8 + 0.1 * e for e in range(E)]))
        w.add_tensor(p + "experts.gate_up_proj", [E, 2 * IE, H],
                     tensor(E, 2 * IE, H, 0.2))
        w.add_tensor(p + "experts.down_proj", [E, H, IE],
                     tensor(E, H, IE, 0.2))
        w.add_tensor(p + "layer_scalar", [1],
                     struct.pack("<1f", 1.0 + 0.02 * (li + 1)))
    w.close()
    print("fixture written to", out)


if __name__ == "__main__":
    main()
