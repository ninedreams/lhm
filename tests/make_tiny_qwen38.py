#!/usr/bin/env python3
"""Build tiny Qwen3.8 .lmf fixtures (结构忠实，随机权重).

Qwen3.8-27B 在 HF 上的架构名仍是 Qwen3_5ForConditionalGeneration（混合
线性注意力 dense 模型），与 Qwen3.5-4B 共用 lhm 的 Qwen35/Qwen35VL 实现。
本脚本生成两个 tiny lmf 覆盖 Qwen3.8 相对 Qwen3.5 新增的配置分支：

  - tiny_qwen38.lmf：arch=qwen3.8，model.output_gate_type="swish"（缺省
    silu 语义），model.partial_rotary_factor=0.25，内嵌带 reasoning_effort
    变量的 chat_template.jinja asset；
  - tiny_qwen38_sigmoid.lmf：arch=qwen3.8，model.output_gate_type="sigmoid"
    （验证图 IR DeltaNetStep 的 z 门激活切换），无 chat_template asset。

文本栈结构覆盖 Qwen3.8 的两个层型（1 Gated DeltaNet + 1 gated full
attention，head_dim=8 且 partial RoPE 只旋转 2 维）。

Usage: make_tiny_qwen38.py <out_dir>
Outputs: <out_dir>/tokenizer.json, <out_dir>/tiny_qwen38.lmf,
         <out_dir>/tiny_qwen38_sigmoid.lmf
"""
import os
import struct
import sys

from make_tiny_gemma4 import LmfWriter, write_tokenizer

H = 8              # hidden
NH = 2             # query heads
NK = 2             # kv heads
HD = 8             # head_dim（partial_rotary_factor=0.25 -> 旋转 2 维）
I = 16             # intermediate
V = 32             # vocab
CTX = 64           # max_position_embeddings
LAYERS = 2
NV = 2             # linear value heads
NLK = 2            # linear key heads
DK = 4             # linear key head_dim
DV = 4             # linear value head_dim
KW = 4             # short conv kernel
C = 2 * NLK * DK + NV * DV          # conv channels / qkv 宽度
LAYER_TYPES = ["linear_attention", "full_attention"]

# Qwen3.8 官方 chat_template.jinja 关键片段（模型侧只检测 reasoning_effort
# 变量是否存在，据此决定是否追加 reasoning effort 系统段）
QWEN38_TEMPLATE = (
    "{%- if enable_thinking is undefined or enable_thinking is true %}\n"
    "  {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}\n"
    "{%- endif %}\n"
)


def write_fixture(out_dir, tok_blob, name, gate_type, with_template):
    seed = 20261227

    def rnd(scale=0.5):
        nonlocal seed
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        return (((seed >> 8) & 0xFFFF) / 65535.0 - 0.5) * 2 * scale

    def tensor(rows, cols, scale=0.5):
        n = rows * cols
        return struct.pack("<%df" % n, *[rnd(scale) for _ in range(n)])

    w = LmfWriter(os.path.join(out_dir, name))
    w.add_asset("tokenizer.json", tok_blob)
    if with_template:
        w.add_asset("chat_template.jinja", QWEN38_TEMPLATE.encode())
    w.add_kv("arch", "qwen3.8")
    w.add_kv("model.model_type", "qwen3_5_text")
    w.add_kv("model.hidden_size", H)
    w.add_kv("model.num_hidden_layers", LAYERS)
    w.add_kv("model.num_attention_heads", NH)
    w.add_kv("model.num_key_value_heads", NK)
    w.add_kv("model.head_dim", HD)
    w.add_kv("model.intermediate_size", I)
    w.add_kv("model.vocab_size", V)
    w.add_kv("model.max_position_embeddings", CTX)
    w.add_kv("model.rms_norm_eps", 1e-6)
    w.add_kv("model.rope_theta", 10000000.0)
    w.add_kv("model.tie_word_embeddings", 0)
    w.add_kv("model.partial_rotary_factor", 0.25)
    w.add_kv("model.output_gate_type", gate_type)
    w.add_kv("model.full_attention_interval", 2)
    w.add_kv("model.linear_num_value_heads", NV)
    w.add_kv("model.linear_num_key_heads", NLK)
    w.add_kv("model.linear_key_head_dim", DK)
    w.add_kv("model.linear_value_head_dim", DV)
    w.add_kv("model.linear_conv_kernel_dim", KW)
    w.add_kv("model.layer_types", LAYER_TYPES)

    w.add_tensor("model.embed_tokens.weight", [V, H], tensor(V, H))
    w.add_tensor("model.norm.weight", [H], tensor(H, 1, 0.2))
    w.add_tensor("lm_head.weight", [V, H], tensor(V, H))

    # layer 0: Gated DeltaNet
    d = "model.layers.0.linear_attn."
    w.add_tensor(d + "in_proj_qkv.weight", [C, H], tensor(C, H, 0.2))
    w.add_tensor(d + "in_proj_z.weight", [NV * DV, H],
                 tensor(NV * DV, H, 0.2))
    w.add_tensor(d + "in_proj_a.weight", [NV, H], tensor(NV, H, 0.2))
    w.add_tensor(d + "in_proj_b.weight", [NV, H], tensor(NV, H, 0.2))
    w.add_tensor(d + "out_proj.weight", [H, NV * DV],
                 tensor(H, NV * DV, 0.2))
    w.add_tensor(d + "conv1d.weight", [C, 1, KW], tensor(C, KW, 0.2))
    w.add_tensor(d + "norm.weight", [DV], tensor(DV, 1, 0.2))
    w.add_tensor(d + "A_log", [NV], tensor(NV, 1, 0.2))
    w.add_tensor(d + "dt_bias", [NV], tensor(NV, 1, 0.2))

    # layer 1: gated full attention（q_proj 每 head 输出 [q | gate]）
    q = "model.layers.1.self_attn."
    w.add_tensor(q + "q_proj.weight", [NH * 2 * HD, H],
                 tensor(NH * 2 * HD, H, 0.2))
    w.add_tensor(q + "k_proj.weight", [NK * HD, H],
                 tensor(NK * HD, H, 0.2))
    w.add_tensor(q + "v_proj.weight", [NK * HD, H],
                 tensor(NK * HD, H, 0.2))
    w.add_tensor(q + "o_proj.weight", [H, NH * HD],
                 tensor(H, NH * HD, 0.2))
    w.add_tensor(q + "q_norm.weight", [HD], tensor(HD, 1, 0.2))
    w.add_tensor(q + "k_norm.weight", [HD], tensor(HD, 1, 0.2))

    for li in range(LAYERS):
        p = "model.layers.%d." % li
        w.add_tensor(p + "mlp.gate_proj.weight", [I, H],
                     tensor(I, H, 0.2))
        w.add_tensor(p + "mlp.up_proj.weight", [I, H], tensor(I, H, 0.2))
        w.add_tensor(p + "mlp.down_proj.weight", [H, I],
                     tensor(H, I, 0.2))
        w.add_tensor(p + "input_layernorm.weight", [H],
                     tensor(H, 1, 0.2))
        w.add_tensor(p + "post_attention_layernorm.weight", [H],
                     tensor(H, 1, 0.2))
    w.close()


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    tok_path = os.path.join(out, "tokenizer.json")
    write_tokenizer(tok_path)
    with open(tok_path, "rb") as f:
        tok_blob = f.read()
    write_fixture(out, tok_blob, "tiny_qwen38.lmf", "swish", True)
    write_fixture(out, tok_blob, "tiny_qwen38_sigmoid.lmf", "sigmoid", False)
    print("qwen3.8 fixtures written to", out)


if __name__ == "__main__":
    main()
