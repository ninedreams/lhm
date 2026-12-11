#!/usr/bin/env python3
"""Build a tiny Qwen4 .lmf fixture (结构忠实，随机权重).

Qwen4（Qwen3.8-Flash-Next / llama.cpp "qwen4exp"）此前没有任何自动化
覆盖：本 fixture 让 load_weights / 图构建 / forward 在单测与图 golden 里
真正跑起来。

结构覆盖 Qwen4 的全部主分支（crop 到 tiny 尺寸）：
  - 超连接（hyper-connections）：hc_mult=2 条并行残差流 + 低秩
    down/up 投影 + block_inject 缺省（has_inject=false 分支）；
  - 混合注意力：linear_attention（Gated DeltaNet，in_proj_qkvz 交织
    布局 + conv1d 通道重排）与 full_attention（q 含 [q|gate]）；
  - dense SwiGLU MLP（num_experts=0 分支）；
  - tied lm_head；
  - 无 QSA indexer / 无 PLE（对应配置分支关闭）。

Usage: make_tiny_qwen4.py <out_dir>
Outputs: <out_dir>/tokenizer.json, <out_dir>/tiny_qwen4.lmf
"""
import os
import struct
import sys

from make_tiny_gemma4 import LmfWriter, write_tokenizer

H = 16             # hidden
NH = 2             # query heads
NKV = 2            # kv heads
HD = 4             # head_dim
I = 16             # intermediate
V = 32             # vocab
CTX = 32           # max_position_embeddings
LAYERS = 2
HC = 2             # hyper_connection_count
HC_LR = 4          # hyper_connection_low_rank
NV = 2             # linear value heads
NLK = 1            # linear key heads
DK = 4             # linear key head_dim
DV = 4             # linear value head_dim
KW = 2             # short conv kernel
REP = NV // NLK
C = 2 * NLK * DK + NV * DV          # conv channels / qkv 逻辑宽度
STRIDE = 2 * DK + 2 * REP * DV      # in_proj_qkvz 每组行数
LAYER_TYPES = ["linear_attention", "full_attention"]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    tok_path = os.path.join(out, "tokenizer.json")
    write_tokenizer(tok_path)
    with open(tok_path, "rb") as f:
        tok_blob = f.read()

    seed = 20261223

    def rnd(scale=0.5):
        nonlocal seed
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        return (((seed >> 8) & 0xFFFF) / 65535.0 - 0.5) * 2 * scale

    def tensor(rows, cols, scale=0.5):
        n = rows * cols
        return struct.pack("<%df" % n, *[rnd(scale) for _ in range(n)])

    w = LmfWriter(os.path.join(out, "tiny_qwen4.lmf"))
    w.add_asset("tokenizer.json", tok_blob)
    w.add_kv("arch", "qwen4")
    w.add_kv("model.model_type", "qwen4exp")
    w.add_kv("model.hidden_size", H)
    w.add_kv("model.num_hidden_layers", LAYERS)
    w.add_kv("model.num_attention_heads", NH)
    w.add_kv("model.num_key_value_heads", NKV)
    w.add_kv("model.head_dim", HD)
    w.add_kv("model.intermediate_size", I)
    w.add_kv("model.vocab_size", V)
    w.add_kv("model.max_position_embeddings", CTX)
    w.add_kv("model.rms_norm_eps", 1e-6)
    w.add_kv("model.rope_theta", 10000.0)
    w.add_kv("model.tie_word_embeddings", 1)
    w.add_kv("model.full_attention_interval", 2)
    w.add_kv("model.linear_num_value_heads", NV)
    w.add_kv("model.linear_num_key_heads", NLK)
    w.add_kv("model.linear_key_head_dim", DK)
    w.add_kv("model.linear_value_head_dim", DV)
    w.add_kv("model.linear_conv_kernel_dim", KW)
    w.add_kv("model.hyper_connection_count", HC)
    w.add_kv("model.hyper_connection_low_rank", HC_LR)
    w.add_kv("model.num_experts", 0)
    w.add_kv("model.layer_types", LAYER_TYPES)

    # 全局张量
    w.add_tensor("model.embed_tokens.weight", [V, H], tensor(V, H))

    def add_hc(prefix):
        w.add_tensor(prefix + "hc_norm", [H * HC], tensor(H * HC, 1, 0.2))
        w.add_tensor(prefix + "input_mix_weight_down", [HC_LR, H * HC],
                     tensor(HC_LR, H * HC, 0.2))
        w.add_tensor(prefix + "input_mix_weight_up", [H * HC, HC_LR],
                     tensor(H * HC, HC_LR, 0.2))

    add_hc("model.hyper_connection_mixer.")

    for li in range(LAYERS):
        p = "model.layers.%d." % li
        add_hc(p + "attn_hyper_connection.")
        add_hc(p + "mlp_hyper_connection.")
        if LAYER_TYPES[li].startswith("linear"):
            q = p + "linear_attn."
            w.add_tensor(q + "in_proj_qkvz.weight", [NLK * STRIDE, H],
                         tensor(NLK * STRIDE, H, 0.2))
            w.add_tensor(q + "in_proj_ba.weight", [2 * NV, H],
                         tensor(2 * NV, H, 0.2))
            w.add_tensor(q + "out_proj.weight", [H, NV * DV],
                         tensor(H, NV * DV, 0.2))
            w.add_tensor(q + "conv1d.weight", [C, 1, KW],
                         tensor(C, KW, 0.2))
            w.add_tensor(q + "norm.weight", [DV], tensor(DV, 1, 0.2))
            w.add_tensor(q + "A_log", [NV], tensor(NV, 1, 0.2))
            w.add_tensor(q + "dt_bias", [NV], tensor(NV, 1, 0.2))
        else:
            q = p + "self_attn."
            w.add_tensor(q + "q_proj.weight", [NH * 2 * HD, H],
                         tensor(NH * 2 * HD, H, 0.2))
            w.add_tensor(q + "k_proj.weight", [NKV * HD, H],
                         tensor(NKV * HD, H, 0.2))
            w.add_tensor(q + "v_proj.weight", [NKV * HD, H],
                         tensor(NKV * HD, H, 0.2))
            w.add_tensor(q + "o_proj.weight", [H, NH * HD],
                         tensor(H, NH * HD, 0.2))
            w.add_tensor(q + "q_norm.weight", [HD], tensor(HD, 1, 0.2))
            w.add_tensor(q + "k_norm.weight", [HD], tensor(HD, 1, 0.2))
        w.add_tensor(p + "mlp.gate_proj.weight", [I, H], tensor(I, H, 0.2))
        w.add_tensor(p + "mlp.up_proj.weight", [I, H], tensor(I, H, 0.2))
        w.add_tensor(p + "mlp.down_proj.weight", [H, I], tensor(H, I, 0.2))
    w.close()
    print("fixture written to", out)


if __name__ == "__main__":
    main()