#!/usr/bin/env python3
"""Build a tiny end-to-end fixture: tokenizer.json + Qwen3.5 .lmf whose
vocab (32) matches the tokenizer ids, so the full pipeline (server/cli
chat -> tokens -> forward -> sample -> decode) produces non-empty text.
The model is a 2-layer hybrid: layer 0 is a Gated DeltaNet linear
attention layer, layer 1 a full Gated Attention layer.

Usage: make_tiny_e2e.py <out_dir> [--hidden N] [--inter N] [--name F]
Outputs: <out_dir>/tokenizer.json, <out_dir>/<name> (default tiny.lmf)

--hidden/--inter 用于生成「量化块对齐」的变体（hidden 为 32/256 整数倍），
供量化链路做真实推理验证：默认 8/16 的 tiny 模型列宽无法按 32/256 分块，
只能验证未对齐的拒绝/跳过路径。
"""
import json
import os
import struct
import sys

V, CTX = 32, 64
SP = "Ġ"  # U+0120 byte-level space
IM_START = "<|" + "im_start" + "|>"
IM_END = "<|" + "im_end" + "|>"

def tok_eot():
    return "<|" + "endoftext" + "|>"

def f32_to_f16_bits(v):
    # struct 原生 'e' 格式即 IEEE 半精度（round-to-nearest-even）
    return struct.unpack("<H", struct.pack("<e", v))[0]

def write_tokenizer(path):
    # single chars get low ids so every prompt token is inside vocab (32)
    vocab = {
        "h": 0, "e": 1, "l": 2, "o": 3, SP: 4, "w": 5, "r": 6, "d": 7,
        "hello": 10, SP + "world": 11,
        "assistant": 20, "user": 21, "\n": 22,
    }
    merges = [
        "h e", "he l", "hel l", "hell o",
        SP + " w", SP + "w o", SP + "wo r", SP + "wor l", SP + "worl d",
    ]
    added = [
        {"id": 24, "content": IM_START, "special": True},
        {"id": 25, "content": IM_END, "special": True},
        {"id": 26, "content": tok_eot(), "special": True},
    ]
    doc = {
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
        "added_tokens": added,
    }
    with open(path, "w") as f:
        json.dump(doc, f)

class LmfWriter:
    """lmf writer (mirrors src/lmf/lmf.cpp, version=1 唯一格式)."""
    MAGIC = b"LMFU"
    VERSION = 1

    def __init__(self, path):
        self.f = open(path, "wb")
        self.f.write(self.MAGIC)
        self.f.write(struct.pack("<I", self.VERSION))
        self.f.write(struct.pack("<Q", 0))       # n_tensors (patched)
        self.f.write(struct.pack("<Q", 0))       # n_kv (patched)
        self.f.write(struct.pack("<Q", 0))       # n_assets (patched)
        self.kvs = []
        self.assets = []   # (key, bytes)
        self.n_tensors = 0
        self._assets_done = False

    def add_kv(self, key, val):
        kb = key.encode()
        self.f.write(struct.pack("<I", len(kb)) + kb)
        if isinstance(val, str):
            vb = val.encode()
            self.f.write(struct.pack("<I", 0))   # STRING
            self.f.write(struct.pack("<Q", len(vb)) + vb)
        elif isinstance(val, int):
            self.f.write(struct.pack("<I", 1))   # INT
            self.f.write(struct.pack("<q", val))
        self.kvs.append(key)

    def add_asset(self, key, blob):
        # assets must all precede the first tensor (same rule as C++ writer)
        assert not self._assets_done, "add_asset after add_tensor"
        assert isinstance(blob, bytes)
        self.assets.append((key, blob))

    def _flush_assets(self):
        """asset table + blobs, written once before the first tensor."""
        if self._assets_done:
            return
        entries = []
        for key, blob in self.assets:
            kb = key.encode()
            self.f.write(struct.pack("<I", len(kb)) + kb)
            self.f.write(struct.pack("<Q", len(blob)))
            entries.append(self.f.tell())
            self.f.write(struct.pack("<Q", 0))   # offset placeholder
        for (key, blob), entry in zip(self.assets, entries):
            start = (self.f.tell() + 31) // 32 * 32
            self.f.write(b"\x00" * (start - self.f.tell()))
            self.f.write(blob)
            end = self.f.tell()
            self.f.seek(entry)
            self.f.write(struct.pack("<Q", start))
            self.f.seek(0, os.SEEK_END)
        self._assets_done = True

    def add_tensor(self, name, dims, data_bytes):
        self._flush_assets()
        nb = name.encode()
        self.f.write(struct.pack("<I", len(nb)) + nb)
        self.f.write(struct.pack("<I", len(dims)))
        for d in dims:
            self.f.write(struct.pack("<q", d))
        self.f.write(struct.pack("<I", 0))       # f32
        self.f.write(struct.pack("<Q", len(data_bytes)))  # size（显式字节数）
        cur = self.f.tell()
        data_start = (cur + 8 + 31) // 32 * 32
        self.f.write(struct.pack("<Q", data_start))
        self.f.write(b"\x00" * (data_start - self.f.tell()))
        self.f.write(data_bytes)
        self.n_tensors += 1

    def close(self):
        # zero-tensor files still carry KV + assets
        self._flush_assets()
        end = self.f.tell()
        self.f.seek(8)
        self.f.write(struct.pack("<Q", self.n_tensors))
        self.f.write(struct.pack("<Q", len(self.kvs)))
        self.f.write(struct.pack("<Q", len(self.assets)))
        self.f.seek(end)
        self.f.close()

def main():
    argv = sys.argv[1:]
    if not argv:
        sys.exit("usage: make_tiny_e2e.py <out_dir> [--hidden N] "
                 "[--inter N] [--name F]")
    out = argv[0]
    hidden, inter, name = 8, 16, "tiny.lmf"
    i = 1
    while i < len(argv):
        if argv[i] == "--hidden" and i + 1 < len(argv):
            hidden = int(argv[i + 1]); i += 2
        elif argv[i] == "--inter" and i + 1 < len(argv):
            inter = int(argv[i + 1]); i += 2
        elif argv[i] == "--name" and i + 1 < len(argv):
            name = argv[i + 1]; i += 2
        else:
            sys.exit("unknown argument: %s" % argv[i])

    os.makedirs(out, exist_ok=True)
    tok_path = os.path.join(out, "tokenizer.json")
    write_tokenizer(tok_path)
    with open(tok_path, "rb") as f:
        tok_blob = f.read()

    # 形状：默认（8/16）保持与已入库 fixture 逐字节一致；指定 --hidden 时按
    # 「所有 gemv 权重的列宽 = hidden 或 inter，同为量化块整数倍」推导
    # DeltaNet 头参数（out_proj 列 = nv*dv = hidden，o_proj 列 = nh*hd = hidden）。
    h, i_dim, nh, nk, vocab, ctx = hidden, inter, 2, 2, V, CTX
    assert h % nh == 0, "hidden 必须能被 num_attention_heads 整除"
    hd = h // nh
    if (hidden, inter) == (8, 16):
        nv, dk, dv = 2, 4, 4          # 与旧 fixture 相同
    else:
        assert h % 8 == 0, "对齐模式要求 hidden 能被 8 整除（nv=8，dk=dv=hidden/8）"
        nv, dk, dv = 8, h // 8, h // 8
    kw = 4
    # conv 通道数必须与运行时约定一致：C = 2*nklin*dk + nv*dv（q/k 各 nk*dk）
    c_conv = 2 * nk * dk + nv * dv
    layers = 2

    seed = 987654321
    def rnd():
        nonlocal seed
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        return ((seed >> 8) & 0xFFFF) / 65535.0 - 0.5

    def tensor(rows, cols):
        return struct.pack("<%df" % (rows * cols),
                           *[rnd() for _ in range(rows * cols)])

    w = LmfWriter(os.path.join(out, name))
    # 内嵌 tokenizer.json，单文件自包含
    w.add_asset("tokenizer.json", tok_blob)
    w.add_kv("arch", "qwen3.5")
    w.add_kv("model.model_type", "qwen3_5")
    w.add_kv("model.hidden_size", h)
    w.add_kv("model.num_hidden_layers", layers)
    w.add_kv("model.num_attention_heads", nh)
    w.add_kv("model.num_key_value_heads", nk)
    w.add_kv("model.intermediate_size", i_dim)
    w.add_kv("model.vocab_size", vocab)
    w.add_kv("model.max_position_embeddings", ctx)
    w.add_kv("model.tie_word_embeddings", 0)
    w.add_kv("model.linear_attention_layer_interval", 2)
    w.add_kv("model.linear_num_value_heads", nv)
    w.add_kv("model.linear_num_key_heads", nk)
    w.add_kv("model.linear_key_head_dim", dk)
    w.add_kv("model.linear_value_head_dim", dv)
    w.add_tensor("model.embed_tokens.weight", [vocab, h], tensor(vocab, h))
    w.add_tensor("model.norm.weight", [h], tensor(h, 1))
    w.add_tensor("lm_head.weight", [vocab, h], tensor(vocab, h))

    # layer 0: Gated DeltaNet linear attention（真实命名 linear_attn.*，
    # 与 Qwen3.5-4B 官方权重一致）
    p = "model.layers.0.linear_attn."
    w.add_tensor(p + "in_proj_qkv.weight", [c_conv, h], tensor(c_conv, h))
    w.add_tensor(p + "in_proj_z.weight", [nv * dv, h], tensor(nv * dv, h))
    w.add_tensor(p + "in_proj_a.weight", [nv, h], tensor(nv, h))
    w.add_tensor(p + "in_proj_b.weight", [nv, h], tensor(nv, h))
    w.add_tensor(p + "out_proj.weight", [h, nv * dv], tensor(h, nv * dv))
    w.add_tensor(p + "conv1d.weight", [c_conv, 1, kw], tensor(c_conv * kw, 1))
    w.add_tensor(p + "norm.weight", [dv], tensor(dv, 1))
    w.add_tensor(p + "A_log", [nv], tensor(nv, 1))
    w.add_tensor(p + "dt_bias", [nv], tensor(nv, 1))

    # layer 1: full gated attention（q_proj 每 head 输出 [q | gate]）
    p = "model.layers.1."
    w.add_tensor(p + "self_attn.q_proj.weight", [nh * 2 * hd, h], tensor(nh * 2 * hd, h))
    w.add_tensor(p + "self_attn.k_proj.weight", [nk * hd, h], tensor(nk * hd, h))
    w.add_tensor(p + "self_attn.v_proj.weight", [nk * hd, h], tensor(nk * hd, h))
    w.add_tensor(p + "self_attn.o_proj.weight", [h, nh * hd], tensor(h, nh * hd))
    w.add_tensor(p + "self_attn.q_norm.weight", [hd], tensor(hd, 1))
    w.add_tensor(p + "self_attn.k_norm.weight", [hd], tensor(hd, 1))

    # shared mlp + norms
    for li in range(layers):
        p = "model.layers.%d." % li
        w.add_tensor(p + "mlp.gate_proj.weight", [i_dim, h], tensor(i_dim, h))
        w.add_tensor(p + "mlp.up_proj.weight", [i_dim, h], tensor(i_dim, h))
        w.add_tensor(p + "mlp.down_proj.weight", [h, i_dim], tensor(h, i_dim))
        w.add_tensor(p + "input_layernorm.weight", [h], tensor(h, 1))
        w.add_tensor(p + "post_attention_layernorm.weight", [h], tensor(h, 1))
    w.close()
    print("fixture written to", os.path.join(out, name))

if __name__ == "__main__":
    main()
