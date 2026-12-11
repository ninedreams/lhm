#!/usr/bin/env python3
"""Build a tiny end-to-end fixture: tokenizer.json + Qwen3.5 .lmf whose
vocab (32) matches the tokenizer ids, so the full pipeline (server/cli
chat -> tokens -> forward -> sample -> decode) produces non-empty text.
The model is a 2-layer hybrid: layer 0 is a Gated DeltaNet linear
attention layer, layer 1 a full Gated Attention layer.

Usage: make_tiny_e2e.py <out_dir>
Outputs: <out_dir>/tokenizer.json, <out_dir>/tiny.lmf
"""
import json
import os
import struct
import sys

H, NH, NK, I, V, CTX, LAYERS = 8, 2, 2, 16, 32, 64, 1
HD = H // NH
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
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    tok_path = os.path.join(out, "tokenizer.json")
    write_tokenizer(tok_path)
    with open(tok_path, "rb") as f:
        tok_blob = f.read()

    seed = 987654321
    def rnd():
        nonlocal seed
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        return ((seed >> 8) & 0xFFFF) / 65535.0 - 0.5

    def tensor(rows, cols):
        return struct.pack("<%df" % (rows * cols),
                           *[rnd() for _ in range(rows * cols)])

    LAYERS = 2
    NV, NK2, DK, DV, KW = 2, 2, 4, 4, 4   # deltanet heads/dims
    C = NV * (2 * DK + DV)                # fused conv channels

    w = LmfWriter(os.path.join(out, "tiny.lmf"))
    # 内嵌 tokenizer.json，单文件自包含
    w.add_asset("tokenizer.json", tok_blob)
    w.add_kv("arch", "qwen3.5")
    w.add_kv("model.model_type", "qwen3_5")
    w.add_kv("model.hidden_size", H)
    w.add_kv("model.num_hidden_layers", LAYERS)
    w.add_kv("model.num_attention_heads", NH)
    w.add_kv("model.num_key_value_heads", NK)
    w.add_kv("model.intermediate_size", I)
    w.add_kv("model.vocab_size", V)
    w.add_kv("model.max_position_embeddings", CTX)
    w.add_kv("model.tie_word_embeddings", 0)
    w.add_kv("model.linear_attention_layer_interval", 2)
    w.add_kv("model.linear_num_value_heads", NV)
    w.add_kv("model.linear_num_key_heads", NK2)
    w.add_kv("model.linear_key_head_dim", DK)
    w.add_kv("model.linear_value_head_dim", DV)
    w.add_tensor("model.embed_tokens.weight", [V, H], tensor(V, H))
    w.add_tensor("model.norm.weight", [H], tensor(H, 1))
    w.add_tensor("lm_head.weight", [V, H], tensor(V, H))

    # layer 0: Gated DeltaNet linear attention（真实命名 linear_attn.*，
    # 与 Qwen3.5-4B 官方权重一致）
    p = "model.layers.0.linear_attn."
    w.add_tensor(p + "in_proj_qkv.weight", [C, H], tensor(C, H))
    w.add_tensor(p + "in_proj_z.weight", [NV * DV, H], tensor(NV * DV, H))
    w.add_tensor(p + "in_proj_a.weight", [NV, H], tensor(NV, H))
    w.add_tensor(p + "in_proj_b.weight", [NV, H], tensor(NV, H))
    w.add_tensor(p + "out_proj.weight", [H, NV * DV], tensor(H, NV * DV))
    w.add_tensor(p + "conv1d.weight", [C, 1, KW], tensor(C * KW, 1))
    w.add_tensor(p + "norm.weight", [DV], tensor(DV, 1))
    w.add_tensor(p + "A_log", [NV], tensor(NV, 1))
    w.add_tensor(p + "dt_bias", [NV], tensor(NV, 1))

    # layer 1: full gated attention（q_proj 每 head 输出 [q | gate]）
    p = "model.layers.1."
    w.add_tensor(p + "self_attn.q_proj.weight", [NH * 2 * HD, H], tensor(NH * 2 * HD, H))
    w.add_tensor(p + "self_attn.k_proj.weight", [NK * HD, H], tensor(NK * HD, H))
    w.add_tensor(p + "self_attn.v_proj.weight", [NK * HD, H], tensor(NK * HD, H))
    w.add_tensor(p + "self_attn.o_proj.weight", [H, NH * HD], tensor(H, NH * HD))
    w.add_tensor(p + "self_attn.q_norm.weight", [HD], tensor(HD, 1))
    w.add_tensor(p + "self_attn.k_norm.weight", [HD], tensor(HD, 1))

    # shared mlp + norms
    for li in range(LAYERS):
        p = "model.layers.%d." % li
        w.add_tensor(p + "mlp.gate_proj.weight", [I, H], tensor(I, H))
        w.add_tensor(p + "mlp.up_proj.weight", [I, H], tensor(I, H))
        w.add_tensor(p + "mlp.down_proj.weight", [H, I], tensor(H, I))
        w.add_tensor(p + "input_layernorm.weight", [H], tensor(H, 1))
        w.add_tensor(p + "post_attention_layernorm.weight", [H], tensor(H, 1))
    w.close()
    print("fixture written to", out)

if __name__ == "__main__":
    main()
