#!/usr/bin/env python3
"""Build a tiny Gemma4 .lmf fixture (结构忠实，随机权重).

用于验证「手写 step → 计算图」迁移的逐位一致性：同一份权重分别喂给迁移前
/迁移后的二进制，greedy 轨迹与 logits 必须完全一致。

结构覆盖 Gemma4 的全部数值分支（crop 到 tiny 尺寸）：
  - 混合注意力层：sliding_attention（window 8 + rope_local_theta）与
    full_attention（rope_theta + partial_rotary_factor）；
  - 逐层异构 head_dim（full 层 global_head_dim = 2 * head_dim）；
  - KV 跨层共享（YOCO，num_kv_shared_layers=2）；
  - use_double_wide_mlp（KV-shared 块 MLP 加宽一倍）；
  - PLE（per-layer embedding）；
  - GeGLU MLP、plain（无 +1）RMSNorm、layer_scalar != 1；
  - tied lm_head + final_logit_softcapping。

Usage: make_tiny_gemma4.py <out_dir>
Outputs: <out_dir>/tokenizer.json, <out_dir>/tiny_gemma4.lmf
"""
import json
import os
import struct
import sys

H = 64
NH = 4
NK = 1
HD_S = 16          # sliding 层 head_dim
HD_F = 32          # full 层 global_head_dim
I = 48             # intermediate_size（KV-shared 块翻倍）
V = 64
PLE_VOCAB = 64
PLE_DIM = 8
LAYERS = 6
CTX = 64
SW = 8             # sliding_window
KV_SHARED = 2
LAYER_TYPES = ["sliding_attention", "full_attention",
               "sliding_attention", "full_attention",
               "sliding_attention", "full_attention"]
SP = "Ġ"
IM_START = "<|" + "im_start" + "|>"
IM_END = "<|" + "im_end" + "|>"


def tok_eot():
    return "<|" + "endoftext" + "|>"


def write_tokenizer(path):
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
    doc = {"model": {"type": "BPE", "vocab": vocab, "merges": merges},
           "added_tokens": added}
    with open(path, "w") as f:
        json.dump(doc, f)


class LmfWriter:
    """lmf writer（version=1，与 src/lmf/lmf.cpp 一致）。"""
    MAGIC = b"LMFU"
    VERSION = 1

    def __init__(self, path):
        self.f = open(path, "wb")
        self.f.write(self.MAGIC)
        self.f.write(struct.pack("<I", self.VERSION))
        self.f.write(struct.pack("<Q", 0))
        self.f.write(struct.pack("<Q", 0))
        self.f.write(struct.pack("<Q", 0))
        self.kvs = 0
        self.assets = []
        self.n_tensors = 0
        self._assets_done = False

    def _str(self, s):
        b = s.encode()
        self.f.write(struct.pack("<Q", len(b)) + b)

    def add_kv(self, key, val):
        kb = key.encode()
        self.f.write(struct.pack("<I", len(kb)) + kb)
        if isinstance(val, bool):
            self.f.write(struct.pack("<I", 3))
            self.f.write(struct.pack("<q", 1 if val else 0))
        elif isinstance(val, str):
            self.f.write(struct.pack("<I", 0))
            self._str(val)
        elif isinstance(val, int):
            self.f.write(struct.pack("<I", 1))
            self.f.write(struct.pack("<q", val))
        elif isinstance(val, float):
            self.f.write(struct.pack("<I", 2))
            self.f.write(struct.pack("<d", val))
        elif isinstance(val, (list, tuple)) and all(
                isinstance(v, str) for v in val):
            self.f.write(struct.pack("<I", 4))
            self.f.write(struct.pack("<Q", len(val)))
            for s in val:
                self._str(s)
        else:
            raise TypeError("unsupported kv type: %r" % (val,))
        self.kvs += 1

    def add_asset(self, key, blob):
        assert not self._assets_done
        self.assets.append((key, blob))

    def _flush_assets(self):
        if self._assets_done:
            return
        entries = []
        for key, blob in self.assets:
            kb = key.encode()
            self.f.write(struct.pack("<I", len(kb)) + kb)
            self.f.write(struct.pack("<Q", len(blob)))
            entries.append(self.f.tell())
            self.f.write(struct.pack("<Q", 0))
        for (key, blob), entry in zip(self.assets, entries):
            start = (self.f.tell() + 31) // 32 * 32
            self.f.write(b"\x00" * (start - self.f.tell()))
            self.f.write(blob)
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
        self.f.write(struct.pack("<I", 0))              # f32
        self.f.write(struct.pack("<Q", len(data_bytes)))
        cur = self.f.tell()
        start = (cur + 8 + 31) // 32 * 32
        self.f.write(struct.pack("<Q", start))
        self.f.write(b"\x00" * (start - self.f.tell()))
        self.f.write(data_bytes)
        self.n_tensors += 1

    def close(self):
        self._flush_assets()
        end = self.f.tell()
        self.f.seek(8)
        self.f.write(struct.pack("<Q", self.n_tensors))
        self.f.write(struct.pack("<Q", self.kvs))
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

    seed = 20261222

    def rnd(scale=0.5):
        nonlocal seed
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        return (((seed >> 8) & 0xFFFF) / 65535.0 - 0.5) * 2 * scale

    def tensor(rows, cols, scale=0.5):
        n = rows * cols
        return struct.pack("<%df" % n, *[rnd(scale) for _ in range(n)])

    w = LmfWriter(os.path.join(out, "tiny_gemma4.lmf"))
    w.add_asset("tokenizer.json", tok_blob)
    w.add_kv("arch", "gemma4")
    w.add_kv("model.model_type", "gemma4_text")
    w.add_kv("model.hidden_size", H)
    w.add_kv("model.num_hidden_layers", LAYERS)
    w.add_kv("model.num_attention_heads", NH)
    w.add_kv("model.num_key_value_heads", NK)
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
    w.add_kv("model.num_kv_shared_layers", KV_SHARED)
    w.add_kv("model.use_double_wide_mlp", 1)
    w.add_kv("model.hidden_size_per_layer_input", PLE_DIM)
    w.add_kv("model.vocab_size_per_layer_input", PLE_VOCAB)
    w.add_kv("model.attn_logit_softcapping", 0.0)
    w.add_kv("model.final_logit_softcapping", 30.0)
    w.add_kv("model.tie_word_embeddings", 1)
    w.add_kv("model.layer_types", LAYER_TYPES)

    # 全局张量
    w.add_tensor("model.embed_tokens.weight", [V, H], tensor(V, H))
    w.add_tensor("model.norm.weight", [H], tensor(H, 1, 0.2))
    ple_total = LAYERS * PLE_DIM
    w.add_tensor("model.embed_tokens_per_layer.weight", [PLE_VOCAB, ple_total],
                 tensor(PLE_VOCAB, ple_total, 0.1))
    w.add_tensor("model.per_layer_model_projection.weight", [ple_total, H],
                 tensor(ple_total, H, 0.2))
    w.add_tensor("model.per_layer_projection_norm.weight", [PLE_DIM],
                 tensor(PLE_DIM, 1, 0.2))

    first_kv_shared = LAYERS - KV_SHARED
    for li in range(LAYERS):
        full = LAYER_TYPES[li].startswith("full")
        hd = HD_F if full else HD_S
        has_kv = li < first_kv_shared
        inter = I * (2 if (not has_kv) else 1)
        p = "model.layers.%d." % li
        for n in ("input_layernorm", "post_attention_layernorm",
                  "pre_feedforward_layernorm", "post_feedforward_layernorm",
                  "post_per_layer_input_norm"):
            w.add_tensor(p + n + ".weight", [H], tensor(H, 1, 0.2))
        q = p + "self_attn."
        w.add_tensor(q + "q_proj.weight", [NH * hd, H], tensor(NH * hd, H, 0.2))
        w.add_tensor(q + "o_proj.weight", [H, NH * hd], tensor(H, NH * hd, 0.2))
        w.add_tensor(q + "q_norm.weight", [hd], tensor(hd, 1, 0.2))
        if has_kv:
            w.add_tensor(q + "k_proj.weight", [NK * hd, H],
                         tensor(NK * hd, H, 0.2))
            w.add_tensor(q + "v_proj.weight", [NK * hd, H],
                         tensor(NK * hd, H, 0.2))
            w.add_tensor(q + "k_norm.weight", [hd], tensor(hd, 1, 0.2))
        w.add_tensor(p + "mlp.gate_proj.weight", [inter, H],
                     tensor(inter, H, 0.2))
        w.add_tensor(p + "mlp.up_proj.weight", [inter, H], tensor(inter, H, 0.2))
        w.add_tensor(p + "mlp.down_proj.weight", [H, inter],
                     tensor(H, inter, 0.2))
        w.add_tensor(p + "per_layer_input_gate.weight", [PLE_DIM, H],
                     tensor(PLE_DIM, H, 0.2))
        w.add_tensor(p + "per_layer_projection.weight", [H, PLE_DIM],
                     tensor(H, PLE_DIM, 0.2))
        # layer_scalar != 1：覆盖 Scale 节点（否则该节点退化）
        w.add_tensor(p + "layer_scalar", [1],
                     struct.pack("<1f", 1.0 + 0.02 * (li + 1)))
    w.close()
    print("fixture written to", out)


if __name__ == "__main__":
    main()