#!/usr/bin/env python3
"""Create a tiny fake HF model (config.json + model.safetensors) for tests.

Usage: make_fake_model.py <out_dir>
"""
import json
import os
import struct
import sys


def f32_to_f16(v):
    import struct as s
    b = s.pack(">f", v)  # network order big-endian for bit ops clarity
    bits = s.unpack(">I", b)[0]
    sign = (bits >> 16) & 0x8000
    rest = bits & 0x7FFFFFFF
    if rest >= 0x7F800000:
        return sign | 0x7C00 | (0x200 if rest & 0x7FFFFF else 0)
    rounded = (rest + 0x0FFF + ((rest >> 13) & 1)) & 0xFFFFE000
    if rounded >= 0x7F800000:
        return sign | 0x7C00
    return sign | (rounded >> 13)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)

    config = {
        "architectures": ["Qwen3_5ForCausalLM"],
        "hidden_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "intermediate_size": 16,
        "vocab_size": 32,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "model_type": "qwen3.5",
    }
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f)

    # tensors: f32 little-endian
    tensors = {
        "model.embed_tokens.weight": (
            [32, 8], [float(i % 7) * 0.25 for i in range(32 * 8)]),
        "model.layers.0.self_attn.q_proj.weight": (
            [16, 8], [0.1 * ((i % 11) - 5) for i in range(16 * 8)]),
        "model.layers.0.mlp.down_proj.weight": (
            [8, 16], [0.05 * (i % 13) for i in range(8 * 16)]),
        "model.norm.weight": ([8], [1.0] * 8),
        "lm_head.weight": ([32, 8], [0.02 * (i % 17) for i in range(32 * 8)]),
    }

    header = {"__metadata__": {"format": "pt"}}
    blob = bytearray()
    for name, (shape, values) in tensors.items():
        data = struct.pack("<%df" % len(values), *values)
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [len(blob), len(blob) + len(data)],
        }
        blob += data

    hjson = json.dumps(header).encode()
    with open(os.path.join(out, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        f.write(blob)

    print("fake model written to", out)


if __name__ == "__main__":
    main()
