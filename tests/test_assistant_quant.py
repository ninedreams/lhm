#!/usr/bin/env python3
"""验证 lhm-safetensors-quantize / lhm-quantize 的 -assistant_q 独立量化策略。

覆盖：
  1. 不指定 -assistant_q：assistant.* 与主模型使用同一量化策略（含 q4_k_m 敏感层提档）；
  2. 指定 -assistant_q：主模型按 -q、assistant.* 按 -assistant_q 分流；
  3. 反向组合（主模型 q8_0、assistant q4_k_m）；
  4. -keep 对 assistant 张量依然生效，1D norm 不量化；
  5. 非法 / 线性 dtype 的 -assistant_q 被拒绝（非 0 退出）。

Usage: test_assistant_quant.py <build_bin_dir> <work_dir>
"""
import json
import os
import struct
import subprocess
import sys

KNOWN_DTYPES = {"f32", "f16", "bf16", "fp8", "q8_0", "q4_0", "q2_k", "q3_k",
                "q4_k", "q5_k", "q6_k", "q8_k"}


def write_safetensors(path, tensors):
    header = {}
    buf = bytearray()
    for name, (shape, floats) in tensors.items():
        data = struct.pack("<%sf" % len(floats), *floats)
        header[name] = {"dtype": "F32", "shape": shape,
                        "data_offsets": [len(buf), len(buf) + len(data)]}
        buf += data
    hb = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(buf)


def ramp(n):
    return [((i * 37) % 101 - 50) / 100.0 for i in range(n)]


def inspect_dtypes(bin_dir, lmf_path):
    out = subprocess.run([os.path.join(bin_dir, "lhm-lmf-inspect"), lmf_path],
                         check=True, capture_output=True, text=True).stdout
    res = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] in KNOWN_DTYPES:
            res[parts[0]] = parts[1]
    return res


def run(cmd, expect_ok=True):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True)
    if expect_ok and p.returncode != 0:
        raise RuntimeError("命令失败 (%d): %s\n%s" % (p.returncode, " ".join(cmd), p.stdout))
    if not expect_ok and p.returncode == 0:
        raise RuntimeError("命令应失败却成功: %s" % " ".join(cmd))
    return p.stdout


def build_tiny_dirs(root):
    main_dir = os.path.join(root, "main")
    asst_dir = os.path.join(root, "assistant")
    os.makedirs(main_dir, exist_ok=True)
    os.makedirs(asst_dir, exist_ok=True)

    with open(os.path.join(main_dir, "config.json"), "w") as f:
        json.dump({"architectures": ["Gemma4ForCausalLM"], "hidden_size": 256,
                   "intermediate_size": 512, "num_hidden_layers": 2,
                   "vocab_size": 512, "head_dim": 128}, f)

    main_tensors = {
        "model.layers.0.self_attn.v_proj.weight": ([256, 256], ramp(256 * 256)),
        "model.layers.0.mlp.gate_proj.weight": ([512, 256], ramp(512 * 256)),
        "model.layers.0.mlp.down_proj.weight": ([256, 512], ramp(256 * 512)),
        "model.norm.weight": ([256], [1.0] * 256),
    }
    write_safetensors(os.path.join(main_dir, "model.safetensors"), main_tensors)

    with open(os.path.join(asst_dir, "config.json"), "w") as f:
        json.dump({
            "architectures": ["DFlash2DraftModel"], "is_causal": False,
            "hidden_size": 256, "num_hidden_layers": 1, "num_attention_heads": 2,
            "num_key_value_heads": 2, "head_dim": 128, "intermediate_size": 512,
            "vocab_size": 512, "block_size": 4, "mask_token_id": 1,
            "selector_top_k": 2, "selector_rank": 64, "conv_kernel_size": 2,
            "conv_group_size": 256, "target_layer_ids": [0],
        }, f)

    at = {
        "fc.weight": ([256, 512], ramp(256 * 512)),
        "hidden_norm.weight": ([256], [1.0] * 256),
        "norm.weight": ([256], [1.0] * 256),
        "selector.hidden_projection.weight": ([256, 256], ramp(256 * 256)),
        "selector.predecessor_codebook.weight": ([512, 64], ramp(512 * 64)),
        "selector.successor_codebook.weight": ([512, 64], ramp(512 * 64)),
        "layers.0.input_layernorm.weight": ([256], [1.0] * 256),
        "layers.0.post_attention_layernorm.weight": ([256], [1.0] * 256),
        "layers.0.self_attn.q_proj.weight": ([256, 256], ramp(256 * 256)),
        "layers.0.self_attn.k_proj.weight": ([256, 256], ramp(256 * 256)),
        "layers.0.self_attn.v_proj.weight": ([256, 256], ramp(256 * 256)),
        "layers.0.self_attn.o_proj.weight": ([256, 256], ramp(256 * 256)),
        "layers.0.self_attn.q_norm.weight": ([128], [1.0] * 128),
        "layers.0.self_attn.k_norm.weight": ([128], [1.0] * 128),
        "layers.0.mlp.gate_proj.weight": ([512, 256], ramp(512 * 256)),
        "layers.0.mlp.up_proj.weight": ([512, 256], ramp(512 * 256)),
        "layers.0.mlp.down_proj.weight": ([256, 512], ramp(256 * 512)),
        "layers.0.attention_conv.base_kernel": ([2, 2, 256], ramp(2 * 2 * 256)),
        "layers.0.attention_conv.kernel_projection.weight": ([4, 256], ramp(4 * 256)),
        "layers.0.mlp_conv.base_kernel": ([2, 2, 256], ramp(2 * 2 * 256)),
        "layers.0.mlp_conv.kernel_projection.weight": ([4, 256], ramp(4 * 256)),
    }
    write_safetensors(os.path.join(asst_dir, "model.safetensors"), at)
    return main_dir, asst_dir


def check_split(d, main_expect, asst_expect, norm_dtype="f32"):
    for suffix, want in main_expect.items():
        k = "model.layers.0." + suffix
        assert d.get(k) == want, "主模型 %s dtype=%s，期望 %s" % (k, d.get(k), want)
    for rel, want in asst_expect.items():
        k = rel if rel.startswith("assistant.") else "assistant.layers.0." + rel
        assert d.get(k) == want, "assistant %s dtype=%s，期望 %s" % (k, d.get(k), want)
    assert d.get("model.norm.weight") == norm_dtype, "1D 主模型 norm 不应量化"
    assert d.get("assistant.norm.weight") == norm_dtype, "1D assistant norm 不应量化"


def main():
    bin_dir, work_dir = sys.argv[1], sys.argv[2]
    os.makedirs(work_dir, exist_ok=True)
    main_dir, asst_dir = build_tiny_dirs(work_dir)

    stq = os.path.join(bin_dir, "lhm-safetensors-quantize")
    st2lmf = os.path.join(bin_dir, "lhm-safetensors2lmf")
    lmq = os.path.join(bin_dir, "lhm-quantize")

    # ---- A. lhm-safetensors-quantize（直接转量化）----
    out_default = os.path.join(work_dir, "stq_default.lmf")
    run([stq, main_dir, out_default, "-q", "q4_k_m", "-assistant", asst_dir,
         "-min_elems", "1024"])
    d = inspect_dtypes(bin_dir, out_default)
    # 未设 -assistant_q：assistant 与主模型完全一致（v/down 提 Q6_K，gate 用 Q4_K）
    check_split(d, {"mlp.gate_proj.weight": "q4_k", "self_attn.v_proj.weight": "q6_k"},
                {"mlp.gate_proj.weight": "q4_k", "self_attn.v_proj.weight": "q6_k"})

    out_split = os.path.join(work_dir, "stq_split.lmf")
    run([stq, main_dir, out_split, "-q", "q4_k_m", "-assistant_q", "q8_0",
         "-assistant", asst_dir, "-min_elems", "1024"])
    d = inspect_dtypes(bin_dir, out_split)
    check_split(d, {"mlp.gate_proj.weight": "q4_k", "self_attn.v_proj.weight": "q6_k"},
                {"mlp.gate_proj.weight": "q8_0", "self_attn.v_proj.weight": "q8_0",
                 "assistant.fc.weight": "q8_0",
                 "assistant.selector.predecessor_codebook.weight": "q8_0"})

    out_rev = os.path.join(work_dir, "stq_rev.lmf")
    run([stq, main_dir, out_rev, "-q", "q8_0", "-assistant_q", "q4_k_m",
         "-assistant", asst_dir, "-min_elems", "1024", "-keep", "codebook"])
    d = inspect_dtypes(bin_dir, out_rev)
    check_split(d, {"mlp.gate_proj.weight": "q8_0", "self_attn.v_proj.weight": "q8_0"},
                {"mlp.gate_proj.weight": "q4_k", "self_attn.v_proj.weight": "q6_k",
                 "assistant.selector.predecessor_codebook.weight": "f32"})
    run([stq, main_dir, out_rev, "-q", "q4_k_m", "-assistant_q", "bad_policy",
         "-assistant", asst_dir], expect_ok=False)
    run([stq, main_dir, out_rev, "-q", "q4_k_m", "-assistant_q", "f16",
         "-assistant", asst_dir], expect_ok=False)

    # ---- B. lhm-quantize（f32 中间 lmf -> 量化）----
    base_f32 = os.path.join(work_dir, "base_f32.lmf")
    run([st2lmf, main_dir, base_f32, "-dtype", "f32", "-assistant", asst_dir])

    lmq_default = os.path.join(work_dir, "lmq_default.lmf")
    run([lmq, base_f32, lmq_default, "-q", "q4_k_m", "-min_elems", "1024"])
    check_split(inspect_dtypes(bin_dir, lmq_default),
                {"mlp.gate_proj.weight": "q4_k", "self_attn.v_proj.weight": "q6_k"},
                {"mlp.gate_proj.weight": "q4_k", "self_attn.v_proj.weight": "q6_k"})
    # 默认回退时，lhm-quantize 与 safetensors 直转量化的逐张量 dtype 应完全一致
    stq_def_dtypes = inspect_dtypes(bin_dir, out_default)
    lmq_def_dtypes = inspect_dtypes(bin_dir, lmq_default)
    assert all(lmq_def_dtypes.get(k) == v for k, v in stq_def_dtypes.items()
               if k.startswith("assistant.")), "默认回退下两工具 assistant dtype 不一致"

    lmq_split = os.path.join(work_dir, "lmq_split.lmf")
    run([lmq, base_f32, lmq_split, "-q", "q4_k_m", "-assistant_q", "q8_0",
         "-min_elems", "1024"])
    check_split(inspect_dtypes(bin_dir, lmq_split),
                {"mlp.gate_proj.weight": "q4_k", "self_attn.v_proj.weight": "q6_k"},
                {"mlp.gate_proj.weight": "q8_0", "self_attn.v_proj.weight": "q8_0",
                 "assistant.fc.weight": "q8_0"})
    stq_dtypes = inspect_dtypes(bin_dir, out_split)
    lmq_dtypes = inspect_dtypes(bin_dir, lmq_split)
    for k, v in lmq_dtypes.items():
        if k.startswith("assistant."):
            assert stq_dtypes.get(k) == v, "混合策略下两工具 %s dtype 不一致" % k

    run([lmq, base_f32, lmq_split, "-q", "q4_k_m", "-assistant_q", "bf16"],
        expect_ok=False)
    run([lmq, base_f32, lmq_split, "-q", "q4_k_m", "-assistant_q", "not_a_q"],
        expect_ok=False)

    # ---- C. 输出参数为已存在目录：自动按 模型名-q[-assistant_q].lmf 命名 ----
    out_dir = os.path.join(work_dir, "out_dir")
    os.makedirs(out_dir, exist_ok=True)

    run([stq, main_dir, out_dir, "-q", "q4_k_m", "-assistant", asst_dir,
         "-min_elems", "1024"])
    assert os.path.isfile(os.path.join(out_dir, "main-q4_k_m.lmf")), \
        "stq 未正确生成 main-q4_k_m.lmf"
    run([stq, main_dir, out_dir, "-q", "q4_k_m", "-assistant_q", "q8_0",
         "-assistant", asst_dir, "-min_elems", "1024"])
    auto_asst = os.path.join(out_dir, "main-q4_k_m-draft_q8_0.lmf")
    assert os.path.isfile(auto_asst), "stq 未正确生成 main-q4_k_m-draft_q8_0.lmf"
    check_split(inspect_dtypes(bin_dir, auto_asst),
                {"mlp.gate_proj.weight": "q4_k", "self_attn.v_proj.weight": "q6_k"},
                {"mlp.gate_proj.weight": "q8_0", "self_attn.v_proj.weight": "q8_0"})

    # ModelScope 缓存目录结构 .../meta-models--Demo-7B/snapshots/master/（带尾斜杠）
    ms_master = os.path.join(work_dir, "models",
                             "meta-models--Demo-7B", "snapshots", "master")
    os.makedirs(ms_master, exist_ok=True)
    for fn in ("config.json", "model.safetensors"):
        dst = os.path.join(ms_master, fn)
        if os.path.exists(dst):
            os.remove(dst)
        os.symlink(os.path.join(main_dir, fn), dst)
    run([stq, ms_master + "/", out_dir, "-q", "q4_k_m", "-min_elems", "1024"])
    assert os.path.isfile(os.path.join(out_dir, "Demo-7B-q4_k_m.lmf")), \
        "ModelScope 目录名提取失败，未生成 Demo-7B-q4_k_m.lmf"

    run([lmq, base_f32, out_dir, "-q", "q4_k_m", "-min_elems", "1024"])
    assert os.path.isfile(os.path.join(out_dir, "base_f32-q4_k_m.lmf")), \
        "lhm-quantize 未正确生成 base_f32-q4_k_m.lmf"
    run([lmq, base_f32, out_dir, "-q", "q4_k_m", "-assistant_q", "q8_0",
         "-min_elems", "1024"])
    assert os.path.isfile(os.path.join(out_dir, "base_f32-q4_k_m-draft_q8_0.lmf")), \
        "lhm-quantize 未正确生成 base_f32-q4_k_m-draft_q8_0.lmf"

    print("test_assistant_quant: ALL OK")


if __name__ == "__main__":
    main()
