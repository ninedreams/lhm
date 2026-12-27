#!/usr/bin/env python3
"""图结构冻结：lhm-graph-dump 输出与 ci/golden/*.txt 逐行比对。

用法：
  python3 ci/check_graph.py                 # 检查（CI / 本地）
  python3 ci/check_graph.py --update-golden # 受控更新 golden
  python3 ci/check_graph.py --json          # 机器可读输出

required 的模型缺失是 FAIL；可选大模型（4B）缺失是 SKIP，不判失败。
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "build" / "bin" / "lhm-graph-dump"
GOLDEN = ROOT / "ci" / "golden"

CASES = [
    {"name": "tiny_f32", "model": "tests/tiny_e2e/tiny.lmf",
     "golden": "graph_tiny_f32.txt", "required": True},
    # Gemma4 / Qwen4 的 tiny fixture（结构覆盖各自全部分支）：
    # 这两个模型此前没有任何图 golden，emit 改动无人拦截。
    {"name": "gemma4_f32", "model": "tests/tiny_e2e/tiny_gemma4.lmf",
     "golden": "graph_gemma4_f32.txt", "required": True},
    {"name": "qwen4_f32", "model": "tests/tiny_e2e/tiny_qwen4.lmf",
     "golden": "graph_qwen4_f32.txt", "required": True},
    # Qwen3.8（Qwen3.5 家族 + output_gate_type=swish / partial RoPE）：
    # DeltaNetStep z_sigmoid 与 partial RoPE 维度的冻结
    {"name": "qwen38_f32", "model": "tests/tiny_e2e/tiny_qwen38.lmf",
     "golden": "graph_qwen38_f32.txt", "required": True},
    # Muse Glimmer 1.5 文本栈（sliding/full + NoPE full 层 + out_gate +
    # QK plain norm + logit_scale）
    {"name": "muse_glimmer_f32", "model": "tests/tiny_e2e/tiny_muse_glimmer.lmf",
     "golden": "graph_muse_glimmer_f32.txt", "required": True},
    {"name": "qwen35_4b_q4km",
     "model": "~/.lhm/models/qwen3.5-4b-q4_k_m.lmf",
     "golden": "graph_qwen35_4b_q4km.txt", "required": False},
]


def model_path(p):
    p = Path(p).expanduser()
    return p if p.is_absolute() else ROOT / p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-golden", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if not TOOL.is_file():
        print("lhm-graph-dump 未构建（cmake --build build --target lhm-graph-dump）")
        return 1

    items = []
    for c in CASES:
        mp, gp = model_path(c["model"]), GOLDEN / c["golden"]
        if not mp.is_file():
            items.append({"name": c["name"],
                          "status": "FAIL" if c["required"] else "SKIP",
                          "detail": "模型缺失 %s" % mp})
            continue
        r = subprocess.run([str(TOOL), "-m", str(mp)], capture_output=True,
                           text=True, timeout=300)
        if r.returncode != 0:
            items.append({"name": c["name"], "status": "FAIL",
                          "detail": "lhm-graph-dump rc=%d %s" %
                                    (r.returncode, r.stderr.strip()[-120:])})
            continue
        if args.update_golden:
            GOLDEN.mkdir(parents=True, exist_ok=True)
            gp.write_text(r.stdout, encoding="utf-8")
            items.append({"name": c["name"], "status": "PASS",
                          "detail": "golden 已更新（%d 行）" %
                                    len(r.stdout.splitlines())})
            continue
        want = gp.read_text(encoding="utf-8") if gp.is_file() else ""
        if r.stdout == want:
            items.append({"name": c["name"], "status": "PASS",
                          "detail": "%d 行一致" % len(want.splitlines())})
        else:
            a, b = want.splitlines(), r.stdout.splitlines()
            first = next((i for i in range(max(len(a), len(b)))
                          if i >= len(a) or i >= len(b) or a[i] != b[i]), 0)
            items.append({"name": c["name"], "status": "FAIL",
                          "detail": "第 %d 行不一致: -%s / +%s" %
                                    (first + 1,
                                     a[first][:100] if first < len(a) else "<EOF>",
                                     b[first][:100] if first < len(b) else "<EOF>")})

    fails = sum(1 for i in items if i["status"] == "FAIL")
    if args.json:
        print(json.dumps({"items": items, "fails": fails}, ensure_ascii=False,
                         indent=2))
        return 1 if fails else 0
    for i in items:
        print("%-5s %-20s %s" % (i["status"], i["name"], i["detail"]))
    print("lhm-graph-dump: %d cases, %d FAIL" % (len(items), fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
