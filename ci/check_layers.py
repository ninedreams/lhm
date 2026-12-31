#!/usr/bin/env python3
"""分层冻结：静态检查目标分层的依赖方向，禁止新增违规。

两种规则：
  hard    —— 必须恒为 0（反向依赖 / 通用层抓具体设备 API），新增即 FAIL；
  ratchet —— 现状作为基线（ci/layers.json），只允许持平或下降；
             新增 FAIL，下降时提示可用 --update-baseline 收紧基线。

用法：
  python3 ci/check_layers.py                  # 检查（CI / 本地）
  python3 ci/check_layers.py --update-baseline  # 冻结当前计数
  python3 ci/check_layers.py --json            # 机器可读输出
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "ci" / "layers.json"

RULES = [
    {
        "id": "duma_no_upward_includes",
        "desc": "duma 不得反向 include 上层（models/runtime/quant/client/server）",
        "globs": ["duma/**/*.cpp", "duma/**/*.h", "duma/**/*.mm", "duma/**/*.cu"],
        "pattern": r'#include\s*[<"](?:models/|runtime/|quant/|client/|server/)',
        "mode": "hard",
    },
    {
        "id": "graph_no_device_api",
        "desc": "src/graph 通用 IR 层不得依赖具体设备 API",
        "globs": ["src/graph/**/*.cpp", "src/graph/**/*.h"],
        "pattern": r'duma/(?:cuda_|metal_)|alloc_dev|register_shared',
        "mode": "hard",
    },
    # 数学同源：rmsnorm/silu/sigmoid/gelu/softmax/rope/softcap 只允许有一份
    # 实现（duma::ref）。覆盖面 = 全部模型层（含 gemma/、qwen/、ops/）+ L2
    # host kernel；模式按"重写原语"的形态匹配，不再只认 std::pow。
    {
        "id": "math_single_source_ref",
        "desc": "数学原语（pow/exp/tanh/softplus/sigmoid/gelu/rope）须委托 duma::ref",
        "globs": ["src/models/**/*.cpp", "src/models/**/*.h",
                  "src/kernels/kernels_host.cpp", "src/kernels/graph_exec*.cpp",
                  "duma/src/cpu/*.cpp", "duma/src/cpu/*.h"],
        "pattern": (r'std::pow\s*\(|std::log1p\s*\(|std::tanh\s*\('
                    r'|std::exp\s*\(\s*-'
                    r'|1\.f?\s*/\s*\(\s*1\.f?\s*\+'
                    r'|\(1\.f?\s*\+\s*std::exp'
                    r'|0\.7978845'),
        "mode": "hard",
    },
    {
        "id": "runtime_no_device_api",
        "desc": "runtime 抓设备 API 不得新增（现状 engine.cpp 显存预留 1 处）",
        "globs": ["src/runtime/**/*.cpp", "src/runtime/**/*.h"],
        "pattern": r'#include\s*[<"]duma/(?:cuda_|metal_)',
        "mode": "ratchet",
    },
    {
        "id": "spec_no_upward_includes",
        "desc": "L2 speculative 不得反向 include 上层（models/runtime/client/server）",
        "globs": ["src/speculative/**/*.cpp", "src/speculative/**/*.h"],
        "pattern": r'#include\s*[<"](?:models/|runtime/|client/|server/)',
        "mode": "hard",
    },
    {
        "id": "model_no_op_switch",
        "desc": "模型层不应承担 OpType 分派（收敛到 KernelTable 后应归零）",
        "globs": ["src/models/**/*.cpp", "src/models/**/*.h"],
        "pattern": r'case\s+OpType::',
        "mode": "ratchet",
    },
    {
        "id": "model_no_raw_device_state",
        "desc": "模型层（含 ModelBase）不得直接持有设备内存/录制细节",
        "globs": ["src/models/**/*.cpp", "src/models/**/*.h"],
        # 只认设备 API 名（L0 的 alloc_dev/h2d/d2h/begin_capture…），不认
        # 能力位名字（device_resident / graph_capture 是 BackendCapability
        # 字段，模型层读它是允许的）。
        "pattern": r'alloc_dev|register_shared|gemv_dev|begin_capture|end_capture|h2d|d2h',
        "mode": "ratchet",
    },
    {
        "id": "model_no_backend_include",
        "desc": "模型层不得 include 具体后端头文件（后端实现归 L2 src/kernels）",
        "globs": ["src/models/**/*.cpp", "src/models/**/*.h"],
        # 与 graph_header_no_duma 同口径：模型层需要设备加速时只允许通过
        # kernels/fused_backend.h 的中性接口，Metal/CUDA 的 include 会立刻
        # 让"模型只实现自身逻辑"的边界失效，因此按 hard（0 容忍）守。
        "pattern": r'#include\s*[<"]duma/(?:cuda_|metal_)',
        "mode": "hard",
    },
    {
        "id": "model_no_executor",
        "desc": "Executor 实现属 L2（src/kernels），模型层不得再定义执行器",
        "globs": ["src/models/**/*.cpp", "src/models/**/*.h"],
        "pattern": r'public\s+lhm::Executor|public\s+Executor|:\s*Executor\b',
        "mode": "hard",
    },
    {
        "id": "graph_header_no_duma",
        "desc": "L1 图 IR 头文件不得直连 duma 设备 API（MemoryPlane 除外）",
        "globs": ["src/graph/graph_ir.h", "src/graph/lowering.h"],
        "pattern": r'duma/(?:cuda_|metal_)|alloc_dev|register_shared|gemv_dev',
        "mode": "hard",
    },
    {
        "id": "graph_api_no_backend_name",
        "desc": "图/执行器接口不得出现具体后端名",
        "globs": ["src/graph/graph_ir.h", "src/kernels/graph_exec.h",
                  "src/kernels/graph_exec_cuda.h"],
        "pattern": r'record_cuda_graph|launch_cuda_graph|backend_name\(|"(?:cuda|metal)"',
        "mode": "hard",
    },
    {
        "id": "modelbase_no_backend_bools",
        "desc": "ModelBase 不应以布尔开关表达后端能力",
        "globs": ["src/models/model_base.cpp", "src/models/model_base.h"],
        "pattern": r'metal_gemv_|cuda_gemv_',
        "mode": "ratchet",
    },
]


def count_hits(rule):
    rx = re.compile(rule["pattern"])
    n = 0
    files = set()
    scanned = 0
    for pat in rule["globs"]:
        for p in ROOT.glob(pat):
            if not p.is_file():
                continue
            scanned += 1
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            # 只匹配代码行：整行注释（// 、* 、/*）不算违规，避免文档里
            # 复述"0.5x(1+tanh(...))"这类公式被误判。
            code = "\n".join(
                ln for ln in text.splitlines()
                if not ln.lstrip().startswith(("//", "*", "/*")))
            k = len(rx.findall(code))
            if k:
                n += k
                files.add(p.relative_to(ROOT).as_posix())
    return n, sorted(files), scanned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-baseline", action="store_true",
                    help="把当前计数写回 ci/layers.json")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    args = ap.parse_args()

    base = {}
    if BASELINE.is_file():
        base = json.loads(BASELINE.read_text(encoding="utf-8"))
    items, fails, improved = [], 0, []
    for r in RULES:
        n, files, scanned = count_hits(r)
        limit = 0 if r["mode"] == "hard" else int(base.get(r["id"], n))
        status, detail = "PASS", ""
        # 空 glob = 规则失效（曾经指向已删除的 src/models/compute_graph.h，
        # 匹配不到任何文件却一直报 PASS）。扫描文件数为 0 一律判 FAIL。
        if scanned == 0:
            status, fails = "FAIL", fails + 1
            detail = "规则未命中任何文件（glob 路径已失效）"
        elif n > limit:
            status, fails = "FAIL", fails + 1
            detail = "命中: %s" % (", ".join(files[:6]) or "-")
        elif r["mode"] == "ratchet" and n < limit:
            improved.append(r["id"])
        items.append({"id": r["id"], "desc": r["desc"], "mode": r["mode"],
                      "count": n, "limit": limit, "status": status,
                      "detail": detail, "files": files, "scanned": scanned})
        if args.update_baseline and r["mode"] == "ratchet":
            base[r["id"]] = n

    if args.update_baseline:
        BASELINE.write_text(json.dumps(base, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")

    if args.json:
        print(json.dumps({"items": items, "fails": fails,
                          "improved": improved}, ensure_ascii=False, indent=2))
        return 1 if fails else 0

    for it in items:
        mark = {"PASS": "OK  ", "FAIL": "FAIL"}[it["status"]]
        print("%s %-32s %3d / %-3d  %s" %
              (mark, it["id"], it["count"], it["limit"], it["desc"]))
        if it["status"] == "FAIL":
            print("    %s" % (it["detail"] or "-"))
    if improved:
        print("提示: 违规数下降 %s，可执行 --update-baseline 收紧基线" %
              ", ".join(improved))
    if args.update_baseline:
        print("基线已写入 %s" % BASELINE.relative_to(ROOT))
    print("layers: %d rules, %d FAIL" % (len(items), fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
