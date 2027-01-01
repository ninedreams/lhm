#!/usr/bin/env python3
"""lhm CI/CD 流水线：本地与 GitHub Actions 共用同一套脚本与判据。

    python3 ci/ci.py build          # 编译 + 单测 + e2e
    python3 ci/ci.py benchmark      # 编译 + 算子基准（build + ops）
    python3 ci/ci.py base           # + cli(q4_k_m, 2 题, 设备 auto)
    python3 ci/ci.py fast           # + server(q4_k_m, 5 题, 设备 cuda,metal) + 两种 param_cases(greedy_base, spec_once)
    python3 ci/ci.py mid            # + ops 基准 + 三种量化 × 设备 cuda,metal × 10 题 + 两种参数组合
    python3 ci/ci.py high           # + 五种量化(q4_k_m..q8_0, q4_0) × 设备 cuda,metal,cpu × 20 题 + 六种参数组合
    python3 ci/ci.py full           # + 九种量化 × 设备 cuda,metal,cpu × 题集全量(30 题) + 完整参数组合

每档 profile 的 devices 是设备类型列表（cuda / metal / cpu），运行时按
lhm-duma-smoke 探测到的可用后端过滤，未探测到的类型跳过并记 INFO；
auto / all 仍可用，--devices 可覆盖 profile 设置。内存或显存任一 >= 24G
且存在加速器时自动切到大模型集，此时强制剔除 cpu，只跑 metal/cuda。

    python3 ci/ci.py model --tier mid --quant q4_k_m --clients server
    python3 ci/ci.py ops --update-baseline
    python3 ci/ci.py fetch --quant q6_k_m
    python3 ci/ci.py full --dry-run

配置集中在 ci/config.json（多档 profile、默认参数、参数组合），判据集中在
ci/baselines.json；结果写入 ci/out/report.json|report.md 与 $GITHUB_STEP_SUMMARY。
完整用法见 docs/ci.md。
"""
import argparse
import json
import os
import platform
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
BIN = BUILD / "bin"
CI = ROOT / "ci"
OUT = CI / "out"
CONFIG = CI / "config.json"
BASELINES = CI / "baselines.json"

PASS, FAIL, SKIP, WARN, INFO = "PASS", "FAIL", "SKIP", "WARN", "INFO"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STAT_RE = re.compile(
    r"\[prompt (\d+) tok, ([\d.]+) token/s \| decode (\d+) tok, ([\d.]+) token/s\]")


# ---------------------------------------------------------------------------
# 基础设施
# ---------------------------------------------------------------------------

class Report:
    def __init__(self, profile, arch=None):
        self.profile = profile
        self.arch = arch or host_arch()
        self.items = []

    def add(self, group, name, status, detail="", metrics=None):
        item = {"group": group, "name": name, "status": status,
                "detail": detail, "metrics": metrics or {}}
        self.items.append(item)
        mark = {PASS: "ok  ", FAIL: "FAIL", SKIP: "skip", WARN: "warn",
                INFO: "info"}[status]
        print("[%s] %-10s %-46s %s" % (mark, group, name, detail), flush=True)
        return item

    def save(self, backends):
        counts = {s: sum(1 for i in self.items if i["status"] == s)
                  for s in (PASS, FAIL, SKIP, WARN, INFO)}
        payload = {"generated_at": datetime.now(timezone.utc).isoformat(),
                   "profile": self.profile, "arch": self.arch,
                   "platform": platform.platform(), "backends": backends,
                   "summary": counts, "items": self.items}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "report.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        lines = ["# lhm CI 报告", "",
                 "profile=%s  arch=%s  backends=%s  " %
                 (self.profile, self.arch, ",".join(backends)) +
                 "PASS=%d FAIL=%d SKIP=%d WARN=%d INFO=%d" %
                 (counts[PASS], counts[FAIL], counts[SKIP], counts[WARN],
                  counts[INFO]), "",
                 "| 阶段 | 项目 | 结果 | 说明 |", "|---|---|---|---|"]
        for i in self.items:
            lines.append("| %s | %s | %s | %s |" %
                         (i["group"], i["name"], i["status"],
                          i["detail"].replace("|", "/")[:160]))
        md = "\n".join(lines) + "\n"
        (OUT / "report.md").write_text(md, encoding="utf-8")
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            with open(summary, "a", encoding="utf-8") as f:
                f.write("\n" + md)
        return counts


def run_cmd(cmd, timeout=900, cwd=ROOT, input_text=None):
    cmd = [str(c) for c in cmd]
    try:
        p = subprocess.run(cmd, cwd=str(cwd), timeout=timeout, input=input_text,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace")
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as e:
        return 124, (e.stdout or "") + "\n[ci] timeout %ss: %s" % (timeout, " ".join(cmd))
    except OSError as e:
        return 127, "[ci] cannot run %s: %s" % (" ".join(cmd), e)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def safe_tag(tag):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", tag)


def host_arch():
    """当前机器的 CPU 架构归一化：arm64 / x86_64（其余保留原名）。"""
    m = platform.machine().lower()
    if m in ("arm64", "aarch64"):
        return "arm64"
    if m in ("x86_64", "amd64"):
        return "x86_64"
    return m or "unknown"


def _host_ram_gb():
    """宿主机物理内存（GiB）：macOS 用 hw.memsize，Linux 读 /proc/meminfo。"""
    try:
        if platform.system() == "Darwin":
            rc, out = run_cmd(["sysctl", "-n", "hw.memsize"], timeout=10)
            if rc == 0 and out.strip().isdigit():
                return int(out.strip()) / float(1024 ** 3)
        else:
            m = re.search(r"MemTotal:\s+(\d+)\s+kB",
                          Path("/proc/meminfo").read_text(encoding="utf-8"))
            if m:
                return int(m.group(1)) * 1024.0 / float(1024 ** 3)
    except Exception:
        pass
    try:
        return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
                / float(1024 ** 3))
    except Exception:
        return None


def _host_vram_gb():
    """独立 GPU 显存（GiB）：有 nvidia-smi 时取各卡最大显存，否则 None。"""
    try:
        rc, out = run_cmd(["nvidia-smi", "--query-gpu=memory.total",
                           "--format=csv,noheader,nounits"], timeout=5)
        if rc == 0:
            vals = []
            for line in out.splitlines():
                s = line.strip()
                try:
                    vals.append(float(s))
                except ValueError:
                    pass
            if vals:
                return max(vals) / 1024.0
    except Exception:
        pass
    return None


def detect_memory_gb(override=None):
    """探测内存/显存容量（GiB）。

    返回 {ram_gb, vram_gb, effective_gb, select_gb, source}。统一内存
    （macOS）只有 ram；effective_gb 取 min(ram, vram)（展示/参考可行性），
    select_gb 取 max(ram, vram)：内存或显存任一 >= 阈值即进入大模型档。
    override 用于命令行/本地模拟档位切换（同时覆盖 effective_gb 与
    select_gb，避免高内存主机用 --memory-gb 模拟低档时仍选中大模型）。
    """
    ram = _host_ram_gb()
    vram = _host_vram_gb()
    if override is not None:
        return {"ram_gb": ram, "vram_gb": vram,
                "effective_gb": float(override),
                "select_gb": float(override), "source": "override"}
    cand = [x for x in (ram, vram) if x is not None]
    eff = min(cand) if cand else None
    sel = max(cand) if cand else None
    src = "min(ram,vram)" if (ram is not None and vram is not None) else (
        "ram" if ram is not None else ("vram" if vram is not None else "unknown"))
    return {"ram_gb": ram, "vram_gb": vram,
            "effective_gb": eff, "select_gb": sel, "source": src}


def ops_baseline_key(ops, backend, arch):
    """ops 判据段中该后端在当前架构下应使用的键。

    后端（metal/cpu/cuda）性能指标与架构相关，同一后端在不同架构下不通用，
    因此优先用 `<backend>_<arch>`；仅当 ops 段里该后端尚无任何架构限定键时，
    回退历史裸键 `<backend>`（兼容未迁移的 baselines.json）。
    """
    exact = "%s_%s" % (backend, arch)
    if exact in ops:
        return exact
    prefix = backend + "_"
    if any(k.startswith(prefix) for k in ops):
        return None
    if backend in ops:
        return backend
    return None


def probe_backends_quiet():
    """不写报告的轻量后端探测（配置解析阶段用）。

    返回探测到的后端名列表；smoke 二进制尚未构建或探测失败时返回 None
    （表示未知，调用方按非 CPU-only 处理）。
    """
    if not (BIN / "lhm-duma-smoke").exists():
        return None
    rc, out = run_cmd([BIN / "lhm-duma-smoke"], timeout=60)
    m = re.search(r"backends:([^)]*)\)", out)
    names = m.group(1).split() if m else []
    return names if rc == 0 and names else None


def _cpu_only_backends(backends):
    """探测到的后端只有 CPU（无 metal/cuda 等加速器）时返回 True。"""
    return bool(backends) and all(b == "cpu" for b in backends)


def detect_backends(rep):
    rc, out = run_cmd([BIN / "lhm-duma-smoke"], timeout=60)
    m = re.search(r"backends:([^)]*)\)", out)
    names = m.group(1).split() if m else []
    arch = host_arch()
    if rc != 0 or not names:
        rep.add("setup", "detect_backends", WARN,
                "arch=%s; lhm-duma-smoke 未给出后端列表，回退 cpu: %s" %
                (arch, out.strip()[:120]))
        names = ["cpu"]
    else:
        rep.add("setup", "detect_backends", PASS,
                "arch=%s, %s" % (arch, ", ".join(names)))
    return names


# ---------------------------------------------------------------------------
# 输出质量判据（内联，语义与 tests/scripts/run_model_test.py 一致）
# ---------------------------------------------------------------------------

MOJIBAKE_RE = re.compile(r"[\u00c0-\u00ff][\u0080-\u00ff]")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def check_garbled(text):
    if "\ufffd" in text:
        return "包含替换字符 U+FFFD"
    if CONTROL_RE.search(text):
        return "包含控制字符"
    if MOJIBAKE_RE.search(text):
        return "疑似 UTF-8 错码（mojibake）"
    return None


# Markdown 结构行（代码围栏、分隔线、表格分隔行）在正常回答里本就会多次出现，
# 不参与「同一行重复」判定，避免把多代码块回答误判为复读。
MD_STRUCT_RE = re.compile(r"^(```.*|~~~.*|[-*_]{3,}|\|?[\s:|-]+\|?)$")
MD_FENCE_RE = re.compile(r"^(```|~~~)")
# 仅字段名的 Markdown 标签行（如 "- **时间复杂度**："、"* **时间复杂度：**"）：
# 在「比较多个对象」类回答里每个对象各出现一次，属于结构而非复读内容，
# 与分隔线同理不参与同一行统计。
MD_LABEL_RE = re.compile(
    r"^(?:(?:[-*+]|\d+[.)])\s+)?\*\*[^*\n]{1,30}\*\*\s*[:：]?\s*$"
    r"|^(?:[-*+]|\d+[.)])\s+[^:：\n]{1,20}[:：]\s*$")


def check_repetition(text):
    # 代码块内：短语句（如 s = s.lower()、return True）在「多种解法」回答里
    # 会随每个方法合法地各出现一次，不能按全文出现次数判复读；只查连续重复。
    # 代码块外：保留全文字面行去重统计（>=3 次且非结构行）。
    counts = {}
    in_code, prev, run = False, None, 0
    for raw in text.splitlines():
        l = raw.strip()
        if not l:
            continue
        if MD_FENCE_RE.match(l):
            in_code = not in_code
            prev, run = None, 0
            continue
        if MD_STRUCT_RE.match(l) or MD_LABEL_RE.match(l):
            continue
        if in_code:
            run = run + 1 if l == prev else 1
            prev = l
            if run >= 3 and len(l) >= 4:
                return "代码块内连续重复 %d 次: %r" % (run, l[:30])
            continue
        prev, run = None, 0
        counts[l] = counts.get(l, 0) + 1
    for l, c in counts.items():
        if c >= 3 and len(l) >= 4:
            return "同一行内容重复出现 %d 次: %r" % (c, l[:30])
    win, i, n = 16, 0, len(text)
    while i + win <= n:
        frag = text[i:i + win]
        if frag.strip():
            c, j = 1, i + win
            while text[j:j + win] == frag:
                c += 1
                j += win
            if c >= 4:
                return "片段循环复读 %d 次: %r" % (c, frag[:20])
        i += 1
    return None


def check_truncation(text, gen_tokens, max_tokens, finish_reason=None):
    if finish_reason == "length":
        return "生成达到 max_tokens=%d 上限（finish_reason=length）" % max_tokens
    if finish_reason:
        return None
    if gen_tokens < max_tokens:
        return None
    tail = text.rstrip()
    if tail and tail[-1] in "。！？.!?\n…】"")":
        return None
    return "生成 %d token 达到 max_tokens=%d 上限且结尾无收尾标点" % (
        gen_tokens, max_tokens)


def quality_issues(text, gen_tokens, max_tokens, finish_reason=None):
    issues = []
    for chk, label in ((check_garbled(text), "乱码"),
                       (check_repetition(text), "重复"),
                       (check_truncation(text, gen_tokens or 0, max_tokens,
                                         finish_reason), "截断")):
        if chk:
            issues.append(label + ": " + chk)
    return issues


# ---------------------------------------------------------------------------
# 配置：defaults <- profile <- 命令行覆盖
# ---------------------------------------------------------------------------

TIERS = ["base", "fast", "mid", "high", "full"]
STAGES = ["build", "ops", "model", "params"]
# 复合入口：按顺序展开为多个阶段，配置取 config.json:profiles 中的同名 profile
COMPOSITE_STEPS = {"benchmark": ["build", "ops"]}
SERVER_FLAGS = {"ctx", "temp", "top_k", "top_p", "spec", "spec_draft_len",
                 "seed", "repeat_penalty", "repeat_last_n", "multimodal",
                 "think"}
CLI_FLAGS = SERVER_FLAGS


def build_config(args):
    doc = load_json(CONFIG)
    cfg = dict(doc["defaults"])
    tier = args.tier or (
        args.step if args.step in TIERS or args.step in COMPOSITE_STEPS else "fast")
    prof = doc["profiles"].get(tier, {})
    cfg.update({k: v for k, v in prof.items() if k != "_comment"})
    cfg["_tier"] = tier
    cfg["_cases"] = doc["param_cases"]
    cfg["_models_explicit"] = "models" in prof   # profile 显式覆盖 models 时不按内存二选一
    overrides = {
        "models_dir": args.models_dir,
        "hf_probe_secs": args.hf_probe_secs, "questions_file": args.questions_file,
        "quants": args.quant, "clients": args.clients, "quant_min_elems": args.quant_min_elems,
        "questions": args.questions, "max_tokens": args.max_tokens,
        "param_cases": args.param_cases, "params_clients": args.params_clients,
    }
    if args.param_cases is not None and args.param_cases.strip().lower() == "all":
        overrides["param_cases"] = ",".join(
            k for k in doc["param_cases"] if k != "_comment")
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = ([x.strip() for x in v.split(",") if x.strip()]
                      if k in ("quants", "clients", "param_cases", "params_clients") else v)
    cfg["_memory"] = detect_memory_gb(args.memory_gb)
    backends_hint = ([b.strip() for b in args.backends.split(",") if b.strip()]
                     if args.backends else probe_backends_quiet())
    cfg["models"] = resolve_models(cfg, args, backends_hint)
    if args.model_path:
        cfg["_model_path"] = str(Path(args.model_path).expanduser().resolve())
        if len(cfg["models"]) != 1:
            raise SystemExit("--model-path 只能与单个模型搭配使用"
                             "（当前选中 %d 个，用 --model 过滤）" % len(cfg["models"]))
    if args.all_backends:
        cfg["devices"] = "all"
    if args.devices:
        _d = args.devices.strip()
        cfg["devices"] = ([x.strip() for x in _d.split(",") if x.strip()]
                          if _d != "all" else "all")
        # 参数组合阶段沿用同一设备（列表/单个后端），快速验证时不必再单独指定
        if _d != "all":
            cfg["_params_devices_override"] = ([x.strip() for x in _d.split(",")
                                                if x.strip()])
    if args.no_fetch:
        cfg["auto_fetch"] = False
    if args.balanced_languages:
        cfg["balanced_languages"] = True
    if args.allow_quantize:
        cfg["allow_quantize"] = True
    if args.no_quantize:
        cfg["allow_quantize"] = False
    if args.only:
        cfg["stages"] = [s.strip() for s in args.only.split(",")]
    cfg["models_dir"] = str(Path(cfg["models_dir"]).expanduser().resolve())
    qf = cfg["questions_file"]
    cfg["questions_file"] = str((ROOT / qf).resolve()) if not os.path.isabs(qf) else qf
    cfg["stages"] = cfg.get("stages", STAGES)
    cfg["quants"] = cfg.get("quants", ["q4_k_m"])
    cfg["clients"] = cfg.get("clients", ["cli", "server"])
    cfg["param_cases"] = cfg.get("param_cases", [])
    cfg["params_clients"] = cfg.get("params_clients", ["server"])
    cfg["params_devices"] = cfg.get("params_devices", ["auto"])
    _pd_ov = cfg.pop("_params_devices_override", None)
    if _pd_ov:
        cfg["params_devices"] = _pd_ov
    if args.params_devices:
        cfg["params_devices"] = [x.strip() for x in args.params_devices.split(",")
                                 if x.strip()]
    return cfg


def _norm_model_specs(raw, args):
    specs = []
    for m in raw:
        m = dict(m)
        name = str(m.get("name") or "").strip()
        if not name:
            raise SystemExit("config.json: models 列表每项必须有 name")
        spec = {"name": name,
                "aliases": [str(a) for a in m.get("aliases", [])],
                "hf_repo": args.hf_repo or m.get("hf_repo") or m.get("ms_repo"),
                "ms_repo": args.ms_repo or m.get("ms_repo") or m.get("hf_repo"),
                "enabled": bool(m.get("enabled", True)),
                "_note": m.get("note", "")}
        if m.get("quants"):
            spec["quants"] = [str(q) for q in m["quants"]]
        if m.get("flags"):
            spec["flags"] = dict(m["flags"])
        specs.append(spec)
    return specs


def resolve_models(cfg, args, backends=None):
    """把配置里的 models 列表 + 命令行覆盖解析成最终选中列表。

    模型集按本机设备与内存/显存自动二选一：select_gb（ram 与 vram 的
    较大值，即内存或显存任一可用容量）>= memory_threshold_gb 且存在加速器
    后端（backends 不只是 cpu）时用 models_large_memory；否则（内存与显存
    都不足，或设备只有 CPU，不论内存多大）用 models。profile 显式写了
    models 时尊重 profile。

    优先级：--model（过滤/临时新增，可点名任一模型集里的 name/alias）>
    自动选中的模型集。每项归一化成 {name, hf_repo, ms_repo, quants?}；
    enabled=false 的条目默认不跑（保留在配置里当文档），显式 --model
    点名仍可启用。
    """
    base_raw = cfg.get("models")
    if not base_raw:   # 兼容旧的单模型写法 {"model": "...", "hf_repo": "..."}
        base_raw = [{"name": cfg.get("model", "qwen3.5-4b"),
                     "hf_repo": cfg.get("hf_repo"), "ms_repo": cfg.get("ms_repo")}]
    large_raw = cfg.get("models_large_memory") or []
    base_specs = _norm_model_specs(base_raw, args)
    large_specs = _norm_model_specs(large_raw, args)
    cfg["_model_sets"] = {"default": base_specs, "large": large_specs}
    mem = cfg.get("_memory") or {}
    threshold = float(cfg.get("memory_threshold_gb", 24) or 24)
    sel = mem.get("select_gb")
    if sel is None:
        sel = mem.get("effective_gb")
    cpu_only = _cpu_only_backends(backends)
    want_large_by_mem = bool(large_specs) and sel is not None and sel >= threshold
    use_large = (not cfg.get("_models_explicit") and want_large_by_mem
                 and not cpu_only)
    forced_set = (getattr(args, "model_set", None) or "auto").lower()
    if forced_set in ("small", "default"):
        use_large = False
    elif forced_set in ("large", "big"):
        if not large_specs:
            raise SystemExit("config.json 未配置 models_large_memory，"
                             "无法 --model-set large")
        use_large = True
    cfg["_model_set"] = "large" if use_large else "default"
    cfg["_model_set_reason"] = (
        "forced-large" if forced_set in ("large", "big")
        else "forced-small" if forced_set in ("small", "default")
        else ("cpu-only" if (cpu_only and want_large_by_mem
                             and not cfg.get("_models_explicit"))
              else ""))
    chosen = large_specs if use_large else base_specs
    if args.model:
        want = [x.strip() for x in args.model.split(",") if x.strip()]
        by_name = {}
        for sp in base_specs + large_specs:   # name 与 aliases 都能点名
            by_name.setdefault(sp["name"], sp)
            for a in sp.get("aliases", []):
                by_name.setdefault(a, sp)
        picked = []
        for w in want:
            if w in by_name:
                picked.append(by_name[w])
                continue
            # 允许直接给 repo id / 任意名字做临时实验（文件按 <name>-<quant>.lmf）
            short = w.rstrip("/").split("/")[-1].lower() or "adhoc"
            picked.append({"name": short,
                           "hf_repo": args.hf_repo or w,
                           "ms_repo": args.ms_repo or w,
                           "enabled": True, "_note": "命令行临时模型"})
        # 显式点名大模型集中的模型时也进入大模型档（设备矩阵剔除 cpu）；
        # --model-set 强制指定优先于按模型名推断
        if forced_set == "auto":
            if any(sp in large_specs for sp in picked):
                cfg["_model_set"] = "large"
                cfg["_model_set_reason"] = "explicit-model"
            elif all(any(sp is b for b in base_specs) for sp in picked):
                # 点名小模型集中的模型时回落到默认档，不沿用按内存选中的大模型档
                # （否则 devices 矩阵会误把 cpu 剔除）
                cfg["_model_set"] = "default"
                cfg["_model_set_reason"] = "explicit-model"
        return picked
    picked = [sp for sp in chosen if sp["enabled"]]
    if not picked:
        raise SystemExit("config.json: models 列表里没有启用的模型"
                         "（enabled 全为 false，或至少配一项）")
    return picked


def reselect_models_for_backends(cfg, args, backends):
    """后端探测晚于配置解析时（如首次 build 后 smoke 才出现）的兜底：

    若探测结果只有 CPU 而此前按内存选了大模型集（且未显式 --model /
    profile 显式 models / --model-path），回退到默认小模型集。
    """
    if (args.model or cfg.get("_models_explicit") or cfg.get("_model_path")
            or (getattr(args, "model_set", None) or "auto").lower() != "auto"):
        return False
    if not _cpu_only_backends(backends) or cfg.get("_model_set") != "large":
        return False
    base = (cfg.get("_model_sets") or {}).get("default") or []
    picked = [sp for sp in base if sp["enabled"]]
    if not picked:
        return False
    cfg["models"] = picked
    cfg["_model_set"] = "default"
    cfg["_model_set_reason"] = "cpu-only"
    return True


def model_quants(cfg, spec):
    """该模型要跑的量化矩阵：条目自带 quants 覆盖全局（求交集保持顺序）。"""
    own = spec.get("quants")
    if not own:
        return list(cfg["quants"])
    return [q for q in cfg["quants"] if q in own] or list(own)


def resolve_devices(cfg, backends, rep=None):
    """解析设备矩阵：auto | all | 列表（cuda / metal / cpu）。

    列表保持配置顺序并按 lhm-duma-smoke 探测到的可用后端过滤，未探测到的
    设备跳过并记 INFO；过滤后为空时回退 auto。backends 尚未探测时不作过滤。
    大模型档（_model_set == "large"）强制剔除 cpu：即使 devices 配置里
    写了 cpu 或 all，也只跑 metal/cuda（大模型 CPU 过慢，无意义）。
    """
    d = cfg.get("devices", "auto")
    large = cfg.get("_model_set") == "large"
    if d == "all":
        out = list(backends or [])
        if large:
            out = [b for b in out if b != "cpu"]
            if backends and not out:
                raise SystemExit("大模型档不跑 CPU，但本机未探测到 metal/cuda 后端"
                                 "（可用: %s）" % ",".join(backends))
        return out
    if isinstance(d, list):
        want = list(dict.fromkeys(
            str(x).strip() for x in d if str(x).strip()))
        bad = [x for x in want if x not in KNOWN_BACKENDS]
        if bad:
            raise SystemExit("devices 只支持 %s / auto / all，未知: %s"
                             % ("/".join(sorted(KNOWN_BACKENDS)),
                                ",".join(bad)))
        dropped_cpu = large and "cpu" in want
        if dropped_cpu:
            want = [x for x in want if x != "cpu"]
        avail = list(backends or [])
        if not avail:
            return want or ["auto"]
        kept = [x for x in want if x in avail]
        skipped = [x for x in want if x not in avail]
        if dropped_cpu and rep is not None and not any(
                it.get("group") == "setup" and it.get("name") == "devices"
                for it in rep.items):
            rep.add("setup", "devices", INFO,
                    "大模型档不跑 CPU（过慢），剔除 cpu；仅跑加速器后端")
        if skipped and rep is not None and not any(
                it.get("group") == "setup" and it.get("name") == "devices"
                for it in rep.items):
            rep.add("setup", "devices", INFO,
                    "本机未探测到后端 %s，跳过（可用: %s）" %
                    (",".join(skipped), ",".join(avail)))
        if kept:
            return kept
        if large:
            accel = [b for b in avail if b in ("metal", "cuda")]
            if accel:
                return accel
            raise SystemExit("大模型档不跑 CPU，但本机未探测到 metal/cuda 后端"
                             "（可用: %s）" % ",".join(avail))
        return ["auto"]
    return [d]


def models_dir(cfg):
    p = Path(cfg["models_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def usable(path):
    """转换/量化中断可能留下几十字节的空壳，必须按大小判定而非仅 exists。"""
    return path.is_file() and path.stat().st_size > 1024


def model_limits(baselines, model_name, backend, quant):
    """门槛优先级：default -> backends -> per_model.default -> per_model.backends
    -> quant_tps_factor -> calibrated[model][backend][quant]。

    多模型下吞吐校准必须按模型分开（4B 与 2B 的 tok/s 不在一个量级），
    所以 calibrated 的键是 [模型名][后端][量化]；旧扁平结构（[后端][量化]）
    在 normalize_baselines() 里迁移到第一个模型名下。
    """
    m = baselines["model"]
    lim = dict(m["default"])
    lim.update(m.get("backends", {}).get(backend, {}))
    per = m.get("per_model", {}).get(model_name, {})
    lim.update(per.get("default", {}))
    lim.update(per.get("backends", {}).get(backend, {}))
    factor = m.get("quant_tps_factor", {}).get(quant, 1.0)
    lim["min_decode_tps"] = round(lim["min_decode_tps"] * factor, 3)
    cal = m.get("calibrated", {}).get(model_name, {}).get(backend, {}).get(quant)
    lim["calibrated"] = bool(cal)
    if cal:
        lim["min_decode_tps"] = cal["min_decode_tps"]
    return lim


KNOWN_BACKENDS = {"cpu", "metal", "cuda"}


def normalize_baselines(baselines, model_names=None):
    """确保 calibrated 结构为 [模型名][后端][量化]，模型之间互不影响。

    - 旧版扁平结构（顶层键全是后端名）迁移到第一个模型名下；
    - 修复历史误嵌套：calibrated[A][B][后端] 中内层键 B 不是后端名时，
      提升为顶层 calibrated[B][后端]。旧实现按「default_model 是否为 dict」
      判断扁平结构，选中单个模型运行时会把它模型的对象整体再包一层嵌套。
    """
    m = baselines.get("model")
    if not m:
        return baselines
    cals = m.get("calibrated")
    if not isinstance(cals, dict) or not cals:
        return baselines
    names = [n for n in (model_names or []) if n]
    if all(k in KNOWN_BACKENDS for k in cals):
        first = names[0] if names else "default"
        m["calibrated"] = {
            first: {k: v for k, v in cals.items() if isinstance(v, dict)}}
        return baselines
    fixed = {}
    for outer, by_be in cals.items():
        if not isinstance(by_be, dict):
            continue
        for k, v in by_be.items():
            if k in KNOWN_BACKENDS:
                fixed.setdefault(outer, {})[k] = v
            elif isinstance(v, dict):
                fixed.setdefault(k, {}).update(v)
    m["calibrated"] = fixed
    return baselines


def write_json_atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def _reload_baselines(model_names):
    return normalize_baselines(load_json(BASELINES), model_names)


def save_model_baseline(baselines, model_names, mname, backend, quant, entry):
    """只更新 baselines.json 中 calibrated[mname][backend][quant]。

    写前重读磁盘，只替换该模型对象，避免分模型/并发执行 --update-baseline
    时用进程启动时的旧快照覆盖其他模型的条目。
    """
    fresh = _reload_baselines(model_names)
    mb = (fresh.setdefault("model", {}).setdefault("calibrated", {})
          .setdefault(mname, {}).setdefault(backend, {}))
    mb[quant] = entry
    write_json_atomic(BASELINES, fresh)
    baselines.clear()
    baselines.update(fresh)


def save_ops_baseline(baselines, model_names, updates):
    """只更新 baselines.json 的 ops 段，model 等其他段保留磁盘上的最新值。"""
    fresh = _reload_baselines(model_names)
    ops = fresh.setdefault("ops", {})
    for (be, metric), spec in updates.items():
        ops.setdefault(be, {})[metric] = spec
    write_json_atomic(BASELINES, fresh)
    baselines.clear()
    baselines.update(fresh)


# ---------------------------------------------------------------------------
# 模型获取：HF 优先（3s 探测），回退 ModelScope，转换 f16 并量化
# ---------------------------------------------------------------------------

def hf_reachable(secs, repo):
    url = "https://huggingface.co/api/models/" + repo
    try:
        with urllib.request.urlopen(url, timeout=secs) as r:
            return r.status == 200
    except Exception:
        return False


def download_repo(cfg, spec, rep):
    """下载一个模型的 safetensors 仓库，返回本地目录；产物落在 models_dir/sources/。

    spec 来自 ci/config.json 的 models 列表：hf_repo 优先（3s 探测可达），
    不可达或未配置时回退 ms_repo。
    """
    md = models_dir(cfg)
    hf, ms = spec.get("hf_repo"), spec.get("ms_repo")
    if hf and hf_reachable(cfg["hf_probe_secs"], hf):
        src, name, cmd = "hf", hf, [
            "hf", "download", hf,
            "--local-dir", str(md / "sources" / "hf" / spec["name"])]
    elif ms:
        if hf:
            rep.add("setup", "hf probe %s" % spec["name"], WARN,
                    "%.1fs 内 HF 不可达，回退 modelscope" % cfg["hf_probe_secs"])
        src, name, cmd = "modelscope", ms, [
            "modelscope", "download", "--model", ms,
            "--local_dir", str(md / "sources" / "modelscope" / spec["name"])]
    else:
        return None, "模型 %s 未配置 hf_repo / ms_repo" % spec["name"]
    target = md / "sources" / src / spec["name"]
    if (target / "config.json").is_file() and list(target.glob("*.safetensors")):
        return target, None
    rep.add("setup", "download %s" % spec["name"], PASS,
            "开始 %s -> %s" % (name, target))
    rc, out = run_cmd(cmd, timeout=cfg["fetch_timeout"])
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / "logs" / ("download_%s_%s.txt" % (spec["name"], src))).write_text(
        out, encoding="utf-8")
    if rc != 0 or not (target / "config.json").is_file():
        return None, "%s 下载失败 rc=%d: %s" % (src, rc, out.strip()[-200:])
    return target, None


def ensure_f16(cfg, spec, rep):
    f16 = models_dir(cfg) / ("%s-f16.lmf" % spec["name"])
    if usable(f16):
        return f16, None
    legacy = ROOT / "models" / ("%s-f16.lmf" % spec["name"])
    if usable(legacy):
        return legacy, None
    if not cfg["auto_fetch"]:
        return None, "缺少 f16 源模型 %s（--no-fetch 已禁用自动下载）" % f16
    repo, err = download_repo(cfg, spec, rep)
    if err:
        return None, err
    rc, out = run_cmd([BIN / "lhm-safetensors2lmf", repo, f16, "-dtype", "f16"],
                      timeout=cfg["convert_timeout"])
    if rc != 0 or not usable(f16):
        f16.unlink(missing_ok=True)
        return None, "lhm-safetensors2lmf 失败 rc=%d: %s" % (rc, out.strip()[-200:])
    rep.add("setup", "convert f16 %s" % spec["name"], PASS,
            "%.2f GiB" % (f16.stat().st_size / (1 << 30)))
    return f16, None


def ensure_model(cfg, spec, quant, rep):
    """返回 (模型路径, 错误)。查找顺序：显式路径 -> models_dir -> ROOT/models -> 量化 -> 下载。"""
    if cfg.get("_model_path"):
        return Path(cfg["_model_path"]), None
    name = "%s-%s.lmf" % (spec["name"], quant)
    out = models_dir(cfg) / name
    if usable(out):
        return out, None
    legacy = ROOT / "models" / name
    if usable(legacy):
        return legacy, None
    if not cfg["allow_quantize"]:
        return None, "模型缺失 %s（--allow-quantize 可从 f16 生成）" % out
    f16, err = ensure_f16(cfg, spec, rep)
    if err:
        return None, err
    rc, log = run_cmd([BIN / "lhm-quantize", f16, out, "-q", quant,
                       "-min_elems", cfg["quant_min_elems"]],
                      timeout=cfg["quantize_timeout"])
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / "logs" / ("quantize_%s_%s.txt" % (spec["name"], quant))).write_text(
        log, encoding="utf-8")
    if rc != 0 or not usable(out):
        out.unlink(missing_ok=True)
        return None, "量化 %s 失败 rc=%d: %s" % (quant, rc, log.strip()[-200:])
    rep.add("setup", "quantize %s %s" % (spec["name"], quant), PASS,
            "%.2f GiB" % (out.stat().st_size / (1 << 30)))
    return out, None


# ---------------------------------------------------------------------------
# 进程会话：server（HTTP）与 cli（stdin/stdout）
# ---------------------------------------------------------------------------

def flag_args(flags, allowed):
    args = []
    for k, v in flags.items():
        if k not in allowed:
            continue
        args.append("-%s=%s" % (k, ("true" if v else "false") if isinstance(v, bool) else v))
    return args


class ServerSession:
    HEALTH_KEYS = {"ctx": "ctx", "temp": "temperature", "top_k": "top_k",
                   "top_p": "top_p", "seed": "seed", "spec": "spec",
                   "spec_draft_len": "spec_draft_len",
                   "repeat_penalty": "repeat_penalty",
                   "repeat_last_n": "repeat_last_n",
                   "think": "think", "multimodal": "multimodal"}

    def __init__(self, model, flags, device, tag, wait_s=300):
        self.model, self.flags, self.device = str(model), dict(flags), device
        self.tag = safe_tag(tag)
        self.wait_s, self.proc, self.logf = wait_s, None, None
        self.port = self._free_port()
        self.base = "http://127.0.0.1:%d" % self.port

    @staticmethod
    def _free_port():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def __enter__(self):
        (OUT / "logs").mkdir(parents=True, exist_ok=True)
        log_path = OUT / "logs" / (self.tag + ".log")
        self.logf = open(log_path, "w")
        cmd = [BIN / "lhm-server", "-m", self.model, "-device", self.device,
               "-host", "127.0.0.1", "-port", str(self.port),
               "-log_file", str(log_path), "-log_level", "info"]
        cmd += flag_args(self.flags, SERVER_FLAGS)
        self.proc = subprocess.Popen(
            [str(c) for c in cmd], cwd=str(ROOT), stdout=self.logf,
            stderr=subprocess.STDOUT, preexec_fn=os.setsid)
        t0 = time.time()
        while time.time() - t0 < self.wait_s:
            if self.proc.poll() is not None:
                raise RuntimeError("server 提前退出 rc=%d，日志 %s" %
                                   (self.proc.returncode, log_path))
            try:
                h = self.get("/health", timeout=5)
                if h.get("model") == "loaded":
                    self.health = h
                    return self
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(0.5)
        raise RuntimeError("等待模型加载超时 %ss，日志 %s" % (self.wait_s, log_path))

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        if self.logf:
            self.logf.close()

    def get(self, path, timeout=10):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
            return json.loads(r.read().decode())

    def chat(self, prompt, max_tokens, timeout):
        body = {"messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "stream": False}
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=timeout) as r:
            resp = json.loads(r.read().decode())
        choice = resp["choices"][0]
        stats = self.get("/health").get("last_stats", {})
        return {"text": choice["message"]["content"],
                "finish_reason": choice.get("finish_reason"),
                "tps": stats.get("gen_tps"), "gen_tokens": stats.get("gen_tokens"),
                "elapsed": time.time() - t0}

    def check_health_params(self):
        got = self.health.get("params", {})
        for flag, key in self.HEALTH_KEYS.items():
            if flag not in self.flags:
                continue
            want, actual = self.flags[flag], got.get(key)
            if actual is None:
                return "缺少 /health.params.%s" % key
            if isinstance(want, float) or isinstance(actual, float):
                if abs(float(want) - float(actual)) > 1e-6:
                    return "%s=%s 实际 %s" % (key, want, actual)
            elif want != actual:
                return "%s=%s 实际 %s" % (key, want, actual)
        return None


class CliSession:
    """一次进程跑 N 题：stdin 逐行问题 + exit，按 stderr 的统计块切分回答。"""

    def __init__(self, model, flags, device, tag):
        self.model, self.flags, self.device = str(model), dict(flags), device
        self.tag = safe_tag(tag)

    def run_questions(self, questions, max_tokens, timeout):
        (OUT / "logs").mkdir(parents=True, exist_ok=True)
        log_base = OUT / "logs" / (self.tag + "_cli.log")
        cmd = [BIN / "lhm-cli", "-m", self.model, "-device", self.device,
               "-log_file", log_base, "-max_new_tokens", max_tokens]
        cmd += flag_args(self.flags, CLI_FLAGS)
        stdin = "\n".join(questions) + "\nexit\n"
        rc, raw = run_cmd(cmd, timeout=timeout, input_text=stdin)
        (OUT / "logs" / (self.tag + ".txt")).write_text(raw, encoding="utf-8")
        clean = ANSI_RE.sub("", raw)
        parts = STAT_RE.split(clean)
        if rc != 0:
            tail = clean.strip()[-120:]
            log_detail = ""
            for lf in sorted((OUT / "logs").glob(self.tag + "_cli*.log")):
                try:
                    lines = lf.read_text(encoding="utf-8", errors="replace").strip().splitlines()
                    if lines:
                        log_detail = lines[-1][:220]
                except OSError:
                    pass
            if log_detail:
                tail = (tail + " | 日志: " + log_detail)[-300:]
            raise RuntimeError("cli rc=%d: %s" % (rc, tail))
        results = []
        for i in range((len(parts) - 1) // 5):
            off = i * 5
            text = parts[off]
            if i == 0:  # 去掉 "Loading model ..." + 模型信息两行
                lines = text.splitlines()
                for j, line in enumerate(lines):
                    if "参数: hidden=" in line:
                        lines = lines[j + 1:]
                        break
                text = "\n".join(lines)
            p_tok, p_tps = int(parts[off + 1]), float(parts[off + 2])
            g_tok, tps = int(parts[off + 3]), float(parts[off + 4])
            results.append({"text": text.strip("\n"),
                            "tps": tps if tps > 0 else None,
                            "gen_tokens": g_tok, "finish_reason": None,
                            "elapsed": (g_tok / tps if tps > 0 else timeout) +
                                       (p_tok / p_tps if p_tps > 0 else 0)})
        if len(results) != len(questions):
            raise RuntimeError("cli 只解析到 %d/%d 题，日志 %s" %
                               (len(results), len(questions), self.tag + ".txt"))
        return results


# ---------------------------------------------------------------------------
# 阶段 1：编译 + 单元测试 + e2e
# ---------------------------------------------------------------------------

def step_build(rep):
    if not (BUILD / "CMakeCache.txt").exists():
        rc, out = run_cmd(["cmake", "-S", ROOT, "-B", BUILD,
                           "-DLHM_BUILD_BENCH=ON", "-DLHM_BUILD_TESTS=ON",
                           "-DLHM_BUILD_TOOLS=ON",
                           "-DDUMA_BUILD_EXAMPLES=ON",
                           "-DCMAKE_BUILD_TYPE=RelWithDebInfo"], timeout=600)
        rep.add("build", "cmake configure", PASS if rc == 0 else FAIL,
                out.strip().splitlines()[-1] if out.strip() else "")
        if rc:
            return
    rc, out = run_cmd(["cmake", "--build", BUILD, "-j"], timeout=1800)
    detail = out.strip().splitlines()[-1] if out.strip() else ""
    if rc != 0:
        # make 最后一行只是 "gmake: *** [Makefile:...] Error 2"，
        # 把真正的编译/链接报错（error:/undefined reference 等）带出来。
        lines = out.splitlines()
        hits = []
        for i, l in enumerate(lines):
            if ("error:" in l or "undefined reference" in l or
                    "Undefined symbols" in l or "collect2:" in l or
                    "ld: " in l and "error" in l.lower()):
                hits.append(l.strip())
                if i + 1 < len(lines) and "undefined reference" in lines[i + 1]:
                    hits.append("  " + lines[i + 1].strip())
        if hits:
            detail = (" | " + " ; ".join(hits[-8:]))[:600] + " || " + detail
    rep.add("build", "cmake --build", PASS if rc == 0 else FAIL, detail)
    if rc:
        return
    rc, out = run_cmd(["ctest", "--test-dir", BUILD, "-N"], timeout=120)
    m = re.search(r"Total Tests: (\d+)", out)
    n = int(m.group(1)) if m else 0
    rep.add("unit", "ctest discovery", PASS if rc == 0 and n > 0 else FAIL,
            "%d 个测试" % n)
    if n == 0:
        return
    rc, out = run_cmd(["ctest", "--test-dir", BUILD, "--output-on-failure"], timeout=900)
    rep.add("unit", "ctest", PASS if rc == 0 else FAIL,
            re.search(r"tests passed.*", out).group(0) if "tests passed" in out
            else out.strip()[-160:])
    rc, out = run_cmd(["bash", ROOT / "tests" / "run_tests.sh"], timeout=900)
    rep.add("e2e", "run_tests.sh", PASS if rc == 0 else FAIL,
            "ALL OK" if "ALL OK" in out else out.strip()[-200:])
    step_freeze(rep)


# ---------------------------------------------------------------------------
# 阶段 1 附加：冻结判据（分层依赖方向 + 计算图 dump golden）
#   四档共用，随 build 阶段自动执行；作为依赖方向与图结构的回退线。
# ---------------------------------------------------------------------------

def step_freeze(rep):
    rc, out = run_cmd([sys.executable, str(CI / "check_layers.py"), "--json"],
                      timeout=120)
    try:
        for it in json.loads(out)["items"]:
            rep.add("freeze", "layers/" + it["id"], it["status"],
                    "%d/%d %s" % (it["count"], it["limit"], it["desc"]))
    except (ValueError, KeyError, TypeError):
        rep.add("freeze", "layers", FAIL,
                "check_layers.py 输出异常: " + out.strip()[-200:])
    rc, out = run_cmd([sys.executable, str(CI / "check_graph.py"), "--json"],
                      timeout=600)
    try:
        for it in json.loads(out)["items"]:
            rep.add("freeze", "lhm-graph-dump/" + it["name"], it["status"],
                    it["detail"])
    except (ValueError, KeyError, TypeError):
        rep.add("freeze", "lhm-graph-dump", FAIL,
                "check_graph.py 输出异常: " + out.strip()[-200:])


# ---------------------------------------------------------------------------
# 阶段 2：算子基准（best-of-3 抗噪，逐项对照基线）
# ---------------------------------------------------------------------------

OP_MAP = {
    "gemv 4096x2560":      ("gemv_4096x2560_mflops", "thr"),
    "matmul 512^3":        ("matmul_512_mflops", "thr"),
    "rmsnorm 4096x2560":   ("rmsnorm_4096x2560_melem_s", "thr"),
    "silu 1M":             ("silu_1m_ms", "ms"),
    "softmax 1M":          ("softmax_1m_ms", "ms"),
    "add 1M":              ("add_1m_ms", "ms"),
    "copy f32->f16 1M":    ("copy_f32_f16_1m_ms", "ms"),
    "transpose_2d 1024^2": ("transpose_2d_1024_mb_s", "thr"),
    "buffer pool 256KB":   ("buffer_pool_256kb_ms", "ms"),
}


def parse_ops(duma_ops, out_matmul, out_cuda, values):
    """duma_ops: {backend: lhm-bench-duma-ops 输出}，指标按 (backend, metric) 归档。"""
    for line in out_matmul.splitlines():
        f = line.split()
        if len(f) == 5 and f[1:4] == ["512", "512", "512"]:
            try:
                values.setdefault((f[0], "matmul_512_gflops"), []).append(float(f[4]))
            except ValueError:
                pass
    for be, out_ops in duma_ops.items():
        for line in out_ops.splitlines():
            m = re.match(r"^(.{28})\s+([\d.]+)\s*(.*)$", line)
            if not m:
                continue
            op, ms, rest = m.group(1).strip(), float(m.group(2)), m.group(3)
            if op not in OP_MAP:
                continue
            key, src = OP_MAP[op]
            val = ms
            if src == "thr":
                t = re.search(r"([\d.]+)", rest)
                if not t:
                    continue
                val = float(t.group(1))
            values.setdefault((be, key), []).append(val)
    if out_cuda:
        gf = [float(x) for x in re.findall(r"\s([\d.]+)\s*$", out_cuda, re.M)]
        if gf:
            values.setdefault(("cuda", "cuda_gemv_min_gflops"), []).append(min(gf))


def judge_ops(rep, baselines, backends, update, samples=3, model_names=None):
    """每项取 best-of-N：at_least 取最大，at_most 取最小，抗瞬时负载噪声。"""
    samples = 1 if update else max(1, samples)
    samples_values, raws, err = {}, {}, None
    duma_errs = {}
    op_backends = [b for b in (backends or []) if b] or ["cpu"]
    for i in range(samples):
        rc, mm = run_cmd([BIN / "lhm-bench-matmul"], timeout=600)
        if rc != 0:
            err = "lhm-bench-matmul rc=%d" % rc
            break
        raws["bench_matmul"] = mm
        duma_ops = {}
        for be in op_backends:
            rcb, ob = run_cmd([BIN / "lhm-bench-duma-ops", "--backend", be],
                              timeout=900)
            if rcb != 0:
                duma_errs[be] = "lhm-bench-duma-ops --backend %s rc=%d" % (
                    be, rcb)
                continue
            duma_ops[be] = ob
            raws["bench_duma_ops_%s" % be] = ob
        cu = ""
        if "cuda" in backends:
            rc2, cu = run_cmd([BIN / "lhm-bench-cuda"], timeout=900)
            if rc2 != 0:
                cu = ""
        if cu:
            raws["bench_cuda"] = cu
        parse_ops(duma_ops, mm, cu, samples_values)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    for name, text in raws.items():
        (OUT / "logs" / (name + ".txt")).write_text(text, encoding="utf-8")
    for be, msg in sorted(duma_errs.items()):
        rep.add("ops", "collect/%s" % be, WARN, msg)
    if err:
        rep.add("ops", "collect", FAIL, err)
        return
    values = {}
    for k, vs in samples_values.items():
        direction = "at_most" if k[1].endswith("_ms") else "at_least"
        values[k] = min(vs) if direction == "at_most" else max(vs)
    head = baselines["tolerance"]["ops_headroom_pct"] / 100.0
    ops = baselines["ops"]
    arch = host_arch()
    pending = {}
    for (be, metric), val in sorted(values.items()):
        # 指标键 = 后端 + 当前机器架构，不同架构不与彼此比较
        store_key = "%s_%s" % (be, arch)
        base_key = ops_baseline_key(ops, be, arch)
        spec = ops.get(base_key, {}).get(metric) if base_key else None
        if update:
            direction = "at_most" if metric.endswith("_ms") else "at_least"
            limit = val * (1 + head) if direction == "at_most" else val * (1 - head)
            pending[(store_key, metric)] = {
                "direction": direction, "limit": round(limit, 3),
                "measured": round(val, 3)}
            rep.add("ops", "%s/%s" % (store_key, metric), PASS,
                    "baseline[%s] <- %.3f (门槛 %.3f)" % (store_key, val, limit))
            continue
        if spec is None or spec.get("limit") is None:
            rep.add("ops", "%s/%s" % (store_key, metric), WARN,
                    "无 %s 基线（%.3f），需在当前架构执行 ops --update-baseline" %
                    (store_key, val), {"value": val, "arch": arch})
            continue
        limit, direction = spec["limit"], spec["direction"]
        ok = val >= limit if direction == "at_least" else val <= limit
        rep.add("ops", "%s/%s" % (store_key, metric), PASS if ok else FAIL,
                "%.3f %s %.3f (best/%d, 基线键=%s)" %
                (val, ">=" if direction == "at_least" else "<=", limit, samples,
                 base_key),
                {"value": val, "limit": limit, "baseline_key": base_key})
    if not update:
        # 只提示当前架构 + 当前可用后端对应的基线，避免拿别的架构/后端刷 WARN
        for be in backends:
            base_key = ops_baseline_key(ops, be, arch)
            if not base_key:
                continue
            for metric, spec in ops.get(base_key, {}).items():
                if spec.get("limit") is not None and (be, metric) not in values:
                    rep.add("ops", "%s/%s" % (base_key, metric), WARN,
                            "本次未采集到指标（后端不可用或 benchmark 跳过）")
    if update and pending:
        save_ops_baseline(baselines, model_names, pending)


# ---------------------------------------------------------------------------
# 阶段 3：模型基准矩阵（量化 × 后端 × cli/server）
# ---------------------------------------------------------------------------

def base_flags(cfg):
    # 模型基准用引擎默认重复惩罚，避免 greedy 下复读退化；
    # 投机解码需 1.0（rep_on 会关掉 spec），已在 params 的 cli spec case 覆盖。
    return {"ctx": cfg["ctx"], "temp": cfg["temp"], "top_k": cfg["top_k"],
            "top_p": cfg["top_p"], "spec": cfg["spec"], "seed": cfg["seed"],
            "repeat_penalty": 1.1}


def question_count(cfg, n_total):
    """cfg['questions'] = 正整数 | 'all'（题集全量），返回实际取题数。"""
    q = cfg.get("questions", "all")
    if isinstance(q, str) and q.strip().lower() in ("all", "0"):
        return n_total
    n = int(q)
    return min(n, n_total) if n > 0 else n_total


def select_questions(qs, n, balanced=False):
    """按比例从中文/英文分区取题，避免题集尾部新增的英文题永远取不到。"""
    if n >= len(qs):
        return list(qs)
    if not balanced:
        return qs[:n]
    en = [q for q in qs if q.isascii()]
    zh = [q for q in qs if not q.isascii()]
    if not en or not zh:
        return qs[:n]
    k = min(len(en), max(1, round(n * len(en) / len(qs))))
    return zh[:n - k] + en[:k]


def run_model_case(rep, cfg, baselines, mname, model, quant, dev, client,
                   questions, update, model_names=None, extra_flags=None):
    label = "%s/%s/%s/%s" % (mname, quant, dev, client)
    flags = base_flags(cfg)
    if extra_flags:
        flags.update(extra_flags)   # 模型条目级附加 flags（如 muse 的 think）
    # auto 不预设具体后端：先取模型/默认门槛，启动后再按实际后端细化
    lim = model_limits(baselines, mname, dev, quant)
    max_tokens = lim["max_tokens"]
    try:
        if client == "server":
            with ServerSession(model, flags, dev, "model_" + label) as s:
                actual = s.health.get("backend") or dev
                lim = model_limits(baselines, mname, actual, quant)
                max_tokens = lim["max_tokens"]
                results = [s.chat(q, max_tokens, lim["max_question_secs"] + 60)
                           for q in questions]
        else:
            sess = CliSession(model, flags, dev, "model_" + label)
            results = sess.run_questions(questions, max_tokens,
                                         lim["max_question_secs"] * len(questions) + 600)
            actual = dev
            m = re.search(r"设备: (\S+)", (OUT / "logs" / (safe_tag("model_" + label) + ".txt"))
                          .read_text(encoding="utf-8", errors="replace"))
            if m:
                actual = m.group(1)
                lim = model_limits(baselines, mname, actual, quant)
        if dev != "auto" and actual != dev:
            raise RuntimeError("实际后端 %s != 请求 %s" % (actual, dev))
    except Exception as e:
        rep.add("model", label, FAIL, "启动/请求失败: %s" % str(e)[:200])
        return
    tps_list, passed, problems = [], 0, []
    for r in results:
        issues = quality_issues(r["text"], r["gen_tokens"], max_tokens,
                                r["finish_reason"])
        if r["elapsed"] > lim["max_question_secs"]:
            issues.append("超时 %.1fs" % r["elapsed"])
        if r["tps"] is not None:
            tps_list.append(r["tps"])
        if not issues:
            passed += 1
        problems.extend(issues[:1])
    ratio = passed / len(questions)
    med = statistics.median(tps_list) if tps_list else 0.0
    metrics = {"median_tps": round(med, 2), "pass_ratio": round(ratio, 2),
               "backend": actual, "questions": len(questions),
               "problems": problems[:3]}
    if update:
        entry = {"min_decode_tps": round(
            med * (1 - baselines["tolerance"]["model_headroom_pct"] / 100), 2),
            "measured_median_tps": round(med, 2), "calibrated": True}
        save_model_baseline(baselines, model_names, mname, actual, quant, entry)
        rep.add("model", label, PASS, "baseline <- median %.2f tok/s" % med, metrics)
        return
    bad = []
    if med < lim["min_decode_tps"]:
        bad.append("吞吐 %.2f < %.2f tok/s" % (med, lim["min_decode_tps"]))
    if ratio < lim["min_pass_ratio"]:
        bad.append("通过率 %.2f < %.2f" % (ratio, lim["min_pass_ratio"]))
        # 组合判据只看吞吐与通过率阈值；单题问题仅在通过率不达标时附作诊断信息，
        # 否则 min_pass_ratio 形同虚设（任何一题小瑕疵都会整体 FAIL）。
        bad.extend(problems[:1])
    note = "未校准基线 " if not lim["calibrated"] else ""
    rep.add("model", label, FAIL if bad else PASS,
            note + ("; ".join(bad) if bad else
                    "median %.2f tok/s, %d/%d 题通过" % (med, passed, len(questions))),
            metrics)


def step_model(rep, cfg, baselines, backends, update, model_names=None):
    qs = load_json(cfg["questions_file"])
    n = question_count(cfg, len(qs))
    questions = select_questions(qs, n, cfg.get("balanced_languages", False))
    raw = str(cfg.get("questions", "all"))
    if raw.isdigit() and int(raw) > len(qs):
        rep.add("setup", "questions", WARN,
                "题集只有 %d 题，少于请求的 %d 题" % (len(qs), int(raw)))
    devs = resolve_devices(cfg, backends, rep)
    for spec in cfg["models"]:
        for quant in model_quants(cfg, spec):
            model, err = ensure_model(cfg, spec, quant, rep)
            if err:
                for dev in devs:
                    for client in cfg["clients"]:
                        rep.add("model", "%s/%s/%s/%s"
                                % (spec["name"], quant, dev, client), SKIP, err)
                continue
            for dev in devs:
                for client in cfg["clients"]:
                    run_model_case(rep, cfg, baselines, spec["name"], model,
                                   quant, dev, client, questions, update,
                                   model_names, spec.get("flags"))


# ---------------------------------------------------------------------------
# 阶段 4：参数组合（temp / top_k / top_p / 投机解码）
# ---------------------------------------------------------------------------

def run_param_case(rep, cfg, client, dev, case_name, outputs):
    label = "%s/%s/%s" % (client, dev, case_name)
    case = cfg["_cases"].get(case_name)
    if case is None:
        rep.add("params", label, FAIL, "config.json 无该参数组合")
        return
    flags = dict(case["flags"])
    flags.setdefault("ctx", cfg["ctx"])
    prompt, max_tokens = cfg["params_prompt"], cfg["params_max_tokens"]
    tiny = ROOT / cfg["params_model"]
    if not tiny.is_file():
        rep.add("params", label, FAIL, "缺少 %s" % tiny)
        return
    try:
        runs = []  # seed 在 Engine::load 时初始化，确定性按「同 flags 重启两次」验证
        for suffix in ("a", "b"):
            if client == "server":
                with ServerSession(tiny, flags, dev,
                                   "params_%s_%s" % (label, suffix)) as s:
                    runs.append((s.check_health_params(),
                                 s.chat(prompt, max_tokens, 60)))
            else:
                sess = CliSession(tiny, flags, dev, "params_%s_%s" % (label, suffix))
                runs.append((None, sess.run_questions([prompt], max_tokens, 120)[0]))
        problems = []
        hp = runs[0][0] or runs[1][0]
        if hp:
            problems.append("flags 未生效: " + hp)
        for _, r in runs:
            # 参数组合用 tiny 随机 fixture，只校验输出可解码；
            # 截断/复读判据留给真实模型的 model 阶段。
            g = check_garbled(r["text"])
            if g:
                problems.append("输出乱码: " + g)
            if not isinstance(r["text"], str):
                problems.append("输出非字符串")
            if not r["gen_tokens"]:
                problems.append("引擎未生成任何 token")
        r1, r2 = runs[0][1], runs[1][1]
        if r1["text"] != r2["text"]:
            problems.append("同 flags 重启后输出不一致（seed 未固化）")
        if case.get("same_as"):
            ref = outputs.get(case["same_as"])
            if ref is None:
                problems.append("参照用例 %s 无输出" % case["same_as"])
            elif ref != r1["text"]:
                problems.append("与 %s 输出不等价" % case["same_as"])
        outputs[case_name] = r1["text"]
        rep.add("params", label, FAIL if problems else PASS,
                "; ".join(problems) if problems else
                "health/deterministic/same_as OK (%d chars)" % len(r1["text"]),
                {"output": r1["text"][:80]})
    except Exception as e:
        rep.add("params", label, FAIL, "启动/请求失败: %s" % str(e)[:200])


def step_params(rep, cfg, backends):
    for client in cfg["params_clients"]:
        for dev in cfg["params_devices"]:
            outputs = {}
            for name in cfg["param_cases"]:
                run_param_case(rep, cfg, client, dev, name, outputs)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def print_matrix(cfg, backends, rep=None):
    devs = resolve_devices(cfg, backends, rep)
    qs = load_json(cfg["questions_file"])
    mem = cfg.get("_memory") or {}
    thr = float(cfg.get("memory_threshold_gb", 24) or 24)
    fmt_gb = lambda v: "?" if v is None else "%.1fGB" % v
    reason = cfg.get("_model_set_reason")
    model_set = cfg.get("_model_set", "default") + (
        "(%s)" % reason if reason else "")
    print("arch=%s  tier=%s  stages=%s" %
          (host_arch(), cfg["_tier"], ",".join(cfg["stages"])))
    print("memory: ram=%s vram=%s usable=%s select=%s(%s)  threshold=%.0fGB  "
          "model_set=%s" %
          (fmt_gb(mem.get("ram_gb")), fmt_gb(mem.get("vram_gb")),
           fmt_gb(mem.get("effective_gb")), fmt_gb(mem.get("select_gb")),
           mem.get("source") or "unknown", thr, model_set))
    print("models=%s" % ", ".join(
        "%s[hf=%s ms=%s quants=%s]" % (sp["name"], sp.get("hf_repo") or "-",
                                       sp.get("ms_repo") or "-",
                                       ",".join(model_quants(cfg, sp)))
        for sp in cfg["models"]))
    print("quants=%s  clients=%s  devices=%s" %
          (",".join(cfg["quants"]), ",".join(cfg["clients"]), ",".join(devs)))
    n = question_count(cfg, len(qs))
    sel = select_questions(qs, n, cfg.get("balanced_languages", False))
    zh = sum(1 for q in sel if not q.isascii())
    print("questions=%d (题集 %d, 中/英 %d/%d; 取题 中/英 %d/%d; request=%s, balanced=%s)  models_dir=%s" %
          (n, len(qs),
           sum(1 for q in qs if not q.isascii()), sum(1 for q in qs if q.isascii()),
           zh, n - zh, cfg.get("questions", "all"),
           cfg.get("balanced_languages", False), cfg["models_dir"]))
    print("param_cases=%s  params_clients=%s  params_devices=%s" %
          (",".join(cfg["param_cases"]) or "-", ",".join(cfg["params_clients"]),
           ",".join(cfg["params_devices"])))
    n_model = sum(len(model_quants(cfg, sp)) for sp in cfg["models"])
    print("model cases=%d（%d 个模型 / 模型×量化组合 %d × 后端 %d × 客户端 %d）  "
          "params cases=%d  hf probe=%ss" %
          (n_model * len(devs) * len(cfg["clients"]), len(cfg["models"]),
           n_model, len(devs), len(cfg["clients"]),
           len(cfg["param_cases"]) * len(cfg["params_clients"]) * len(cfg["params_devices"]),
           cfg["hf_probe_secs"]))


def main():
    ap = argparse.ArgumentParser(
        description="lhm CI/CD 流水线（base/fast/mid/high/full/benchmark）")
    ap.add_argument("step", choices=(TIERS + STAGES + list(COMPOSITE_STEPS) +
                                     ["fetch", "backends", "config"]))
    ap.add_argument("--tier", choices=TIERS, help="单阶段执行时取哪一档的配置")
    ap.add_argument("--only", help="覆盖 profile 的阶段列表，逗号分隔")
    ap.add_argument("--model-set", choices=("auto", "small", "large"),
                    dest="model_set", default="auto",
                    help="强制模型集，覆盖按内存/显存自动二选一：small=只在 "
                         "models（小模型，如 qwen3.5-4b / gemma4-e2b-it），"
                         "large=只在 models_large_memory（大模型，如 muse-glimmer / "
                         "qwen3.8-27b / gemma4-26b）")
    ap.add_argument("--model",
                    help="模型名过滤（逗号分隔或重复给；默认按内存/显存自动选 "
                         "models 或 models_large_memory 列表；name 与 aliases "
                         "都能点名，如 gemma4-2b / muse-glimmer / qwen3.8 / "
                         "gemma4-26b；未在列表里的名字按临时实验处理"
                         "（文件 <name>-<quant>.lmf）")
    ap.add_argument("--memory-gb", type=float,
                    help="覆盖探测到的可用内存/显存容量（GiB），用于模型集选择"
                         "（< memory_threshold_gb 用小模型集，否则用大模型集）")
    ap.add_argument("--model-path", help="直接指定 .lmf，跳过命名/量化解析")
    ap.add_argument("--quant", help="量化矩阵，逗号分隔")
    ap.add_argument("--clients", help="cli,server")
    ap.add_argument("--backends", help="覆盖 lhm-duma-smoke 动态发现结果")
    ap.add_argument("--devices", help="auto|all|逗号分隔后端，覆盖 profile；"
                                      "同时作为 params 阶段的设备")
    ap.add_argument("--params-devices",
                    help="参数组合阶段设备，逗号分隔，覆盖 params_devices"
                         "（默认沿用 --devices，否则用 profile 的 params_devices）")
    ap.add_argument("--all-backends", action="store_true", help="等价于 --devices all")
    ap.add_argument("--questions", help="题数（正整数）或 all 表示题集全量")
    ap.add_argument("--max-tokens", dest="max_tokens", type=int)
    ap.add_argument("--param-cases", help="参数组合名，逗号分隔")
    ap.add_argument("--params-clients", help="参数组合使用的客户端")
    ap.add_argument("--questions-file", help="题集 JSON 路径")
    ap.add_argument("--models-dir", help="量化模型目录（默认 ~/.lhm/models）")
    ap.add_argument("--hf-repo", dest="hf_repo", help="HF 仓库 id")
    ap.add_argument("--ms-repo", dest="ms_repo", help="ModelScope 仓库 id")
    ap.add_argument("--hf-probe-secs", type=float, help="HF 探测超时（默认 3）")
    ap.add_argument("--quant-min-elems", type=int, help="量化最小张量元素数")
    ap.add_argument("--no-fetch", action="store_true", help="禁用自动下载/转换")
    ap.add_argument("--allow-quantize", action="store_true", help="允许从 f16 现场量化")
    ap.add_argument("--no-quantize", action="store_true", help="禁止现场量化（只报 SKIP）")
    ap.add_argument("--update-baseline", action="store_true", help="实测刷新 ops/model 门槛")
    ap.add_argument("--ops-samples", type=int, default=3, help="算子基准采样次数")
    ap.add_argument("--dry-run", action="store_true", help="只打印矩阵，不执行")
    ap.add_argument("--balanced-languages", action="store_true",
                    help="取题时按中英文比例配额，保证英文题进入基准")
    ap.add_argument("--profile", default=os.environ.get("LHM_CI_PROFILE", "local"))
    args = ap.parse_args()
    if args.questions is not None:
        q = args.questions.strip().lower()
        if q != "all" and (not q.isdigit() or int(q) <= 0):
            ap.error("--questions 需为正整数或 all")
        args.questions = q

    OUT.mkdir(parents=True, exist_ok=True)
    baselines = load_json(BASELINES)
    cfg = build_config(args)
    model_names = [sp["name"] for sp in cfg["models"]]
    baselines = normalize_baselines(baselines, model_names)
    rep = Report("%s/%s" % (args.profile, cfg["_tier"]))
    stages = ([] if args.step == "fetch" else
              cfg["stages"] if args.step in TIERS or args.step in COMPOSITE_STEPS
              else [args.step])
    backends = ([b.strip() for b in args.backends.split(",") if b.strip()]
                if args.backends else None)
    # 初次编译前 build/bin 里还没有 lhm-duma-smoke，探测依赖该二进制；
    # 本流程包含 build 时延后到编译完成后再探测，避免首次运行误报告警。
    if backends is None and (BIN / "lhm-duma-smoke").exists():
        backends = detect_backends(rep)
    if reselect_models_for_backends(cfg, args, backends or []):
        model_names = [sp["name"] for sp in cfg["models"]]
    if args.step == "backends":
        backends = backends or detect_backends(rep)
        print(" ".join(backends))
        return 0
    print_matrix(cfg, backends or [], rep)
    if args.step == "config" or args.dry_run:
        return 0

    if args.step == "fetch":
        for spec in cfg["models"]:
            for q in model_quants(cfg, spec):
                p, err = ensure_model(cfg, spec, q, rep)
                rep.add("fetch", "%s/%s" % (spec["name"], q),
                        PASS if p else FAIL, str(p) if p else err)
    for s in stages:
        print("\n=== %s ===" % s, flush=True)
        if s == "build":
            step_build(rep)
            continue
        if backends is None:
            backends = detect_backends(rep)
            if reselect_models_for_backends(cfg, args, backends):
                model_names = [sp["name"] for sp in cfg["models"]]
        if s == "ops":
            judge_ops(rep, baselines, backends, args.update_baseline,
                      args.ops_samples, model_names)
        elif s == "model":
            step_model(rep, cfg, baselines, backends, args.update_baseline,
                       model_names)
        elif s == "params":
            step_params(rep, cfg, backends)
    if backends is None:
        backends = detect_backends(rep)
    counts = rep.save(backends)
    print("\n汇总: PASS=%d FAIL=%d SKIP=%d WARN=%d INFO=%d  报告 %s" %
          (counts[PASS], counts[FAIL], counts[SKIP], counts[WARN],
           counts[INFO], OUT / "report.md"))
    return 1 if counts[FAIL] else 0


if __name__ == "__main__":
    sys.exit(main())
