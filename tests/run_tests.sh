#!/bin/bash
# lhm integration tests: unit suites + end-to-end pipeline.
# Run from anywhere; paths resolve via script location.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="$ROOT/build"
BUILD="$BUILD_DIR/bin"
FIX="$ROOT/tests/tiny_e2e"

echo "== 1/6 unit tests (ctest)"
NTESTS=$(ctest --test-dir "$BUILD_DIR" -N | sed -n 's/^Total Tests: \([0-9][0-9]*\)/\1/p')
if [ -z "$NTESTS" ] || [ "$NTESTS" -eq 0 ]; then
    echo "FAIL: ctest 未发现任何测试（检查 LHM_BUILD_TESTS / thirdparty/googletest）"
    exit 1
fi
ctest --test-dir "$BUILD_DIR" --output-on-failure

echo "== 2/6 build tiny e2e fixture"
if [ ! -f "$FIX/tiny.lmf" ]; then
    python3 "$ROOT/tests/make_tiny_e2e.py" "$FIX"
fi

echo "== 3/6 cli end-to-end"
OUT=$(printf 'hello world\nexit\n' | \
    "$BUILD/lhm-cli" -m "$FIX/tiny.lmf" \
    --temp 0 --max_new_tokens 6 2>/dev/null || true)
echo "cli output: $OUT"
if [ -z "$OUT" ]; then
    echo "FAIL: lhm-cli produced no output"
    exit 1
fi

echo "== 4/6 server API (health + chat + SSE stream)"
# 端口由测试自己取空闲端口（bind(0)）：写死端口会被上次泄漏的
# lhm-server 占住，新进程 bind 失败，测试却连到旧进程上做断言。
python3 "$ROOT/tests/test_server_api.py" "$BUILD/lhm-server" "$FIX/tiny.lmf"

echo "== 5/6 speculative decoding must be lossless (greedy: spec on/off byte-identical)"
# prompt 内自我重复 -> prompt-lookup 草稿必命中，从而真正走进 verify/accept 分支。
# spec=true 强制开启投机：采样参数（temp/top_k/top_p/seed/repeat_penalty）
# 全部失效，按 greedy 解码；因此 A 故意带非 greedy 采样参数与重复惩罚，
# 输出仍必须与 B（spec=false, greedy）逐字一致。
# 投机解码依赖主机侧状态快照：CUDA 设备驻留状态下自动关闭，因此显式
# 指定 -device cpu，保证本用例在 CUDA 主机上同样验证 CPU 计算流程。
REP='hello hello hello hello hello hello hello hello'
for mx in 1 2 3 5 9 40; do
    A=$(printf '%s\nexit\n' "$REP" | "$BUILD/lhm-cli" -m "$FIX/tiny.lmf" -device cpu \
        --temp 0.9 --top_k 50 --top_p 0.95 --seed 123 --repeat_penalty 2.0 \
        --max_new_tokens "$mx" --spec true 2>/dev/null || true)
    B=$(printf '%s\nexit\n' "$REP" | "$BUILD/lhm-cli" -m "$FIX/tiny.lmf" -device cpu \
        --temp 0 --max_new_tokens "$mx" --spec false --repeat_penalty 1.0 2>/dev/null || true)
    if [ "$A" != "$B" ]; then
        echo "FAIL: spec on/off differ at max=$mx"
        echo "--- spec=true ---"; echo "$A"
        echo "--- spec=false ---"; echo "$B"
        exit 1
    fi
done

# spec 生效 trace 断言：--log_level trace 下 draft/verify 真实发生
# （spec_on 时引擎打 "spec: active=true"；lookup 命中后逐轮打
# "spec: draft k=.." / "spec: verify k=.. accepted=.."）。
# daily_file_sink 会把日期插进文件名（spec_trace_YYYY-MM-DD.log），
# 断言按前缀通配。
rm -f "$BUILD_DIR"/spec_trace*.log
# REP（hello x8）在 tiny 上生成的尾 gram 无更早出现（draft 不命中）；
# "hello world" 的贪心输出自成重复模式，draft/verify 逐轮命中。
printf '%s\nexit\n' "hello world" | "$BUILD/lhm-cli" -m "$FIX/tiny.lmf" -device cpu \
    --max_new_tokens 40 --spec true \
    --log_level trace --log_file "$BUILD_DIR/spec_trace.log" >/dev/null 2>&1 || true
TRACE_LOG=$(ls "$BUILD_DIR"/spec_trace*.log 2>/dev/null | head -1)
[ -n "$TRACE_LOG" ] \
    || { echo "FAIL: trace 日志未生成（--log_level trace）"; exit 1; }
grep -q "spec: active=true" "$TRACE_LOG" \
    || { echo "FAIL: trace 无 'spec: active=true'（投机未生效）"; exit 1; }
grep -Eq "spec: draft k=[1-9]" "$TRACE_LOG" \
    || { echo "FAIL: trace 无 'spec: draft k>=1'（起草未发生）"; exit 1; }
grep -Eq "spec: verify k=[1-9] accepted=" "$TRACE_LOG" \
    || { echo "FAIL: trace 无 'spec: verify'（验证未发生）"; exit 1; }
echo "spec trace OK (active/draft/verify)"

# 默认 spec=false：不传 -spec 时不得启用投机（日志应显示 disabled，trace 无 active=true）
rm -f "$BUILD_DIR"/spec_default*.log
printf '%s\nexit\n' "hello world" | "$BUILD/lhm-cli" -m "$FIX/tiny.lmf" -device cpu \
    --max_new_tokens 6 --log_level trace \
    --log_file "$BUILD_DIR/spec_default.log" >/dev/null 2>&1 || true
DEF_LOG=$(ls "$BUILD_DIR"/spec_default*.log 2>/dev/null | head -1)
[ -n "$DEF_LOG" ] \
    || { echo "FAIL: 默认 spec trace 日志未生成"; exit 1; }
grep -q "speculative decoding disabled" "$DEF_LOG" \
    || { echo "FAIL: 默认（不传 -spec）未关闭投机解码"; exit 1; }
grep -q "spec: active=true" "$DEF_LOG" \
    && { echo "FAIL: 默认（不传 -spec）仍启用了投机解码"; exit 1; }
echo "spec default off OK"

echo "speculative lossless OK (spec=true forces greedy, sampling ignored; max_new 1..40, incl. mid-turn stop)"

# L2 speculative 显式算法选择：模型无对应钩子时加载必须失败（不静默降级），
# 显式 ngram 仍可用且与自动选择一致。
if printf 'hello world\nexit\n' | "$BUILD/lhm-cli" -m "$FIX/tiny.lmf" -device cpu \
        --temp 0 --max_new_tokens 4 --spec true --spec_type mtp \
        >/dev/null 2>&1; then
    echo "FAIL: --spec_type mtp 在无 MTP 钩子的模型上未显式失败"
    exit 1
fi
NG_OUT=$(printf 'hello world\nexit\n' | "$BUILD/lhm-cli" -m "$FIX/tiny.lmf" -device cpu \
    --temp 0 --max_new_tokens 6 --spec true --spec_type ngram \
    --repeat_penalty 1.0 2>/dev/null || true)
if [ -z "$NG_OUT" ]; then
    echo "FAIL: --spec_type ngram 不可用"
    exit 1
fi
echo "spec_type selection OK (explicit unavailable fails, ngram works)"

echo "== 6/6 quantize (对齐预检 + Q8_0/K-quant + 量化模型真实推理)"
# 量化产物写进 build/（构建目录），不覆盖 tests/tiny_e2e/ 下已入库的 fixture
Q8="$BUILD_DIR/tiny.q8.lmf"
QK="$BUILD_DIR/tiny.k.lmf"
STRICT_OUT="$BUILD_DIR/tiny.strict.lmf"
rm -f "$Q8" "$QK" "$STRICT_OUT"

# 6a) 未对齐模型（tiny hidden=8）：默认跳过行宽未对齐的张量并告警，产物仍
#     必须可加载可推理（旧版会写出「工具成功、加载期必失败」的坏文件）
Q8_LOG=$("$BUILD/lhm-quantize" "$FIX/tiny.lmf" "$Q8" -q q8_0 -min_elems 64 2>&1 || true)
echo "$Q8_LOG" | grep -q "跳过量化" \
    || { echo "FAIL: 未对齐张量未告警跳过"; echo "$Q8_LOG"; exit 1; }
OUT=$(printf 'hello\nexit\n' | "$BUILD/lhm-cli" -m "$Q8" --max_new_tokens 4 2>/dev/null || true)
[ -n "$OUT" ] || { echo "FAIL: 未对齐模型量化产物无法加载/推理"; exit 1; }

# 6b) -strict 必须在写盘前拒绝同一模型（否则产物加载期必失败）
if "$BUILD/lhm-quantize" "$FIX/tiny.lmf" "$STRICT_OUT" -q q8_0 -min_elems 64 -strict \
        >/dev/null 2>&1; then
    echo "FAIL: -strict 未拒绝行宽未对齐的模型"
    exit 1
fi

# 6c) 对齐模型（hidden=256，为 32/256 整数倍）：-strict 通过、混合档位正确，
#     且量化产物能真正跑推理（旧版只 lhm-lmf-inspect，覆盖不到加载与前向）
ALIGN="$BUILD_DIR/aligned_e2e"
if [ ! -f "$ALIGN/aligned.lmf" ]; then
    python3 "$ROOT/tests/make_tiny_e2e.py" "$ALIGN" \
        --hidden 256 --inter 512 --name aligned.lmf >/dev/null
fi
"$BUILD/lhm-quantize" "$ALIGN/aligned.lmf" "$QK" -q q4_k_m -min_elems 64 -strict \
    >/dev/null || { echo "FAIL: 对齐模型 q4_k_m -strict 量化失败"; exit 1; }
# 混合策略：down_proj / v_proj / conv1d -> Q6_K，其余 -> Q4_K
N6=$("$BUILD/lhm-lmf-inspect" "$QK" | grep -c q6_k)
N4=$("$BUILD/lhm-lmf-inspect" "$QK" | grep -c q4_k)
if [ "$N6" -lt 1 ] || [ "$N4" -lt 1 ]; then
    echo "FAIL: q4_k_m mix (q6_k=$N6 q4_k=$N4)"
    exit 1
fi
OUT=$(printf 'hello world\nexit\n' | \
    "$BUILD/lhm-cli" -m "$QK" --temp 0 --max_new_tokens 4 2>/dev/null || true)
[ -n "$OUT" ] || { echo "FAIL: q4_k_m 量化模型推理无输出"; exit 1; }

"$BUILD/lhm-quantize" "$ALIGN/aligned.lmf" "$BUILD_DIR/aligned.q8.lmf" \
    -q q8_0 -min_elems 64 -strict >/dev/null \
    || { echo "FAIL: 对齐模型 q8_0 量化失败"; exit 1; }
"$BUILD/lhm-lmf-inspect" "$BUILD_DIR/aligned.q8.lmf" | grep -q q8_0 \
    || { echo "FAIL: no q8_0 tensors found"; exit 1; }

# 6d) 已量化输入必须被拒绝（旧版静默输出 quantized: 0 并改写 quant 标签）
if "$BUILD/lhm-quantize" "$QK" "$BUILD_DIR/requant.lmf" -q q8_0 \
        >/dev/null 2>&1; then
    echo "FAIL: 已量化输入未被拒绝"
    exit 1
fi

# 6e) 主模型与 assistant（drafter）独立量化策略：lhm-quantize 与
#     lhm-safetensors-quantize 均须支持 -assistant_q，缺省回退 -q
python3 "$ROOT/tests/test_assistant_quant.py" "$BUILD" \
    "$BUILD_DIR/assistant_q_test" \
    || { echo "FAIL: -assistant_q 独立量化策略测试失败"; exit 1; }
echo "quantize: 对齐预检/strict/混合档位/真实推理/拒绝重复量化 OK (q6_k=$N6 q4_k=$N4)"

echo "run_tests.sh: ALL OK"
