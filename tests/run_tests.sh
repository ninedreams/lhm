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
    --temp 0 --max 6 2>/dev/null || true)
echo "cli output: $OUT"
if [ -z "$OUT" ]; then
    echo "FAIL: lhm-cli produced no output"
    exit 1
fi

echo "== 4/6 server API (health + chat + SSE stream)"
python3 "$ROOT/tests/test_server_api.py" \
    "$BUILD/lhm-server" "$FIX/tiny.lmf" 18091

echo "== 5/6 speculative decoding must be lossless (greedy: spec on/off byte-identical)"
# prompt 内自我重复 -> prompt-lookup 草稿必命中，从而真正走进 verify/accept 分支。
# spec 默认被 repeat_penalty>1 关掉，这里显式设 1.0 强制开启。
REP='hello hello hello hello hello hello hello hello'
for mx in 1 2 3 5 9 40; do
    A=$(printf '%s\nexit\n' "$REP" | "$BUILD/lhm-cli" -m "$FIX/tiny.lmf" \
        --temp 0 --max "$mx" --spec true --repeat_penalty 1.0 2>/dev/null || true)
    B=$(printf '%s\nexit\n' "$REP" | "$BUILD/lhm-cli" -m "$FIX/tiny.lmf" \
        --temp 0 --max "$mx" --spec false --repeat_penalty 1.0 2>/dev/null || true)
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
printf '%s\nexit\n' "hello world" | "$BUILD/lhm-cli" -m "$FIX/tiny.lmf" \
    --temp 0 --max 40 --spec true --repeat_penalty 1.0 \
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

echo "speculative lossless OK (max_new 1..40, incl. mid-turn stop)"

echo "== 6/6 quantize (Q8_0 + K-quant 混合策略)"
# 量化产物写进 build/（构建目录），不覆盖 tests/tiny_e2e/ 下已入库的 fixture
Q8="$BUILD_DIR/tiny.q8.lmf"
QK="$BUILD_DIR/tiny.k.lmf"
"$BUILD/quantize" "$FIX/tiny.lmf" "$Q8" -q q8_0 -min_elems 64 \
    >/dev/null || { echo "FAIL: quantize q8_0"; exit 1; }
"$BUILD/lmf_inspect" "$Q8" | grep -q q8_0 \
    || { echo "FAIL: no q8_0 tensors found"; exit 1; }
"$BUILD/quantize" "$FIX/tiny.lmf" "$QK" -q q4_k_m -min_elems 64 \
    >/dev/null || { echo "FAIL: quantize q4_k_m"; exit 1; }
# 混合策略：down_proj -> Q6_K，其余 -> Q4_K
N6=$("$BUILD/lmf_inspect" "$QK" | grep -c q6_k)
N4=$("$BUILD/lmf_inspect" "$QK" | grep -c q4_k)
if [ "$N6" -lt 1 ] || [ "$N4" -lt 1 ]; then
    echo "FAIL: q4_k_m mix (q6_k=$N6 q4_k=$N4)"
    exit 1
fi
echo "quantize: q8_0 + q4_k_m (q6_k=$N6 q4_k=$N4) OK"

echo "run_tests.sh: ALL OK"
