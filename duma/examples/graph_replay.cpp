// examples/graph_replay.cpp — Graph 录制 / 打印 / 回放示例。
//
// Context::set_record(true) 后，所有 op 除立即执行外还会按顺序记录进
// Context::graph()；Graph::replay() 可把记录下来的 op 链重新执行一遍
// （复用同一组 Tensor，结果写回各自的输出 tensor）。
//
// 用法：
//   ./lhm-duma-example-graph-replay [--backend cpu|metal]
#include <cstdio>
#include <string>
#include <vector>

#include "common.h"
#include "duma/duma.h"
#include "duma/reference_ops.h"

using namespace duma;

static std::string shape_str(const Shape& s) {
    std::string r = "(";
    for (size_t i = 0; i < s.size(); ++i) {
        if (i) r += ", ";
        r += std::to_string(s[i]);
    }
    return r + ")";
}

int main(int argc, char** argv) {
    const std::string be = ex::pick_backend(argc, argv);
    ex::print_backends();
    std::printf("backend: %s\n", be.c_str());

    Context ctx(be);
    ctx.set_record(true);

    // 计算链：x(2,3) -> scale 2 -> silu -> @ w(3,2) -> scale 0.5 -> out(2,2)
    const std::vector<float> x0{1, -1, 2, 0, 1, -2};
    const std::vector<float> w{1, 2, 3, 4, 5, 6};
    auto tx = ctx.tensor_from(DType::F32, {2, 3}, x0.data(),
                              x0.size() * sizeof(float), "x");
    auto tw = ctx.tensor_from(DType::F32, {3, 2}, w.data(),
                              w.size() * sizeof(float), "w");

    auto t_s   = ctx.scale(*tx, 2.0f);
    auto t_a   = ctx.silu(*t_s);
    auto t_y   = ctx.matmul(*t_a, *tw);
    auto t_out = ctx.scale(*t_y, 0.5f);

    // ---- 打印录制的图 ----------------------------------------------------
    const auto& g = ctx.graph();
    std::printf("\ngraph nodes: %zu\n", g.size());
    for (size_t i = 0; i < g.size(); ++i) {
        const GraphNode& n = g.nodes()[i];
        std::printf("  #%zu %-8s", i, op_name(n.op));
        for (const auto& t : n.tensors) {
            std::printf(" %s%s", t->numel() == 0 ? "?" : "",
                        shape_str(t->shape()).c_str());
        }
        for (float f : n.fargs) std::printf(" farg=%.3g", f);
        std::printf("\n");
    }
    ex::expect(g.size() == 4, "4 ops recorded");
    ex::expect(g.nodes().back().op == OpCode::SCALE, "last op is SCALE");

    // ---- 第一次结果（即录制期间 eager 执行的结果）--------------------------
    const auto out1 = ex::to_vec(*t_out);
    std::printf("\nout(expected):");
    for (float v : out1) std::printf(" %.4f", v);
    std::printf("\n");

    // ---- 原地改输入，再 replay 应得到与新输入一致的结果 -------------------
    const std::vector<float> x1{2, 0, -1, 1, 2, 1};
    for (size_t i = 0; i < x1.size(); ++i)
        tx->set_f32((int64_t)i, x1[i]);
    g.replay();
    const auto out2 = ex::to_vec(*t_out);

    // host 侧参照：对每个输出位置手算 silu(2*x) @ w * 0.5
    std::vector<float> want(4, 0.f);
    std::vector<float> act(6);
    for (size_t i = 0; i < act.size(); ++i)
        act[i] = duma::ref::silu(2.0f * x1[i]);
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 2; ++c) {
            float acc = 0.f;
            for (int k = 0; k < 3; ++k)
                acc += act[(size_t)(r * 3 + k)] * w[(size_t)(k * 2 + c)];
            want[(size_t)(r * 2 + c)] = 0.5f * acc;
        }
    ex::expect(ex::all_near(out2, want), "replay output matches host recompute");
    ex::expect(!ex::all_near(out1, out2), "replay did recompute (output changed)");

    // ---- 关闭录制：之后的 op 不再进 Graph --------------------------------
    ctx.set_record(false);
    auto extra = ctx.scale(*t_out, 1.0f);
    (void)extra;
    ex::expect(ctx.graph().size() == 4, "set_record(false) stops recording");

    return ex::finish("lhm-duma-example-graph-replay");
}
