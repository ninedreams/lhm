// L1 图 IR 的负向校验（越界 / 重复写 / 乱序 / 别名 / 形状 /
// attrs / StateRef 被拒）+ 正向的拓扑、liveness 复用与稳定 dump。
//
// 这些用例只依赖 lhm_graph（L1）与 duma（L0），不加载模型、不碰设备 API，
// 因此 CI 上任何后端组合都能跑，作为独立回退线。
#include <gtest/gtest.h>

#include <string>

#include "graph/graph_ir.h"

using namespace lhm;

namespace {

// 4x8 的权重描述符：形状校验只看 rows/cols/dtype，不需要真实权重数据。
const WeightRef kW{nullptr, 0, 4, 8};

struct Fixture {
    ComputeGraph g;
    GraphBuilder b;
    Fixture() : b(g) {}
};

MatAttrs gemv_attrs() { return MatAttrs{&kW, nullptr, 4, 8, 0}; }

// 合法链：x(8) → norm(8) → norm(8) → norm(8) → gemv → out(4)
// 共 5 个槽位、4 个节点；liveness 复用后物理槽位应降到 2。
void build_chain(Fixture& f) {
    const int x = f.b.alloc(8);
    f.b.mark_external_input(x);
    const int s1 = f.b.alloc(8), s2 = f.b.alloc(8), s3 = f.b.alloc(8);
    const int o  = f.b.alloc(4);
    f.b.add_node(OpType::RMSNorm, {x}, {s1}, NormAttrs{8, 1e-5f, nullptr});
    f.b.add_node(OpType::RMSNorm, {s1}, {s2}, NormAttrs{8, 1e-5f, nullptr});
    f.b.add_node(OpType::RMSNorm, {s2}, {s3}, NormAttrs{8, 1e-5f, nullptr});
    f.b.add_node(OpType::Gemv, {s3}, {o}, gemv_attrs());
}

void expect_error(GraphBuilder& b, const char* needle) {
    EXPECT_FALSE(b.finalize()) << b.error();
    EXPECT_NE(b.error().find(needle), std::string::npos)
        << "期望包含 '" << needle << "'，实际: " << b.error();
    EXPECT_TRUE(b.topo().empty());
}

// 极简 Executor：验证图对外只有中性 capture/launch 接口。
struct ProbeExecutor final : Executor {
    bool supports = true;
    int captured = 0, launched = 0;
    bool supports_graph() const override { return supports; }
    bool capture(ComputeGraph&) override { ++captured; return true; }
    void launch(ComputeGraph&) override { ++launched; }
    void execute_node(ComputeGraph&, const GraphNode&, ExecContext&) override {}
    void execute_all(ComputeGraph&, ExecContext&) override {}
};

} // namespace

// ---- 负向用例（≥8）------------------------------------------------------

TEST(GraphIRNegative, InputSlotOutOfRange) {
    Fixture f;
    const int x = f.b.alloc(8);
    const int y = f.b.alloc(8);
    f.b.mark_external_input(x);
    f.b.add_node(OpType::RMSNorm, {99}, {y}, NormAttrs{8, 1e-5f, nullptr});
    expect_error(f.b, "输入槽越界");
}

TEST(GraphIRNegative, OutputSlotOutOfRange) {
    Fixture f;
    const int x = f.b.alloc(8);
    f.b.mark_external_input(x);
    f.b.add_node(OpType::RMSNorm, {x}, {99}, NormAttrs{8, 1e-5f, nullptr});
    expect_error(f.b, "输出槽越界");
}

TEST(GraphIRNegative, AttrsTypeMismatch) {
    Fixture f;
    const int x = f.b.alloc(8);
    const int y = f.b.alloc(8);
    f.b.mark_external_input(x);
    f.b.add_node(OpType::Gemv, {x}, {y}, NormAttrs{8, 1e-5f, nullptr});
    expect_error(f.b, "attrs 与 op 类型不符");
}

TEST(GraphIRNegative, EmptyAttrsRejected) {
    Fixture f;
    const int x = f.b.alloc(8);
    const int y = f.b.alloc(8);
    f.b.mark_external_input(x);
    f.b.add_node(OpType::RMSNorm, {x}, {y}, std::monostate{});
    expect_error(f.b, "attrs 与 op 类型不符");
}

TEST(GraphIRNegative, ShapeMismatch) {
    Fixture f;
    const int x = f.b.alloc(8);
    const int y = f.b.alloc(8);
    f.b.mark_external_input(x);
    // n=100 超过槽位容量，且权重描述符与 rows/cols 不一致也算形状违规
    f.b.add_node(OpType::RMSNorm, {x}, {y}, NormAttrs{100, 1e-5f, nullptr});
    expect_error(f.b, "形状/attrs 与槽位容量不符");
}

TEST(GraphIRNegative, WeightShapeMismatch) {
    Fixture f;
    const int x = f.b.alloc(8);
    const int y = f.b.alloc(4);
    f.b.mark_external_input(x);
    f.b.add_node(OpType::Gemv, {x}, {y}, MatAttrs{&kW, nullptr, 8, 8, 0});
    expect_error(f.b, "形状/attrs 与槽位容量不符");
}

TEST(GraphIRNegative, DuplicateWrite) {
    Fixture f;
    const int x = f.b.alloc(8);
    const int y = f.b.alloc(8);
    f.b.mark_external_input(x);
    f.b.add_node(OpType::RMSNorm, {x}, {y}, NormAttrs{8, 1e-5f, nullptr});
    f.b.add_node(OpType::RMSNorm, {x}, {y}, NormAttrs{8, 1e-5f, nullptr});
    expect_error(f.b, "重复写槽");
}

TEST(GraphIRNegative, InPlaceAliasRejected) {
    Fixture f;
    const int x = f.b.alloc(8);
    f.b.mark_external_input(x);
    // 只有语义上就是"就地改写"的算子可声明原地别名；投影类算子的
    // 输出槽必须是独立槽位（in-place 会让输入在写入过程中被覆盖）。
    f.b.add_node(OpType::Gemv, {x}, {x}, MatAttrs{&kW, nullptr, 4, 8, 0});
    expect_error(f.b, "非法 in-place 别名");
}

TEST(GraphIRNegative, UndefinedInput) {
    Fixture f;
    (void)f.b.alloc(8);           // slot 0
    (void)f.b.alloc(8);           // slot 1：既不写也不标为外部输入
    const int o = f.b.alloc(8);
    f.b.add_node(OpType::RMSNorm, {1}, {o}, NormAttrs{8, 1e-5f, nullptr});
    expect_error(f.b, "输入槽未定义");
}

TEST(GraphIRNegative, OutOfOrderRead) {
    Fixture f;
    const int x = f.b.alloc(8);
    const int y = f.b.alloc(8);
    const int o = f.b.alloc(8);
    f.b.mark_external_input(x);
    // node 0 先读 slot 1，node 1 才写它 → 前向引用（乱序）
    f.b.add_node(OpType::RMSNorm, {y}, {o}, NormAttrs{8, 1e-5f, nullptr});
    f.b.add_node(OpType::RMSNorm, {x}, {y}, NormAttrs{8, 1e-5f, nullptr});
    expect_error(f.b, "前向引用（乱序）");
}

TEST(GraphIRNegative, StateRefMissing) {
    Fixture f;
    const int x = f.b.alloc(8);
    const int o = f.b.alloc(8);
    f.b.mark_external_input(x);
    AttnAttrs a;
    a.NH = 2; a.NK = 2; a.HD = 4; a.half = 2; a.scale = 0.5f;
    // 输入槽容量按 AttnAttrs 校验：q=NH*2*HD=16，k/v=NK*HD=8，out=NH*HD=8
    const int q = f.b.alloc(16), k = f.b.alloc(8), v = f.b.alloc(8);
    (void)x; (void)o;
    f.b.add_node(OpType::AttentionDecode, {q, k, v}, {o}, a);
    // q/k/v 从未写入 → 先被"输入槽未定义"挡下；补齐外部输入声明以触达状态校验
    f.g.mark_external_input(q);
    f.g.mark_external_input(k);
    f.g.mark_external_input(v);
    expect_error(f.b, "StateRef kind 与 op 不符");
}

TEST(GraphIRNegative, StateRefDuplicateId) {
    Fixture f;
    const int q = f.b.alloc(16), k = f.b.alloc(8), v = f.b.alloc(8);
    const int o1 = f.b.alloc(8), o2 = f.b.alloc(8);
    for (int s : {q, k, v}) f.b.mark_external_input(s);
    AttnAttrs a;
    a.NH = 2; a.NK = 2; a.HD = 4; a.half = 2; a.scale = 0.5f;
    const StateRef st{7, StateKind::KVCache, 1024};
    f.b.add_node(OpType::AttentionDecode, {q, k, v}, {o1}, a, st);
    f.b.add_node(OpType::AttentionDecode, {q, k, v}, {o2}, a, st);
    expect_error(f.b, "StateRef id 重复");
}

TEST(GraphIRNegative, StateRefIdNotMonotone) {
    Fixture f;
    const int q = f.b.alloc(16), k = f.b.alloc(8), v = f.b.alloc(8);
    const int o1 = f.b.alloc(8), o2 = f.b.alloc(8);
    for (int s : {q, k, v}) f.b.mark_external_input(s);
    AttnAttrs a;
    a.NH = 2; a.NK = 2; a.HD = 4; a.half = 2; a.scale = 0.5f;
    f.b.add_node(OpType::AttentionDecode, {q, k, v}, {o1}, a,
                 StateRef{9, StateKind::KVCache, 1024});
    f.b.add_node(OpType::AttentionDecode, {q, k, v}, {o2}, a,
                 StateRef{3, StateKind::KVCache, 1024});
    expect_error(f.b, "StateRef id 未按拓扑序递增");
}

// ---- 扩展算子（OpType::Extension）的注册契约 -----------------------------
// 参数是不透明句柄：L1 只保证「非空 + 由描述符深拷贝」，不能允许节点
// 持有调用方的栈上指针（图活过构造作用域即悬空）。

struct ProbeParams {
    int n = 8;
};

std::shared_ptr<void> clone_probe(const void* p) {
    if (!p) return nullptr;
    return std::make_shared<ProbeParams>(*static_cast<const ProbeParams*>(p));
}

ExtensionOp probe_ext(bool with_clone) {
    ExtensionOp e;
    e.name   = "Probe";
    e.lower  = {duma::OpCode::RMSNORM};
    e.kernel = [](void*) { return true; };
    e.clone_params = with_clone ? clone_probe : nullptr;
    return e;
}

TEST(GraphIRNegative, ExtensionWithoutCloneParamsRejected) {
    // 缺 clone_params：节点只能存调用方指针，生命周期无人担保。
    Fixture f;
    const int x = f.b.alloc(8), o = f.b.alloc(8);
    f.b.mark_external_input(x);
    ExtensionOp e = probe_ext(false);
    ProbeParams p;
    f.b.add_extension(e, {x}, {o}, &p);
    expect_error(f.b, "clone_params");
}

TEST(GraphIRNegative, ExtensionNullParamsRejected) {
    // 参数为空：L3 的 check_shapes 会直接解引用，必须在 finalize 拦住。
    Fixture f;
    const int x = f.b.alloc(8), o = f.b.alloc(8);
    f.b.mark_external_input(x);
    ExtensionOp e = probe_ext(true);
    f.b.add_extension(e, {x}, {o}, nullptr);
    expect_error(f.b, "参数为空");
}

TEST(GraphIRPositive, ExtensionWithOwnedParamsFinalizes) {
    // 参数在栈上构造后立即销毁，图仍能 finalize + 稳定 dump 出注册名。
    Fixture f;
    const int x = f.b.alloc(8), o = f.b.alloc(8);
    f.b.mark_external_input(x);
    ExtensionOp e = probe_ext(true);
    {
        ProbeParams p;
        p.n = 8;
        f.b.add_extension(e, {x}, {o}, &p);
    }
    ASSERT_TRUE(f.b.finalize()) << f.b.error();
    ASSERT_EQ(f.g.num_nodes(), 1);
    const auto* attrs = std::get_if<ExtensionAttrs>(&f.g.nodes()[0].attrs);
    ASSERT_NE(attrs, nullptr);
    EXPECT_NE(attrs->params, nullptr);
    EXPECT_TRUE(attrs->owned != nullptr);
    EXPECT_STREQ(node_op_name(f.g.nodes()[0]), "Probe");
}

// ---- 正向用例 ------------------------------------------------------------

TEST(GraphIRPositive, ValidGraphFinalizes) {
    Fixture f;
    build_chain(f);
    ASSERT_TRUE(f.b.finalize()) << f.b.error();
    EXPECT_TRUE(f.b.error().empty());
    EXPECT_TRUE(f.g.finalized());
    EXPECT_EQ(f.g.num_nodes(), 4);
    EXPECT_EQ(f.g.pool().num_slots(), 5);
    ASSERT_EQ(f.b.topo().size(), 4u);
    for (size_t i = 0; i < f.b.topo().size(); ++i)
        EXPECT_EQ(f.b.topo()[i], i) << "构建顺序即拓扑序";
    // finalize() 不压缩槽位：物理槽位数 = 分配数
    EXPECT_EQ(f.g.pool().num_slots(), 5);
}

TEST(GraphIRPositive, TensorDescAndStableDump) {
    Fixture f;
    build_chain(f);
    ASSERT_TRUE(f.b.finalize()) << f.b.error();
    ASSERT_EQ(f.g.tensors().size(), 5u);
    EXPECT_EQ(f.g.tensors()[0].numel(), 8);
    EXPECT_EQ(f.g.tensors()[0].dtype, DType::F32);
    ASSERT_EQ(f.g.tensors()[0].stride.size(), 1u);
    EXPECT_EQ(f.g.tensors()[0].stride[0], 1);
    EXPECT_EQ(f.g.tensors()[0].slot, 0);
    const std::string d = f.g.dump();
    EXPECT_NE(d.find("# lhm graph dump v2\nnodes=4 slots=5 elems=36 bytes=144\n"),
              std::string::npos) << d;
    // v2 每行都必须带上状态声明与 attrs 明细两个投影列（v1 的盲区）
    EXPECT_NE(d.find("|devmask=0|st=-|a=p1=1"), std::string::npos) << d;
    EXPECT_EQ(d.find("|a=\n"), std::string::npos) << "attrs 投影不得为空列";
    EXPECT_NE(d.find("node 0|RMSNorm|in=0|out=1|w=-|w2=-|n=8|rows=0|cols=0"),
              std::string::npos) << d;
    EXPECT_NE(d.find("node 3|Gemv|in=3|out=4|w=4x8@0|w2=-|n=0|rows=4|cols=8"),
              std::string::npos) << d;
}

TEST(GraphIRPositive, LivenessReuseCompactsPhysicalSlots) {
    Fixture f;
    build_chain(f);
    ASSERT_TRUE(f.b.finalize(true)) << f.b.error();
    const int planned = (int)f.g.pool().num_slots();
    ASSERT_GT(planned, 0);
    EXPECT_LT(planned, 5) << "liveness 必须真的复用槽位";
    EXPECT_EQ(f.g.tensors().size(), (size_t)planned);
    // 节点引用必须全部落到压缩后的槽位范围内，且描述符与物理槽一致
    for (const auto& n : f.g.nodes()) {
        for (int s : n.inputs) {
            EXPECT_GE(s, 0);
            EXPECT_LT(s, planned);
            EXPECT_GE((int64_t)f.g.pool().size(s), 0);
        }
        for (int s : n.outputs) {
            EXPECT_GE(s, 0);
            EXPECT_LT(s, planned);
        }
    }
    EXPECT_NE(f.g.dump().find("slots=" + std::to_string(planned)),
              std::string::npos);
}

TEST(GraphIRPositive, NeutralCaptureLaunchAPI) {
    Fixture f;
    build_chain(f);
    ASSERT_TRUE(f.b.finalize()) << f.b.error();
    ProbeExecutor e;
    EXPECT_TRUE(f.g.capture(e));
    EXPECT_EQ(e.captured, 1);
    f.g.launch(e);
    EXPECT_EQ(e.launched, 1);
    e.supports = false;
    EXPECT_FALSE(f.g.capture(e));
    EXPECT_EQ(e.captured, 1);
}

TEST(GraphIRPositive, ClearRebuildsGraph) {
    Fixture f;
    build_chain(f);
    ASSERT_TRUE(f.b.finalize()) << f.b.error();
    f.g.clear();
    EXPECT_EQ(f.g.num_nodes(), 0);
    EXPECT_EQ(f.g.pool().num_slots(), 0);
    EXPECT_FALSE(f.g.finalized());
    build_chain(f);
    EXPECT_TRUE(f.b.finalize()) << f.b.error();
    EXPECT_EQ(f.g.num_nodes(), 4);
}
