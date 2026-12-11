// 量化 tiny fixture + 图 dump golden + CPU 为基准的跨后端数值一致性。
//
// 现有 tests/tiny_e2e/tiny.k.lmf 的行宽是 8/16，既过不了 find_wmat 的
// K-quant 行宽校验（256 倍数），也不满足 Metal gemv 的 cols & 255 == 0，
// 因此本文件在运行时生成一个 hidden=256 的 Q4_K/Q6_K 混合 tiny 模型，
// 真正覆盖量化 gemv 的 CPU / Metal 两条 kernel 路径。
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "duma/duma.h"
#include "duma/kernel_table.h"
#include "duma/metal_gemv.h"
#include "kernels/kernel_call.h"
#include "lmf/lmf.h"
#include "models/model.h"
#include "models/model_registry.h"
#include "models/qwen/qwen35.h"
#include "quant/quant.h"

using namespace lhm;
using namespace duma;
using quant::Type;

namespace {

constexpr int kH = 256, kNH = 2, kHD = 128, kNK = 2, kI = 256;
constexpr int kV = 32, kNV = 2, kNK2 = 2, kDK = 128, kDV = 128, kKW = 4;
constexpr int kC = 2 * kNK2 * kDK + kNV * kDV;  // fused conv channels = 768

std::string fixture_path() {
    return std::string(LHM_TEST_TMP_DIR) + "/tiny_quant_q4km.lmf";
}
std::string golden_path(const char* name) {
    return std::string(LHM_TEST_GOLDEN_DIR) + "/" + name;
}
std::string read_file(const std::string& p) {
    std::ifstream f(p);
    return std::string(std::istreambuf_iterator<char>(f),
                       std::istreambuf_iterator<char>());
}

float rnd() {
    static uint32_t seed = 987654321u;
    seed = seed * 1664525u + 1013904223u;
    return ((seed >> 8) & 0xffff) / 65535.0f - 0.5f;
}

void add_kv_int(LmfWriter& w, const char* k, int64_t v) {
    LmfKV kv;
    kv.key = k; kv.type = LmfKVType::INT; kv.i = v;
    w.add_kv(kv);
}

// t == nullptr 写 f32，否则写对应 K-quant 类型。
void add_tensor(LmfWriter& w, const std::string& name,
                std::vector<int64_t> dims, const Type* t) {
    int64_t n = 1;
    for (auto d : dims) n *= d;
    std::vector<float> v((size_t)n);
    for (auto& x : v) x = rnd();
    if (!t) {
        w.add_tensor(name, dims, 0, v.data(), (uint64_t)(n * sizeof(float)));
        return;
    }
    const uint64_t bytes = quant::nbytes(*t, (uint64_t)n);
    std::vector<uint8_t> buf((size_t)bytes, 0);
    quant::quantize_f32(*t, v.data(), (uint64_t)n, buf.data());
    w.add_tensor(name, dims, (uint32_t)*t, buf.data(), bytes);
}

const Type kQ4 = Type::Q4_K;
const Type kQ6 = Type::Q6_K;

// 与 qwen35.cpp::load_weights 的张量命名一致；q4_k_m 混合策略：
// down_proj / v_proj 用 Q6_K，其余大矩阵用 Q4_K，小张量保持 f32。
void write_quant_tiny(const std::string& path) {
    LmfWriter w;
    w.open(path);
    LmfKV arch;
    arch.key = "arch"; arch.type = LmfKVType::STRING; arch.s = "qwen3.5";
    w.add_kv(arch);
    LmfKV mt;
    mt.key = "model.model_type"; mt.type = LmfKVType::STRING; mt.s = "qwen3_5";
    w.add_kv(mt);
    add_kv_int(w, "model.hidden_size", kH);
    add_kv_int(w, "model.num_hidden_layers", 2);
    add_kv_int(w, "model.num_attention_heads", kNH);
    add_kv_int(w, "model.num_key_value_heads", kNK);
    add_kv_int(w, "model.intermediate_size", kI);
    add_kv_int(w, "model.vocab_size", kV);
    add_kv_int(w, "model.max_position_embeddings", 64);
    add_kv_int(w, "model.tie_word_embeddings", 0);
    add_kv_int(w, "model.linear_attention_layer_interval", 2);
    add_kv_int(w, "model.linear_num_value_heads", kNV);
    add_kv_int(w, "model.linear_num_key_heads", kNK2);
    add_kv_int(w, "model.linear_key_dim", kDK);
    add_kv_int(w, "model.linear_value_dim", kDV);

    add_tensor(w, "model.embed_tokens.weight", {kV, kH}, &kQ4);
    add_tensor(w, "model.norm.weight", {kH}, nullptr);
    add_tensor(w, "lm_head.weight", {kV, kH}, &kQ4);

    const std::string d = "model.layers.0.linear_attn.";
    add_tensor(w, d + "in_proj_qkv.weight", {kC, kH}, &kQ4);
    add_tensor(w, d + "in_proj_z.weight", {kNV * kDV, kH}, &kQ4);
    add_tensor(w, d + "in_proj_a.weight", {kNV, kH}, &kQ4);
    add_tensor(w, d + "in_proj_b.weight", {kNV, kH}, &kQ4);
    add_tensor(w, d + "out_proj.weight", {kH, kNV * kDV}, &kQ4);
    add_tensor(w, d + "conv1d.weight", {kC, 1, kKW}, nullptr);
    add_tensor(w, d + "norm.weight", {kDV}, nullptr);
    add_tensor(w, d + "A_log", {kNV}, nullptr);
    add_tensor(w, d + "dt_bias", {kNV}, nullptr);

    const std::string a = "model.layers.1.self_attn.";
    add_tensor(w, a + "q_proj.weight", {kNH * 2 * kHD, kH}, &kQ4);
    add_tensor(w, a + "k_proj.weight", {kNK * kHD, kH}, &kQ4);
    add_tensor(w, a + "v_proj.weight", {kNK * kHD, kH}, &kQ6);
    add_tensor(w, a + "o_proj.weight", {kH, kNH * kHD}, &kQ4);
    add_tensor(w, a + "q_norm.weight", {kHD}, nullptr);
    add_tensor(w, a + "k_norm.weight", {kHD}, nullptr);

    for (int li = 0; li < 2; ++li) {
        const std::string p = "model.layers." + std::to_string(li) + ".";
        add_tensor(w, p + "mlp.gate_proj.weight", {kI, kH}, &kQ4);
        add_tensor(w, p + "mlp.up_proj.weight", {kI, kH}, &kQ4);
        add_tensor(w, p + "mlp.down_proj.weight", {kH, kI}, &kQ6);
        add_tensor(w, p + "input_layernorm.weight", {kH}, nullptr);
        add_tensor(w, p + "post_attention_layernorm.weight", {kH}, nullptr);
    }
    w.close();
}

struct Loaded {
    std::unique_ptr<LmfReader> lmf;
    std::unique_ptr<Model> model;
    Qwen35* q = nullptr;
};

Loaded load(const std::string& path, const char* backend) {
    Loaded r;
    r.lmf = std::make_unique<LmfReader>();
    r.lmf->open(path);
    r.model = ModelRegistry::instance().create(parse_arch(*r.lmf));
    if (!r.model) return r;
    const ModelConfig cfg = r.model->parse_config(*r.lmf);
    // Context 必须活到 load_weights 之后：Qwen35::init 读取 backend_name
    static std::vector<std::unique_ptr<Context>> keep;
    auto ctx = std::make_unique<Context>(backend);
    Context* cp = ctx.get();
    keep.push_back(std::move(ctx));
    if (!r.model->init(cfg, *cp)) return r;
    if (!r.model->load_weights(*r.lmf)) return r;
    r.q = dynamic_cast<Qwen35*>(r.model.get());
    return r;
}

std::vector<float> run_sequence(Model& m, Qwen35& q) {
    q.reset_state();
    const std::vector<int> prefill = {1, 2, 3};
    (void)m.forward(prefill, 0);
    auto a = m.forward({5}, 3);
    auto b = m.forward({7}, 4);
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

void expect_close(const std::vector<float>& ref,
                  const std::vector<float>& got, float rel) {
    ASSERT_EQ(ref.size(), got.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got[i])) << "idx " << i;
        const float tol = rel * std::max(1.f, std::fabs(ref[i]));
        EXPECT_NEAR(ref[i], got[i], tol) << "logit idx " << i;
    }
}

} // namespace

// 图 dump 冻结：f32 tiny 必须与 golden 逐行一致。
TEST(GraphGolden, TinyF32DumpMatches) {
    Loaded c = load(std::string(LHM_TEST_FIXTURE_DIR) + "/tiny.lmf", "cpu");
    ASSERT_TRUE(c.q != nullptr);
    ASSERT_TRUE(c.q->graph_exec());
    const std::string want = read_file(golden_path("graph_tiny_f32.txt"));
    ASSERT_FALSE(want.empty()) << "golden 缺失";
    EXPECT_EQ(want, c.q->decode_graph().dump());
    c.lmf->close();
}

// 量化 tiny 能真正被加载并建图（且图结构与 f32 tiny 同构，行列按 fixture 变化）。
TEST(GraphGolden, QuantTinyDumpMatches) {
    const std::string path = fixture_path();
    write_quant_tiny(path);
    Loaded c = load(path, "cpu");
    ASSERT_TRUE(c.q != nullptr) << "量化 tiny 加载失败";
    ASSERT_TRUE(c.q->graph_exec());
    const std::string want = read_file(golden_path("graph_tiny_quant_q4km.txt"));
    ASSERT_FALSE(want.empty()) << "golden 缺失";
    EXPECT_EQ(want, c.q->decode_graph().dump());
    c.lmf->close();
}

// CPU 为 golden 的跨后端数值一致性；Metal gemv 开关必须真的打开。
TEST(BackendGolden, MetalGraphMatchesCpu) {
    if (!metal::gemv_supported()) GTEST_SKIP() << "metal backend 不可用";
    const std::string path = fixture_path();
    if (!std::ifstream(path).good()) write_quant_tiny(path);
    Loaded cpu = load(path, "cpu");
    Loaded mtl = load(path, "metal");
    ASSERT_TRUE(cpu.q != nullptr);
    ASSERT_TRUE(mtl.q != nullptr);
    ASSERT_TRUE(mtl.q->metal_gemv_active()) << "Metal gemv 未启用（fixture 未覆盖 GPU kernel）";
    const auto ref = run_sequence(*cpu.model, *cpu.q);
    const auto got = run_sequence(*mtl.model, *mtl.q);
    ASSERT_EQ(ref.size(), (size_t)2 * kV);
    expect_close(ref, got, 2e-3f);
    cpu.lmf->close();
    mtl.lmf->close();
}

// 直接给 Metal gemv kernel 一个 CPU golden（Q4_K / Q6_K 各一块）。
TEST(BackendGolden, MetalGemvKernelMatchesCpu) {
    if (!metal::gemv_supported()) GTEST_SKIP() << "metal backend 不可用";
    const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    const size_t cols = 256, rows = 2;
    const size_t wbytes = (size_t)quant::nbytes(Type::Q6_K, cols * rows);
    // w / x / y 各占独立页，整块一次注册为共享内存
    const size_t total = 3 * ps;
    void* base = nullptr;
    ASSERT_EQ(0, posix_memalign(&base, ps, total));
    ASSERT_TRUE(metal::register_shared(base, total)) << "共享内存注册失败";
    uint8_t* wbuf = (uint8_t*)base;
    float* x = (float*)((uint8_t*)base + ps);
    float* y = (float*)((uint8_t*)base + 2 * ps);

    for (size_t i = 0; i < cols; ++i) x[i] = rnd();
    std::vector<float> src(cols * rows);
    for (auto& v : src) v = rnd();

    for (Type t : {Type::Q4_K, Type::Q6_K}) {
        std::memset(wbuf, 0, wbytes);
        quant::quantize_f32(t, src.data(), cols * rows, wbuf);
        std::vector<float> deq(cols * rows);
        quant::dequant_f32(t, wbuf, cols * rows, deq.data());
        const bool ok = (t == Type::Q4_K)
            ? metal::gemv_q4k(wbuf, x, y, (uint32_t)rows, (uint32_t)cols)
            : metal::gemv_q6k(wbuf, x, y, (uint32_t)rows, (uint32_t)cols);
        ASSERT_TRUE(ok) << quant::name(t) << " kernel 未执行";
        for (size_t r = 0; r < rows; ++r) {
            float ref = 0.f;
            for (size_t i = 0; i < cols; ++i)
                ref += deq[r * cols + i] * x[i];
            EXPECT_NEAR(ref, y[r], 2e-2f * std::max(1.f, std::fabs(ref)))
                << quant::name(t) << " row " << r;
        }
    }
    metal::unregister_shared(base);
    std::free(base);
}

// KernelTable 是唯一派发源，必须覆盖 9 OpType × 3 后端。
TEST(KernelTable, CoversAllOpsAndBackends) {
    const duma::KernelTable& t = duma::KernelTable::instance();
    EXPECT_EQ(t.size(), 27u) << "9 OpType x 3 backends";
    const OpType ops[] = {
        OpType::RMSNorm, OpType::ResidualAdd, OpType::Gemv, OpType::Gemv2,
        OpType::Gemm, OpType::AttentionDecode, OpType::DeltaNetStep,
        OpType::SwiGLU, OpType::LMHead,
    };
    for (auto op : ops) {
        for (auto bk : {duma::BackendKind::Cpu, duma::BackendKind::Metal,
                        duma::BackendKind::Cuda}) {
            const duma::KernelEntry* e =
                t.get(lhm::kernels::op_id(op), bk);
            ASSERT_NE(e, nullptr) << lhm::op_name(op) << " backend "
                                  << (int)bk;
            ASSERT_NE(e->fn, nullptr);
            EXPECT_STREQ(e->name, lhm::op_name(op));
            EXPECT_EQ(e->cap.device_backed,
                      bk == duma::BackendKind::Cuda);
            EXPECT_EQ(e->cap.graph_capture,
                      bk == duma::BackendKind::Cuda);
        }
    }
    EXPECT_EQ(t.get(63, duma::BackendKind::Cpu), nullptr)
        << "未注册 op 不得静默兜底";
}

// 执行计划在 load 期冻结：按节点顺序解析，切换后端会重建，缺 kernel 直接失败。
TEST(KernelTable, PlanFreezesNodesInOrder) {
    ComputeGraph g;
    g.add_node(OpType::RMSNorm, {0}, {1}, NormAttrs{});
    g.add_node(OpType::SwiGLU, {1}, {1}, ElemAttrs{});
    lhm::kernels::Plan plan;
    ASSERT_TRUE(plan.build(g, duma::BackendKind::Cpu));
    ASSERT_EQ(plan.size(), 2u);
    EXPECT_STREQ(plan.at(0).name, "RMSNorm");
    EXPECT_STREQ(plan.at(1).name, "SwiGLU");
    ASSERT_TRUE(plan.build(g, duma::BackendKind::Cuda));
    EXPECT_TRUE(plan.at(0).cap.device_backed);
    EXPECT_EQ(plan.at(0).fn,
              duma::KernelTable::instance()
                  .get(lhm::kernels::op_id(OpType::RMSNorm),
                       duma::BackendKind::Cuda)->fn);

    ComputeGraph bad;
    bad.add_node(static_cast<OpType>(63), {}, {}, ElemAttrs{});
    lhm::kernels::Plan missing;
    EXPECT_FALSE(missing.build(bad, duma::BackendKind::Cpu));
}
