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

#include "duma/cuda_gemv.h"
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

// golden 比对/刷新：默认逐字节比对；设置 LHM_UPDATE_GOLDEN=1 时改为写盘
// （golden 维护入口，dump 格式升级后用它重新冻结，避免手抄）。
void expect_golden(const char* name, const std::string& got) {
    const std::string p = golden_path(name);
    if (std::getenv("LHM_UPDATE_GOLDEN")) {
        std::ofstream out(p, std::ios::binary);
        out.write(got.data(), (std::streamsize)got.size());
        return;
    }
    const std::string want = read_file(p);
    ASSERT_FALSE(want.empty()) << "golden 缺失: " << p;
    EXPECT_EQ(want, got) << "golden 不一致: " << p;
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
    if (!r.model->init(cfg, backend)) return r;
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

struct AnyLoaded {
    std::unique_ptr<LmfReader> lmf;
    std::unique_ptr<Model> model;
};

AnyLoaded load_any(const std::string& path, const char* backend) {
    AnyLoaded r;
    r.lmf = std::make_unique<LmfReader>();
    r.lmf->open(path);
    r.model = ModelRegistry::instance().create(parse_arch(*r.lmf));
    if (!r.model) return r;
    const ModelConfig cfg = r.model->parse_config(*r.lmf);
    if (!r.model->init(cfg, backend)) { r.model.reset(); return r; }
    if (!r.model->load_weights(*r.lmf)) { r.model.reset(); return r; }
    return r;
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
    expect_golden("graph_tiny_f32.txt", c.q->decode_graph().dump());
    c.lmf->close();
}

// 量化 tiny 能真正被加载并建图（且图结构与 f32 tiny 同构，行列按 fixture 变化）。
TEST(GraphGolden, QuantTinyDumpMatches) {
    const std::string path = fixture_path();
    write_quant_tiny(path);
    Loaded c = load(path, "cpu");
    ASSERT_TRUE(c.q != nullptr) << "量化 tiny 加载失败";
    ASSERT_TRUE(c.q->graph_exec());
    expect_golden("graph_tiny_quant_q4km.txt", c.q->decode_graph().dump());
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

// 直接给 Metal gemv/gemv2 kernel 一个 CPU golden（覆盖 f16 + 全部量化 dtype）。
TEST(BackendGolden, MetalGemvKernelMatchesCpu) {
    if (!metal::gemv_supported()) GTEST_SKIP() << "metal backend 不可用";
    const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    const size_t cols = 256, rows = 2;
    // f16 / Q8_0 / Q4_0 / Q2_K..Q8_K 的最大块字节数（Q8_K = 258B/256 元素）
    const size_t wbytes = (size_t)quant::nbytes(Type::Q8_K, cols * rows);
    // w1 / w2 / x / y1 / y2 各占独立页，整块一次注册为共享内存
    const size_t total = 5 * ps;
    void* base = nullptr;
    ASSERT_EQ(0, posix_memalign(&base, ps, total));
    ASSERT_TRUE(metal::register_shared(base, total)) << "共享内存注册失败";
    uint8_t* w1buf = (uint8_t*)base;
    uint8_t* w2buf = (uint8_t*)base + ps;
    float* x  = (float*)((uint8_t*)base + 2 * ps);
    float* y1 = (float*)((uint8_t*)base + 3 * ps);
    float* y2 = (float*)((uint8_t*)base + 4 * ps);

    for (size_t i = 0; i < cols; ++i) x[i] = rnd();
    std::vector<float> src(cols * rows), src2(cols * rows);
    for (auto& v : src)  v = rnd();
    for (auto& v : src2) v = rnd();

    for (Type t : {Type::F16, Type::Q8_0, Type::Q4_0, Type::Q2_K,
                   Type::Q3_K, Type::Q4_K, Type::Q5_K, Type::Q6_K,
                   Type::Q8_K}) {
        std::memset(w1buf, 0, ps);
        std::memset(w2buf, 0, ps);
        quant::quantize_f32(t, src.data(), cols * rows, w1buf);
        quant::quantize_f32(t, src2.data(), cols * rows, w2buf);
        std::vector<float> deq(cols * rows), deq2(cols * rows);
        quant::dequant_f32(t, w1buf, cols * rows, deq.data());
        quant::dequant_f32(t, w2buf, cols * rows, deq2.data());
        const uint32_t dt = (uint32_t)t;
        ASSERT_TRUE(metal::gemv_dtype(dt, w1buf, x, y1,
                                      (uint32_t)rows, (uint32_t)cols))
            << quant::name(t) << " gemv kernel 未执行";
        std::vector<float> g1(rows);
        for (size_t r = 0; r < rows; ++r) g1[r] = y1[r];
        ASSERT_TRUE(metal::gemv2_dtype(dt, w1buf, w2buf, x, y1, y2,
                                       (uint32_t)rows, (uint32_t)cols))
            << quant::name(t) << " gemv2 kernel 未执行";
        for (size_t r = 0; r < rows; ++r) {
            float ref1 = 0.f, ref2 = 0.f;
            for (size_t i = 0; i < cols; ++i) {
                ref1 += deq[r * cols + i] * x[i];
                ref2 += deq2[r * cols + i] * x[i];
            }
            const float tol1 = 2e-2f * std::max(1.f, std::fabs(ref1));
            const float tol2 = 2e-2f * std::max(1.f, std::fabs(ref2));
            EXPECT_NEAR(ref1, g1[r], tol1) << quant::name(t) << " row " << r;
            EXPECT_NEAR(ref1, y1[r], tol1) << quant::name(t) << " gemv2-1 row " << r;
            EXPECT_NEAR(ref2, y2[r], tol2) << quant::name(t) << " gemv2-2 row " << r;
        }
    }
    metal::unregister_shared(base);
    std::free(base);
}

// 分段注册的跨段权重：分段上限小于注册区间时，跨段大张量（如 lm_head）
// 必须按请求区间单独绑定，gemv 结果与 CPU 参考一致（否则越界读 → 损坏）。
TEST(BackendGolden, MetalSegmentedBufferCrossingGemvMatchesCpu) {
    if (!metal::gemv_supported()) GTEST_SKIP() << "metal backend 不可用";
    const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    const uint32_t rows = 4, cols = 256;
    // 把分段上限压到 2 页，制造分段边界
    const std::string chunk = std::to_string(2 * ps);
    setenv("LHM_METAL_CHUNK_BYTES", chunk.c_str(), 1);
    const size_t total = 8 * ps;
    void* base = nullptr;
    ASSERT_EQ(0, posix_memalign(&base, ps, total));
    ASSERT_TRUE(metal::register_shared(base, total)) << "共享内存注册失败";
    unsetenv("LHM_METAL_CHUNK_BYTES");

    // 权重起点落在第 2 页尾部、跨过 2 页边界（Q4_K 每行 138B）
    uint8_t* w = (uint8_t*)base + 2 * ps - 200;
    const size_t wbytes = (size_t)rows * (cols >> 8) * 138;
    ASSERT_GT(wbytes, (size_t)200);
    float* x = (float*)((uint8_t*)base + 4 * ps);
    float* y = (float*)((uint8_t*)base + 5 * ps);
    for (size_t i = 0; i < cols; ++i) x[i] = rnd();
    std::vector<float> src((size_t)rows * cols);
    for (auto& v : src) v = rnd();
    quant::quantize_f32(Type::Q4_K, src.data(), (int)((size_t)rows * cols), w);
    std::vector<float> deq((size_t)rows * cols);
    quant::dequant_f32(Type::Q4_K, w, (int)((size_t)rows * cols), deq.data());

    ASSERT_TRUE(metal::gemv_dtype((uint32_t)Type::Q4_K, w, x, y, rows, cols))
        << "跨段权重 gemv 未执行";
    for (uint32_t r = 0; r < rows; ++r) {
        float ref = 0.f;
        for (uint32_t i = 0; i < cols; ++i) ref += deq[r * cols + i] * x[i];
        const float tol = 2e-2f * std::max(1.f, std::fabs(ref));
        EXPECT_NEAR(ref, y[r], tol) << "segment-crossing row " << r;
    }
    metal::unregister_shared(base);
    std::free(base);
}

// 直接给 CUDA gemv/gemv2/gemm kernel 一个 CPU golden（覆盖 f16 + 全部
// 量化 dtype）：CUDA 设备端量化投影必须与 CPU 参考逐行数值一致。
TEST(BackendGolden, CudaGemvKernelMatchesCpu) {
    if (!cuda::gemv_supported()) GTEST_SKIP() << "cuda backend 不可用";
    const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    const size_t cols = 256, rows = 2;
    // w1 / w2 / x(gemm X) / y1(gemm Y) / y2 各占独立页，整块一次注册上传。
    const size_t total = 5 * ps;
    void* base = nullptr;
    ASSERT_EQ(0, posix_memalign(&base, ps, total));
    uint8_t* w1buf = (uint8_t*)base;
    uint8_t* w2buf = (uint8_t*)base + ps;
    float* x  = (float*)((uint8_t*)base + 2 * ps);
    float* y1 = (float*)((uint8_t*)base + 3 * ps);
    float* y2 = (float*)((uint8_t*)base + 4 * ps);

    // gemm 批量（n=3）：X 复用 x 页（3*cols*4B = 3KB < 4KB）。
    constexpr int kN = 3;
    std::vector<float> X(kN * cols);
    for (auto& v : X) v = rnd();
    std::vector<float> src(cols * rows), src2(cols * rows);
    for (auto& v : src)  v = rnd();
    for (auto& v : src2) v = rnd();

    for (Type t : {Type::F16, Type::Q8_0, Type::Q4_0, Type::Q2_K,
                   Type::Q3_K, Type::Q4_K, Type::Q5_K, Type::Q6_K,
                   Type::Q8_K}) {
        std::memset(w1buf, 0, ps);
        std::memset(w2buf, 0, ps);
        quant::quantize_f32(t, src.data(), cols * rows, w1buf);
        quant::quantize_f32(t, src2.data(), cols * rows, w2buf);
        std::vector<float> deq(cols * rows), deq2(cols * rows);
        quant::dequant_f32(t, w1buf, cols * rows, deq.data());
        quant::dequant_f32(t, w2buf, cols * rows, deq2.data());
        // 每轮重新上传（寄存的是注册时刻的权重副本，量化数据变了必须重传）。
        ASSERT_TRUE(cuda::register_weights(base, total))
            << quant::name(t) << " CUDA 权重上传失败";
        const uint32_t dt = (uint32_t)t;
        // gemv（x 前 cols 个元素）
        ASSERT_TRUE(cuda::gemv(dt, w1buf, X.data(), y1,
                               (uint32_t)rows, (uint32_t)cols))
            << quant::name(t) << " cuda gemv 未执行";
        for (size_t r = 0; r < rows; ++r) {
            float ref1 = 0.f;
            for (size_t i = 0; i < cols; ++i) ref1 += deq[r * cols + i] * X[i];
            const float tol = 2e-2f * std::max(1.f, std::fabs(ref1));
            EXPECT_NEAR(ref1, y1[r], tol) << quant::name(t) << " row " << r;
        }
        // gemv2（融合双矩阵）
        ASSERT_TRUE(cuda::gemv2(dt, w1buf, w2buf, X.data(), y1, y2,
                                (uint32_t)rows, (uint32_t)cols))
            << quant::name(t) << " cuda gemv2 未执行";
        for (size_t r = 0; r < rows; ++r) {
            float ref1 = 0.f, ref2 = 0.f;
            for (size_t i = 0; i < cols; ++i) {
                ref1 += deq[r * cols + i] * X[i];
                ref2 += deq2[r * cols + i] * X[i];
            }
            const float tol1 = 2e-2f * std::max(1.f, std::fabs(ref1));
            const float tol2 = 2e-2f * std::max(1.f, std::fabs(ref2));
            EXPECT_NEAR(ref1, y1[r], tol1) << quant::name(t) << " gemv2-1 row " << r;
            EXPECT_NEAR(ref2, y2[r], tol2) << quant::name(t) << " gemv2-2 row " << r;
        }
        // gemm（批量 n=3，一次反量化服务多 token）
        std::vector<float> Y(kN * rows, 0.f);
        ASSERT_TRUE(cuda::gemm(dt, w1buf, X.data(), kN, Y.data(),
                               (uint32_t)rows, (uint32_t)cols))
            << quant::name(t) << " cuda gemm 未执行";
        for (int n = 0; n < kN; ++n) {
            for (size_t r = 0; r < rows; ++r) {
                float ref = 0.f;
                for (size_t i = 0; i < cols; ++i)
                    ref += deq[r * cols + i] * X[(size_t)n * cols + i];
                const float tol = 2e-2f * std::max(1.f, std::fabs(ref));
                EXPECT_NEAR(ref, Y[(size_t)n * rows + r], tol)
                    << quant::name(t) << " gemm token " << n << " row " << r;
            }
        }
        cuda::unregister_weights(base);
    }
    std::free(base);
}

// 跨后端数值一致性（CUDA）：Qwen3.5 设备图执行（CUDA 9 个设备 kernel +
// 状态驻显存 + 整图 capture/launch）与 CPU golden 对比。
TEST(BackendGolden, CudaGraphMatchesCpu) {
    if (!cuda::gemv_supported()) GTEST_SKIP() << "cuda backend 不可用";
    const std::string path = fixture_path();
    if (!std::ifstream(path).good()) write_quant_tiny(path);
    Loaded cpu = load(path, "cpu");
    Loaded cud = load(path, "cuda");
    ASSERT_TRUE(cpu.q != nullptr);
    ASSERT_TRUE(cud.q != nullptr) << "CUDA 设备图加载失败";
    ASSERT_TRUE(cud.q->cuda_graph_active()) << "CUDA 设备执行器未就绪（落回 host？）";
    const auto ref = run_sequence(*cpu.model, *cpu.q);
    const auto got = run_sequence(*cud.model, *cud.q);
    ASSERT_EQ(ref.size(), (size_t)2 * kV);
    for (float x : got) ASSERT_TRUE(std::isfinite(x));
    expect_close(ref, got, 2e-2f);
    cpu.lmf->close();
    cud.lmf->close();
}

// 跨后端数值一致性（CUDA）：Gemma4 设备图（混合 sliding/full +
// 异构 head_dim + YOCO 共享 KV + PLE + GeGLU + softcap）与 CPU golden 对比。
TEST(BackendGolden, CudaGemma4MatchesCpu) {
    if (!cuda::gemv_supported()) GTEST_SKIP() << "cuda backend 不可用";
    const std::string path =
        std::string(LHM_TEST_FIXTURE_DIR) + "/tiny_gemma4.lmf";
    AnyLoaded cpu = load_any(path, "cpu");
    AnyLoaded cud = load_any(path, "cuda");
    ASSERT_TRUE(cpu.model != nullptr);
    ASSERT_TRUE(cud.model != nullptr) << "Gemma4 CUDA 设备图加载失败";
    ASSERT_TRUE(cud.model->has_device_executor());
    auto run = [](Model& m) {
        m.reset_state();
        (void)m.forward({1, 2, 3}, 0);
        auto a = m.forward({5}, 3);
        auto b = m.forward({7}, 4);
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    const auto ref = run(*cpu.model);
    const auto got = run(*cud.model);
    ASSERT_FALSE(ref.empty());
    expect_close(ref, got, 2e-2f);
    cpu.lmf->close();
    cud.lmf->close();
}

// KernelTable 是唯一派发源：Cpu/Metal 必须覆盖全部 OpType；Cuda 只覆盖
// 已下沉到设备端的算子（其余 8 个图化专用算子在 CUDA 上无 kernel，
// 计划生成期显式失败，绝不静默回退 host）。
TEST(KernelTable, CoversAllOpsAndBackends) {
    const duma::KernelTable& t = duma::KernelTable::instance();
    const OpType cuda_ops[] = {
        OpType::RMSNorm, OpType::ResidualAdd, OpType::Gemv, OpType::Gemv2,
        OpType::Gemm, OpType::AttentionDecode, OpType::DeltaNetStep,
        OpType::SwiGLU, OpType::LMHead, OpType::GeGLU, OpType::Scale,
        OpType::Extension,
    };
    int registered = 0;
    for (int i = 0; i < (int)lhm::kOpTypeCount; ++i) {
        const auto op = (OpType)i;
        for (auto bk : {duma::BackendKind::Cpu, duma::BackendKind::Metal}) {
            const duma::KernelEntry* e =
                t.get(lhm::kernels::op_id(op), bk);
            ASSERT_NE(e, nullptr) << lhm::op_name(op) << " backend "
                                  << (int)bk;
            ASSERT_NE(e->fn, nullptr);
            ++registered;
        }
    }
    EXPECT_EQ(registered, (int)lhm::kOpTypeCount * 2)
        << "全部 OpType x {Cpu, Metal}";
    int cuda_registered = 0;
    for (auto op : cuda_ops) {
        const duma::KernelEntry* e = t.get(lhm::kernels::op_id(op),
                                           duma::BackendKind::Cuda);
        ASSERT_NE(e, nullptr) << lhm::op_name(op) << " cuda";
        ASSERT_NE(e->fn, nullptr);
        ++cuda_registered;
    }
    EXPECT_EQ(cuda_registered, 12) << "设备端已下沉的 11 个通用算子 + "
                                      "Extension trampoline";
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
    ASSERT_TRUE(plan.build(g, duma::BackendKind::Cuda));
    EXPECT_EQ(plan.at(0).fn,
              duma::KernelTable::instance()
                  .get(lhm::kernels::op_id(OpType::RMSNorm),
                       duma::BackendKind::Cuda)->fn);

    ComputeGraph bad;
    bad.add_node(static_cast<OpType>(63), {}, {}, ElemAttrs{});
    lhm::kernels::Plan missing;
    EXPECT_FALSE(missing.build(bad, duma::BackendKind::Cpu));
}

// 幂等键必须包含图结构版本：只比节点数会把"节点数不变但换算子"的图
// 当成同一张图，沿用旧 KernelEntry 静默跑错内核。
TEST(KernelTable, PlanRebuildsOnGraphMutation) {
    const auto* norm = duma::KernelTable::instance().get(
        lhm::kernels::op_id(OpType::RMSNorm), duma::BackendKind::Cpu);
    const auto* swiglu = duma::KernelTable::instance().get(
        lhm::kernels::op_id(OpType::SwiGLU), duma::BackendKind::Cpu);
    ASSERT_NE(norm, nullptr);
    ASSERT_NE(swiglu, nullptr);

    ComputeGraph g;
    g.add_node(OpType::RMSNorm, {0}, {1}, NormAttrs{});
    const uint64_t v0 = g.version();
    lhm::kernels::Plan plan;
    ASSERT_TRUE(plan.build(g, duma::BackendKind::Cpu));
    ASSERT_EQ(plan.size(), 1u);
    EXPECT_EQ(plan.at(0).fn, norm->fn);

    // 同一张图重复 build：命中幂等，返回 true 且不重建。
    EXPECT_EQ(g.version(), v0);
    ASSERT_TRUE(plan.build(g, duma::BackendKind::Cpu));
    EXPECT_EQ(plan.at(0).fn, norm->fn);

    // 换成一个节点数相同、算子不同的图：必须重建。
    g.clear();
    EXPECT_GT(g.version(), v0);
    g.add_node(OpType::SwiGLU, {0}, {1}, ElemAttrs{});
    ASSERT_TRUE(plan.build(g, duma::BackendKind::Cpu));
    ASSERT_EQ(plan.size(), 1u);
    EXPECT_EQ(plan.at(0).fn, swiglu->fn)
        << "结构变了仍复用旧 kernel：幂等键漏了版本号";
}

// 端到端批量 prefill（Metal）：量化 tiny 上长度 > kBatchMinPrefix 的 prompt
// 走批量层栈图（half-MMA 批量 GEMM + 批量设备注意力/DeltaNet + Gemm/Extension
// 不打断批处理），与 CPU 批量路径 logits 一致。
TEST(BackendGolden, MetalBatchPrefillMatchesCpu) {
    if (!metal::gemv_supported()) GTEST_SKIP() << "metal backend 不可用";
    const std::string path = fixture_path();
    if (!std::ifstream(path).good()) write_quant_tiny(path);
    Loaded cpu = load(path, "cpu");
    Loaded mtl = load(path, "metal");
    ASSERT_TRUE(cpu.q != nullptr);
    ASSERT_TRUE(mtl.q != nullptr);
    ASSERT_TRUE(mtl.q->metal_gemv_active());
    std::vector<int> prompt;
    for (int i = 0; i < 12; ++i) prompt.push_back((i * 7 + 1) % kV);
    cpu.q->reset_state();
    const auto ref = cpu.model->forward(prompt, 0);
    mtl.q->reset_state();
    const auto got = mtl.model->forward(prompt, 0);
    ASSERT_EQ(ref.size(), (size_t)kV);
    expect_close(ref, got, 5e-3f);
    cpu.lmf->close();
    mtl.lmf->close();
}

// ---------------------------------------------------------------------------
// P0 回归：Metal gemv 自适应线程组（大列宽 / 奇数行）、批量 prefill 设备
// 注意力与批量 DeltaNet 必须与逐 token 路径一致。
// ---------------------------------------------------------------------------
TEST(BackendGolden, MetalGemvKernelLargeColsMatchesCpu) {
    if (!metal::gemv_supported()) GTEST_SKIP() << "metal backend 不可用";
    const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    struct Shape { uint32_t rows, cols; };
    for (Shape sh : {Shape{5, 2560}, Shape{3, 1024}, Shape{2, 512}}) {
        const uint32_t rows = sh.rows, cols = sh.cols;
        auto roundp = [&](size_t b) { return ((b + ps - 1) / ps) * ps; };
        const size_t region = roundp(
            (size_t)quant::nbytes(Type::Q8_K, (uint64_t)rows * cols));
        const size_t xbytes = roundp((size_t)cols * 4);
        const size_t ybytes = roundp((size_t)rows * 4);
        const size_t total = 2 * region + xbytes + 2 * ybytes;
        void* base = nullptr;
        ASSERT_EQ(0, posix_memalign(&base, ps, total));
        std::memset(base, 0, total);
        uint8_t* w1buf = (uint8_t*)base;
        uint8_t* w2buf = w1buf + region;
        float* x = (float*)(w2buf + region);
        float* y1 = (float*)((uint8_t*)x + xbytes);
        float* y2 = (float*)((uint8_t*)y1 + ybytes);
        ASSERT_TRUE(metal::register_shared(base, total)) << "共享内存注册失败";
        for (uint32_t i = 0; i < cols; ++i) x[i] = rnd() * 2.f;
        std::vector<float> src((size_t)rows * cols);
        for (auto& v : src) v = rnd();
        for (Type t : {Type::F16, Type::Q8_0, Type::Q4_0, Type::Q2_K,
                       Type::Q3_K, Type::Q4_K, Type::Q5_K, Type::Q6_K,
                       Type::Q8_K}) {
            const size_t nb = (size_t)quant::nbytes(t, (uint64_t)rows * cols);
            std::memset(w1buf, 0, region);
            std::memset(w2buf, 0, region);
            quant::quantize_f32(t, src.data(), cols * rows, w1buf);
            // 第二个矩阵用源数据翻转，检验 gemv2 两路互不串扰。
            std::vector<float> src2 = src;
            for (auto& v : src2) v = -v;
            quant::quantize_f32(t, src2.data(), cols * rows, w2buf);
            std::vector<float> deq(cols * rows), deq2(cols * rows);
            quant::dequant_f32(t, w1buf, cols * rows, deq.data());
            quant::dequant_f32(t, w2buf, cols * rows, deq2.data());
            const uint32_t dt = (uint32_t)t;
            ASSERT_TRUE(metal::gemv_dtype(dt, w1buf, x, y1, rows, cols))
                << quant::name(t) << " gemv kernel 未执行";
            std::vector<float> g1(rows);
            for (uint32_t r = 0; r < rows; ++r) g1[r] = y1[r];
            ASSERT_TRUE(metal::gemv2_dtype(dt, w1buf, w2buf, x, y1, y2,
                                           rows, cols))
                << quant::name(t) << " gemv2 kernel 未执行";
            for (uint32_t r = 0; r < rows; ++r) {
                float ref1 = 0.f, ref2 = 0.f;
                for (uint32_t i = 0; i < cols; ++i) {
                    ref1 += deq[(size_t)r * cols + i] * x[i];
                    ref2 += deq2[(size_t)r * cols + i] * x[i];
                }
                const float tol1 = 2e-2f * std::max(1.f, std::fabs(ref1));
                const float tol2 = 2e-2f * std::max(1.f, std::fabs(ref2));
                EXPECT_NEAR(ref1, g1[r], tol1)
                    << quant::name(t) << " rows=" << rows << " cols=" << cols
                    << " row " << r;
                EXPECT_NEAR(ref1, y1[r], tol1);
                EXPECT_NEAR(ref2, y2[r], tol2);
            }
        }
        metal::unregister_shared(base);
        std::free(base);
    }
}

TEST(BackendGolden, MetalBatchedAttentionMatchesPerToken) {
    if (!metal::gemv_supported()) GTEST_SKIP() << "metal backend 不可用";
    const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    struct Cfg {
        bool q_gate, out_gate, plain_norm, v_norm;
        int window;
        float softcap;
    };
    const Cfg cfgs[] = {
        {true, false, false, false, 0, 0.f},
        {false, true, true, true, 3, 30.f},
    };
    struct Shape { int NH, NK; };
    const Shape shapes[] = {{4, 2}, {5, 1}};
    for (const Shape& shp : shapes)
    for (const Cfg& cfg : cfgs) {
        const int NH = shp.NH, NK = shp.NK, HD = 64, half = 32, n = 5;
        const size_t qrow = (size_t)NH * HD * (cfg.q_gate ? 2u : 1u);
        const size_t kvrow = (size_t)NK * HD;
        const size_t orow = (size_t)NH * HD;
        const size_t qbytes = (size_t)n * qrow * 4;
        const size_t kvbytes = (size_t)n * kvrow * 4;
        const size_t obytes = (size_t)n * orow * 4;
        const size_t cache_bytes = (size_t)16 * NK * HD * sizeof(uint16_t);
        const size_t rope_bytes = (size_t)n * 2 * half * 4;
        size_t off = 0;
        auto amt = [&](size_t bytes) {
            size_t o = off;
            off += ((bytes + ps - 1) / ps) * ps;
            return o;
        };
        const size_t oq = amt(qbytes), ok = amt(kvbytes), ov = amt(kvbytes);
        const size_t oob = amt(obytes), oos = amt(obytes);
        const size_t og = amt(obytes);
        const size_t okcb = amt(cache_bytes), ovcb = amt(cache_bytes);
        const size_t okcs = amt(cache_bytes), ovcs = amt(cache_bytes);
        const size_t oqn = amt((size_t)HD * 4), okn = amt((size_t)HD * 4);
        const size_t orc = amt(rope_bytes), ors = amt(rope_bytes);
        const size_t total = off;
        void* base = nullptr;
        ASSERT_EQ(0, posix_memalign(&base, ps, total));
        std::memset(base, 0, total);
        uint8_t* bp = (uint8_t*)base;
        float* q = (float*)(bp + oq);
        float* k = (float*)(bp + ok);
        float* v = (float*)(bp + ov);
        float* out_b = (float*)(bp + oob);
        float* out_s = (float*)(bp + oos);
        float* gate = (float*)(bp + og);
        float* kc_b = (float*)(bp + okcb);
        float* vc_b = (float*)(bp + ovcb);
        float* kc_s = (float*)(bp + okcs);
        float* vc_s = (float*)(bp + ovcs);
        float* qn = (float*)(bp + oqn);
        float* kn = (float*)(bp + okn);
        float* rc = (float*)(bp + orc);
        float* rs = (float*)(bp + ors);
        ASSERT_TRUE(metal::register_shared(base, total));
        for (size_t i = 0; i < (size_t)n * qrow; ++i) q[i] = rnd();
        for (size_t i = 0; i < (size_t)n * kvrow; ++i) { k[i] = rnd(); v[i] = rnd(); }
        for (size_t i = 0; i < (size_t)n * orow; ++i) gate[i] = rnd();
        for (int i = 0; i < HD; ++i) { qn[i] = 1.f + 0.2f * rnd(); kn[i] = 1.f + 0.2f * rnd(); }
        for (size_t i = 0; i < (size_t)n * 2 * half; ++i) { rc[i] = rnd() * 0.5f; rs[i] = rnd() * 0.5f; }

        metal::AttnArgs a{};
        a.qbuf = q; a.kbuf = k; a.vbuf = v;
        a.out_gate = cfg.out_gate ? gate : nullptr;
        a.out = out_b;
        a.k_cache = kc_b; a.v_cache = vc_b;
        a.q_norm_w = qn; a.k_norm_w = kn;
        a.rope_cos = rc; a.rope_sin = rs;
        a.NH = NH; a.NK = NK; a.HD = HD; a.half = half;
        a.scale = 1.f / std::sqrt((float)HD); a.eps = 1e-5f;
        a.softcap = cfg.softcap; a.window = cfg.window;
        a.q_gate = cfg.q_gate ? 1 : 0;
        a.plain_norm = cfg.plain_norm ? 1 : 0;
        a.v_norm = cfg.v_norm ? 1 : 0;
        a.write_kv = 1; a.ctx_pos = 0;
        a.n = n;
        a.q_row = qrow; a.kv_row = kvrow; a.o_row = orow; a.og_row = orow;
        a.rope_stride = (size_t)2 * half;
        ASSERT_TRUE(metal::attention_decode(a)) << "batched attention_decode 未执行";
        metal::flush();

        for (int t = 0; t < n; ++t) {
            metal::AttnArgs s{};
            s.qbuf = q + (size_t)t * qrow;
            s.kbuf = k + (size_t)t * kvrow;
            s.vbuf = v + (size_t)t * kvrow;
            s.out_gate = cfg.out_gate ? gate + (size_t)t * orow : nullptr;
            s.out = out_s + (size_t)t * orow;
            s.k_cache = kc_s; s.v_cache = vc_s;
            s.q_norm_w = qn; s.k_norm_w = kn;
            s.rope_cos = rc + (size_t)t * 2 * half;
            s.rope_sin = rs + (size_t)t * 2 * half;
            s.NH = NH; s.NK = NK; s.HD = HD; s.half = half;
            s.scale = a.scale; s.eps = a.eps; s.softcap = cfg.softcap;
            s.window = cfg.window;
            s.q_gate = a.q_gate; s.plain_norm = a.plain_norm;
            s.v_norm = a.v_norm; s.write_kv = 1;
            s.ctx_pos = t;
            ASSERT_TRUE(metal::attention_decode(s)) << "single attention_decode 未执行 t=" << t;
            metal::flush();
        }
        for (size_t i = 0; i < (size_t)n * orow; ++i) {
            ASSERT_TRUE(std::isfinite(out_b[i]));
            EXPECT_NEAR(out_b[i], out_s[i], 1e-5f) << "cfg=" << cfg.q_gate << " idx=" << i;
        }
        metal::unregister_shared(base);
        std::free(base);
    }
}

TEST(BackendGolden, MetalBatchedDeltaNetMatchesPerToken) {
    if (!metal::gemv_supported()) GTEST_SKIP() << "metal backend 不可用";
    const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    struct Cfg { bool shared_ab, z_sigmoid; };
    const Cfg cfgs[] = {{false, false}, {true, true}};
    for (const Cfg& cfg : cfgs) {
        const int nk = 2, nv = 4, dk = 16, dv = 16, kw = 4, n = 6;
        const size_t C = (size_t)(2 * nk * dk + nv * dv);
        const size_t zrow = (size_t)nv * dv;
        const size_t abrow = cfg.shared_ab ? (size_t)2 * nv : (size_t)nv;
        const size_t a_off = cfg.shared_ab ? (size_t)nv : 0u;
        const size_t b_off = 0u;
        size_t off = 0;
        auto alloc = [&](size_t bytes) {
            size_t o = off;
            off += ((bytes + ps - 1) / ps) * ps;
            return o;
        };
        const size_t oqkv_b = alloc((size_t)n * C * 4);
        const size_t oqkv_s = alloc((size_t)n * C * 4);
        const size_t oz = alloc((size_t)n * zrow * 4);
        const size_t oab = alloc((size_t)n * abrow * 4);
        const size_t oob = alloc((size_t)n * zrow * 4);
        const size_t oos = alloc((size_t)n * zrow * 4);
        const size_t ost_b = alloc((size_t)nv * dk * dv * 4);
        const size_t ost_s = alloc((size_t)nv * dk * dv * 4);
        const size_t ohist_b = alloc((size_t)(kw - 1) * C * 4);
        const size_t ohist_s = alloc((size_t)(kw - 1) * C * 4);
        const size_t ocw = alloc((size_t)C * kw * 4);
        const size_t oal = alloc((size_t)nv * 4);
        const size_t odb = alloc((size_t)nv * 4);
        const size_t ogn = alloc((size_t)dv * 4);
        const size_t total = off;
        void* base = nullptr;
        ASSERT_EQ(0, posix_memalign(&base, ps, total));
        std::memset(base, 0, total);
        uint8_t* bp = (uint8_t*)base;
        float* qkv_b = (float*)(bp + oqkv_b);
        float* qkv_s = (float*)(bp + oqkv_s);
        float* z = (float*)(bp + oz);
        float* ab = (float*)(bp + oab);
        float* out_b = (float*)(bp + oob);
        float* out_s = (float*)(bp + oos);
        float* st_b = (float*)(bp + ost_b);
        float* st_s = (float*)(bp + ost_s);
        float* hist_b = (float*)(bp + ohist_b);
        float* hist_s = (float*)(bp + ohist_s);
        float* cw = (float*)(bp + ocw);
        float* al = (float*)(bp + oal);
        float* db = (float*)(bp + odb);
        float* gn = (float*)(bp + ogn);
        ASSERT_TRUE(metal::register_shared(base, total));
        for (size_t i = 0; i < (size_t)n * C; ++i) qkv_b[i] = qkv_s[i] = rnd();
        for (size_t i = 0; i < (size_t)n * zrow; ++i) z[i] = rnd();
        for (size_t i = 0; i < (size_t)n * abrow; ++i) ab[i] = rnd();
        for (size_t i = 0; i < (size_t)nv * dk * dv; ++i) st_b[i] = st_s[i] = 0.01f * rnd();
        for (size_t i = 0; i < (size_t)(kw - 1) * C; ++i) hist_b[i] = hist_s[i] = rnd();
        for (size_t i = 0; i < (size_t)C * kw; ++i) cw[i] = 0.5f * rnd();
        for (int i = 0; i < nv; ++i) { al[i] = rnd(); db[i] = rnd(); }
        for (int i = 0; i < dv; ++i) gn[i] = 1.f + 0.2f * rnd();

        metal::DeltaNetArgs a{};
        a.qkv_in = qkv_b; a.z = z; a.a = ab; a.b = ab; a.out = out_b;
        a.dn_state = st_b; a.dn_conv_hist = hist_b;
        a.conv_w = cw; a.a_log = al; a.dt_bias = db; a.gnorm = gn;
        a.nk = nk; a.nv = nv; a.dk = dk; a.dv = dv; a.kw = kw;
        a.eps = 1e-5f; a.a_off = (int)a_off; a.b_off = (int)b_off;
        a.z_sigmoid = cfg.z_sigmoid ? 1 : 0;
        a.n = n;
        a.qkv_row = C; a.z_row = zrow; a.a_row = abrow; a.b_row = abrow;
        ASSERT_TRUE(metal::deltanet_step(a)) << "batched deltanet_step 未执行";
        metal::flush();

        for (int t = 0; t < n; ++t) {
            metal::DeltaNetArgs s{};
            s.qkv_in = qkv_s + (size_t)t * C;
            s.z = z + (size_t)t * zrow;
            s.a = ab + (size_t)t * abrow;
            s.b = ab + (size_t)t * abrow;
            s.out = out_s + (size_t)t * zrow;
            s.dn_state = st_s; s.dn_conv_hist = hist_s;
            s.conv_w = cw; s.a_log = al; s.dt_bias = db; s.gnorm = gn;
            s.nk = nk; s.nv = nv; s.dk = dk; s.dv = dv; s.kw = kw;
            s.eps = 1e-5f; s.a_off = (int)a_off; s.b_off = (int)b_off;
            s.z_sigmoid = cfg.z_sigmoid ? 1 : 0;
            ASSERT_TRUE(metal::deltanet_step(s)) << "single deltanet_step 未执行 t=" << t;
            metal::flush();
        }
        for (size_t i = 0; i < (size_t)n * zrow; ++i) {
            ASSERT_TRUE(std::isfinite(out_b[i]));
            EXPECT_NEAR(out_b[i], out_s[i], 1e-5f)
                << "shared_ab=" << cfg.shared_ab << " out idx=" << i;
        }
        for (size_t i = 0; i < (size_t)nv * dk * dv; ++i)
            EXPECT_NEAR(st_b[i], st_s[i], 1e-5f)
                << "shared_ab=" << cfg.shared_ab << " state idx=" << i;
        for (size_t i = 0; i < (size_t)(kw - 1) * C; ++i)
            EXPECT_NEAR(hist_b[i], hist_s[i], 1e-5f)
                << "shared_ab=" << cfg.shared_ab << " hist idx=" << i;
        metal::unregister_shared(base);
        std::free(base);
    }
}
