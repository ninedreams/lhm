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
        OpType::PlePrepare,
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
    EXPECT_EQ(cuda_registered, 12) << "设备端已下沉的 12 个算子"
                                   << "（Qwen3.5 9 个 + Gemma4 GeGLU/Scale/"
                                      "PlePrepare）";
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
// 当成同一张图，沿用旧 KernelEntry 静默跑错内核（审查 P1-③）。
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
