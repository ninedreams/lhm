// End-to-end model test: build a tiny Qwen3.5 lmf (hybrid: one Gated
// DeltaNet linear-attention layer + one full Gated Attention layer) with
// deterministic pseudo-random weights, load it through the registry, run
// forward passes.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <vector>

#include "duma/duma.h"
#include "lmf/lmf.h"
#include "models/model.h"
#include "models/model_registry.h"
#include "models/qwen/qwen35.h"
#include "quant/quant.h"

using namespace lhm;
using namespace duma;

namespace {

constexpr int kH   = 8;  // hidden
constexpr int kNH  = 2;  // heads
constexpr int kHD  = 4;  // head_dim
constexpr int kNK  = 2;  // kv heads
constexpr int kI   = 16; // intermediate
constexpr int kV   = 32; // vocab
constexpr int kNV  = 2;  // linear value heads
constexpr int kNK2 = 2;  // linear key heads
constexpr int kDK  = 4;  // linear key dim
constexpr int kDV  = 4;  // linear value dim
constexpr int kKW  = 4;  // short conv kernel
constexpr int kC   = kNV * (2 * kDK + kDV); // fused conv channels

void write_config_kv(LmfWriter& w) {
    auto add_int = [&](const char* k, int64_t v) {
        LmfKV kv;
        kv.key = k; kv.type = LmfKVType::INT; kv.i = v;
        w.add_kv(kv);
    };
    LmfKV arch;
    arch.key = "arch"; arch.type = LmfKVType::STRING; arch.s = "qwen3.5";
    w.add_kv(arch);
    LmfKV mt;
    mt.key = "model.model_type"; mt.type = LmfKVType::STRING; mt.s = "qwen3_5";
    w.add_kv(mt);
    add_int("model.hidden_size", kH);
    add_int("model.num_hidden_layers", 2);
    add_int("model.num_attention_heads", kNH);
    add_int("model.num_key_value_heads", kNK);
    add_int("model.intermediate_size", kI);
    add_int("model.vocab_size", kV);
    add_int("model.max_position_embeddings", 64);
    add_int("model.tie_word_embeddings", 0);
    add_int("model.linear_attention_layer_interval", 2);
    add_int("model.linear_num_value_heads", kNV);
    add_int("model.linear_num_key_heads", kNK2);
    add_int("model.linear_key_head_dim", kDK);
    add_int("model.linear_value_head_dim", kDV);
}

// truncate_name ：该张量只写入一半字节（模拟文件截断 / 尺寸与 dims 不符）
// quantize_name ：该张量写成 Q8_0（用于验证"行宽必须与量化块对齐"）
std::string write_tiny_lmf(const std::string& path,
                           const char* truncate_name = nullptr,
                           const char* quantize_name = nullptr) {
    LmfWriter w;
    w.open(path);
    write_config_kv(w);

    // deterministic pseudo-random data
    uint32_t seed = 12345;
    auto rnd = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return ((seed >> 8) & 0xffff) / 65535.0f - 0.5f;
    };
    auto add_tensor = [&](const char* name, std::vector<int64_t> dims) {
        int64_t n = 1;
        for (auto d : dims) n *= d;
        std::vector<float> v((size_t)n);
        for (auto& x : v) x = rnd();
        uint32_t dtype = 0;   // f32
        size_t   bytes = v.size() * sizeof(float);
        if (quantize_name && std::string(name) == quantize_name) {
            dtype = 8;        // Q8_0（块大小 32：行宽不是 32 倍数即非法）
            bytes = (size_t)lhm::quant::nbytes(lhm::quant::Type::Q8_0,
                                              (uint64_t)n);
        }
        if (truncate_name && std::string(name) == truncate_name)
            bytes = bytes / 2;  // 只写一半
        w.add_tensor(name, dims, dtype, v.data(), bytes);
    };

    add_tensor("model.embed_tokens.weight", {kV, kH});
    add_tensor("model.norm.weight", {kH});
    add_tensor("lm_head.weight", {kV, kH});

    // layer 0: Gated DeltaNet linear attention（真实命名 linear_attn.*，
    // 与 Qwen3.5-4B 官方权重一致）
    const std::string d = "model.layers.0.linear_attn.";
    add_tensor((d + "in_proj_qkv.weight").c_str(), {kC, kH});
    add_tensor((d + "in_proj_z.weight").c_str(), {kNV * kDV, kH});
    add_tensor((d + "in_proj_a.weight").c_str(), {kNV, kH});
    add_tensor((d + "in_proj_b.weight").c_str(), {kNV, kH});
    add_tensor((d + "out_proj.weight").c_str(), {kH, kNV * kDV});
    add_tensor((d + "conv1d.weight").c_str(), {kC, 1, kKW});
    add_tensor((d + "norm.weight").c_str(), {kDV});
    add_tensor((d + "A_log").c_str(), {kNV});
    add_tensor((d + "dt_bias").c_str(), {kNV});

    // layer 1: full gated attention（q_proj 每 head 输出 [q | gate]）
    add_tensor("model.layers.1.self_attn.q_proj.weight", {kNH * 2 * kHD, kH});
    add_tensor("model.layers.1.self_attn.k_proj.weight", {kNK * kHD, kH});
    add_tensor("model.layers.1.self_attn.v_proj.weight", {kNK * kHD, kH});
    add_tensor("model.layers.1.self_attn.o_proj.weight", {kH, kNH * kHD});
    add_tensor("model.layers.1.self_attn.q_norm.weight", {kHD});
    add_tensor("model.layers.1.self_attn.k_norm.weight", {kHD});

    // shared mlp + norms for both layers
    for (int li = 0; li < 2; ++li) {
        const std::string p = "model.layers." + std::to_string(li) + ".";
        add_tensor((p + "mlp.gate_proj.weight").c_str(), {kI, kH});
        add_tensor((p + "mlp.up_proj.weight").c_str(), {kI, kH});
        add_tensor((p + "mlp.down_proj.weight").c_str(), {kH, kI});
        add_tensor((p + "input_layernorm.weight").c_str(), {kH});
        add_tensor((p + "post_attention_layernorm.weight").c_str(), {kH});
    }
    w.close();
    return path;
}

} // namespace

TEST(Qwen35, RegistryHasQwen35) {
    EXPECT_TRUE(ModelRegistry::instance().has("qwen3.5"));
    EXPECT_TRUE(ModelRegistry::instance().has("qwen3_5"));
    auto names = ModelRegistry::instance().names();
    EXPECT_FALSE(names.empty());
}

TEST(Qwen35, ForwardProducesFiniteLogits) {
    const std::string path =
        std::string(LHM_TEST_TMP_DIR) + "/tiny_qwen35.lmf";
    write_tiny_lmf(path);

    LmfReader lmf;
    lmf.open(path);
    // 配置解析下沉到模型（先建实例再 parse_config，与 Engine::load 一致）
    auto model = ModelRegistry::instance().create("qwen3.5");
    ASSERT_TRUE(model != nullptr);
    ModelConfig cfg = model->parse_config(lmf);
    EXPECT_EQ(cfg.hidden_size, kH);
    EXPECT_EQ(cfg.head_dim, kHD);
    EXPECT_EQ(cfg.lin_num_v_heads, kNV);
    EXPECT_EQ(cfg.lin_key_dim, kDK);
    EXPECT_EQ(cfg.lin_attn_interval, 2);
    EXPECT_STREQ(cfg.arch.c_str(), "qwen3.5");

    ASSERT_TRUE(model->init(cfg, "cpu"));
    ASSERT_TRUE(model->load_weights(lmf));

    // prefill 3 tokens through deltanet + full-attn layers
    auto logits = model->forward({1, 2, 3}, 0);
    ASSERT_EQ((int)logits.size(), kV);
    int finite = 0;
    for (float x : logits) if (std::isfinite(x)) ++finite;
    EXPECT_EQ(finite, kV);

    // decode step (stateful deltanet recurrence must carry over)
    auto l2 = model->forward({5}, 3);
    ASSERT_EQ((int)l2.size(), kV);
    for (float x : l2) EXPECT_TRUE(std::isfinite(x));
    lmf.close();
}

TEST(Qwen35, MissingTensorFails) {
    // config-only lmf: load_weights must fail (no tensors)
    const std::string path =
        std::string(LHM_TEST_TMP_DIR) + "/tiny_qwen35_bad.lmf";
    LmfWriter w;
    w.open(path);
    write_config_kv(w);
    w.close();

    LmfReader lmf;
    lmf.open(path);
    auto model = ModelRegistry::instance().create("qwen3.5");
    ASSERT_TRUE(model != nullptr);
    ModelConfig cfg = model->parse_config(lmf);
    ASSERT_TRUE(model->init(cfg, "cpu"));
    EXPECT_FALSE(model->load_weights(lmf));
    lmf.close();
}

// 张量 dims 声明的字节数与文件内实际长度不符：必须加载失败，不得按
// rows*cols 越界读。
TEST(Qwen35, TruncatedWeightFails) {
    const std::string path =
        std::string(LHM_TEST_TMP_DIR) + "/tiny_qwen35_trunc.lmf";
    write_tiny_lmf(path, "model.layers.0.mlp.gate_proj.weight", nullptr);

    LmfReader lmf;
    lmf.open(path);
    auto model = ModelRegistry::instance().create("qwen3.5");
    ASSERT_TRUE(model != nullptr);
    ModelConfig cfg = model->parse_config(lmf);
    ASSERT_TRUE(model->init(cfg, "cpu"));
    EXPECT_FALSE(model->load_weights(lmf));
    lmf.close();
}

// 块量化权重行宽不是块大小整数倍（Q8_0 需 32 的倍数）：必须加载失败。
// 旧实现会在 dequant_row 里按 row*cols 定位块 → 跨块错位读 + exit(1)。
TEST(Qwen35, UnalignedQuantWeightFails) {
    const std::string path =
        std::string(LHM_TEST_TMP_DIR) + "/tiny_qwen35_align.lmf";
    write_tiny_lmf(path, nullptr, "model.layers.0.mlp.gate_proj.weight");

    LmfReader lmf;
    lmf.open(path);
    auto model = ModelRegistry::instance().create("qwen3.5");
    ASSERT_TRUE(model != nullptr);
    ModelConfig cfg = model->parse_config(lmf);
    ASSERT_TRUE(model->init(cfg, "cpu"));
    EXPECT_FALSE(model->load_weights(lmf));
    lmf.close();
}

// 配置硬校验：GQA 头数不整除 / head_dim 超过 kernel 定长暂存上限时，
// init 必须在加载期失败（否则执行期会越界写栈）。
TEST(Qwen35, BadHeadConfigFails) {
    const std::string path =
        std::string(LHM_TEST_TMP_DIR) + "/tiny_qwen35_cfg.lmf";
    write_tiny_lmf(path);

    LmfReader lmf;
    lmf.open(path);

    {
        auto model = ModelRegistry::instance().create("qwen3.5");
        ASSERT_TRUE(model != nullptr);
        ModelConfig cfg = model->parse_config(lmf);
        cfg.n_heads    = 3;   // 3 % 2 != 0
        cfg.n_kv_heads = 2;
        EXPECT_FALSE(model->init(cfg, "cpu"));
    }
    {
        auto model = ModelRegistry::instance().create("qwen3.5");
        ASSERT_TRUE(model != nullptr);
        ModelConfig cfg = model->parse_config(lmf);
        cfg.head_dim = 512;   // > ops::kMaxHeadDim
        EXPECT_FALSE(model->init(cfg, "cpu"));
    }
    {
        auto model = ModelRegistry::instance().create("qwen3.5");
        ASSERT_TRUE(model != nullptr);
        ModelConfig cfg = model->parse_config(lmf);
        cfg.lin_value_dim = 256;   // > ops::kMaxLinHeadDim
        EXPECT_FALSE(model->init(cfg, "cpu"));
    }
    lmf.close();
}

// decode 计算图一致性（CPU 后端）：同一序列重复执行必须逐位一致，
// forward_all（投机 verify）与逐 token forward 的 logits 也必须一致，
// 且 restore_state 回退后继续 decode 结果不变。
TEST(Qwen35, GraphDecodeConsistent) {
    const std::string path =
        std::string(LHM_TEST_TMP_DIR) + "/tiny_qwen35_graph.lmf";
    write_tiny_lmf(path);

    LmfReader lmf;
    lmf.open(path);
    auto model = ModelRegistry::instance().create("qwen3.5");
    ASSERT_TRUE(model != nullptr);
    ModelConfig cfg = model->parse_config(lmf);
    ASSERT_TRUE(model->init(cfg, "cpu"));
    ASSERT_TRUE(model->load_weights(lmf));

    auto* q = dynamic_cast<Qwen35*>(model.get());
    ASSERT_TRUE(q != nullptr);
    ASSERT_TRUE(q->graph_exec());   // 图已构建

    const std::vector<int> prefill = {1, 2, 3};

    // 第一次：prefill + 两条 decode token（位置 3、4）
    q->reset_state();
    ASSERT_EQ((int)model->forward(prefill, 0).size(), kV);
    auto ref1 = model->forward({5}, 3);
    auto ref2 = model->forward({7}, 4);

    // 第二次：同序列、同状态起点，图执行必须逐位一致
    q->reset_state();
    ASSERT_EQ((int)model->forward(prefill, 0).size(), kV);
    auto got1 = model->forward({5}, 3);
    auto got2 = model->forward({7}, 4);
    ASSERT_EQ(ref1.size(), got1.size());
    ASSERT_EQ(ref2.size(), got2.size());
    for (size_t i = 0; i < ref1.size(); ++i)
        EXPECT_EQ(ref1[i], got1[i]) << "token5 logit index " << i;
    for (size_t i = 0; i < ref2.size(); ++i)
        EXPECT_EQ(ref2[i], got2[i]) << "token7 logit index " << i;

    // forward_all（投机 verify 路径）与逐 token forward 一致
    q->reset_state();
    ASSERT_EQ((int)model->forward(prefill, 0).size(), kV);
    const std::vector<int> cand = {5, 7};
    auto la = model->forward_all(cand, 3, 2);
    ASSERT_EQ((int)la.size(), 2 * kV);
    for (int i = 0; i < kV; ++i) {
        EXPECT_EQ(la[(size_t)i], ref1[(size_t)i]) << "verify row0 idx " << i;
        EXPECT_EQ(la[(size_t)kV + i], ref2[(size_t)i])
            << "verify row1 idx " << i;
    }

    // restore_state 回退到第 1 步后重新 decode，结果与 ref2 一致
    q->restore_state(1);
    auto restored = model->forward({7}, 4);
    ASSERT_EQ((int)restored.size(), kV);
    for (int i = 0; i < kV; ++i)
        EXPECT_EQ(restored[(size_t)i], ref2[(size_t)i]) << "restore idx " << i;
    lmf.close();
}

// 回归：投机 verify 失败（forward_all 返回空）后，引擎调用 restore_state(0)
// 必须回到"本次 verify 的基线"，而不是上一轮的旧快照。覆盖两处修复：
//   (1) qwen35::forward_all 把 save_state() 前置到所有 return 之前；
//   (2) engine 失败分支补 model_->restore_state(0)。
// 若快照延迟到 token 越界校验之后，失败的 verify 不会刷新 snaps[0]，
// restore_state(0) 就会把状态污染成更早的基线，后续 decode 静默错乱。
TEST(Qwen35, SpecFailureRollbackToBaseline) {
    const std::string path =
        std::string(LHM_TEST_TMP_DIR) + "/tiny_qwen35_rollback.lmf";
    write_tiny_lmf(path);

    LmfReader lmf;
    lmf.open(path);
    auto model = ModelRegistry::instance().create("qwen3.5");
    ASSERT_TRUE(model != nullptr);
    ModelConfig cfg = model->parse_config(lmf);
    ASSERT_TRUE(model->init(cfg, "cpu"));
    ASSERT_TRUE(model->load_weights(lmf));
    auto* q = dynamic_cast<Qwen35*>(model.get());
    ASSERT_TRUE(q != nullptr);

    const std::vector<int> prefill = {1, 2, 3};

    // 参考路径：prefill 后逐 token 处理 5(pos3) 得到状态 S1，再处理 9(pos4)。
    q->reset_state();
    ASSERT_EQ((int)model->forward(prefill, 0).size(), kV);
    model->forward({5}, 3);
    auto ref = model->forward({9}, 4);
    ASSERT_EQ((int)ref.size(), kV);

    // 失败路径：先成功 verify 建立 snaps，再回退到第 1 步（S1）；随后一次
    // token 越界的 verify 失败返回空，引擎按修复调用 restore_state(0)。
    q->reset_state();
    ASSERT_EQ((int)model->forward(prefill, 0).size(), kV);
    auto la = model->forward_all({5, 7}, 3, 2);   // 成功，snaps[0] = S
    ASSERT_EQ((int)la.size(), 2 * kV);
    q->restore_state(1);                          // 回到 S1（已处理 5）
    auto bad = model->forward_all({5, kV + 100}, 4, 2);  // 越界 token -> 空
    EXPECT_TRUE(bad.empty());
    q->restore_state(0);                          // 应回退到本次基线 S1
    auto got = model->forward({9}, 4);            // 从回退后状态处理 9
    ASSERT_EQ((int)got.size(), kV);
    for (int i = 0; i < kV; ++i)
        EXPECT_FLOAT_EQ(got[(size_t)i], ref[(size_t)i])
            << "rollback-to-baseline idx " << i;
    lmf.close();
}

// Metal 后端（Apple 统一内存）：gemv 路由 Apple GPU，其余算子在
// register_shared 的共享内存上由 CPU 执行，全程无 H2D/D2H。
// 验证：图已构建、logits 有限、同一序列重复执行逐位一致。
TEST(Qwen35, MetalGraphDecodeConsistent) {
    const std::string path =
        std::string(LHM_TEST_TMP_DIR) + "/tiny_qwen35_metal.lmf";
    write_tiny_lmf(path);

    // 无 Metal 设备的环境（headless / 无 GPU 会话）下 Context 构造即抛异常，
    // 与 backend_name() 检查一并作为 skip 条件。
    std::unique_ptr<duma::Context> probe;
    try {
        probe = std::make_unique<duma::Context>("metal");
    } catch (const std::exception& e) {
        GTEST_SKIP() << "metal backend 不可用: " << e.what();
    }
    if (probe->backend_name() != "metal")
        GTEST_SKIP() << "metal backend 不可用";

    LmfReader lmf;
    lmf.open(path);
    auto model = ModelRegistry::instance().create("qwen3.5");
    ASSERT_TRUE(model != nullptr);
    ModelConfig cfg = model->parse_config(lmf);
    ASSERT_TRUE(model->init(cfg, probe->backend_name()));
    ASSERT_TRUE(model->load_weights(lmf));

    auto* q = dynamic_cast<Qwen35*>(model.get());
    ASSERT_TRUE(q != nullptr);
    ASSERT_TRUE(q->graph_exec());

    const std::vector<int> prefill = {1, 2, 3};

    q->reset_state();
    ASSERT_EQ((int)model->forward(prefill, 0).size(), kV);
    auto ref1 = model->forward({5}, 3);
    auto ref2 = model->forward({7}, 4);

    q->reset_state();
    ASSERT_EQ((int)model->forward(prefill, 0).size(), kV);
    auto got1 = model->forward({5}, 3);
    auto got2 = model->forward({7}, 4);

    ASSERT_EQ(ref1.size(), got1.size());
    ASSERT_EQ(ref2.size(), got2.size());
    for (float x : got1) ASSERT_TRUE(std::isfinite(x));
    for (size_t i = 0; i < ref1.size(); ++i)
        EXPECT_EQ(ref1[i], got1[i]) << "token5 logit index " << i;
    for (size_t i = 0; i < ref2.size(); ++i)
        EXPECT_EQ(ref2[i], got2[i]) << "token7 logit index " << i;
    lmf.close();
}

// 批量 prefill 图一致性（CPU）：长度 > kBatchMinPrefix(8) 的 prompt 走批量
// 层栈图（attention/deltanet 节点 attrs.n=bn 依序推进、投影走 Gemm），
// 必须与逐 token 路径（decode/verify 图）logits 一致。
TEST(Qwen35, BatchPrefillConsistent) {
    const std::string path =
        std::string(LHM_TEST_TMP_DIR) + "/tiny_qwen35_batch.lmf";
    write_tiny_lmf(path);

    LmfReader lmf;
    lmf.open(path);
    auto model = ModelRegistry::instance().create("qwen3.5");
    ASSERT_TRUE(model != nullptr);
    ModelConfig cfg = model->parse_config(lmf);
    ASSERT_TRUE(model->init(cfg, "cpu"));
    ASSERT_TRUE(model->load_weights(lmf));

    auto* q = dynamic_cast<Qwen35*>(model.get());
    ASSERT_TRUE(q != nullptr);

    std::vector<int> prompt;
    for (int i = 0; i < 12; ++i) prompt.push_back((i + 1) % kV);

    // 批量路径：一次 forward(prompt, 0)（前缀 11 token 走批量图，末 token decode）
    q->reset_state();
    auto got = model->forward(prompt, 0);
    ASSERT_EQ((int)got.size(), kV);

    // 参考路径：逐 token forward（单 token 图，不触发批量）
    q->reset_state();
    for (size_t i = 0; i + 1 < prompt.size(); ++i)
        (void)model->forward({prompt[i]}, (int)i);
    auto ref = model->forward({prompt.back()}, (int)prompt.size() - 1);
    ASSERT_EQ(ref.size(), got.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got[i]));
        EXPECT_NEAR(got[i], ref[i], 1e-5f) << "batch logit index " << i;
    }
    lmf.close();
}

// 批量 prefill 图一致性（Metal）：长度 > kBatchMinPrefix 的 prompt 在 Metal
// 后端走批量层栈图，必须与逐 token 路径 logits 一致（tiny 模型权重为 f32，
// Metal half-MMA 批量 GEMM 前提不满足 → 回落 CPU wgemm，语义逐位一致）。
TEST(Qwen35, MetalBatchPrefillConsistent) {
    const std::string path =
        std::string(LHM_TEST_TMP_DIR) + "/tiny_qwen35_batch_metal.lmf";
    write_tiny_lmf(path);

    std::unique_ptr<duma::Context> probe;
    try {
        probe = std::make_unique<duma::Context>("metal");
    } catch (const std::exception& e) {
        GTEST_SKIP() << "metal backend 不可用: " << e.what();
    }
    if (probe->backend_name() != "metal")
        GTEST_SKIP() << "metal backend 不可用";

    LmfReader lmf;
    lmf.open(path);
    auto model = ModelRegistry::instance().create("qwen3.5");
    ASSERT_TRUE(model != nullptr);
    ModelConfig cfg = model->parse_config(lmf);
    ASSERT_TRUE(model->init(cfg, probe->backend_name()));
    ASSERT_TRUE(model->load_weights(lmf));

    auto* q = dynamic_cast<Qwen35*>(model.get());
    ASSERT_TRUE(q != nullptr);

    std::vector<int> prompt;
    for (int i = 0; i < 12; ++i) prompt.push_back((i + 1) % kV);

    q->reset_state();
    auto got = model->forward(prompt, 0);
    ASSERT_EQ((int)got.size(), kV);

    q->reset_state();
    for (size_t i = 0; i + 1 < prompt.size(); ++i)
        (void)model->forward({prompt[i]}, (int)i);
    auto ref = model->forward({prompt.back()}, (int)prompt.size() - 1);
    ASSERT_EQ(ref.size(), got.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got[i]));
        EXPECT_NEAR(got[i], ref[i], 1e-4f) << "metal batch logit index " << i;
    }
    lmf.close();
}
