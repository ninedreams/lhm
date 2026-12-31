// Qwen3.5-VL 端到端模型测试：合成 tiny lmf（文本栈同
// test_qwen35 + 1 层视觉塔），验证多模态能力接口与 prefill
// embedding 注入路径。合成权重只验证形状/有限性/注入链路；
// 语义正确性由真实 Qwen3.5-4B 权重走读验证。
#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

#include "duma/duma.h"
#include "lmf/lmf.h"
#include "media/media.h"
#include "models/model.h"
#include "models/model_registry.h"
#include "models/qwen/qwen35_vl.h"

using namespace lhm;
using namespace duma;

namespace {

constexpr int kH    = 8;  // text hidden（同 test_qwen35）
constexpr int kNH   = 2;
constexpr int kHD   = 4;
constexpr int kNK   = 2;
constexpr int kI    = 16;
constexpr int kV    = 32;
constexpr int kNV   = 2;
constexpr int kNK2  = 2;
constexpr int kDK   = 4;
constexpr int kDV   = 4;
constexpr int kKW   = 4;
constexpr int kC    = kNV * (2 * kDK + kDV);
// 视觉塔：1 层、hidden 8、heads 2、patch 2、temporal 1、merge 2
// （图片 8x8 -> 4 patches -> merger 2x2 -> 4 tokens）
constexpr int kVH   = 8;   // vision hidden
constexpr int kVI   = 16;  // vision intermediate

void write_config_kv(LmfWriter& w) {
    auto add_int = [&](const char* k, int64_t v) {
        LmfKV kv;
        kv.key = k; kv.type = LmfKVType::INT; kv.i = v;
        w.add_kv(kv);
    };
    LmfKV arch;
    arch.key = "arch"; arch.type = LmfKVType::STRING; arch.s = "qwen35_vl";
    w.add_kv(arch);
    LmfKV mt;
    mt.key = "model.model_type"; mt.type = LmfKVType::STRING;
    mt.s = "qwen3_5_vl";
    w.add_kv(mt);
    // 文本栈（同 test_qwen35）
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
    // 视觉塔（键名对齐 Qwen3.5-4B 实测 vision_config）
    add_int("vision.hidden_size", kVH);
    add_int("vision.depth", 1);
    add_int("vision.num_heads", 2);
    add_int("vision.intermediate_size", kVI);
    add_int("vision.out_hidden_size", kH);   // = 文本 hidden
    add_int("vision.patch_size", 2);
    add_int("vision.temporal_patch_size", 1);
    add_int("vision.spatial_merge_size", 2);
    add_int("vision.num_position_embeddings", 16);
    add_int("vision.min_pixels", 16);
    add_int("vision.max_pixels", 1024);
}

std::string write_tiny_vl_lmf(const std::string& path, bool with_vision = true) {
    LmfWriter w;
    w.open(path);
    write_config_kv(w);
    uint32_t seed = 54321;
    auto rnd = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return ((seed >> 8) & 0xffff) / 65535.0f - 0.5f;
    };
    auto add_tensor = [&](const char* name, std::vector<int64_t> dims) {
        int64_t n = 1;
        for (auto d : dims) n *= d;
        std::vector<float> v((size_t)n);
        for (auto& x : v) x = rnd();
        w.add_tensor(name, dims, 0, v.data(),
                     v.size() * sizeof(float));
    };
    // ---- 文本栈（同 test_qwen35）----
    add_tensor("model.embed_tokens.weight", {kV, kH});
    add_tensor("model.norm.weight", {kH});
    add_tensor("lm_head.weight", {kV, kH});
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
    add_tensor("model.layers.1.self_attn.q_proj.weight",
               {kNH * 2 * kHD, kH});
    add_tensor("model.layers.1.self_attn.k_proj.weight", {kNK * kHD, kH});
    add_tensor("model.layers.1.self_attn.v_proj.weight", {kNK * kHD, kH});
    add_tensor("model.layers.1.self_attn.o_proj.weight", {kH, kNH * kHD});
    add_tensor("model.layers.1.self_attn.q_norm.weight", {kHD});
    add_tensor("model.layers.1.self_attn.k_norm.weight", {kHD});
    for (int li = 0; li < 2; ++li) {
        const std::string p =
            "model.layers." + std::to_string(li) + ".";
        add_tensor((p + "mlp.gate_proj.weight").c_str(), {kI, kH});
        add_tensor((p + "mlp.up_proj.weight").c_str(), {kI, kH});
        add_tensor((p + "mlp.down_proj.weight").c_str(), {kH, kI});
        add_tensor((p + "input_layernorm.weight").c_str(), {kH});
        add_tensor((p + "post_attention_layernorm.weight").c_str(), {kH});
    }
    // ---- 视觉塔（visual.*，权重名/形状对齐 Qwen3.5-4B 实测 safetensors）
    if (!with_vision) {
        w.close();
        return path;   // 纯文本栈：无 visual.* 张量
    }
    // patch_embed: Conv3d(3, hidden, k=(temporal,patch,patch))，展平
    // (hidden, 3*temporal*patch*patch = 3*1*2*2 = 12)
    add_tensor("visual.patch_embed.proj.weight", {kVH, 12});
    add_tensor("visual.patch_embed.proj.bias", {kVH});
    // pos_embed: [num_position_embeddings, hidden] 加性位置表（无 M-RoPE）
    add_tensor("visual.pos_embed.weight", {16, kVH});
    // block 0: norm1 -> qkv(+bias) -> attn -> proj(+bias) -> norm2 ->
    //          mlp.linear_fc1(+bias) -> gelu_tanh -> mlp.linear_fc2(+bias)
    add_tensor("visual.blocks.0.norm1.weight", {kVH});
    add_tensor("visual.blocks.0.norm1.bias", {kVH});
    add_tensor("visual.blocks.0.attn.qkv.weight", {3 * kVH, kVH});
    add_tensor("visual.blocks.0.attn.qkv.bias", {3 * kVH});
    add_tensor("visual.blocks.0.attn.proj.weight", {kVH, kVH});
    add_tensor("visual.blocks.0.attn.proj.bias", {kVH});
    add_tensor("visual.blocks.0.norm2.weight", {kVH});
    add_tensor("visual.blocks.0.norm2.bias", {kVH});
    add_tensor("visual.blocks.0.mlp.linear_fc1.weight", {kVI, kVH});
    add_tensor("visual.blocks.0.mlp.linear_fc1.bias", {kVI});
    add_tensor("visual.blocks.0.mlp.linear_fc2.weight", {kVH, kVI});
    add_tensor("visual.blocks.0.mlp.linear_fc2.bias", {kVH});
    // merger: norm -> 2x2 拼接(4*hidden) -> linear_fc1(+bias) ->
    //         gelu_tanh -> linear_fc2(+bias) -> out_hidden(=文本 hidden)
    add_tensor("visual.merger.norm.weight", {kVH});
    add_tensor("visual.merger.norm.bias", {kVH});
    add_tensor("visual.merger.linear_fc1.weight", {kVI, 4 * kVH});
    add_tensor("visual.merger.linear_fc1.bias", {kVI});
    add_tensor("visual.merger.linear_fc2.weight", {kH, kVI});
    add_tensor("visual.merger.linear_fc2.bias", {kH});
    w.close();
    return path;
}

media::ContentPart make_image_part() {
    media::ContentPart p = media::ContentPart::make_image({});
    p.image().w = 8;
    p.image().h = 8;
    p.image().rgb.assign(8 * 8 * 3, 128);
    return p;
}

std::unique_ptr<Qwen35VL> load_vl(const LmfReader& lmf) {
    auto model = std::unique_ptr<Qwen35VL>(new Qwen35VL());
    ModelConfig cfg = model->parse_config(lmf);
    if (!model->init(cfg, "cpu")) return nullptr;
    if (!model->load_weights(lmf)) return nullptr;
    return model;
}

} // namespace

TEST(Qwen35VL, RegistryAndCapability) {
    EXPECT_TRUE(ModelRegistry::instance().has("qwen35_vl"));
    const std::string path =
        std::string(LHM_TEST_TMP_DIR) + "/tiny_qwen35_vl.lmf";
    write_tiny_vl_lmf(path);
    LmfReader lmf;
    lmf.open(path);
    auto model = load_vl(lmf);
    ASSERT_TRUE(model != nullptr);
    EXPECT_TRUE(model->supports_multimodal());
    // 注入能力自检：模型声明实现了 embedding 注入（Engine 据此拒绝
    // 「编码成功但注入被静默忽略」的模型）
    EXPECT_TRUE(model->supports_embedding_injection());
    // 能力预检：图片/视频可用，音频无编码器（显式不支持）
    EXPECT_TRUE(model->supports_media(media::ContentPart::Kind::Image));
    EXPECT_TRUE(model->supports_media(media::ContentPart::Kind::Video));
    EXPECT_FALSE(model->supports_media(media::ContentPart::Kind::Audio));
    // 模型侧单请求媒体段数上限（Qwen-VL 约定 ≤ 4）
    EXPECT_EQ(model->max_media_parts(), 4);
    // 占位符（tokenizer.json 需有同名 special token）
    EXPECT_EQ(model->media_placeholder(media::ContentPart::Kind::Image),
              "<|image_pad|>");
    EXPECT_EQ(model->media_placeholder(media::ContentPart::Kind::Video),
              "<|video_pad|>");
    lmf.close();
}

TEST(Qwen35VL, MediaTokenCount) {
    const std::string path =
        std::string(LHM_TEST_TMP_DIR) + "/tiny_qwen35_vl_cnt.lmf";
    write_tiny_vl_lmf(path);
    LmfReader lmf;
    lmf.open(path);
    auto model = load_vl(lmf);
    ASSERT_TRUE(model != nullptr);
    // 8x8 图片：smart_resize(f=patch*merge=4) 后 8x8 ->
    // (8/4)*(8/4) = 4 tokens
    auto img = make_image_part();
    EXPECT_EQ(model->media_token_count(img), 4);
    // audio：显式不支持
    media::ContentPart au = media::ContentPart::make_audio({});
    EXPECT_EQ(model->media_token_count(au), -1);
    lmf.close();
}

TEST(Qwen35VL, EncodeMediaAndInjectPrefill) {
    const std::string path =
        std::string(LHM_TEST_TMP_DIR) + "/tiny_qwen35_vl_enc.lmf";
    write_tiny_vl_lmf(path);
    LmfReader lmf;
    lmf.open(path);
    auto model = load_vl(lmf);
    ASSERT_TRUE(model != nullptr);

    // 1) encode_media：8x8 图 -> 4 tokens x hidden 8 = 32 floats
    std::vector<media::ContentPart> parts{make_image_part()};
    std::vector<std::vector<float>> vecs;
    ASSERT_TRUE(model->encode_media(parts, vecs));
    ASSERT_EQ(vecs.size(), 1u);
    ASSERT_EQ((int)vecs[0].size(), 4 * kVH);
    int finite = 0;
    for (float x : vecs[0]) if (std::isfinite(x)) ++finite;
    EXPECT_EQ(finite, 4 * kVH);

    // 2) 注入 prefill：tokens[1..4] 为媒体段（1 个前导 token +
    //    4 个媒体 token + 2 个后继），forward 出有限 logits
    PrecomputedEmb emb;
    emb.token_start = 1;
    emb.embeddings  = vecs[0];
    model->set_input_embeddings({emb});
    auto logits = model->forward({1, 2, 3, 4, 5, 6, 7}, 0);
    model->clear_input_embeddings();
    ASSERT_EQ((int)logits.size(), kV);
    finite = 0;
    for (float x : logits) if (std::isfinite(x)) ++finite;
    EXPECT_EQ(finite, kV);

    // 3) clear 后普通 decode 不受注入影响（状态干净）
    auto l2 = model->forward({8}, 7);
    ASSERT_EQ((int)l2.size(), kV);
    for (float x : l2) EXPECT_TRUE(std::isfinite(x));
    lmf.close();
}

TEST(Qwen35VL, MissingVisionWeightsFails) {
    // 完整文本栈 + 视觉 KV，但缺视觉张量：load_weights 必须失败
    // （视觉权重缺失不得静默通过——宁可显式报错也不允许半加载状态）
    const std::string path =
        std::string(LHM_TEST_TMP_DIR) + "/tiny_qwen35_vl_bad.lmf";
    {
        LmfWriter w;
        w.open(path);
        write_config_kv(w);
        w.close();
    }
    LmfReader lmf;
    lmf.open(path);
    auto raw = ModelRegistry::instance().create("qwen35_vl");
    ASSERT_TRUE(raw != nullptr);
    ModelConfig cfg = raw->parse_config(lmf);
    ASSERT_TRUE(raw->init(cfg, "cpu"));
    EXPECT_FALSE(raw->load_weights(lmf));
    lmf.close();
}

TEST(Qwen35VL, MultimodalDisabledTextOnly) {
    // -multimodal=false（ModelConfig::multimodal = false）：
    // 1) 缺视觉张量也能成功 init + load_weights（visual.* 不读）
    // 2) supports_multimodal / media_token_count / encode_media 全关闭
    // 3) 文本栈 forward 正常
    const std::string path =
        std::string(LHM_TEST_TMP_DIR) + "/tiny_qwen35_vl_mm_off.lmf";
    // 完整文本栈 + 视觉 KV，但无视觉张量（with_vision=false）
    write_tiny_vl_lmf(path, /*with_vision=*/false);
    LmfReader lmf;
    lmf.open(path);
    auto model = std::unique_ptr<Qwen35VL>(new Qwen35VL());
    ModelConfig cfg = model->parse_config(lmf);
    cfg.multimodal = false;
    ASSERT_TRUE(model->init(cfg, "cpu"));
    ASSERT_TRUE(model->load_weights(lmf));
    EXPECT_FALSE(model->supports_multimodal());
    EXPECT_FALSE(model->supports_media(media::ContentPart::Kind::Image));
    EXPECT_FALSE(model->supports_media(media::ContentPart::Kind::Video));
    EXPECT_FALSE(model->supports_media(media::ContentPart::Kind::Audio));
    // 多模态关闭时模型侧上限为 0（未声明，由服务端 flag 决定）
    EXPECT_EQ(model->max_media_parts(), 0);
    EXPECT_EQ(model->media_token_count(make_image_part()), -1);
    std::vector<std::vector<float>> vecs;
    EXPECT_FALSE(model->encode_media({make_image_part()}, vecs));
    auto logits = model->forward({1, 2, 3}, 0);
    ASSERT_EQ((int)logits.size(), kV);
    for (float x : logits) EXPECT_TRUE(std::isfinite(x));
    lmf.close();
}
