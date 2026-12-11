#include <gtest/gtest.h>

#include <cstdio>
#include <vector>

#include "lmf/lmf.h"

using namespace lhm;

namespace {

// Unique temp file per test inside the project build dir.
std::string tmp_path(const char* tag) {
    static int seq = 0;
    char buf[256];
    std::snprintf(buf, sizeof buf, "test_lmf_%s_%d.lmf", tag, seq++);
    return std::string(LHM_TEST_TMP_DIR "/") + buf;
}

} // namespace

TEST(Lmf, WriteReadRoundtrip) {
    auto path = tmp_path("roundtrip");

    {
        LmfWriter w;
        w.open(path);
        LmfKV arch;
        arch.key = "arch"; arch.type = LmfKVType::STRING; arch.s = "qwen3.5";
        w.add_kv(arch);
        LmfKV nl;
        nl.key = "n_layers"; nl.type = LmfKVType::INT; nl.i = 28;
        w.add_kv(nl);
        const std::vector<float> t1{1.f, 2.f, 3.5f, -4.f};
        w.add_tensor("layer0.weight", {2, 2}, 0 /*f32*/,
                     t1.data(), t1.size() * 4);
        w.close();
    }

    LmfReader r;
    r.open(path);
    std::string s;
    ASSERT_TRUE(r.get_string("arch", s));
    EXPECT_EQ(s, "qwen3.5");
    int64_t nl = 0;
    ASSERT_TRUE(r.get_int("n_layers", nl));
    EXPECT_EQ(nl, 28);

    ASSERT_EQ(r.tensors().size(), 1u);
    EXPECT_EQ(r.tensors()[0].name, "layer0.weight");
    uint64_t bytes = 0;
    const float* data = (const float*)r.tensor_data("layer0.weight", &bytes);
    EXPECT_EQ(bytes, 16u);
    ASSERT_NE(data, nullptr);
    EXPECT_FLOAT_EQ(data[0], 1.f);
    EXPECT_FLOAT_EQ(data[2], 3.5f);
    EXPECT_FLOAT_EQ(data[3], -4.f);
    r.close();
}

TEST(Lmf, MultipleTensorsAndAlignment) {
    auto path = tmp_path("align");

    {
        LmfWriter w;
        w.open(path);
        // all KV must precede tensors (streaming constraint)
        LmfKV hs;
        hs.key = "hidden_size"; hs.type = LmfKVType::INT; hs.i = 6;
        w.add_kv(hs);
        const std::vector<float> a{1, 2, 3, 4, 5, 6};
        const std::vector<int32_t> b{7, 8};
        w.add_tensor("a", {2, 3}, 0, a.data(), a.size() * 4);
        w.add_tensor("b", {2}, 2 /*i32*/, b.data(), b.size() * 4);
        w.close();
    }

    LmfReader r;
    r.open(path);
    EXPECT_EQ(r.tensors().size(), 2u);
    int64_t hs = 0;
    ASSERT_TRUE(r.get_int("hidden_size", hs));
    EXPECT_EQ(hs, 6);

    const auto& t1 = r.tensors()[1];
    // tensor data starts at a 32-byte aligned absolute offset
    EXPECT_EQ(t1.offset % 32u, 0u);

    uint64_t bytes = 0;
    const int32_t* b = (const int32_t*)r.tensor_data("b", &bytes);
    EXPECT_EQ(bytes, 8u);
    EXPECT_EQ(b[0], 7);
    EXPECT_EQ(b[1], 8);
    r.close();
}

TEST(Lmf, EmbeddedAssetsRoundtrip) {
    auto path = tmp_path("assets");

    const std::string tok_json = R"({"model":{"vocab":{"a":0}}})";
    const std::string cfg      = "x";
    {
        LmfWriter w;
        w.open(path);
        LmfKV arch;
        arch.key = "arch"; arch.type = LmfKVType::STRING; arch.s = "qwen3.5";
        w.add_kv(arch);
        w.add_asset("tokenizer.json", tok_json.data(), tok_json.size());
        w.add_asset("tokenizer_config.json", cfg.data(), cfg.size());
        const std::vector<float> t{1.f, 2.f};
        w.add_tensor("t", {2}, 0, t.data(), 8);
        w.close();
    }

    LmfReader r;
    r.open(path);
    ASSERT_EQ(r.assets().size(), 2u);
    EXPECT_EQ(r.assets()[0].key, "tokenizer.json");
    EXPECT_EQ(r.assets()[0].size, tok_json.size());

    // zero-copy pointer into the mmap region
    uint64_t bytes = 0;
    const char* p = (const char*)r.asset_data("tokenizer.json", &bytes);
    ASSERT_NE(p, nullptr);
    EXPECT_EQ(bytes, tok_json.size());
    EXPECT_EQ(std::string(p, bytes), tok_json);

    std::string out;
    ASSERT_TRUE(r.read_asset("tokenizer_config.json", out));
    EXPECT_EQ(out, "x");
    EXPECT_FALSE(r.read_asset("nope", out));
    EXPECT_EQ(r.asset_data("nope", &bytes), nullptr);

    // tensors still readable after the asset section
    ASSERT_EQ(r.tensors().size(), 1u);
    const float* tp = (const float*)r.tensor_data("t", &bytes);
    EXPECT_EQ(tp[1], 2.f);
    r.close();
}

TEST(Lmf, MissingTensorThrows) {
    auto path = tmp_path("missing");
    {
        LmfWriter w;
        w.open(path);
        const float x = 1.f;
        w.add_tensor("x", {1}, 0, &x, 4);
        w.close();
    }
    LmfReader r;
    r.open(path);
    uint64_t bytes = 0;
    EXPECT_THROW(r.tensor_data("nope", &bytes), std::runtime_error);
    r.close();
}
