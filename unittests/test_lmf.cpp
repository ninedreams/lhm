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

// ---- 恶意输入回归 ---------------------------------------------------------
// 解析器的所有长度/偏移都来自文件，必须先把它们当敌意数据处理：
//   - key_len / ndims 的 unsigned 回绕（klen+4 == 0 绕过 need()）
//   - 条目数远超文件大小（vector reserve 几十 GB）
//   - asset/tensor 的 offset+size 回绕（指针比较被绕过）
// 期望行为：抛 std::runtime_error，绝不越界读、绝不 GB 级分配。

namespace {

void put_u32(std::vector<uint8_t>& v, uint32_t x) {
    for (int i = 0; i < 4; ++i) v.push_back((uint8_t)(x >> (8 * i)));
}
void put_u64(std::vector<uint8_t>& v, uint64_t x) {
    for (int i = 0; i < 8; ++i) v.push_back((uint8_t)(x >> (8 * i)));
}

// 32B 头：magic | version | n_tensors | n_kv | n_assets
std::vector<uint8_t> lmf_header(uint64_t n_tensors, uint64_t n_kv,
                                uint64_t n_assets) {
    std::vector<uint8_t> v{'L', 'M', 'F', 'U'};
    put_u32(v, 1);
    put_u64(v, n_tensors);
    put_u64(v, n_kv);
    put_u64(v, n_assets);
    return v;
}

void write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
    FILE* f = std::fopen(path.c_str(), "wb");
    ASSERT_NE(f, nullptr);
    ASSERT_EQ(std::fwrite(bytes.data(), 1, bytes.size(), f), bytes.size());
    std::fclose(f);
}

} // namespace

TEST(LmfMalformed, KvKeyLenWrap) {
    // klen = 0xFFFFFFFC：原实现 need(klen + 4) 里 uint32 回绕为 0
    auto bytes = lmf_header(0, 1, 0);
    put_u32(bytes, 0xFFFFFFFCu);
    auto path = tmp_path("kvwrap");
    write_file(path, bytes);
    LmfReader r;
    EXPECT_THROW(r.open(path), std::runtime_error);
}

TEST(LmfMalformed, AssetKeyLenWrap) {
    // klen + 16 的回绕（原实现里 0xFFFFFFF0 + 16 == 0）
    auto bytes = lmf_header(0, 0, 1);
    put_u32(bytes, 0xFFFFFFF0u);
    auto path = tmp_path("assetwrap");
    write_file(path, bytes);
    LmfReader r;
    EXPECT_THROW(r.open(path), std::runtime_error);
}

TEST(LmfMalformed, EntryCountExceedsFileSize) {
    // 头里声明 400 万张量，文件只有 32 字节 -> 必须拒绝而不是 reserve
    auto bytes = lmf_header(4000000ull, 0, 0);
    auto path = tmp_path("hugecount");
    write_file(path, bytes);
    LmfReader r;
    EXPECT_THROW(r.open(path), std::runtime_error);
}

TEST(LmfMalformed, TensorNdimsTooLarge) {
    // ndims = 10 亿：dims.resize 会申请 8GB
    auto bytes = lmf_header(1, 0, 0);
    put_u32(bytes, 1);            // name_len
    bytes.push_back('a');
    put_u32(bytes, 1000000000u);  // ndims
    auto path = tmp_path("ndims");
    write_file(path, bytes);
    LmfReader r;
    EXPECT_THROW(r.open(path), std::runtime_error);
}

TEST(LmfMalformed, TensorOffsetWrap) {
    // offset + size 在 u64 里回绕成小值，绕过 data_end > end 的指针比较
    auto bytes = lmf_header(1, 0, 0);
    put_u32(bytes, 1);
    bytes.push_back('t');
    put_u32(bytes, 2);            // ndims
    put_u64(bytes, 1);            // dims
    put_u64(bytes, 1);
    put_u32(bytes, 0);            // dtype f32
    put_u64(bytes, 8);            // size
    put_u64(bytes, ~0ull);        // offset = UINT64_MAX -> offset+8 回绕成 7
    auto path = tmp_path("offwrap");
    write_file(path, bytes);
    LmfReader r;
    EXPECT_THROW(r.open(path), std::runtime_error);
}

TEST(LmfMalformed, AssetOffsetOutOfRange) {
    auto bytes = lmf_header(0, 0, 1);
    put_u32(bytes, 1);
    bytes.push_back('a');
    put_u64(bytes, 1024);         // size
    put_u64(bytes, 8);            // offset 落在头部里，size 越界
    auto path = tmp_path("assetrange");
    write_file(path, bytes);
    LmfReader r;
    EXPECT_THROW(r.open(path), std::runtime_error);
}

TEST(LmfMalformed, AssetDataAfterCloseIsNull) {
    // close() 必须清掉 data_base，否则 asset_data() 返回悬垂指针
    auto path = tmp_path("closed");
    {
        LmfWriter w;
        w.open(path);
        const char blob[] = "ABC";
        w.add_asset("tok", blob, 3);
        const float x = 1.f;
        w.add_tensor("t", {1}, 0, &x, 4);
        w.close();
    }
    LmfReader r;
    r.open(path);
    uint64_t bytes = 0;
    ASSERT_NE(r.asset_data("tok", &bytes), nullptr);
    r.close();
    EXPECT_EQ(r.asset_data("tok", &bytes), nullptr);
    EXPECT_EQ(bytes, 0u);
}

TEST(LmfMalformed, WriterDestructorSwallowsUnfinishedStream) {
    // 分块张量没写完就析构：原来 close() 从析构函数抛异常 -> terminate
    auto path = tmp_path("dtor");
    {
        LmfWriter w;
        w.open(path);
        w.begin_tensor("t", {4}, 0, 16);
    }   // 仅写了 0/16 字节，析构触发 close() -> fail()
    SUCCEED();
}
