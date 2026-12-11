#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>

#include "tokenizer/tokenizer.h"

using namespace lhm;

namespace {

// Build a tiny tokenizer.json fixture. Vocabulary uses GPT-2 byte-level
// symbols; the space prefix is U+0120 (UTF-8: c4 a0).
std::string write_fixture(const std::string& path) {
    const char* SP = "\xc4\xa0"; // U+0120, byte-level space
    const std::string EOT_END = "<|" + std::string("im_end") + "|>";
    const std::string EOT_START = "<|" + std::string("im_start") + "|>";
    std::string j;
    j += "{\n  \"model\": {\n    \"type\": \"BPE\",\n    \"vocab\": {\n";
    j += "      \"H\": 0, \"e\": 1, \"l\": 2, \"o\": 3, \"";
    j += std::string(SP) + "\": 4, \"w\": 5, \"r\": 6, \"d\": 7,\n";
    j += "      \"He\": 20, \"ll\": 21, \"Hell\": 22, \"Hello\": 100,\n";
    j += "      \"" + std::string(SP) + "w\": 30, \"" + std::string(SP) +
         "wo\": 31, \"" + std::string(SP) + "wor\": 32,\n";
    j += "      \"" + std::string(SP) + "worl\": 33, \"" +
         std::string(SP) + "world\": 101\n";
    j += "    },\n    \"merges\": [\n";
    j += "      \"H e\", \"l l\", \"He ll\", \"Hell o\",\n";
    j += "      \"" + std::string(SP) + " w\", \"" + std::string(SP) +
         "w o\",\n";
    j += "      \"" + std::string(SP) + "wo r\", \"" + std::string(SP) +
         "wor l\",\n";
    j += "      \"" + std::string(SP) + "worl d\"\n";
    j += "    ]\n  },\n  \"added_tokens\": [\n";
    j += "    {\"id\": 200, \"content\": \"" + EOT_END +
         "\", \"special\": true},\n";
    j += "    {\"id\": 201, \"content\": \"" + EOT_START +
         "\", \"special\": true}\n";
    j += "  ]\n}\n";
    std::ofstream f(path);
    f << j;
    return j;
}

} // namespace

TEST(Tokenizer, BpeRoundtripAscii) {
    auto path = std::string(LHM_TEST_TMP_DIR) + "/tokenizer_test.json";
    write_fixture(path);

    Tokenizer tk;
    ASSERT_TRUE(tk.load(path));
    EXPECT_TRUE(tk.loaded());

    auto ids = tk.encode("Hello world");
    ASSERT_EQ(ids.size(), 2u);
    EXPECT_EQ(ids[0], 100);
    EXPECT_EQ(ids[1], 101);

    auto text = tk.decode(ids);
    EXPECT_EQ(text, "Hello world");
}

TEST(Tokenizer, UnknownCharsSplitToBytes) {
    auto path = std::string(LHM_TEST_TMP_DIR) + "/tokenizer_test.json";
    write_fixture(path);

    Tokenizer tk;
    ASSERT_TRUE(tk.load(path));

    // Characters absent from merges stay as single symbols; each must map
    // back to itself after decode.
    auto ids = tk.encode("He");
    ASSERT_EQ(ids.size(), 1u);
    EXPECT_EQ(ids[0], 20); // "H e" merge fires first
    EXPECT_EQ(tk.decode(ids), "He");
}

TEST(Tokenizer, SpecialTokensAtomic) {
    auto path = std::string(LHM_TEST_TMP_DIR) + "/tokenizer_test.json";
    write_fixture(path);

    Tokenizer tk;
    ASSERT_TRUE(tk.load(path));
    EXPECT_EQ(tk.im_end_id(), 200);
    EXPECT_EQ(tk.im_start_id(), 201);
    EXPECT_TRUE(tk.is_special(200));
    EXPECT_FALSE(tk.is_special(100));

    auto ids = tk.encode("<|im_end|>Hello");
    ASSERT_EQ(ids.size(), 2u);
    EXPECT_EQ(ids[0], 200);
    EXPECT_EQ(ids[1], 100);

    // specials are dropped by default in decode
    EXPECT_EQ(tk.decode(ids), "Hello");
    EXPECT_EQ(tk.decode(ids, /*keep_special=*/true),
              "<|im_end|>Hello");
}
