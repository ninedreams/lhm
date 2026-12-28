// 流式 think 标签过滤器单测（Model::make_think_tag_filter / StreamFilter）。
//
// 覆盖 ec0fb09 抽取的统一过滤器与 50c8dd4 的 strlen 修复：
//   1. <think> / </think> 跨任意 piece 边界的增量匹配（tokenizer 切分不可控）；
//   2. </think> 8 字节完整跳过（64-bit 上 sizeof(kThinkClose)-1==7 会漏出 '>'）；
//   3. start_in_think=true（Qwen4 prompt 已预填开标签）与 start_in_think=false
//      （Qwen3.5 关闭 think 时预填空 think 段）两种起点；
//   4. 未闭合 think 段（max_tokens 截断）在 flush 时回吐思考内容；
//   5. 模型侧 -think 开关：开启直通、关闭过滤，且与 build_chat_prompt 配套。
#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "lmf/lmf.h"
#include "models/model.h"
#include "models/model_registry.h"

using namespace lhm;

namespace {

std::string run_all(Model::StreamFilter& f,
                    const std::vector<std::string>& pieces) {
    std::string out;
    for (const auto& p : pieces) out += f.feed(p);
    out += f.flush();
    return out;
}

std::vector<std::string> chunk(const std::string& s, size_t n) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size(); i += n)
        out.push_back(s.substr(i, n));
    return out;
}

std::unique_ptr<Model> create_model(const char* path) {
    LmfReader lmf;
    lmf.open(path);
    const std::string arch = parse_arch(lmf);
    if (arch.empty()) return nullptr;
    auto model = ModelRegistry::instance().create(arch);
    if (!model) return nullptr;
    if (!model->init(model->parse_config(lmf), "cpu")) return nullptr;
    return model;
}

} // namespace

// 一次给定整段的过滤器语义（默认起点在 think 段外）。
TEST(ThinkFilter, BasicOpenClose) {
    auto f = Model::make_think_tag_filter(false);
    const std::string out = run_all(*f, {
        "Hello ", "<think>", "private reasoning", "</think>", "world"});
    EXPECT_EQ(out, "Hello world");
    EXPECT_EQ(out.find("private"), std::string::npos);
    EXPECT_EQ(out.find("think"), std::string::npos);
    EXPECT_EQ(out.find('>'), std::string::npos);
}

// 标签可能被 tokenizer 拆成任意碎片：按 1..9 字节逐块喂入，结果必须一致。
// 同时验证 </think> 跳过 8 字节而非 7 字节（否则 '>' 会漏进正文）。
TEST(ThinkFilter, CrossPieceTagsAtEveryChunkSize) {
    const std::string stream =
        "prefix<think>hidden chain-of-thought</think>suffix<think>more</think>!";
    const std::string want = "prefixsuffix!";
    for (size_t n = 1; n <= 9; ++n) {
        auto f = Model::make_think_tag_filter(false);
        const std::string out = run_all(*f, chunk(stream, n));
        EXPECT_EQ(out, want) << "chunk size = " << n;
        EXPECT_EQ(out.find('>'), std::string::npos) << "chunk size = " << n;
        EXPECT_EQ(out.find("hidden"), std::string::npos) << "chunk size = " << n;
    }
}

// 标签恰好跨两个 piece 断开，且断开位置处于标签内部。
TEST(ThinkFilter, TagSplitMidToken) {
    auto f = Model::make_think_tag_filter(false);
    const std::string out = run_all(*f, {
        "A<thi", "nk>reason", "</thi", "nk>B"});
    EXPECT_EQ(out, "AB");
}

// Qwen4：prompt 已预填 <think>，输出从 think 段内部开始。
TEST(ThinkFilter, StartInThink) {
    const std::string stream = "reasoning steps</think>final answer";
    for (size_t n = 1; n <= 9; ++n) {
        auto f = Model::make_think_tag_filter(true);
        const std::string out = run_all(*f, chunk(stream, n));
        EXPECT_EQ(out, "final answer") << "chunk size = " << n;
        EXPECT_EQ(out.find("reasoning"), std::string::npos)
            << "chunk size = " << n;
        EXPECT_EQ(out.find('>'), std::string::npos) << "chunk size = " << n;
    }
}

// max_tokens 截断导致 think 未闭合：缓冲的思考内容在 flush 时回吐。
TEST(ThinkFilter, TruncatedThinkReplayedOnFlush) {
    {
        auto f = Model::make_think_tag_filter(false);
        const std::string out = run_all(*f, {"Hi<think>unfinished thought"});
        EXPECT_EQ(out, "Hiunfinished thought");
    }
    {
        auto f = Model::make_think_tag_filter(true);
        const std::string out = run_all(*f, {"unfinished thought"});
        EXPECT_EQ(out, "unfinished thought");
    }
    // 尾部的未闭合标签片段也应原样回吐，不能吞掉字符。
    {
        auto f = Model::make_think_tag_filter(false);
        const std::string out = run_all(*f, {"hello<thi", "nk"});
        EXPECT_EQ(out, "hello<think");
    }
    // think 段内尾部残留的半截闭合标签，flush 时须连同思考内容一起回吐。
    {
        auto f = Model::make_think_tag_filter(true);
        const std::string out = run_all(*f, chunk("reason</thi", 1));
        EXPECT_EQ(out, "reason</thi");
    }
}

// 思考内容里的近似标签（非 </think>）不能误触发闭合。
TEST(ThinkFilter, NearTagInsideThinkIgnored) {
    auto f = Model::make_think_tag_filter(false);
    const std::string out = run_all(
        *f, chunk("<think>not </thunk> or </thinker> a tag</think>ok", 1));
    EXPECT_EQ(out, "ok");
}

// 模型 -think 开关：Qwen3.5 关闭 think 时预填空 think 段，过滤器从头匹配 <think>。
TEST(ThinkFilter, Qwen35ThinkSwitch) {
    auto m = create_model(LHM_TEST_FIXTURE_DIR "/tiny.lmf");
    ASSERT_NE(m, nullptr);
    ASSERT_TRUE(m->supports_think());

    m->set_think_enabled(true);
    EXPECT_NE(m->build_chat_prompt("hi").find("<think>"), std::string::npos);
    EXPECT_EQ(m->build_chat_prompt("hi").find("</think>"), std::string::npos);
    {
        auto f = m->create_stream_filter();
        EXPECT_EQ(run_all(*f, {"<think>reason", "</think>", "answer"}),
                  "<think>reason</think>answer");
    }

    m->set_think_enabled(false);
    EXPECT_NE(m->build_chat_prompt("hi").find("<think>\n\n</think>"),
              std::string::npos);
    {
        auto f = m->create_stream_filter();
        EXPECT_EQ(run_all(*f, {"<think>reason", "</thi", "nk>", "answer"}),
                  "answer");
    }
}

// Qwen4 的 prompt 始终预填 <think>；-think 关闭时过滤器必须从 think 段内开始。
TEST(ThinkFilter, Qwen4ThinkSwitch) {
    auto m = create_model(LHM_TEST_FIXTURE_DIR "/tiny_qwen4.lmf");
    ASSERT_NE(m, nullptr);
    ASSERT_TRUE(m->supports_think());
    EXPECT_NE(m->build_chat_prompt("hi").find("<think>"),
              std::string::npos);

    m->set_think_enabled(true);
    {
        auto f = m->create_stream_filter();
        EXPECT_EQ(run_all(*f, {"reason", "</think>", "answer"}),
                  "reason</think>answer");
    }

    m->set_think_enabled(false);
    {
        auto f = m->create_stream_filter();
        EXPECT_EQ(run_all(*f, {"reason", "</thi", "nk>", "answer"}),
                  "answer");
    }
}
