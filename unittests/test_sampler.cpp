#include <gtest/gtest.h>

#include <map>

#include "sampling/sampler.h"

using namespace lhm;

TEST(Sampler, GreedyArgmax) {
    SampleParams p;
    p.temperature = 0.f;
    Sampler s(p);
    std::vector<float> logits{0.1f, 3.0f, -1.f, 2.9f};
    EXPECT_EQ(s.sample(logits), 1);
    EXPECT_EQ(Sampler::argmax(logits), 1);
}

TEST(Sampler, TopKOneIsDeterministic) {
    SampleParams p;
    p.temperature = 1.0f;
    p.top_k = 1;
    p.top_p = 0.f;
    Sampler s(p);
    std::vector<float> logits{0.1f, 3.0f, -1.f};
    for (int i = 0; i < 20; ++i) EXPECT_EQ(s.sample(logits), 1);
}

TEST(Sampler, DistributionCoversSupport) {
    SampleParams p;
    p.temperature = 5.f;   // flat-ish
    p.top_k = 0;           // off
    p.top_p = 1.01f;       // off
    Sampler s(p);
    std::vector<float> logits{0.f, 0.1f, -0.1f};
    std::map<int, int> hist;
    for (int i = 0; i < 600; ++i) ++hist[s.sample(logits)];
    EXPECT_EQ(hist.size(), 3u); // every token sampled at least once
}

TEST(Sampler, TopPKeeperIsContiguousPrefix) {
    // top_k=2 -> only 2 candidates regardless of logits spread
    SampleParams p;
    p.temperature = 10.f;
    p.top_k = 2;
    p.top_p = 1.01f;
    Sampler s(p);
    std::vector<float> logits{5.f, 4.f, 3.f, 2.f};
    std::map<int, int> hist;
    for (int i = 0; i < 200; ++i) ++hist[s.sample(logits)];
    EXPECT_EQ(hist.size(), 2u);
    EXPECT_EQ(hist.count(0), 1);
    EXPECT_EQ(hist.count(1), 1);
}

TEST(Sampler, TopKOnLargeVocabAndBufferReuse) {
    // 真实 vocab 规模（Qwen 系 152K）下的 top-k：候选集必须恰好是
    // logits 最高的 k 个（nth_element + 局部排序路径），并且复用
    // sampler 内部缓冲不串味（连续调用不同长度 logits）。
    SampleParams p;
    p.temperature  = 1.f;
    p.top_k        = 5;
    p.top_p        = 1.01f;   // 关闭
    Sampler s(p);

    std::vector<float> logits(152064, 0.f);
    const int top[5] = {1000, 70000, 152063, 3, 4242};
    for (int i = 0; i < 5; ++i) logits[top[i]] = 9.f - (float)i * 0.5f;

    int seen[5] = {0, 0, 0, 0, 0};
    for (int i = 0; i < 300; ++i) {
        const int t = s.sample(logits);
        int       hit = -1;
        for (int j = 0; j < 5; ++j)
            if (t == top[j]) hit = j;
        ASSERT_GE(hit, 0) << "sampled token " << t << " is outside top-k";
        ++seen[hit];
    }
    for (int j = 0; j < 5; ++j) EXPECT_GT(seen[j], 0) << "top[" << j << "]";

    // 缓冲复用：换小 vocab 后仍只落在最大项
    std::vector<float> small{0.f, 5.f, 1.f};
    for (int i = 0; i < 20; ++i) EXPECT_EQ(s.sample(small), 1);
}
