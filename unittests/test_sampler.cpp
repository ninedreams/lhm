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
