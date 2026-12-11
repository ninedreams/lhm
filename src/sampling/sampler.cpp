#include "sampling/sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "common/log.h"

namespace lhm {

namespace {
// Softmax over a compact value vector (already gathered/filtered).
std::vector<float> softmax_compact(const std::vector<float>& v) {
    float mx = -1e30f;
    for (float x : v) mx = std::max(mx, x);
    std::vector<float> p(v.size());
    float sum = 0;
    for (size_t k = 0; k < v.size(); ++k) {
        p[k] = std::exp(v[k] - mx);
        sum += p[k];
    }
    for (auto& x : p) x /= sum;
    return p;
}

int sample_from(const std::vector<float>& probs,
                const std::vector<int>& idx, std::mt19937_64& rng) {
    std::uniform_real_distribution<float> uni(0.f, 1.f);
    float r = uni(rng);
    float acc = 0;
    for (size_t k = 0; k < probs.size(); ++k) {
        acc += probs[k];
        if (r <= acc) return idx[k];
    }
    return idx.back();
}
} // namespace

Sampler::Sampler(const SampleParams& p) : params_(p) {
    const uint64_t seed = p.seed ? p.seed : std::random_device{}();
    rng_.seed(seed);
    LHM_DEBUG("sampler: seed={} temp={} top_k={} top_p={} rep={}x{}",
              seed, p.temperature, p.top_k, p.top_p,
              p.repeat_penalty, p.repeat_last_n);
}

int Sampler::argmax(const std::vector<float>& logits) {
    int best = 0;
    for (size_t i = 1; i < logits.size(); ++i)
        if (logits[i] > logits[best]) best = (int)i;
    return best;
}

int Sampler::sample(const std::vector<float>& logits) {
    if (logits.empty())
        return -1; // no candidates (e.g. empty forward)
    if (params_.temperature <= 0.f) {
        const int id = argmax(logits);
        LHM_TRACE("sample: greedy -> {}", id);
        return id;
    }

    // candidate set after top-k / top-p filtering
    std::vector<int> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return logits[a] > logits[b]; });

    if (params_.top_k > 0 && (size_t)params_.top_k < order.size())
        order.resize((size_t)params_.top_k);

    if (params_.top_p > 0.f && params_.top_p < 1.f) {
        std::vector<float> v(order.size());
        for (size_t k = 0; k < order.size(); ++k)
            v[k] = logits[order[k]];
        std::vector<float> p = softmax_compact(v);
        float acc = 0;
        size_t keep = 0;
        for (; keep < p.size(); ++keep) {
            acc += p[keep];
            if (acc >= params_.top_p) { ++keep; break; }
        }
        if (keep < order.size()) order.resize(keep);
    }

    // temperature
    std::vector<float> t(order.size());
    for (size_t k = 0; k < order.size(); ++k)
        t[k] = logits[order[k]] / params_.temperature;
    std::vector<float> probs = softmax_compact(t);
    const int picked = sample_from(probs, order, rng_);
    LHM_TRACE("sample: {} candidates -> {}", order.size(), picked);
    return picked;
}

} // namespace lhm
