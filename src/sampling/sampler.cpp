#include "sampling/sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "common/log.h"
#include "duma/reference_ops.h"

namespace lhm {

namespace {
// 候选 logits → 概率。数学在 L0（duma::ref::softmax_row），本文件不再自己
// 写一份 max/exp/求和：采样分布与模型内部 attention/router 的 softmax 必须
// 是同一条实现，否则同一个 logits 在不同路径上的概率会有 ulp 级分叉。
void softmax_inplace(std::vector<float>& v) {
    if (v.empty()) return;   // softmax_row 要求 n > 0
    duma::ref::softmax_row(v.data(), (int64_t)v.size(), v.data());
}

int sample_from(const std::vector<float>& probs, const std::vector<int>& idx,
                std::mt19937_64& rng) {
    std::uniform_real_distribution<float> uni(0.f, 1.f);
    const float r   = uni(rng);
    float       acc = 0;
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

    // 候选按 logits 降序。top_k 生效时只需要前 k 个：nth_element 是
    // O(n) 的平均选择，比全量 sort（152K 项、比较器随机访问 logits，
    // 缓存不友好）快一个量级；再只对这 k 个排序即可得到同样的候选集。
    const size_t n = logits.size();
    order_.resize(n);
    std::iota(order_.begin(), order_.end(), 0);
    const auto cmp = [&](int a, int b) { return logits[a] > logits[b]; };

    size_t keep = n;
    if (params_.top_k > 0 && (size_t)params_.top_k < n) {
        keep = (size_t)params_.top_k;
        std::nth_element(order_.begin(), order_.begin() + keep,
                         order_.end(), cmp);
        std::sort(order_.begin(), order_.begin() + keep, cmp);
    } else {
        std::sort(order_.begin(), order_.end(), cmp);
    }
    order_.resize(keep);

    // gather（top_p 与 temperature 共用同一份候选 logits）
    vbuf_.resize(keep);
    for (size_t k = 0; k < keep; ++k) vbuf_[k] = logits[order_[k]];

    if (params_.top_p > 0.f && params_.top_p < 1.f) {
        pbuf_.assign(vbuf_.begin(), vbuf_.end());
        softmax_inplace(pbuf_);
        float  acc = 0;
        size_t cut = 0;
        for (; cut < pbuf_.size(); ++cut) {
            acc += pbuf_[cut];
            if (acc >= params_.top_p) { ++cut; break; }
        }
        if (cut < order_.size()) {
            order_.resize(cut);
            vbuf_.resize(cut);
        }
    }

    // temperature + softmax -> 概率
    tbuf_.resize(vbuf_.size());
    const float inv_t = 1.f / params_.temperature;
    for (size_t k = 0; k < vbuf_.size(); ++k) tbuf_[k] = vbuf_[k] * inv_t;
    softmax_inplace(tbuf_);

    const int picked = sample_from(tbuf_, order_, rng_);
    LHM_TRACE("sample: {} candidates -> {}", order_.size(), picked);
    return picked;
}

} // namespace lhm
