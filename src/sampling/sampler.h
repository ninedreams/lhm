// Token sampling: greedy / temperature / top-k / top-p.
#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace lhm {

struct SampleParams {
    float    temperature = 0.8f; // <= 0 -> greedy
    int      top_k       = 40;   // <= 0 -> disabled
    float    top_p       = 0.95f;// <= 0 -> disabled
    uint64_t seed        = 42;   // 0 = nondeterministic
    // 重复惩罚：对最近 repeat_last_n 个已生成 token 的 logits 施加惩罚
    // （>0 除以 p、<0 乘以 p）。1.0 = 关闭。由 Engine::generate 施加，
    // 用于抑制小模型/量化模型在长文生成时的重复退化（否则不会自然
    // 产出停止符，一路复读到 max 而表现为“回答未完成”）。
    // 窗口须覆盖模型的整段重复单元（实测多模态图片描述段落约 100+ token，
    // 64 窗口无法阻止整段复读，256 可覆盖）。
    float    repeat_penalty = 1.1f;
    int      repeat_last_n  = 256;
};

class Sampler {
public:
    explicit Sampler(const SampleParams& p);

    // logits: one per vocab entry; returns sampled token id.
    int sample(const std::vector<float>& logits);
    // Deterministic argmax (ignores all params).
    static int argmax(const std::vector<float>& logits);
    // 当前采样参数（投机解码判定 greedy 用）
    const SampleParams& params() const { return params_; }

private:
    std::mt19937_64 rng_;
    SampleParams     params_;
    // sample() 的常驻工作缓冲：每 token 采样一次，原来每次新建 5 个
    // vector（152K vocabs 时 ~600KB 分配 + 清零）。复用后零分配。
    std::vector<int>   order_;
    std::vector<float> vbuf_;   // gather 后的候选 logits
    std::vector<float> pbuf_;   // softmax 概率
    std::vector<float> tbuf_;   // temperature 后的候选 logits
};

} // namespace lhm
