// Model 默认实现：parse_config 只解析各架构通用的键，架构特有的
// 键与推导由各模型覆盖 parse_config 自行处理（见 model.h 注释）。
#include "models/model.h"

#include <cstring>

namespace lhm {

namespace {

class ThinkTagFilter final : public Model::StreamFilter {
public:
    explicit ThinkTagFilter(bool start_in_think) : in_think_(start_in_think) {}

    std::string feed(const std::string& piece) override {
        buf_ += piece;
        std::string out;
        size_t pos = 0;
        for (;;) {
            const size_t p = in_think_ ? buf_.find(kThinkClose, pos)
                                       : buf_.find(kThinkOpen, pos);
            if (p == std::string::npos) break;
            if (!in_think_) {
                out += buf_.substr(pos, p - pos);
            } else {
                think_buf_.clear();  // think 闭合：缓冲内容整体丢弃
            }
            // kThinkOpen/kThinkClose 是 const char*：用 strlen 而非 sizeof，
            // 否则 64-bit 上 sizeof(kThinkClose)-1==7 会漏掉 '>'。
            pos       = p + (in_think_ ? std::strlen(kThinkClose)
                                       : std::strlen(kThinkOpen));
            in_think_ = !in_think_;
            if (!in_think_) think_buf_.clear();
        }
        // 两种状态下都要保留最长标签（</think> 8 字节）的尾部在 buf_，
        // 否则 </think> 跨 piece 断开时无法与下一批拼合匹配。
        constexpr size_t kTailKeep = 8;
        const size_t     safe      = buf_.size() - pos > kTailKeep
                                         ? buf_.size() - pos - kTailKeep
                                         : 0;
        if (in_think_) {
            // think 内容整体缓冲（闭合丢弃，未闭合在 flush 时回吐）
            think_buf_ += buf_.substr(pos, safe);
        } else {
            if (safe > 0) out += buf_.substr(pos, safe);
        }
        buf_ = buf_.substr(pos + safe);
        return out;
    }

    std::string flush() override {
        if (!in_think_) return std::move(buf_);
        // 未闭合 think 段（截断）：回吐缓冲的思考内容与尾部未匹配片段
        think_buf_ += buf_;
        buf_.clear();
        return std::move(think_buf_);
    }

private:
    static constexpr const char* kThinkOpen  = "<think>";
    static constexpr const char* kThinkClose = "</think>";
    std::string buf_;
    std::string think_buf_;
    bool        in_think_ = false;
};

} // namespace

std::unique_ptr<Model::StreamFilter> Model::make_think_tag_filter(
    bool start_in_think) {
    return std::make_unique<ThinkTagFilter>(start_in_think);
}

bool Model::build_media_prompt(const media::ContentPart& part,
                               MediaPrompt& out) const {
    out = MediaPrompt{};
    const int n = media_token_count(part);
    if (n <= 0) return false;
    const std::string ph = media_placeholder(part.kind);
    if (ph.empty()) return false;
    out.text = media_span_prefix(part.kind);
    for (int i = 0; i < n; ++i) out.text += ph;
    out.text += media_span_suffix(part.kind);
    out.spans.push_back(MediaEmbSpan{ph, n, 0});
    return true;
}

ModelConfig Model::parse_config(const LmfReader& lmf) const {
    ModelConfig c;
    int64_t     v = 0;
    double      d = 0;
    std::string s;
    if (lmf.get_int("model.hidden_size", v))  c.hidden_size = (int)v;
    if (lmf.get_int("model.num_hidden_layers", v)) c.n_layers = (int)v;
    if (lmf.get_int("model.num_attention_heads", v)) c.n_heads = (int)v;
    if (lmf.get_int("model.num_key_value_heads", v)) c.n_kv_heads = (int)v;
    if (lmf.get_int("model.intermediate_size", v))
        c.intermediate_size = (int)v;
    if (lmf.get_int("model.vocab_size", v))    c.vocab_size = (int)v;
    if (lmf.get_int("model.max_position_embeddings", v))
        c.max_ctx = (int)v;
    if (lmf.get_int("model.eos_token_id", v))
        c.eos_token_id_hint = (int)v;
    if (lmf.get_float("model.rope_theta", d))  c.rope_theta = d;
    if (lmf.get_float("model.rms_norm_eps", d)) c.rms_eps = d;
    if (lmf.get_int("model.tie_word_embeddings", v))
        c.tie_embeddings = v != 0;
    if (lmf.get_string("arch", s))             c.arch = s;
    else if (lmf.get_string("model.model_type", s)) c.arch = s; // fallback
    if (lmf.get_int("model.head_dim", v)) c.head_dim = (int)v;
    // head_dim：config 显式给出时优先，否则按 hidden/n_heads 推导
    if (c.head_dim <= 0 && c.n_heads > 0 && c.hidden_size > 0)
        c.head_dim = c.hidden_size / c.n_heads;
    if (c.n_kv_heads <= 0) c.n_kv_heads = c.n_heads;
    return c;
}

} // namespace lhm
