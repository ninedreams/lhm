// Model 默认实现：parse_config 只解析各架构通用的键，架构特有的
// 键与推导由各模型覆盖 parse_config 自行处理（见 model.h 注释）。
#include "models/model.h"

namespace lhm {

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
