// BPE tokenizer（tokenizer.json 兼容，两种风格自动探测）：
//   - byte-level BBPE（Qwen 家族）：GPT-2 byte<->unicode 映射 + Ġ 空格；
//   - sentencepiece-▁ 风格（Gemma4 家族）：normalizer 把空格替换为
//     U+2581（▁），词表为 ▁ 前缀原始 UTF-8 串，byte_fallback
//     （<0xXX>）兜底未知码点。
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

namespace lhm {

class Tokenizer {
public:
    // Load from HuggingFace-style tokenizer.json (Qwen family).
    bool load(const std::string& path);
    // Load from an in-memory tokenizer.json (e.g. lmf embedded asset).
    bool load_from_memory(const std::string& json_text);
    bool loaded() const { return loaded_; }

    int vocab_size() const { return (int)vocab_.size(); }
    int eot_id() const { return eot_id_; }          // <|endoftext|>
    int im_start_id() const { return im_start_id_; }
    int im_end_id() const { return im_end_id_; }

    // Text -> token ids. Special tokens in text (e.g. <|im_end|>) are
    // recognized atomically.
    std::vector<int> encode(const std::string& text) const;

    // Token ids -> text. Special tokens are skipped unless keep_special.
    std::string decode(const std::vector<int>& ids, bool keep_special = false) const;

    bool is_special(int id) const;

private:
    bool bpe_one_chunk(const std::string& chunk,
                       std::vector<int>& out_ids) const;

    // sentencepiece-▁ 风格单 token 还原（<0xXX> → 字节，▁ → 空格）。
    void decode_sp_token(const std::string& tok, std::string& out) const;

    std::unordered_map<std::string, int> vocab_;    // token string -> id
    std::vector<std::string>           id_to_token_;
    std::unordered_map<std::string, int> merges_;   // "a b" -> rank
    std::unordered_map<int, bool>       special_;   // id -> is special
    int eot_id_       = -1;
    int im_start_id_  = -1;
    int im_end_id_    = -1;
    bool sp_style_    = false;   // true = Gemma4 sentencepiece-▁ 风格
    bool loaded_      = false;
};

} // namespace lhm
