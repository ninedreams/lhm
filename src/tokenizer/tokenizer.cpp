#include "tokenizer/tokenizer.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <fstream>

#include <nlohmann/json.hpp>

#include "common/log.h"

using json = nlohmann::json;

namespace lhm {

namespace {

// Special-token names built at runtime to keep this source free of
// literal special-token strings.
std::string tok_eot()       { return "<|" + std::string("endoftext") + "|>"; }
std::string tok_im_start()  { return "<|" + std::string("im_start") + "|>"; }
std::string tok_im_end()    { return "<|" + std::string("im_end") + "|>"; }

// GPT-2 byte-level mapping: printable ASCII maps to itself, space maps to
// U+0120, other bytes map into the U+0100.. range.
std::string byte_encode(const std::string& raw) {
    // GPT-2 byte<->unicode table:
    //   33..126, 161..172, 174..255 map to themselves;
    //   0..32 -> 0x100..0x120, 127..160 -> 0x121..0x142, 173 -> 0x143
    std::string out;
    out.reserve(raw.size() * 2);
    auto push_utf8 = [&out](unsigned int cp) {
        if (cp < 0x80) {
            out.push_back((char)cp);
        } else if (cp < 0x800) {
            out.push_back((char)(0xc0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3f)));
        } else {
            out.push_back((char)(0xe0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3f)));
            out.push_back((char)(0x80 | (cp & 0x3f)));
        }
    };
    for (unsigned char c : raw) {
        if ((c >= 33 && c <= 126) || (c >= 0xa1 && c <= 0xac) ||
            (c >= 0xae && c <= 0xff)) {
            push_utf8(c);
        } else if (c <= 32) {
            push_utf8(0x100u + c);
        } else if (c >= 0x7f && c <= 0xa0) {
            push_utf8(0x121u + (c - 0x7f));
        } else { // 173
            push_utf8(0x143u);
        }
    }
    return out;
}


// Pre-tokenizer: approximation of the GPT-2/Qwen pattern.
// 近似 Qwen 的 pre-tokenizer（GPT-4 风格 regex 的轻量实现）：
//   - 连续"字母类"码点（ASCII 字母/数字/_ + 非 ASCII 中非标点者，覆盖
//     CJK 连写）合成一个 chunk（对应 [\p{L}\p{N}]+）
//   - 空格吸附到后面的词（GPT 风格 " word" chunk）
//   - 其余单码点成 chunk（标点、换行等）
// 修正点：此前每个 CJK 码点独立成 chunk，导致"你好"无法合并成
// 单 token（HF 参考：109266），跨字符 BPE 合并全部丢失。
std::vector<std::string> pretokenize(const std::string& text) {
    // UTF-8 解码一个码点
    auto next_cp = [&](size_t at, uint32_t& cp, size_t& len) {
        const unsigned char c = (unsigned char)text[at];
        if (c < 0x80) { cp = c; len = 1; return; }
        if ((c & 0xe0) == 0xc0) { cp = c & 0x1f; len = 2; }
        else if ((c & 0xf0) == 0xe0) { cp = c & 0x0f; len = 3; }
        else { cp = c & 0x07; len = 4; }
        for (size_t k = 1; k < len && at + k < text.size(); ++k)
            cp = (cp << 6) | ((unsigned char)text[at + k] & 0x3f);
    };
    // 非 ASCII 标点/符号块（近似 \p{P}\p{S}）：这些码点不成词
    auto cp_is_punct = [&](uint32_t cp) {
        return (cp >= 0x2000 && cp <= 0x206f) ||  // General Punct
               (cp >= 0x3000 && cp <= 0x303f) ||  // CJK 符号/标点
               (cp >= 0xff00 && cp <= 0xffef) ||  // 全角形式
               (cp >= 0x2e00 && cp <= 0x2e7f) ||  // CJK 补充标点
               (cp >= 0xfe30 && cp <= 0xfe4f);
    };
    auto cp_is_word = [&](uint32_t cp) {
        if (cp < 0x80)
            return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') ||
                   (cp >= '0' && cp <= '9') || cp == '_';
        return !cp_is_punct(cp);  // 非 ASCII：非标点一律视作字母类
    };
    std::vector<std::string> chunks;
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        uint32_t cp;
        size_t len;
        next_cp(i, cp, len);
        if (cp == ' ') {
            // GPT 风格：" word"（空格吸附后面的词）
            size_t j = i + 1;
            while (j < n) {
                uint32_t c2;
                size_t l2;
                next_cp(j, c2, l2);
                if (!cp_is_word(c2)) break;
                j += l2;
            }
            chunks.emplace_back(text.substr(i, j - i));
            i = j;
        } else if (cp_is_word(cp)) {
            size_t j = i + len;
            while (j < n) {
                uint32_t c2;
                size_t l2;
                next_cp(j, c2, l2);
                if (!cp_is_word(c2)) break;
                j += l2;
            }
            chunks.emplace_back(text.substr(i, j - i));
            i = j;
        } else {
            // 标点 / 换行等：单码点 chunk
            chunks.emplace_back(text.substr(i, len));
            i += len;
        }
    }
    return chunks;
}

// Decode one vocab token (byte-level) back to raw bytes.
std::string byte_decode_token(const std::string& tok) {
    std::string out;
    out.reserve(tok.size());
    size_t i = 0;
    while (i < tok.size()) {
        unsigned char c = (unsigned char)tok[i];
        if (c < 0x80) {
            out.push_back((char)c);
            ++i;
            continue;
        }
        size_t len = 1;
        unsigned int cp = c;
        if ((c & 0xe0) == 0xc0) {
            len = 2;
            cp = c & 0x1f;
        } else if ((c & 0xf0) == 0xe0) {
            len = 3;
            cp = c & 0x0f;
        } else if ((c & 0xf8) == 0xf0) {
            len = 4;
            cp = c & 0x07;
        }
        for (size_t k = 1; k < len && i + k < tok.size(); ++k)
            cp = (cp << 6) | ((unsigned char)tok[i + k] & 0x3f);
        i += len;
        // inverse of the byte_encode table
        if ((cp >= 0x100u && cp <= 0x120u))
            out.push_back((char)(cp - 0x100u));
        else if (cp >= 0x121u && cp <= 0x142u)
            out.push_back((char)(0x7f + (cp - 0x121u)));
        else if (cp == 0x143u)
            out.push_back((char)0xad);
        else if (cp <= 0xff)
            out.push_back((char)cp);
        // else: not produced by byte_encode; skip
    }
    return out;
}

} // namespace

bool Tokenizer::load(const std::string& path) {
    loaded_ = false;
    std::ifstream f(path);
    if (!f) {
        LHM_ERROR("tokenizer: cannot open {}", path);
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(f)),
                     std::istreambuf_iterator<char>());
    return load_from_memory(text);
}

bool Tokenizer::load_from_memory(const std::string& json_text) {
    loaded_ = false;
    json root;
    try {
        root = json::parse(json_text);
    } catch (const std::exception& e) {
        LHM_ERROR("tokenizer: bad JSON: {}", e.what());
        return false;
    }

    vocab_.clear();
    id_to_token_.clear();
    merges_.clear();
    special_.clear();

    // 风格探测：normalizer 为 Replace(" " -> "▁") 时是 Gemma4
    // sentencepiece-▁ 风格（词表是 ▁ 前缀原始 UTF-8 串）；
    // 否则按 Qwen byte-level BBPE 处理。
    sp_style_ = false;
    {
        const std::string kUnderscore = "\xE2\x96\x81";  // U+2581
        if (root.contains("normalizer") && root["normalizer"].is_object()) {
            const json& nm = root["normalizer"];
            if (nm.value("type", std::string()) == "Replace" &&
                nm.contains("pattern") &&
                nm["pattern"].value("String", std::string()) == " " &&
                nm.value("content", std::string()) == kUnderscore)
                sp_style_ = true;
        }
    }

    try {
        const json& model = root.at("model");
        for (auto& [tok, id] : model.at("vocab").items())
            vocab_[tok] = id.get<int>();
        // merges 两种序列化格式都兼容：
        //   旧版：["a b", ...]（空格拼接字符串）
        //   新版（Gemma4 等）：[["a","b"], ...]（数组对）
        for (auto& m : model.at("merges")) {
            std::string s;
            if (m.is_string()) {
                s = m.get<std::string>();
            } else if (m.is_array() && m.size() == 2 &&
                       m[0].is_string() && m[1].is_string()) {
                s = m[0].get<std::string>() + " " + m[1].get<std::string>();
            } else {
                LHM_ERROR("tokenizer: bad merges entry: {}", m.dump());
                return false;
            }
            merges_[s] = (int)merges_.size();
        }
    } catch (const std::exception& e) {
        LHM_ERROR("tokenizer: missing model section: {}", e.what());
        return false;
    }

    int max_id = -1;
    for (auto& [tok, id] : vocab_) {
        (void)tok;
        max_id = std::max(max_id, id);
    }
    id_to_token_.assign((size_t)(max_id + 1), std::string());
    for (auto& [tok, id] : vocab_)
        if (id >= 0 && (size_t)id < id_to_token_.size())
            id_to_token_[(size_t)id] = tok;

    // added tokens (specials)
    if (root.contains("added_tokens")) {
        for (auto& at : root["added_tokens"]) {
            const int id = at.at("id").get<int>();
            const std::string content = at.at("content").get<std::string>();
            const bool spec = at.value("special", true);
            vocab_.emplace(content, id);
            if (id >= (int)id_to_token_.size())
                id_to_token_.resize((size_t)id + 1);
            id_to_token_[(size_t)id] = content;
            special_[id] = spec;
        }
    }

    auto find_id = [&](const std::string& key) {
        auto it = vocab_.find(key);
        return it == vocab_.end() ? -1 : it->second;
    };
    eot_id_      = find_id(tok_eot());
    im_start_id_ = find_id(tok_im_start());
    im_end_id_   = find_id(tok_im_end());
    // 停止 token 家族回退链：不同架构的 EOT / turn 结束符不同。
    //   Qwen： / <|im_end|>（Qwen family defaults 兜底）
    //   Gemma4：<eos> / <turn|>；Gemma3：<eos> / <end_of_turn>
    //   Muse Glimmer：<|end_of_text|> / <|eot|>（ATEM 回合结束符）
    if (eot_id_ < 0) eot_id_ = find_id("<|end_of_text|>");
    if (eot_id_ < 0) eot_id_ = find_id("<eos>");
    if (eot_id_ < 0) eot_id_ = 151643;      // Qwen family defaults
    if (im_start_id_ < 0) im_start_id_ = 151644;
    if (im_end_id_ < 0) im_end_id_ = find_id("<|eot|>");
    if (im_end_id_ < 0) im_end_id_ = find_id("<end_of_turn>");
    if (im_end_id_ < 0) im_end_id_ = find_id("<turn|>");
    if (im_end_id_ < 0) im_end_id_ = 151645;

    loaded_ = true;
    LHM_DEBUG("tokenizer: {} vocab, {} merges, {} specials, "
              "eot={} im_start={} im_end={}",
              vocab_.size(), merges_.size(), special_.size(),
              eot_id_, im_start_id_, im_end_id_);
    return true;
}

bool Tokenizer::is_special(int id) const {
    auto it = special_.find(id);
    return it != special_.end() && it->second;
}

bool Tokenizer::bpe_one_chunk(const std::string& chunk,
                              std::vector<int>& out_ids) const {
    std::vector<std::string> syms;
    if (sp_style_) {
        // sentencepiece-▁ 风格（Gemma4）：符号 = 原始 UTF-8 码点，
        // 不做 GPT-2 byte<->unicode 映射（chunk 已把空格替换为 ▁）
        for (size_t i = 0; i < chunk.size();) {
            const unsigned char c = (unsigned char)chunk[i];
            size_t len = 1;
            if ((c & 0xe0) == 0xc0) len = 2;
            else if ((c & 0xf0) == 0xe0) len = 3;
            else if ((c & 0xf8) == 0xf0) len = 4;
            if (i + len > chunk.size()) len = chunk.size() - i;
            syms.emplace_back(chunk.substr(i, len));
            i += len;
        }
    } else {
        // Qwen byte-level：GPT-2 映射后按 2 字节符号切分
        std::string enc = byte_encode(chunk);
        for (size_t i = 0; i < enc.size();) {
            unsigned char c = (unsigned char)enc[i];
            size_t len = (c & 0x80) ? 2 : 1;
            syms.emplace_back(enc.substr(i, len));
            i += len;
        }
    }
    bool ok = true;
    while (syms.size() > 1) {
        int best_rank = -1;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            auto it = merges_.find(syms[i] + " " + syms[i + 1]);
            if (it != merges_.end() &&
                (best_rank < 0 || it->second < best_rank)) {
                best_rank = it->second;
                best_i = i;
            }
        }
        if (best_rank < 0) break;
        syms[best_i] += syms[best_i + 1];
        syms.erase(syms.begin() + (long)(best_i + 1));
    }
    // 未知符号只警告一次：decode/encode 每 token 都可能命中，刷屏
    // 既拖慢推理又淹没正常日志。用 atomic 做一次性门闩（原来是裸
    // static bool，server 多线程首次命中时会竞争）。
    static std::atomic<bool> warned{false};
    for (auto& s : syms) {
        auto it = vocab_.find(s);
        if (it != vocab_.end()) {
            out_ids.push_back(it->second);
            continue;
        }
        if (sp_style_) {
            // sentencepiece byte_fallback：未知码点按 UTF-8 字节
            // 逐字节查 <0xXX> 词元
            bool all = true;
            std::vector<int> fb;
            for (unsigned char b : s) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
                auto bt = vocab_.find(buf);
                if (bt == vocab_.end()) { all = false; break; }
                fb.push_back(bt->second);
            }
            if (all) {
                for (int id : fb) out_ids.push_back(id);
                continue;
            }
        }
        if (!warned.exchange(true, std::memory_order_relaxed)) {
            LHM_WARN("tokenizer: unknown symbol '{}' (warn once)", s);
        }
        ok = false;
    }
    return ok;
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    std::vector<int> ids;
    if (!loaded_) return ids;

    // added tokens（含 special=false 的 <think>/</think> 等）全部按
    // 原子匹配：HF 的 tokenizer 对 added_tokens 一律走原子 trie，
    // 只有 special 标志控制 decode 时是否隐藏（is_special）。若只原子
    // 匹配 special=true，chat 模板里的 </think> 会被拆成多个 BPE 片段，
    // 与训练时的 token 序列不一致（Qwen3.8-27B 非思考模板会直接输出
    // im_end）。按长度降序做贪心匹配。
    std::vector<std::pair<std::string, int>> specials;
    for (auto& [id, sp] : special_) {
        (void)sp;
        if (id < 0 || (size_t)id >= id_to_token_.size()) continue;
        const std::string& tok = id_to_token_[(size_t)id];
        if (!tok.empty()) specials.emplace_back(tok, id);
    }
    std::sort(specials.begin(), specials.end(),
              [](auto& a, auto& b) { return a.first.size() > b.first.size(); });

    size_t i = 0;
    while (i < text.size()) {
        bool matched = false;
        for (auto& [tok, id] : specials) {
            if (text.compare(i, tok.size(), tok) == 0) {
                ids.push_back(id);
                i += tok.size();
                matched = true;
                break;
            }
        }
        if (matched) continue;
        // consume until the next '<' (cheap boundary heuristic)
        size_t j = text.find('<', i + 1);
        if (j == std::string::npos) j = text.size();
        if (j == i) ++j; // literal '<'
        const std::string seg = text.substr(i, j - i);
        if (sp_style_) {
            // Gemma4 sentencepiece-▁：空格替换为 ▁ 后整段一次 BPE
            //（HF 顺序 normalizer -> model，无 pretokenizer 切分）
            std::string norm;
            norm.reserve(seg.size());
            for (char c : seg) {
                if (c == ' ')
                    norm += "\xE2\x96\x81";
                else
                    norm.push_back(c);
            }
            bpe_one_chunk(norm, ids);
        } else {
            for (auto& chunk : pretokenize(seg))
                bpe_one_chunk(chunk, ids);
        }
        i = j;
    }
    LHM_TRACE("encode: {} bytes -> {} ids", text.size(), ids.size());
    return ids;
}

// sentencepiece-▁ 单词元还原：<0xXX> → 字节；▁(U+2581) → 空格；
// 其余字节原样透传。
void Tokenizer::decode_sp_token(const std::string& tok,
                                std::string& out) const {
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    if (tok.size() == 6 && tok.compare(0, 3, "<0x") == 0 &&
        tok[5] == '>') {
        const int hi = hex(tok[3]), lo = hex(tok[4]);
        if (hi >= 0 && lo >= 0) {
            out.push_back((char)((hi << 4) | lo));
            return;
        }
    }
    static const std::string kU = "\xE2\x96\x81";  // U+2581 ▁
    size_t i = 0;
    while (i < tok.size()) {
        if (tok.compare(i, 3, kU) == 0) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(tok[i]);
            ++i;
        }
    }
}

std::string Tokenizer::decode(const std::vector<int>& ids,
                              bool keep_special) const {
    std::string out;
    for (int id : ids) {
        if (id < 0 || (size_t)id >= id_to_token_.size()) continue;
        if (!keep_special && is_special(id)) continue;
        if (sp_style_)
            decode_sp_token(id_to_token_[(size_t)id], out);
        else
            out += byte_decode_token(id_to_token_[(size_t)id]);
    }
    LHM_TRACE("decode: {} ids -> {} bytes", ids.size(), out.size());
    return out;
}

} // namespace lhm
