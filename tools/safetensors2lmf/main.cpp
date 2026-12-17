// safetensors2lmf: convert HuggingFace safetensors weights (+config.json)
// into the lmf container. Supports multi-shard safetensors.
//
// Usage:
//   safetensors2lmf <model_dir> <out.lmf> [-dtype f32|f16]
//
// <model_dir> must contain: config.json, *.safetensors (or model.safetensors).
//
// 源权重 dtype 支持 F32 / F16 / BF16 / FP8(E4M3, E5M2)；BF16 与 FP8 在
// 转换时就地展开为 f32（lmf 无原生 bf16/fp8 dtype），再按 -dtype 决定
// 落盘为 f32 或 f16。多分片按文件逐个打开、逐张量流式转换，内存占用
// 只与单个最大张量有关，与分片数量无关。
#include "common/f16.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <gflags/gflags.h>
#include <nlohmann/json.hpp>

DEFINE_string(dtype, "f32", "output tensor dtype: f32 | f16");
DEFINE_uint64(max_mem_mb, 4096,
              "单张量转换的内存预算（MB）。张量峰值内存（源块 + f32 中间 + "
              "f16 输出）超过该值时自动分块流式转换，小内存机器可转换大模型");

#include "common/log.h"
#include "lmf/lmf.h"

using json = nlohmann::json;

namespace {

struct Shard {
    std::string path;
    std::ifstream file;
    json         header;
    uint64_t     data_base = 0; // header offset where data starts
};

struct TensorEntry {
    std::string shard_path; // "" if from single file
    uint64_t    offset = 0; // within shard data section
    uint64_t    nbytes = 0;
    std::vector<int64_t> shape;
    std::string dtype;
};

[[noreturn]] void die(const std::string& msg) {
    LHM_CRITICAL("safetensors2lmf: {}", msg);
    std::exit(1);
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) die("cannot open " + path);
    return std::string((std::istreambuf_iterator<char>(f)),
                       std::istreambuf_iterator<char>());
}

void open_shard(Shard& s) {
    std::ifstream& f = s.file;
    f.open(s.path, std::ios::binary);
    if (!f) die("cannot open " + s.path);
    uint64_t hlen = 0;
    f.read((char*)&hlen, 8);
    if (!f) die("bad safetensors header size in " + s.path);
    std::string hbuf((size_t)hlen, '\0');
    f.read(hbuf.data(), (std::streamsize)hlen);
    if (!f) die("truncated safetensors header in " + s.path);
    try {
        s.header = json::parse(hbuf);
    } catch (const std::exception& e) {
        die(std::string("bad JSON header in ") + s.path + ": " + e.what());
    }
    s.data_base = 8 + hlen;
}

// 源张量类型。浮点类（F32/F16/BF16/FP8）在需要时统一归一化为 f32，
// 再由 -dtype 决定最终落盘为 f32 或 f16；整数类原样透传。
enum class SrcKind {
    F32, F16, BF16,
    FP8_E4M3, FP8_E5M2,
    I32, I64, U8,
};

struct DtypeMap {
    uint32_t lmf_code;  // 落盘 dtype 码（浮点类先按 f32=0，f16 在转换时改写）
    uint64_t esize;     // 源元素字节数（校验 nbytes 用）
    SrcKind  kind;
};

// safetensors dtype string -> 落盘码 + 源元素大小 + 源类型。
// BF16 / FP8 映射到 lmf_code=0（f32）：lmf 无对应原生 dtype，转换时
// 就地展开成 f32（再按 -dtype 决定是否转 f16）。
DtypeMap map_dtype(const std::string& st) {
    if (st == "F32")  return {0, 4, SrcKind::F32};
    if (st == "F16")  return {1, 2, SrcKind::F16};
    if (st == "BF16") return {0, 2, SrcKind::BF16};
    // safetensors 规范：F8_E4M3（即 E4M3FN）/ F8_E5M2；兼容常见别名
    if (st == "F8_E4M3" || st == "F8_E4M3FN" || st == "F8_E4M3FNUZ")
        return {0, 1, SrcKind::FP8_E4M3};
    if (st == "F8_E5M2" || st == "F8_E5M2FNUZ")
        return {0, 1, SrcKind::FP8_E5M2};
    if (st == "I32")  return {2, 4, SrcKind::I32};
    if (st == "I64")  return {3, 8, SrcKind::I64};
    if (st == "U8")   return {4, 1, SrcKind::U8};
    die("unsupported safetensors dtype: " + st);
}

// FP8 E4M3FN -> f32：1 符号 / 4 指数(bias 7) / 3 尾数；无 inf，
// S.1111.111 为 NaN，最大值 ±448。
float fp8_e4m3_to_f32(uint8_t b) {
    const bool neg = (b & 0x80) != 0;
    const uint32_t e = (b >> 3) & 0xF;
    const uint32_t m = b & 0x7;
    float v;
    if (e == 0xF && m == 0x7) return std::nanf("");     // NaN
    if (e == 0x0) v = (float)m * std::ldexp(1.0f, -9);  // 次正规: m*2^-9
    else          v = (1.0f + (float)m / 8.0f) * std::ldexp(1.0f, (int)e - 7);
    return neg ? -v : v;
}

// FP8 E5M2 -> f32：1 符号 / 5 指数(bias 15) / 2 尾数；支持 inf/NaN。
float fp8_e5m2_to_f32(uint8_t b) {
    const bool neg = (b & 0x80) != 0;
    const uint32_t e = (b >> 2) & 0x1F;
    const uint32_t m = b & 0x3;
    if (e == 0x1F) {
        if (m == 0) return neg ? -INFINITY : INFINITY;
        return std::nanf("");
    }
    float v;
    if (e == 0x0) v = (float)m * std::ldexp(1.0f, -16); // 次正规: m*2^-16
    else          v = (1.0f + (float)m / 4.0f) * std::ldexp(1.0f, (int)e - 15);
    return neg ? -v : v;
}

} // namespace

int main(int argc, char** argv) {
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    if (argc < 3)
        die("usage: safetensors2lmf <model_dir> <out.lmf> [-dtype f32|f16]");
    const std::string model_dir = argv[1];
    const std::string out_path  = argv[2];
    if (FLAGS_dtype != "f32" && FLAGS_dtype != "f16")
        die("-dtype must be f32 or f16");
    const bool to_f16 = FLAGS_dtype == "f16";

    // --- config.json -----------------------------------------------------
    json config;
    try {
        config = json::parse(read_file(model_dir + "/config.json"));
    } catch (const std::exception& e) {
        die(std::string("cannot parse config.json: ") + e.what());
    }

    // --- discover shards -------------------------------------------------
    std::vector<std::string> shard_paths;
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        // 1) 单文件 model.safetensors 优先
        std::string single = model_dir + "/model.safetensors";
        if (fs::exists(single, ec) && !ec) {
            shard_paths.push_back(single);
        } else {
            // 2) 多分片。兼容 HuggingFace（model-XXXXX-of-YYYYY.safetensors）
            //    与 ModelScope（model.safetensors-XXXXX-of-YYYYY.safetensors）
            //    两种命名，按文件名排序保证权重顺序。
            for (const auto& entry : fs::directory_iterator(model_dir, ec)) {
                const std::string name = entry.path().filename().string();
                const std::string suffix = ".safetensors";
                if (name.rfind("model", 0) == 0 &&
                    name.size() > suffix.size() + 2 &&
                    name.compare(name.size() - suffix.size(),
                                 suffix.size(), suffix) == 0)
                    shard_paths.push_back(entry.path().string());
            }
            std::sort(shard_paths.begin(), shard_paths.end());
        }
    }
    if (shard_paths.empty())
        die("no safetensors files found in " + model_dir);

    // --- 分片 header 预扫（header 小，常驻内存可忽略）-------------------
    // Qwen4 需要跨张量/跨分片的信息，流式过程中拿不到：
    //   - FP8 权重的 per-tensor weight_scale / blockwise
    //     weight_scale_inv（sibling 张量，转换时乘入，不单独落盘）；
    //   - PLE 嵌入分片（ple_embedding.ngram_embedding.shard_*_of_*，
    //     沿 dim 0 拼接为单表）。
    // 权重数据本身仍然逐分片逐张量流式转换，内存占用不变。
    struct Meta {
        size_t      shard_idx = 0;
        uint64_t    data_base = 0;
        uint64_t    offset    = 0;
        std::string dtype;
        std::vector<int64_t> shape;
    };
    std::map<std::string, Meta> tindex;
    {
        for (size_t i = 0; i < shard_paths.size(); ++i) {
            Shard s;
            s.path = shard_paths[i];
            open_shard(s);
            for (auto it = s.header.begin(); it != s.header.end(); ++it) {
                const std::string& nm = it.key();
                if (nm == "__metadata__") continue;
                Meta m;
                m.shard_idx = i;
                m.data_base = s.data_base;
                m.dtype     = it.value().at("dtype").get<std::string>();
                for (auto& d : it.value().at("shape"))
                    m.shape.push_back(d.get<int64_t>());
                m.offset =
                    it.value().at("data_offsets")[0].get<uint64_t>();
                if (!tindex.emplace(nm, m).second)
                    die("duplicate tensor name across shards: " + nm);
            }
            s.file.close();
        }
    }

    // 读小张量为 f32 向量（scale 等常量，独立 ifstream 不打断流式读）
    const auto read_meta_f32 = [&](const Meta& m,
                                   std::vector<float>& out) -> bool {
        std::ifstream f(shard_paths[m.shard_idx], std::ios::binary);
        if (!f) return false;
        f.seekg((std::streamoff)(m.data_base + m.offset));
        uint64_t elems = 1;
        for (auto d : m.shape) elems *= (uint64_t)d;
        if (elems == 0) return false;
        const DtypeMap sdm = map_dtype(m.dtype);
        std::vector<char> raw((size_t)(elems * sdm.esize));
        f.read(raw.data(), (std::streamsize)raw.size());
        if (!f) return false;
        out.assign((size_t)elems, 0.f);
        for (uint64_t i = 0; i < elems; ++i) {
            switch (sdm.kind) {
            case SrcKind::F32:
                std::memcpy(&out[(size_t)i], &raw[(size_t)(i * 4)], 4);
                break;
            case SrcKind::F16:
                out[(size_t)i] = lhm::f16_bits_to_f32(
                    (uint16_t)(uint8_t)raw[(size_t)(i * 2)] |
                    (uint16_t)((uint16_t)(uint8_t)raw[(size_t)(i * 2 + 1)]
                               << 8));
                break;
            case SrcKind::BF16: {
                // bf16 = f32 高 16 位（little-endian：低字节在前）
                const uint32_t u =
                    (uint32_t)(uint8_t)raw[(size_t)(i * 2)] |
                    ((uint32_t)(uint8_t)raw[(size_t)(i * 2 + 1)] << 8);
                const uint32_t x = u << 16;
                std::memcpy(&out[(size_t)i], &x, 4);
                break;
            }
            case SrcKind::FP8_E4M3:
                out[(size_t)i] =
                    fp8_e4m3_to_f32((uint8_t)raw[(size_t)i]);
                break;
            case SrcKind::FP8_E5M2:
                out[(size_t)i] =
                    fp8_e5m2_to_f32((uint8_t)raw[(size_t)i]);
                break;
            default:
                return false;   // 整数类 scale 不支持（也不应出现）
            }
        }
        return true;
    };

    const auto ends_with = [](const std::string& s, const std::string& suf) {
        return s.size() >= suf.size() &&
               s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
    };
    // FP8 scale sibling（HF 命名随版本漂移，多候选）
    const auto is_scale_name = [&](const std::string& n) {
        return ends_with(n, "weight_scale") ||
               ends_with(n, "weight_scale_inv");
    };

    // PLE 嵌入分片合并计划（按 shard 序号排序）
    std::vector<std::string> ple_shards;
    {
        std::map<int, std::string> by_idx;
        static const std::string pfx =
            "ple_embedding.ngram_embedding.shard_";
        for (const auto& [nm, m] : tindex) {
            if (nm.rfind(pfx, 0) != 0) continue;
            const std::string rest = nm.substr(pfx.size());
            const size_t       of  = rest.find("_of_");
            if (of == std::string::npos || of == 0)
                die("bad PLE shard tensor name: " + nm);
            by_idx[std::atoi(rest.c_str())] = nm;
        }
        for (const auto& [i, nm] : by_idx) ple_shards.push_back(nm);
    }

    // --- write lmf ---------------------------------------------------------
    lhm::LmfWriter w;
    size_t n_tensors = 0;
    try {
        w.open(out_path);

        // KV: architecture + hyperparameters (prefix "model." to config keys)
        auto add_int = [&](const std::string& key, int64_t v) {
            lhm::LmfKV kv;
            kv.key = key; kv.type = lhm::LmfKVType::INT; kv.i = v;
            w.add_kv(kv);
        };
        auto add_str = [&](const std::string& key, const std::string& v) {
            lhm::LmfKV kv;
            kv.key = key; kv.type = lhm::LmfKVType::STRING; kv.s = v;
            w.add_kv(kv);
        };
        auto add_float = [&](const std::string& key, double v) {
            lhm::LmfKV kv;
            kv.key = key; kv.type = lhm::LmfKVType::FLOAT; kv.f = v;
            w.add_kv(kv);
        };

        std::string arch = "lhm";
        if (config.contains("architectures") && !config["architectures"].empty()) {
            std::string a = config["architectures"][0].get<std::string>();
            if (a.find("Qwen4") != std::string::npos) {
                // Qwen4ExpForConditionalGeneration / Qwen4ForCausalLM /
                // Qwen4MoeFor*（Qwen3.8-Flash-Next，llama.cpp "qwen4exp"）
                arch = "qwen4";
            } else if (a.find("Qwen3.5") != std::string::npos ||
                       a.find("Qwen3_5") != std::string::npos) {
                arch = "qwen3.5";
            } else if (a.find("Gemma4") != std::string::npos) {
                // Gemma4ForConditionalGeneration / Gemma4ForCausalLM
                arch = "gemma4";
            } else {
                die("unsupported architecture: " + a);
            }
        }
        add_str("arch", arch);
        add_str("source", "safetensors2lmf");

        // --- 内嵌资产：tokenizer.json / tokenizer_config.json ---------
        // 单文件自包含：本地部署不再需要散落的 tokenizer.json。
        // Qwen4 FP8 checkpoint 的 tokenizer 在 tokenizer-compat/ 子目录
        //（按 llama.cpp conversion/qwen4exp.py 的 fallback 顺序）。
        const auto first_exists = [&](const std::vector<std::string>& paths,
                                      std::string& out) {
            namespace fs = std::filesystem;
            for (const auto& p : paths) {
                std::error_code ec;
                if (fs::exists(p, ec) && !ec) {
                    out = p;
                    return true;
                }
            }
            return false;
        };
        std::vector<std::pair<std::string, std::vector<std::string>>>
            embed_files = {
                {"tokenizer.json",
                 {model_dir + "/tokenizer.json",
                  model_dir + "/tokenizer-compat/tokenizer.json"}},
                {"tokenizer_config.json",
                 {model_dir + "/tokenizer_config.json",
                  model_dir + "/tokenizer-compat/tokenizer_config.json"}},
        };
        std::vector<std::string> components = {"text"};
        for (auto& [key, paths] : embed_files) {
            std::string path;
            if (!first_exists(paths, path)) continue;
            const std::string content = read_file(path);
            w.add_asset(key, content.data(), content.size());
        }
        // 多模态：vision_config 展平为 vision.*，components 声明组件
        const bool multimodal =
            config.contains("vision_config") &&
            config["vision_config"].is_object();
        if (multimodal) {
            components.push_back("vision");
            for (auto it = config["vision_config"].begin();
                 it != config["vision_config"].end(); ++it) {
                if (it->is_boolean()) {
                    add_int("vision." + it.key(), it->get<bool>() ? 1 : 0);
                } else if (it->is_number_float()) {
                    add_float("vision." + it.key(), it->get<double>());
                } else if (it->is_number_integer()) {
                    add_int("vision." + it.key(), it->get<int64_t>());
                } else if (it->is_string()) {
                    add_str("vision." + it.key(), it->get<std::string>());
                }
            }
        }
        {
            lhm::LmfKV comp;
            comp.key = "components";
            comp.type = lhm::LmfKVType::ARRAY_STRING;
            comp.as = components;
            w.add_kv(comp);
        }
        {
            lhm::LmfKV mm;
            mm.key = "multimodal";
            mm.type = lhm::LmfKVType::BOOL;
            mm.b = multimodal;
            w.add_kv(mm);
        }
        // 多模态 Qwen3.5（Qwen3_5ForConditionalGeneration）的文本超参嵌套
        // 在 text_config 里；引擎 parse_config 只认平铺的 model.* 键。
        // 先写顶层，再让 text_config 覆盖/补充，保证拿到真实 hidden_size 等。
        json flat = config;
        if (config.contains("text_config") &&
            config["text_config"].is_object()) {
            for (auto it = config["text_config"].begin();
                 it != config["text_config"].end(); ++it) {
                // text_config 的键覆盖顶层同名键（如 model_type）
                flat[it.key()] = it.value();
            }
        }
        // rope 超参嵌套在 rope_parameters 里（rope_theta /
        // partial_rotary_factor），一并展平（Qwen 风格：扁平标量）
        if (flat.contains("rope_parameters") &&
            flat["rope_parameters"].is_object()) {
            for (auto it = flat["rope_parameters"].begin();
                 it != flat["rope_parameters"].end(); ++it)
                if (!it->is_object() && !it->is_array())
                    flat[it.key()] = it.value();
        }
        for (auto it = flat.begin(); it != flat.end(); ++it) {
            const std::string& k = it.key();
            // eos_token_id 列表（Qwen 风格 [151645, 151643]）：取首个
            // 作为标量落盘（模型 PLE 哈希截断用）
            if (it->is_array() && k == "eos_token_id" && !it->empty() &&
                (*it)[0].is_number_integer()) {
                add_int("model." + k, (*it)[0].get<int64_t>());
                continue;
            }
            if (it->is_boolean()) {
                // bool 写成 INT 0/1：parse_config 走 get_int（如
                // tie_word_embeddings 必须落盘，否则默认 false 导致
                // 输出层错误）
                add_int("model." + k, it->get<bool>() ? 1 : 0);
            } else if (it->is_number_float()) {
                // rope_theta / rms_norm_eps 等浮点超参必须落盘
                add_float("model." + k, it->get<double>());
            } else if (it->is_number_integer()) {
                add_int("model." + k, it->get<int64_t>());
            } else if (it->is_string()) {
                add_str("model." + k, it->get<std::string>());
            }
            // 数组/嵌套对象（layer_types、rope_parameters、vision_config
            // 等）不落盘；模型按默认约定处理
        }

        // ---- Gemma4 特有：layer_types 数组与按注意力类型嵌套的双 RoPE --
        // text_config.layer_types（ARRAY_STRING）：full / sliding 混合布局
        // 无法从标量推导，必须落盘。
        if (flat.contains("layer_types") && flat["layer_types"].is_array()) {
            lhm::LmfKV lt;
            lt.key = "model.layer_types";
            lt.type = lhm::LmfKVType::ARRAY_STRING;
            for (const auto& e : flat["layer_types"])
                lt.as.push_back(e.get<std::string>());
            w.add_kv(lt);
        }
        // Gemma4 风格 rope_parameters：
        //   {full_attention: {rope_theta, partial_rotary_factor},
        //    sliding_attention: {rope_theta}}
        if (flat.contains("rope_parameters") &&
            flat["rope_parameters"].is_object() &&
            flat["rope_parameters"].contains("full_attention")) {
            const json& rp = flat["rope_parameters"];
            auto rp_get = [&](const std::string& type,
                              const std::string& key) -> double {
                if (rp.contains(type) && rp[type].is_object() &&
                    rp[type].contains(key))
                    return rp[type].at(key).get<double>();
                return -1.0;
            };
            const double th_full =
                rp_get("full_attention", "rope_theta");
            const double th_slid =
                rp_get("sliding_attention", "rope_theta");
            const double partial =
                rp_get("full_attention", "partial_rotary_factor");
            if (th_full > 0) add_float("model.rope_theta", th_full);
            if (th_slid > 0) add_float("model.rope_local_theta", th_slid);
            if (partial > 0)
                add_float("model.partial_rotary_factor", partial);
        }

        // Tensors：分片逐个打开，按 data_offsets 顺序流式读取/转换/写盘。
        // 同一时刻只持有一个分片的文件句柄 + 一个张量的数据缓冲，
        // 因此内存占用与分片数量无关，只与单个最大张量有关。
        // 缓冲跨张量复用：源块 buf / f32 中间视图 f32buf / f16 输出 f16buf。
        // 超过 -max_mem_mb 预算的张量按 chunk 分块"读→转→写"，任一时刻
        // 驻留内存不超过预算，小内存机器也能转换。
        std::vector<char>     buf;
        std::vector<float>    f32buf;
        std::vector<uint16_t> f16buf;
        std::set<std::string> seen;
        for (auto& path : shard_paths) {
            Shard s;
            s.path = path;
            open_shard(s); // 打开该分片并解析 header

            // 收集本分片张量元数据，按数据偏移排序以实现顺序读取
            struct Ent {
                std::string name;
                std::string dtype;
                std::vector<int64_t> shape;
                uint64_t offset = 0;
                uint64_t nbytes = 0;
            };
            std::vector<Ent> ents;
            ents.reserve(s.header.size());
            for (auto it = s.header.begin(); it != s.header.end(); ++it) {
                const std::string& name = it.key();
                if (name == "__metadata__") continue;
                const json& t = it.value();
                Ent e;
                e.name = name;
                e.dtype = t.at("dtype").get<std::string>();
                for (auto& d : t.at("shape"))
                    e.shape.push_back(d.get<int64_t>());
                e.offset = t.at("data_offsets")[0].get<uint64_t>();
                e.nbytes = t.at("data_offsets")[1].get<uint64_t>() - e.offset;
                ents.push_back(std::move(e));
            }
            std::sort(ents.begin(), ents.end(),
                      [](const Ent& a, const Ent& b) {
                          return a.offset < b.offset;
                      });

            for (const auto& e : ents) {
                if (!seen.insert(e.name).second)
                    die("duplicate tensor name across shards: " + e.name);

                // Gemma4 多模态：视觉/音频塔与图像/音频 embedding 不参与
                // 文本推理，跳过（省盘省内存；lmf 仅文本组件）
                if (e.name.rfind("model.vision_tower.", 0) == 0 ||
                    e.name.rfind("model.audio_tower.", 0) == 0 ||
                    e.name.rfind("model.embed_vision.", 0) == 0 ||
                    e.name.rfind("model.embed_audio.", 0) == 0)
                    continue;

                // 多模态权重命名空间归一化
                std::string name = e.name;
                const std::string lm_prefix = "model.language_model.";
                if (name.rfind(lm_prefix, 0) == 0)
                    name = "model." + name.substr(lm_prefix.size());
                const std::string vis_prefix = "model.visual.";
                if (name.rfind(vis_prefix, 0) == 0)
                    name = "visual." + name.substr(vis_prefix.size());

                // Qwen4：FP8 scale 张量不单独落盘（转换时乘入权重）
                if (is_scale_name(name)) continue;
                // PLE 分片：主循环后统一合并落盘
                if (name.rfind("ple_embedding.ngram_embedding.shard_",
                               0) == 0)
                    continue;

                const DtypeMap dm = map_dtype(e.dtype);
                uint64_t elems = 1;
                for (auto d : e.shape) elems *= (uint64_t)d;
                if (e.nbytes != elems * dm.esize)
                    die("bad tensor size for " + name + ": " +
                        std::to_string(e.nbytes) + " vs " +
                        std::to_string(elems * dm.esize));

                // ---- Qwen4 FP8 scale（per-tensor / blockwise 128×128）----
                // weight_scale（标量，乘全张量）或 weight_scale_inv
                //（(rows/128, cols/128) 逐块）。sibling 命名多候选。
                float              wscale     = 1.f;
                std::vector<float> scale_inv;   // blockwise（行主序）
                int64_t            si_stride  = 0;   // scale_inv 列数
                int64_t            t_cols     =
                    e.shape.empty() ? (int64_t)elems : e.shape.back();
                if (dm.kind == SrcKind::FP8_E4M3 ||
                    dm.kind == SrcKind::FP8_E5M2) {
                    const Meta* sm = nullptr;
                    for (const std::string& cand :
                         {e.name + "_scale_inv", e.name + "_scale",
                          e.name + ".weight_scale_inv",
                          e.name + ".weight_scale"}) {
                        const auto it2 = tindex.find(cand);
                        if (it2 != tindex.end()) {
                            sm = &it2->second;
                            break;
                        }
                    }
                    if (sm == nullptr) {
                        LHM_WARN("FP8 张量 {} 无 scale sibling，按 scale=1 转换",
                                 name);
                    } else {
                        std::vector<float> sv;
                        if (!read_meta_f32(*sm, sv))
                            die("无法读取 scale 张量: " + e.name);
                        uint64_t sel = 1;
                        for (auto d : sm->shape) sel *= (uint64_t)d;
                        if (sel == 1) {
                            wscale = sv[0];
                        } else if (sel > 1 && sm->shape.size() == 2) {
                            scale_inv = std::move(sv);
                            si_stride = sm->shape[1];
                            LHM_INFO("{}: blockwise scale_inv {}x{}",
                                     name, sm->shape[0], sm->shape[1]);
                        } else {
                            die("不支持的 scale 形状: " + e.name);
                        }
                    }
                }

                // ---- 输出格式（整张量固定）----
                // 浮点类源（F32/BF16/FP8）归一化到 f32 视图，再按 -dtype
                // 落盘 f32/f16；F16 与整数类原样透传。
                const bool norm_f32 =
                    dm.kind == SrcKind::BF16 || dm.kind == SrcKind::FP8_E4M3 ||
                    dm.kind == SrcKind::FP8_E5M2;
                uint32_t out_dtype = dm.lmf_code;
                uint64_t out_esize = dm.esize;
                if (dm.lmf_code == 0 && to_f16) {
                    out_dtype = 1;
                    out_esize = 2;
                }

                // ---- 内存预算与分块 ----
                // 单元素峰值 = 源块 + f32 中间视图（可选）+ f16 输出（可选）。
                // 峰值超过 -max_mem_mb 时按 chunk 分块流式"读→转→写"。
                const uint64_t per_elem = dm.esize + (norm_f32 ? 4 : 0) +
                                          (out_esize > 0 &&
                                               out_dtype != dm.lmf_code
                                           ? out_esize
                                           : 0);
                const uint64_t budget =
                    FLAGS_max_mem_mb * uint64_t(1024) * uint64_t(1024);
                uint64_t chunk = elems;
                if (per_elem * elems > budget && per_elem > 0)
                    chunk = std::max<uint64_t>(256, budget / per_elem);
                chunk = std::min<uint64_t>(chunk, elems);
                if (chunk < elems)
                    LHM_INFO("{}: {} elems 超过 {}MB 预算，按 {} elems/块流式转换",
                             name, elems, FLAGS_max_mem_mb, chunk);

                // 只读取本张量数据（分块）
                s.file.clear();
                s.file.seekg((std::streamoff)(s.data_base + e.offset));
                buf.resize((size_t)(chunk * dm.esize));
                f32buf.resize(norm_f32 ? (size_t)chunk : 0);
                f16buf.resize(dm.lmf_code == 0 && to_f16 ? (size_t)chunk : 0);

                w.begin_tensor(name, e.shape, out_dtype, out_esize * elems);
                for (uint64_t off = 0; off < elems; off += chunk) {
                    const uint64_t n = std::min<uint64_t>(chunk, elems - off);
                    s.file.read(buf.data(), (std::streamsize)(n * dm.esize));
                    if (!s.file) die("short read on " + e.name);

                    const void* data_ptr = buf.data();
                    uint64_t    data_bytes = n * dm.esize;
                    if (dm.kind == SrcKind::BF16) {
                        // bf16 是 f32 的高 16 位，移位无损展开
                        const uint16_t* src = (const uint16_t*)buf.data();
                        for (uint64_t i = 0; i < n; ++i) {
                            const uint32_t u = (uint32_t)src[i] << 16;
                            std::memcpy(&f32buf[(size_t)i], &u, 4);
                        }
                        data_ptr = f32buf.data();
                        data_bytes = n * 4;
                    } else if (dm.kind == SrcKind::FP8_E4M3 ||
                               dm.kind == SrcKind::FP8_E5M2) {
                        // fp8 解码为 f32（lmf 无原生 fp8 dtype），
                        // 乘入 Qwen4 scale（标量或 128×128 blockwise）
                        const uint8_t* src = (const uint8_t*)buf.data();
                        const bool     e4 = dm.kind == SrcKind::FP8_E4M3;
                        for (uint64_t i = 0; i < n; ++i) {
                            float v = e4 ? fp8_e4m3_to_f32(src[i])
                                         : fp8_e5m2_to_f32(src[i]);
                            if (!scale_inv.empty()) {
                                const uint64_t gidx = off + i;
                                const int64_t  r =
                                    t_cols > 0
                                        ? (int64_t)(gidx / (uint64_t)t_cols)
                                        : 0;
                                const int64_t cc =
                                    t_cols > 0
                                        ? (int64_t)(gidx % (uint64_t)t_cols)
                                        : (int64_t)gidx;
                                v *= scale_inv[(size_t)(r / 128) *
                                               (size_t)si_stride +
                                               (size_t)(cc / 128)];
                            } else {
                                v *= wscale;
                            }
                            f32buf[(size_t)i] = v;
                        }
                        data_ptr = f32buf.data();
                        data_bytes = n * 4;
                    }

                    if (dm.lmf_code == 0 && to_f16) {
                        // f32 -> f16（编译器原生半精度，RNE）
                        const float* src = (const float*)data_ptr;
                        for (uint64_t i = 0; i < n; ++i)
                            f16buf[(size_t)i] = lhm::f32_to_f16_bits(src[i]);
                        data_ptr = f16buf.data();
                        data_bytes = n * 2;
                    }
                    w.add_tensor_chunk(data_ptr, data_bytes);
                }
                ++n_tensors;
            }
            s.file.close();
        }

        // ---- Qwen4 PLE：n-gram 哈希嵌入分片合并为单表 -----------------
        // ple_embedding.ngram_embedding.shard_XXXXX_of_YYYYY 沿 dim 0
        //（行）拼接；可选 weight_scale（标量）乘入。逐行流式，内存占用
        // 与行宽成正比。
        if (!ple_shards.empty()) {
            int64_t rows = 0, cols = -1;
            for (const auto& nm : ple_shards) {
                const Meta& m = tindex.at(nm);
                if (m.shape.size() != 2)
                    die("PLE 分片非 2D: " + nm);
                if (cols < 0) cols = m.shape[1];
                if (m.shape[1] != cols)
                    die("PLE 分片列宽不一致: " + nm);
                rows += m.shape[0];
            }
            float ple_scale = 1.f;
            {
                const auto it2 =
                    tindex.find("ple_embedding.ngram_embedding.weight_scale");
                std::vector<float> sv;
                if (it2 != tindex.end() && read_meta_f32(it2->second, sv) &&
                    sv.size() == 1)
                    ple_scale = sv[0];
            }
            const uint64_t total = (uint64_t)rows * (uint64_t)cols;
            std::vector<int64_t> mshape = {rows, cols};
            w.begin_tensor("ple_embedding.ngram_embedding.weight", mshape,
                           to_f16 ? 1u : 0u,
                           (to_f16 ? 2u : 4u) * total);
            std::vector<char>  rbuf;
            std::vector<float> frow;
            std::vector<uint16_t> hrow;
            for (const auto& nm : ple_shards) {
                const Meta&      m = tindex.at(nm);
                const DtypeMap   pdm = map_dtype(m.dtype);
                std::ifstream    f(shard_paths[m.shard_idx],
                                std::ios::binary);
                if (!f) die("cannot open PLE shard " + nm);
                f.seekg((std::streamoff)(m.data_base + m.offset));
                rbuf.resize((size_t)((uint64_t)cols * pdm.esize));
                frow.resize((size_t)cols);
                if (to_f16) hrow.resize((size_t)cols);
                for (int64_t r = 0; r < m.shape[0]; ++r) {
                    f.read(rbuf.data(), (std::streamsize)rbuf.size());
                    if (!f) die("short read on PLE shard " + nm);
                    for (int64_t j = 0; j < cols; ++j) {
                        float v = 0.f;
                        switch (pdm.kind) {
                        case SrcKind::F32:
                            std::memcpy(&v, &rbuf[(size_t)(j * 4)], 4);
                            break;
                        case SrcKind::F16: {
                            const uint16_t u =
                                (uint16_t)(uint8_t)rbuf[(size_t)(j * 2)] |
                                (uint16_t)((uint16_t)(uint8_t)
                                               rbuf[(size_t)(j * 2 + 1)]
                                           << 8);
                            v = lhm::f16_bits_to_f32(u);
                            break;
                        }
                        case SrcKind::BF16: {
                            const uint32_t u =
                                (uint32_t)(uint8_t)rbuf[(size_t)(j * 2)] |
                                ((uint32_t)(uint8_t)
                                     rbuf[(size_t)(j * 2 + 1)]
                                 << 8);
                            const uint32_t x = u << 16;
                            std::memcpy(&v, &x, 4);
                            break;
                        }
                        case SrcKind::FP8_E4M3:
                            v = fp8_e4m3_to_f32(
                                (uint8_t)rbuf[(size_t)j]);
                            break;
                        case SrcKind::FP8_E5M2:
                            v = fp8_e5m2_to_f32(
                                (uint8_t)rbuf[(size_t)j]);
                            break;
                        default:
                            die("PLE 分片 dtype 不支持: " + nm);
                        }
                        frow[(size_t)j] = v * ple_scale;
                    }
                    if (to_f16) {
                        for (int64_t j = 0; j < cols; ++j)
                            hrow[(size_t)j] =
                                lhm::f32_to_f16_bits(frow[(size_t)j]);
                        w.add_tensor_chunk(hrow.data(),
                                           (size_t)cols * 2);
                    } else {
                        w.add_tensor_chunk(frow.data(),
                                           (size_t)cols * 4);
                    }
                }
            }
            ++n_tensors;
            LHM_INFO("ple_embedding.ngram_embedding: {} 分片合并为 {}x{}"
                     "（scale={}）",
                     ple_shards.size(), rows, cols, ple_scale);
        }
        w.close();
    } catch (const std::exception& e) {
        die(e.what());
    }

    std::printf("wrote %s: %zu tensors\n", out_path.c_str(), n_tensors);
    return 0;
}
