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

    // 张量不做全局索引：分片逐个打开、逐个张量流式转换，避免一次性
    // 持有全部张量数据（大模型/多分片时内存不足）。重名在流式过程中检测。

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
            if (a.find("Qwen3.5") != std::string::npos ||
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
        std::vector<std::pair<std::string, std::string>> embed_files = {
            {"tokenizer.json",         model_dir + "/tokenizer.json"},
            {"tokenizer_config.json",  model_dir + "/tokenizer_config.json"},
        };
        std::vector<std::string> components = {"text"};
        for (auto& [key, path] : embed_files) {
            namespace fs = std::filesystem;
            std::error_code ec;
            if (!fs::exists(path, ec) || ec) continue;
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

                const DtypeMap dm = map_dtype(e.dtype);
                uint64_t elems = 1;
                for (auto d : e.shape) elems *= (uint64_t)d;
                if (e.nbytes != elems * dm.esize)
                    die("bad tensor size for " + name + ": " +
                        std::to_string(e.nbytes) + " vs " +
                        std::to_string(elems * dm.esize));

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
                        // fp8 解码为 f32（lmf 无原生 fp8 dtype）
                        const uint8_t* src = (const uint8_t*)buf.data();
                        const bool     e4 = dm.kind == SrcKind::FP8_E4M3;
                        for (uint64_t i = 0; i < n; ++i)
                            f32buf[(size_t)i] =
                                e4 ? fp8_e4m3_to_f32(src[i])
                                   : fp8_e5m2_to_f32(src[i]);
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
        w.close();
    } catch (const std::exception& e) {
        die(e.what());
    }

    std::printf("wrote %s: %zu tensors\n", out_path.c_str(), n_tensors);
    return 0;
}
