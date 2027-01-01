// safetensors -> lmf 转换核心实现（h2 工具共用）。
#include "convert.h"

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

#include <nlohmann/json.hpp>

#include "common/log.h"
#include "lmf/lmf.h"
#include "quant/quant.h"

using json = nlohmann::json;

namespace lhm::conv {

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
    LHM_CRITICAL("lhm-safetensors2lmf: {}", msg);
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
// 再由 -dtype（auto/f32/f16/bf16/fp8）决定最终落盘类型；整数类原样透传。
enum class SrcKind {
    F32, F16, BF16,
    FP8_E4M3, FP8_E5M2,
    I32, I64, U8,
};

struct DtypeMap {
    uint32_t lmf_code;  // 源类型对应的 lmf 码（浮点类实际落盘由 resolve_target 决定）
    uint64_t esize;     // 源元素字节数（校验 nbytes 用）
    SrcKind  kind;
};

// safetensors dtype string -> lmf 码 + 源元素大小 + 源类型。
// FP8 映射到 lmf_code=0（f32）：lmf 无裸 fp8，转换时先按 scale 展开成
// f32；实际落盘类型由 resolve_target 按 -dtype 决定。
DtypeMap map_dtype(const std::string& st) {
    if (st == "F32")  return {0, 4, SrcKind::F32};
    if (st == "F16")  return {1, 2, SrcKind::F16};
    if (st == "BF16") return {5, 2, SrcKind::BF16};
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
    
    
    // 单个浮点张量的落盘目标（整数类不参与，原样透传）
    enum class Target { F32, F16, BF16, FP8 };
    
    bool is_int_kind(SrcKind k) {
        return k == SrcKind::I32 || k == SrcKind::I64 || k == SrcKind::U8;
    }
    
    // 源类型 + -dtype -> 落盘目标。auto 下"源是什么就转什么"：
    // F32→f32、F16→f16、BF16→bf16、FP8→fp8。
    Target resolve_target(SrcKind k, DtypeMode want) {
        switch (want) {
            case DtypeMode::F32:  return Target::F32;
            case DtypeMode::F16:  return Target::F16;
            case DtypeMode::BF16: return Target::BF16;
            case DtypeMode::FP8:  return Target::FP8;
            case DtypeMode::Auto: break;
        }

        switch (k) {
            case SrcKind::F32: return Target::F32;
            case SrcKind::F16: return Target::F16;
            case SrcKind::BF16: return Target::BF16;
            case SrcKind::FP8_E4M3:
            case SrcKind::FP8_E5M2: return Target::FP8;
            default: return Target::F32;
        }
    }

// 名字是否命中逗号分隔的 keep 子串列表
bool name_kept(const std::string& name, const std::string& keep_csv) {
    size_t pos = 0;
    while (pos <= keep_csv.size()) {
        const size_t comma = keep_csv.find(',', pos);
        const std::string sub = keep_csv.substr(
            pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!sub.empty() && name.find(sub) != std::string::npos) return true;
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return false;
}

// 量化类型的块元素数（基础块 32 / K-quant 超块 256）
int quant_block_elems(lhm::quant::Type t) {
    return (t == lhm::quant::Type::Q8_0 || t == lhm::quant::Type::Q4_0 ||
            t == lhm::quant::Type::FP8)
               ? lhm::quant::kBlockSize
               : lhm::quant::kQK_K;
}

// 选择张量所属量化策略：归一化后以 assistant. 开头的张量属于 drafter，
// 指定了 assistant_policy 时优先用它，否则回退到主模型 policy。
const std::string& quant_policy_for(const QuantOptions& q,
                                    const std::string& name) {
    if (name.rfind("assistant.", 0) == 0 && !q.assistant_policy.empty())
        return q.assistant_policy;
    return q.policy;
}

// FP8 是块量化（block=32）：2D 以上张量按行主序展平为 (rows, cols)，
// 行宽取最后一维（MoE 专家权重 [E, R, C] 行宽是 C，不是 R*C），
// 不是 32 的整数倍时加载期 gemv 会拒绝（行宽不对齐块大小）。与
// lhm-quantize 一致：跳过量化并告警，退回非量化类型保证产物可加载。
bool fp8_row_aligned(const std::vector<int64_t>& shape) {
    if (shape.size() <= 1) return true;
    const uint64_t cols = (uint64_t)shape.back();
    return cols % (uint64_t)lhm::quant::kBlockSize == 0;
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

// 从 config.json 的 architectures[0] 推断 lmf arch 标识。
// 未来新增模型在此扩展分支即可，main 不感知具体模型名。
std::string detect_arch(const json& config) {
    std::string arch = "lhm";
    if (config.contains("architectures") && !config["architectures"].empty()) {
        std::string a = config["architectures"][0].get<std::string>();
        if (a.find("Qwen4") != std::string::npos) {
            // Qwen4ExpForConditionalGeneration / Qwen4ForCausalLM /
            // Qwen4MoeFor*（Qwen3.8-Flash-Next，llama.cpp "qwen4exp"）
            arch = "qwen4";
        } else if (a.find("Qwen3.5") != std::string::npos ||
                   a.find("Qwen3_5") != std::string::npos ||
                   a.find("Qwen3.8") != std::string::npos ||
                   a.find("Qwen3_8") != std::string::npos) {
            // Qwen3.8-27B 的 HF 架构名仍是 Qwen3_5ForConditionalGeneration
            // （model_type=qwen3_5），靠 text_config.output_gate_type 区分
            // Qwen3.8 系列（Qwen3.5-4B 无该键）。两者共用 lhm 的 Qwen35
            // 实现，仅 arch 名不同（registry 对两组名字都注册）。
            const bool has_gate_type =
                config.contains("text_config") &&
                config["text_config"].is_object() &&
                config["text_config"].contains("output_gate_type");
            const bool qwen38 =
                a.find("Qwen3.8") != std::string::npos ||
                a.find("Qwen3_8") != std::string::npos || has_gate_type;
            // Qwen3.5-4B 本身是多模态模型（config.json 内嵌
            // vision_config，Qwen3_5ForConditionalGeneration）：
            // 带视觉塔的标 VL arch，走 Qwen35VL（视觉塔 + 文本栈）
            const bool vl = config.contains("vision_config");
            if (qwen38)
                arch = vl ? "qwen38_vl" : "qwen3.8";
            else
                arch = vl ? "qwen35_vl" : "qwen3.5";
        } else if (a.find("Gemma4") != std::string::npos) {
            // Gemma4ForConditionalGeneration / Gemma4ForCausalLM
            arch = "gemma4";
        } else if (a.find("MuseGlimmer") != std::string::npos) {
            // MuseGlimmerForConditionalGeneration（Muse Glimmer 1.5）：
            // 文本栈 + 视觉塔走 lhm 的 muse_glimmer；DFlash2 drafter
            //（MuseGlimmerAssistantModel）经 -assistant <dir> 并入同一
            // lmf（assistant.* 前缀），模型侧按其实现 DFlash2 投机钩子。
            if (a.find("Assistant") != std::string::npos)
                die("unsupported architecture: " + a +
                    " (MuseGlimmer assistant/drafter 须随主模型一起转换："
                    "lhm-safetensors2lmf <main_dir> <out.lmf> "
                    "-assistant <drafter_dir>)");
            arch = "muse_glimmer";
        } else {
            die("unsupported architecture: " + a);
        }
    }
    return arch;
}

// 分片 header 预扫的张量元数据（跨分片索引）
struct Meta {
    size_t      shard_idx = 0;
    uint64_t    data_base = 0;
    uint64_t    offset    = 0;
    std::string dtype;
    std::vector<int64_t> shape;
};

// 发现 model_dir 下的 safetensors 分片文件
std::vector<std::string> discover_shards(const std::string& model_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<std::string> shard_paths;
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
    if (shard_paths.empty())
        die("no safetensors files found in " + model_dir);
    return shard_paths;
}

// 分片 header 预扫：构建跨分片张量索引
std::map<std::string, Meta> scan_tensor_index(
    const std::vector<std::string>& shard_paths) {
    std::map<std::string, Meta> tindex;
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
    return tindex;
}

// 读小张量为 f32 向量（scale 等常量，独立 ifstream 不打断流式读）
bool read_meta_f32(const std::vector<std::string>& shard_paths,
                   const Meta& m, std::vector<float>& out) {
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
            const uint32_t u =
                (uint32_t)(uint8_t)raw[(size_t)(i * 2)] |
                ((uint32_t)(uint8_t)raw[(size_t)(i * 2 + 1)] << 8);
            const uint32_t x = u << 16;
            std::memcpy(&out[(size_t)i], &x, 4);
            break;
        }
        case SrcKind::FP8_E4M3:
            out[(size_t)i] = fp8_e4m3_to_f32((uint8_t)raw[(size_t)i]);
            break;
        case SrcKind::FP8_E5M2:
            out[(size_t)i] = fp8_e5m2_to_f32((uint8_t)raw[(size_t)i]);
            break;
        default:
            return false;
        }
    }
    return true;
}

// FP8 scale sibling 判断（HF 命名随版本漂移，多候选）
bool is_scale_name(const std::string& n) {
    const auto ends_with = [](const std::string& s, const std::string& suf) {
        return s.size() >= suf.size() &&
               s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
    };
    return ends_with(n, "weight_scale") ||
           ends_with(n, "weight_scale_inv");
}

// PLE 嵌入分片合并计划（按 shard 序号排序）
std::vector<std::string> collect_ple_shards(
    const std::map<std::string, Meta>& tindex) {
    std::vector<std::string> ple_shards;
    std::map<int, std::string> by_idx;
    // 真实 HF 权重在 model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_*.weight
    // 兼容转换后的 model.layers.1.ple.ple_embedding.ngram_embedding.shard_*.weight
    // 兼容顶层 ple_embedding.ngram_embedding.shard_*.weight
    static const std::string pfx1 =
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_";
    static const std::string pfx2 =
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_";
    static const std::string pfx3 =
        "ple_embedding.ngram_embedding.shard_";
    for (const auto& [nm, m] : tindex) {
        std::string prefix;
        if (nm.rfind(pfx1, 0) == 0) prefix = pfx1;
        else if (nm.rfind(pfx2, 0) == 0) prefix = pfx2;
        else if (nm.rfind(pfx3, 0) == 0) prefix = pfx3;
        else continue;
        const std::string rest = nm.substr(prefix.size());
        // 解析 shard 序号：支持 shard_0.weight 或 shard_0_of_128 格式
        int idx = -1;
        const size_t dot = rest.find('.');
        const size_t of  = rest.find("_of_");
        if (of != std::string::npos && of > 0) {
            // shard_0_of_128 格式
            idx = std::atoi(rest.c_str());
        } else if (dot != std::string::npos && dot > 0) {
            // shard_0.weight 格式
            idx = std::atoi(rest.substr(0, dot).c_str());
        } else {
            // 纯数字格式 shard_0
            idx = std::atoi(rest.c_str());
        }
        if (idx < 0)
            die("bad PLE shard tensor name: " + nm);
        by_idx[idx] = nm;
    }
    for (const auto& [i, nm] : by_idx) ple_shards.push_back(nm);
    return ple_shards;
}

// 归一化源张量名：去掉多模态作用域前缀，与写出的 lmf 张量名一致
std::string normalize_tensor_name(const std::string& raw) {
    std::string name = raw;
    const std::string lm_prefix = "model.language_model.";
    if (name.rfind(lm_prefix, 0) == 0)
        name = "model." + name.substr(lm_prefix.size());
    // Muse Glimmer DFlash drafter（MuseGlimmerAssistantModel）：
    // 主分片里内嵌的 drafter 权重统一归一到 `assistant.` 前缀
    //（HF 命名随版本漂移，兼容常见变体）。
    for (const char* pfx :
         {"model.assistant_model.", "model.assistant.", "model.draft_model.",
          "assistant_model.", "assistant.", "draft_model."}) {
        if (name.rfind(pfx, 0) == 0)
            return std::string("assistant.") + name.substr(std::strlen(pfx));
    }
    // Qwen3.5-VL 视觉塔：model.visual.* -> visual.*
    const std::string vis_prefix = "model.visual.";
    if (name.rfind(vis_prefix, 0) == 0)
        name = "visual." + name.substr(vis_prefix.size());
    // Gemma4 多模态：视觉塔 / 音频塔 / 投影层统一去掉 model. 前缀，
    // 与文本栈 model.* 分离（后续模型侧按 vision_tower./audio_tower./
    // embed_vision./embed_audio. 读取）
    const auto strip = [&](const std::string& pfx, const std::string& dst) {
        if (name.rfind(pfx, 0) == 0)
            name = dst + name.substr(pfx.size());
    };
    strip("model.vision_tower.", "vision_tower.");
    strip("model.vision_adapter.", "vision_adapter.");
    strip("model.vision_projection.", "vision_projection.");
    strip("model.audio_tower.", "audio_tower.");
    strip("model.embed_vision.", "embed_vision.");
    strip("model.embed_audio.", "embed_audio.");
    return name;
}

// 解析 MoE 单专家权重名：model.layers.<L>.mlp.experts.<E>.<proj>.weight
// 命中时返回合并后的目标名（model.layers.<L>.mlp.experts.<proj>）与专家序号。
bool parse_moe_expert_name(const std::string& raw, std::string& group,
                           int& eidx) {
    const std::string name = normalize_tensor_name(raw);
    static const std::string marker = ".mlp.experts.";
    const size_t p = name.find(marker);
    if (p == std::string::npos) return false;
    const size_t num_start = p + marker.size();
    if (num_start >= name.size() || name[num_start] < '0' ||
        name[num_start] > '9')
        return false;
    size_t num_end = num_start;
    while (num_end < name.size() && name[num_end] >= '0' &&
           name[num_end] <= '9')
        ++num_end;
    if (num_end >= name.size() || name[num_end] != '.') return false;
    const std::string proj = name.substr(num_end + 1);
    if (proj != "gate_proj.weight" && proj != "up_proj.weight" &&
        proj != "down_proj.weight")
        return false;
    eidx = std::atoi(name.substr(num_start, num_end - num_start).c_str());
    group = name.substr(0, p + marker.size()) +
            proj.substr(0, proj.size() - std::string(".weight").size());
    return true;
}

// 收集 MoE 专家合并计划：group -> 按专家序号排序的源张量名列表
std::map<std::string, std::vector<std::string>> collect_moe_groups(
    const std::map<std::string, Meta>& tindex) {
    std::map<std::string, std::map<int, std::string>> tmp;
    for (const auto& [nm, m] : tindex) {
        if (is_scale_name(nm)) continue;
        std::string group;
        int eidx = 0;
        if (!parse_moe_expert_name(nm, group, eidx)) continue;
        if (!tmp[group].emplace(eidx, nm).second)
            die("duplicate MoE expert tensor: " + nm);
    }
    std::map<std::string, std::vector<std::string>> out;
    for (auto& [g, by_idx] : tmp) {
        auto& v = out[g];
        int expect = 0;
        for (auto& [idx, nm] : by_idx) {
            if (idx != expect)
                die("MoE expert index gap in " + g + ": expect " +
                    std::to_string(expect) + " got " + std::to_string(idx));
            v.push_back(nm);
            ++expect;
        }
    }
    return out;
}

// 读取单个源张量并归一化为 f32（处理 F32/F16/BF16/FP8 + scale）
bool read_tensor_f32(const std::vector<std::string>& shard_paths,
                     const std::map<std::string, Meta>& tindex,
                     const std::string& nm, std::vector<float>& out) {
    const auto it = tindex.find(nm);
    if (it == tindex.end()) return false;
    const Meta& m = it->second;
    const DtypeMap dm = map_dtype(m.dtype);
    if (is_int_kind(dm.kind)) return false;
    uint64_t elems = 1;
    for (auto d : m.shape) elems *= (uint64_t)d;
    std::ifstream f(shard_paths[m.shard_idx], std::ios::binary);
    if (!f) die("cannot open shard for " + nm);
    f.seekg((std::streamoff)(m.data_base + m.offset));
    std::vector<char> raw((size_t)(elems * dm.esize));
    f.read(raw.data(), (std::streamsize)raw.size());
    if (!f) die("short read on " + nm);
    out.resize((size_t)elems);
    if (dm.kind == SrcKind::F32) {
        std::memcpy(out.data(), raw.data(), (size_t)elems * 4);
        return true;
    }
    if (dm.kind == SrcKind::F16) {
        const uint16_t* s = (const uint16_t*)raw.data();
        for (uint64_t i = 0; i < elems; ++i)
            out[(size_t)i] = lhm::f16_bits_to_f32(s[i]);
        return true;
    }
    if (dm.kind == SrcKind::BF16) {
        const uint16_t* s = (const uint16_t*)raw.data();
        for (uint64_t i = 0; i < elems; ++i) {
            const uint32_t x = (uint32_t)s[i] << 16;
            std::memcpy(&out[(size_t)i], &x, 4);
        }
        return true;
    }
    // FP8：per-tensor scale 或 blockwise scale_inv
    float wscale = 1.f;
    std::vector<float> scale_inv;
    int64_t si_stride = 0;
    int64_t t_cols = m.shape.empty() ? (int64_t)elems : m.shape.back();
    const Meta* sm = nullptr;
    for (const std::string& cand : {nm + "_scale_inv", nm + "_scale",
                                    nm + ".weight_scale_inv",
                                    nm + ".weight_scale"}) {
        auto it2 = tindex.find(cand);
        if (it2 != tindex.end()) {
            sm = &it2->second;
            break;
        }
    }
    if (sm != nullptr) {
        std::vector<float> sv;
        if (!read_meta_f32(shard_paths, *sm, sv))
            die("无法读取 scale 张量: " + nm);
        uint64_t sel = 1;
        for (auto d : sm->shape) sel *= (uint64_t)d;
        if (sel == 1) {
            wscale = sv[0];
        } else if (sel > 1 && sm->shape.size() == 2) {
            scale_inv = std::move(sv);
            si_stride = sm->shape[1];
        } else {
            die("不支持的 scale 形状: " + nm);
        }
    }
    const bool e4 = dm.kind == SrcKind::FP8_E4M3;
    const uint8_t* s = (const uint8_t*)raw.data();
    for (uint64_t i = 0; i < elems; ++i) {
        float v = e4 ? fp8_e4m3_to_f32(s[i]) : fp8_e5m2_to_f32(s[i]);
        if (!scale_inv.empty()) {
            const int64_t r =
                t_cols > 0 ? (int64_t)(i / (uint64_t)t_cols) : 0;
            const int64_t cc =
                t_cols > 0 ? (int64_t)(i % (uint64_t)t_cols) : (int64_t)i;
            v *= scale_inv[(size_t)(r / 128) * (size_t)si_stride +
                           (size_t)(cc / 128)];
        } else {
            v *= wscale;
        }
        out[(size_t)i] = v;
    }
    return true;
}

// MoE 单专家权重合并写出：把 n 个专家的同类投影张量沿行拼接为一个
// 合并张量（形状 [n*rows_per, cols]），按与普通张量相同的规则量化/落盘。
void write_moe_experts(
    lhm::LmfWriter& w, const std::vector<std::string>& shard_paths,
    const std::map<std::string, Meta>& tindex,
    const std::map<std::string, std::vector<std::string>>& groups,
    const Options& opts, size_t& n_tensors) {
    for (const auto& [out_name, experts] : groups) {
        if (experts.empty()) continue;
        int64_t rows = 0, cols = -1;
        for (const auto& nm : experts) {
            const Meta& m = tindex.at(nm);
            if (m.shape.size() != 2) die("MoE 专家张量非 2D: " + nm);
            if (cols < 0) cols = m.shape[1];
            if (m.shape[1] != cols)
                die("MoE 专家列宽不一致: " + nm);
            rows += m.shape[0];
        }
        const uint64_t total = (uint64_t)rows * (uint64_t)cols;
        const std::vector<int64_t> mshape = {rows, cols};
        const DtypeMap dm0 = map_dtype(tindex.at(experts[0]).dtype);
        Target tgt = resolve_target(dm0.kind, opts.dtype);
        if (tgt == Target::FP8 && (cols % lhm::quant::kBlockSize) != 0) {
            LHM_WARN("{}: 行宽不是 FP8 量化块 {} 的整数倍，跳过量化",
                     out_name, lhm::quant::kBlockSize);
            if (dm0.kind == SrcKind::F16) tgt = Target::F16;
            else if (dm0.kind == SrcKind::BF16) tgt = Target::BF16;
            else tgt = Target::F32;
        }
        bool quant_it = false;
        lhm::quant::Type qt = lhm::quant::Type::F16;
        const std::string& qpolicy = quant_policy_for(opts.quant, out_name);
        if (!qpolicy.empty() &&
            !name_kept(out_name, opts.quant.keep) &&
            total >= opts.quant.min_elems) {
            quant_it = true;
            qt = lhm::quant::mix_pick(qpolicy, out_name);
            const int bs = quant_block_elems(qt);
            if ((cols % bs) != 0) {
                if (bs == lhm::quant::kQK_K &&
                    (cols % lhm::quant::kBlockSize) == 0) {
                    LHM_INFO("{}: 行宽 {} 不整除超块 {}，降级为 Q4_0 量化",
                             out_name, cols, bs);
                    qt = lhm::quant::Type::Q4_0;
                } else if (opts.quant.strict) {
                    die(out_name + " 行宽 " + std::to_string(cols) +
                        " 不是量化块 " + std::to_string(bs) + " 的整数倍");
                } else {
                    LHM_WARN("{}: 行宽 {} 不是量化块 {} 的整数倍（{}），"
                             "跳过量化保持原 dtype",
                             out_name, cols, bs, lhm::quant::name(qt));
                    quant_it = false;
                }
            }
        }
        uint32_t out_dtype = 0;
        uint64_t out_total = total * 4;
        if (quant_it) {
            out_dtype = (uint32_t)qt;
            out_total =
                (uint64_t)rows * lhm::quant::nbytes(qt, (uint64_t)cols);
        } else if (tgt == Target::F16) {
            out_dtype = 1;
            out_total = total * 2;
        } else if (tgt == Target::BF16) {
            out_dtype = lhm::kLmfDtypeBF16;
            out_total = total * 2;
        } else if (tgt == Target::FP8) {
            out_dtype = lhm::kLmfDtypeFP8;
            out_total = lhm::quant::nbytes(lhm::quant::Type::FP8, total);
        }
        w.begin_tensor(out_name, mshape, out_dtype, out_total);
        std::vector<float> f;
        std::vector<uint16_t> h;
        std::vector<unsigned char> q;
        for (const auto& nm : experts) {
            if (!read_tensor_f32(shard_paths, tindex, nm, f))
                die("MoE 专家张量转换失败: " + nm);
            const uint64_t elems = (uint64_t)f.size();
            if (quant_it) {
                q.resize((size_t)lhm::quant::nbytes(qt, elems));
                lhm::quant::quantize_f32(qt, f.data(), elems, q.data());
                w.add_tensor_chunk(q.data(),
                                   lhm::quant::nbytes(qt, elems));
            } else if (tgt == Target::F32) {
                w.add_tensor_chunk(f.data(), (size_t)elems * 4);
            } else if (tgt == Target::F16 || tgt == Target::BF16) {
                h.resize((size_t)elems);
                lhm::quant::quantize_f32(tgt == Target::F16
                                             ? lhm::quant::Type::F16
                                             : lhm::quant::Type::BF16,
                                         f.data(), elems, h.data());
                w.add_tensor_chunk(h.data(), (size_t)elems * 2);
            } else {  // FP8
                q.resize((size_t)lhm::quant::nbytes(
                    lhm::quant::Type::FP8, elems));
                lhm::quant::quantize_f32(lhm::quant::Type::FP8, f.data(),
                                         elems, q.data());
                w.add_tensor_chunk(
                    q.data(), lhm::quant::nbytes(lhm::quant::Type::FP8,
                                                 elems));
            }
        }
        LHM_INFO("moe experts {}: {} 专家合并为 {}x{}", out_name,
                 experts.size(), rows, cols);
        ++n_tensors;
    }
}

// 写入 KV 元数据：arch / source / 内嵌资产 / vision_config / model.* 超参
void write_kv_metadata(lhm::LmfWriter& w, const json& config,
                       const std::string& model_dir, const Options& opts,
                       const std::string& arch) {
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

    add_str("arch", arch);
    add_str("source", "lhm-safetensors2lmf");
    if (!opts.quant.policy.empty())
        add_str("quant", opts.quant.policy);
    if (!opts.quant.assistant_policy.empty() &&
        opts.quant.assistant_policy != opts.quant.policy)
        add_str("quant.assistant", opts.quant.assistant_policy);

    // --- 内嵌资产：tokenizer.json / tokenizer_config.json ---------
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
            {"preprocessor_config.json",
             {model_dir + "/preprocessor_config.json"}},
            {"video_preprocessor_config.json",
             {model_dir + "/video_preprocessor_config.json"}},
            {"processor_config.json",
             {model_dir + "/processor_config.json"}},
            // 官方 chat 模板：Qwen3.8 模板带 reasoning_effort 变量，
            // Qwen35 据此在 thinking 开启时追加 reasoning effort 系统段
            {"chat_template.jinja",
             {model_dir + "/chat_template.jinja"}},
    };
    std::vector<std::string> components = {"text"};
    for (auto& [key, paths] : embed_files) {
        std::string path;
        if (!first_exists(paths, path)) continue;
        const std::string content = read_file(path);
        w.add_asset(key, content.data(), content.size());
    }
    // 多模态：vision_config 展平为 vision.*，audio_config 展平为 audio.*，
    // components 声明组件（Gemma4 同时带视觉塔与音频塔）。
    const bool has_vision =
        config.contains("vision_config") &&
        config["vision_config"].is_object();
    const bool has_audio =
        config.contains("audio_config") &&
        config["audio_config"].is_object();
    const bool multimodal = has_vision || has_audio;
    auto flatten_subconfig = [&](const json& sub, const std::string& pfx) {
        for (auto it = sub.begin(); it != sub.end(); ++it) {
            if (it->is_boolean()) {
                add_int(pfx + it.key(), it->get<bool>() ? 1 : 0);
            } else if (it->is_number_float()) {
                add_float(pfx + it.key(), it->get<double>());
            } else if (it->is_number_integer()) {
                add_int(pfx + it.key(), it->get<int64_t>());
            } else if (it->is_string()) {
                add_str(pfx + it.key(), it->get<std::string>());
            } else if (it->is_array()) {
                // 字符串数组（如 vision.layer_types）原样落盘为
                // ARRAY_STRING；数值数组（image_mean 等）跳过（模型侧
                // 从内嵌 processor_config.json 或默认值读取）。
                bool all_str = !it->empty();
                for (const auto& e : *it)
                    if (!e.is_string()) { all_str = false; break; }
                if (all_str) {
                    lhm::LmfKV kv;
                    kv.key = pfx + it.key();
                    kv.type = lhm::LmfKVType::ARRAY_STRING;
                    for (const auto& e : *it)
                        kv.as.push_back(e.get<std::string>());
                    w.add_kv(kv);
                }
            } else if (it->is_object()) {
                // 一级嵌套（如 vision 的 rope_parameters）展平到同前缀：
                // vision.rope_parameters.rope_theta -> vision.rope_theta
                for (auto jt = it->begin(); jt != it->end(); ++jt) {
                    if (jt->is_boolean())
                        add_int(pfx + jt.key(), jt->get<bool>() ? 1 : 0);
                    else if (jt->is_number_float())
                        add_float(pfx + jt.key(), jt->get<double>());
                    else if (jt->is_number_integer())
                        add_int(pfx + jt.key(), jt->get<int64_t>());
                    else if (jt->is_string())
                        add_str(pfx + jt.key(), jt->get<std::string>());
                }
            }
        }
    };
    if (has_vision) {
        components.push_back("vision");
        flatten_subconfig(config["vision_config"], "vision.");
    }
    if (has_audio) {
        components.push_back("audio");
        flatten_subconfig(config["audio_config"], "audio.");
    }
    // Gemma4 预处理超参来自 processor_config.json（无 preprocessor_config），
    // 抽成 KV 供模型层读取：image.* / video.* / audio_fe.* 等。
    {
        namespace fs = std::filesystem;
        std::string ppath = model_dir + "/processor_config.json";
        std::error_code ec;
        if (fs::exists(ppath, ec) && !ec) {
            try {
                const json proc = json::parse(read_file(ppath));
                if (proc.contains("image_seq_length"))
                    add_int("image.max_soft_tokens",
                            proc["image_seq_length"].get<int64_t>());
                if (proc.contains("audio_seq_length"))
                    add_int("audio.seq_length",
                            proc["audio_seq_length"].get<int64_t>());
                if (proc.contains("audio_ms_per_token"))
                    add_int("audio.ms_per_token",
                            proc["audio_ms_per_token"].get<int64_t>());
                if (proc.contains("image_processor") &&
                    proc["image_processor"].is_object()) {
                    flatten_subconfig(proc["image_processor"], "image.");
                }
                if (proc.contains("video_processor") &&
                    proc["video_processor"].is_object()) {
                    flatten_subconfig(proc["video_processor"], "video.");
                }
                if (proc.contains("feature_extractor") &&
                    proc["feature_extractor"].is_object()) {
                    flatten_subconfig(proc["feature_extractor"], "audio_fe.");
                }
            } catch (const std::exception&) {
                // 预处理超参解析失败不阻断转换（模型侧有默认值）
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
    // 多模态 Qwen3.5 的文本超参嵌套在 text_config 里；
    // 先写顶层，再让 text_config 覆盖/补充。
    json flat = config;
    if (config.contains("text_config") &&
        config["text_config"].is_object()) {
        for (auto it = config["text_config"].begin();
             it != config["text_config"].end(); ++it)
            flat[it.key()] = it.value();
    }
    // rope 超参嵌套在 rope_parameters 里，一并展平
    if (flat.contains("rope_parameters") &&
        flat["rope_parameters"].is_object()) {
        for (auto it = flat["rope_parameters"].begin();
             it != flat["rope_parameters"].end(); ++it)
            if (!it->is_object() && !it->is_array())
                flat[it.key()] = it.value();
    }
    for (auto it = flat.begin(); it != flat.end(); ++it) {
        const std::string& k = it.key();
        if (it->is_array() && k == "eos_token_id" && !it->empty() &&
            (*it)[0].is_number_integer()) {
            add_int("model." + k, (*it)[0].get<int64_t>());
            continue;
        }
        if (it->is_boolean()) {
            add_int("model." + k, it->get<bool>() ? 1 : 0);
        } else if (it->is_number_float()) {
            add_float("model." + k, it->get<double>());
        } else if (it->is_number_integer()) {
            add_int("model." + k, it->get<int64_t>());
        } else if (it->is_string()) {
            add_str("model." + k, it->get<std::string>());
        }
    }

    // ---- Gemma4 特有：layer_types 数组与按注意力类型嵌套的双 RoPE --
    if (flat.contains("layer_types") && flat["layer_types"].is_array()) {
        lhm::LmfKV lt;
        lt.key = "model.layer_types";
        lt.type = lhm::LmfKVType::ARRAY_STRING;
        for (const auto& e : flat["layer_types"])
            lt.as.push_back(e.get<std::string>());
        w.add_kv(lt);
    }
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
        const double th_full = rp_get("full_attention", "rope_theta");
        const double th_slid = rp_get("sliding_attention", "rope_theta");
        const double partial =
            rp_get("full_attention", "partial_rotary_factor");
        if (th_full > 0) add_float("model.rope_theta", th_full);
        if (th_slid > 0) add_float("model.rope_local_theta", th_slid);
        if (partial > 0)
            add_float("model.partial_rotary_factor", partial);
    }
}

// drafter 分片源张量名 -> lmf assistant.* 名（独立 drafter 目录场景）：
// 去掉 "model." 前缀后统一挂到 assistant. 命名空间；candidate_selector.*
// 归一为 assistant.selector.*。
std::string assistant_tensor_name(const std::string& raw) {
    std::string name = raw;
    if (name.rfind("model.", 0) == 0) name = name.substr(std::strlen("model."));
    const std::string sel = "candidate_selector.";
    if (name.rfind(sel, 0) == 0) {
        name = "selector." + name.substr(sel.size());
        // HF nn.Embedding 权重无 .weight 后缀（参考实现以 key_mapping
        // 补齐）：统一补 .weight 与模型侧命名一致。
        const std::string cb = "selector.predecessor_codebook";
        const std::string cb2 = "selector.successor_codebook";
        if (name.rfind(cb, 0) == 0 && name != cb + ".weight")
            name = cb + ".weight";
        if (name.rfind(cb2, 0) == 0 && name != cb2 + ".weight")
            name = cb2 + ".weight";
    }
    return "assistant." + name;
}

// 流式转换所有权重张量（逐分片逐张量，内存与分片数无关）
size_t convert_tensors(lhm::LmfWriter& w,
                       const std::vector<std::string>& shard_paths,
                       const std::map<std::string, Meta>& tindex,
                       const Options& opts,
                       const std::string& arch, int head_dim,
                       float qk_scale, bool assistant_mode = false) {
    size_t n_tensors = 0;
    std::vector<char>        buf;
    std::vector<float>       f32buf;
    std::vector<uint16_t>    f16buf;
    std::vector<unsigned char> qbuf;
    std::set<std::string> seen;
    for (auto& path : shard_paths) {
        Shard s;
        s.path = path;
        open_shard(s);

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

            // 多模态权重保留并归一化落盘：
            //   - gemma4：视觉塔 / 音频塔 / embed_*；
            //   - muse_glimmer：vision_tower / vision_adapter /
            //     vision_projection（Muse Glimmer 1.5 视觉塔）；
            // 其余既有模型仍跳过这些非文本作用域权重（各自模型侧未支持）。
            const bool gemma4_mm = (arch == "gemma4");
            const bool muse_mm = (arch == "muse_glimmer");
            if (e.name.rfind("model.vision_adapter.", 0) == 0 ||
                e.name.rfind("model.vision_projection.", 0) == 0) {
                if (!muse_mm) continue;
            } else if (!gemma4_mm && !muse_mm &&
                       (e.name.rfind("model.vision_tower.", 0) == 0 ||
                        e.name.rfind("model.audio_tower.", 0) == 0 ||
                        e.name.rfind("model.embed_vision.", 0) == 0 ||
                        e.name.rfind("model.embed_audio.", 0) == 0)) {
                continue;
            }

            std::string name = assistant_mode ? assistant_tensor_name(e.name)
                                              : normalize_tensor_name(e.name);

            if (is_scale_name(name)) continue;
            // MoE 单专家权重统一在 write_moe_experts 中合并写出
            {
                std::string moe_group;
                int moe_eidx = 0;
                if (parse_moe_expert_name(name, moe_group, moe_eidx)) continue;
            }
            // 跳过 PLE 分片（两种路径都跳过）
            if (name.rfind("ple_embedding.ngram_embedding.shard_", 0) == 0 ||
                name.rfind("model.layers.1.ple.ple_embedding.ngram_embedding.shard_", 0) == 0)
                continue;

            const DtypeMap dm = map_dtype(e.dtype);
            uint64_t elems = 1;
            for (auto d : e.shape) elems *= (uint64_t)d;
            if (e.nbytes != elems * dm.esize)
                die("bad tensor size for " + name + ": " +
                    std::to_string(e.nbytes) + " vs " +
                    std::to_string(elems * dm.esize));

            // ---- FP8 scale（per-tensor / blockwise 128×128）----
            float              wscale     = 1.f;
            std::vector<float> scale_inv;
            int64_t            si_stride  = 0;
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
                    if (!read_meta_f32(shard_paths, *sm, sv))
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
            }                        // ---- 输出格式 ----
                        // 整数类（I32/I64/U8）不参与浮点转换，原样透传；
                        // 浮点类按 -dtype（auto 时按源类型）落盘
                        // f32 / f16 / bf16 / fp8，或在 -q 下直接量化。
                        const bool is_int = is_int_kind(dm.kind);
                        Target tgt = Target::F32;
                        bool quant_it = false;
                        lhm::quant::Type qt = lhm::quant::Type::F16;
                        uint32_t out_dtype = dm.lmf_code;
                        uint64_t out_total = elems * dm.esize;
                        if (!is_int) {
                            tgt = resolve_target(dm.kind, opts.dtype);
                            if (tgt == Target::FP8 && !fp8_row_aligned(e.shape)) {
                                LHM_WARN("{}: 行宽不是 FP8 量化块 {} 的整数倍，跳过量化",
                                         name, lhm::quant::kBlockSize);
                                if (dm.kind == SrcKind::F16) tgt = Target::F16;
                                else if (dm.kind == SrcKind::BF16) tgt = Target::BF16;
                                else tgt = Target::F32;
                            }

                            // 直接量化：源解码到 f32 后按策略块量化
                            //（assistant.* 可用独立的 assistant_policy）
                            const std::string& qpolicy =
                                quant_policy_for(opts.quant, name);
                            if (!qpolicy.empty() &&
                                !name_kept(name, opts.quant.keep) &&
                                e.shape.size() >= 2 &&
                                elems >= opts.quant.min_elems &&
                                !(e.shape.size() == 3 && e.shape[1] == 1)) {
                                quant_it = true;
                                qt = lhm::quant::mix_pick(qpolicy, name);
                                // 行宽取最后一维：>=3D 张量（MoE 专家 [E, R, C]）
                                // 按行主序展平为 (E*R, C) 行，块边界按 C 对齐
                                const int64_t cols = e.shape.back();
                                const int bs = quant_block_elems(qt);
                                if ((cols % bs) != 0) {
                                    if (bs == lhm::quant::kQK_K &&
                                        (cols % lhm::quant::kBlockSize) == 0) {
                                        LHM_INFO("{}: 行宽 {} 不整除超块 {}，"
                                                 "降级为 Q4_0 量化",
                                                 name, cols, bs);
                                        qt = lhm::quant::Type::Q4_0;
                                    } else if (opts.quant.strict) {
                                        die(name + " 行宽 " +
                                            std::to_string(cols) +
                                            " 不是量化块 " +
                                            std::to_string(bs) + " 的整数倍");
                                    } else {
                                        LHM_WARN("{}: 行宽 {} 不是量化块 {} 的"
                                                 "整数倍（{}），跳过量化保持原"
                                                 " dtype",
                                                 name, cols, bs,
                                                 lhm::quant::name(qt));
                                        quant_it = false;
                                    }
                                }
                            }

                            if (quant_it) {
                                out_dtype = (uint32_t)qt;
                                out_total = lhm::quant::nbytes(qt, elems);
                            } else {
                                switch (tgt) {
                                    case Target::F32:
                                        out_dtype = 0;
                                        out_total = elems * 4;
                                        break;
                                    case Target::F16:
                                        out_dtype = 1;
                                        out_total = elems * 2;
                                        break;
                                    case Target::BF16:
                                        out_dtype = lhm::kLmfDtypeBF16;
                                        out_total = elems * 2;
                                        break;
                                    case Target::FP8:
                                        out_dtype = lhm::kLmfDtypeFP8;
                                        out_total = lhm::quant::nbytes(
                                            lhm::quant::Type::FP8, elems);
                                        break;
                                }
                            }
                        }            // ---- 内存预算与分块 ----
            // 源块 + f32 归一化中间缓冲 + 输出缓冲（量化/fp8 约 <=2B/elem）
            const uint64_t per_elem =
                is_int ? dm.esize
                       : (dm.esize + 4 +
                          ((quant_it || tgt == Target::F16 ||
                            tgt == Target::BF16 || tgt == Target::FP8)
                               ? 2
                               : 0));
            const uint64_t budget =
                opts.max_mem_mb * uint64_t(1024) * uint64_t(1024);
            uint64_t chunk = elems;
            if (per_elem * elems > budget && per_elem > 0)
                chunk = std::max<uint64_t>(32, budget / per_elem);
            // 块量化：非尾块必须按块元素数整数倍，否则每块各自补齐尾块会
            // 让输出字节数与 nbytes(量化类型, elems) 对不上
            const int block_elems =
                quant_it ? quant_block_elems(qt)
                         : (tgt == Target::FP8 ? lhm::quant::kBlockSize : 1);
            if (block_elems > 1) {
                const uint64_t bs = (uint64_t)block_elems;
                chunk = std::max<uint64_t>(bs, chunk / bs * bs);
            }
            chunk = std::min<uint64_t>(chunk, elems);
            if (chunk < elems)
                LHM_INFO("{}: {} elems 超过 {}MB 预算，按 {} elems/块流式转换",
                         name, elems, opts.max_mem_mb, chunk);

            s.file.clear();
            s.file.seekg((std::streamoff)(s.data_base + e.offset));
            buf.resize((size_t)(chunk * dm.esize));
            f32buf.resize(is_int ? 0 : (size_t)chunk);
            // f16buf 复用为 16-bit 输出缓冲（f16 / bf16 共用 uint16 存储）
            f16buf.resize((tgt == Target::F16 || tgt == Target::BF16) &&
                                  !quant_it
                              ? (size_t)chunk
                              : 0);
            const lhm::quant::Type qbuf_type =
                quant_it ? qt
                         : (tgt == Target::FP8 ? lhm::quant::Type::FP8
                                               : lhm::quant::Type::F16);
            qbuf.resize((quant_it || tgt == Target::FP8)
                            ? (size_t)lhm::quant::nbytes(qbuf_type, chunk)
                            : 0);


            w.begin_tensor(name, e.shape, out_dtype, out_total);
            for (uint64_t off = 0; off < elems; off += chunk) {
                const uint64_t n = std::min<uint64_t>(chunk, elems - off);
                s.file.read(buf.data(), (std::streamsize)(n * dm.esize));
                if (!s.file) die("short read on " + e.name);

                if (is_int) {  // 整数类原样透传
                    w.add_tensor_chunk(buf.data(), n * dm.esize);
                    continue;
                }

                // 1) 源块 -> f32 归一化（所有浮点源统一解到 f32，屏蔽
                //    BF16 / FP8(scale) 差异，后续按目标类型再编码）
                if (dm.kind == SrcKind::F32) {
                    std::memcpy(f32buf.data(), buf.data(), (size_t)n * 4);
                } else if (dm.kind == SrcKind::F16) {
                    const uint16_t* src = (const uint16_t*)buf.data();
                    for (uint64_t i = 0; i < n; ++i)
                        f32buf[(size_t)i] = lhm::f16_bits_to_f32(src[i]);
                } else if (dm.kind == SrcKind::BF16) {
                    const uint16_t* src = (const uint16_t*)buf.data();
                    for (uint64_t i = 0; i < n; ++i) {
                        const uint32_t u = (uint32_t)src[i] << 16;
                        std::memcpy(&f32buf[(size_t)i], &u, 4);
                    }
                } else {  // FP8_E4M3 / FP8_E5M2：按 scale 展开为 f32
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
                }                // 2) f32 -> 目标编码
                if (quant_it) {
                    lhm::quant::quantize_f32(qt, f32buf.data(), n,
                                             qbuf.data());
                    w.add_tensor_chunk(qbuf.data(),
                                       lhm::quant::nbytes(qt, n));
                } else if (tgt == Target::F32) {
                                    w.add_tensor_chunk(f32buf.data(), n * 4);
                                } else if (tgt == Target::F16) {
                                    lhm::quant::quantize_f32(lhm::quant::Type::F16,
                                                             f32buf.data(), n, f16buf.data());
                                    w.add_tensor_chunk(f16buf.data(), n * 2);
                                } else if (tgt == Target::BF16) {
                                    lhm::quant::quantize_f32(lhm::quant::Type::BF16,
                                                             f32buf.data(), n, f16buf.data());
                                    w.add_tensor_chunk(f16buf.data(), n * 2);
                                } else {  // FP8 块量化（块缩放 E4M3FN）
                                    lhm::quant::quantize_f32(lhm::quant::Type::FP8,
                                                             f32buf.data(), n, qbuf.data());
                                    w.add_tensor_chunk(
                                        qbuf.data(),
                                        lhm::quant::nbytes(lhm::quant::Type::FP8, n));
                                }
            }
            ++n_tensors;
            // Muse Glimmer：Q/K 是无权重 RMSNorm × qk_scale_factor；
            // 与 llama.cpp 转换一致合成 q_norm（常数 qk_scale_factor）与
            // k_norm（全 1）权重，供 plain-w QK-norm 使用。
            // 仅主模型层栈（model.layers.*）；drafter（assistant.*）
            // 无 QK-norm，不合成。
            if (!assistant_mode && arch == "muse_glimmer" && head_dim > 0 &&
                name.rfind("model.layers.", 0) == 0) {
                static const std::string kQ = ".self_attn.q_proj.weight";
                if (name.size() > kQ.size() &&
                    name.compare(name.size() - kQ.size(), kQ.size(), kQ) == 0) {
                    const std::string prefix =
                        name.substr(0, name.size() - std::string("q_proj.weight").size());
                    std::vector<float> qn((size_t)head_dim, qk_scale);
                    std::vector<float> kn((size_t)head_dim, 1.f);
                    const uint64_t nb = (uint64_t)head_dim * 4;
                    w.begin_tensor(prefix + "q_norm.weight", {head_dim}, 0, nb);
                    w.add_tensor_chunk(qn.data(), nb);
                    w.begin_tensor(prefix + "k_norm.weight", {head_dim}, 0, nb);
                    w.add_tensor_chunk(kn.data(), nb);
                    n_tensors += 2;
                }
            }
        }
        s.file.close();
    }
    return n_tensors;
}

// Qwen4 PLE：n-gram 哈希嵌入分片合并为单表
void write_ple_embedding(lhm::LmfWriter& w,
                         const std::vector<std::string>& shard_paths,
                         const std::map<std::string, Meta>& tindex,
                         const std::vector<std::string>& ple_shards,
                         const Options& opts) {
    if (ple_shards.empty()) return;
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
        // 兼容多种 scale 路径（含 HF 的 model.language_model 前缀）
        static const std::vector<std::string> scale_cands = {
            "ple_embedding.ngram_embedding.weight_scale",
            "model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
            "model.language_model.layers.1.ple.ple_embedding."
            "ngram_embedding.weight_scale",
        };
        for (const auto& cand : scale_cands) {
            const auto it2 = tindex.find(cand);
            if (it2 == tindex.end()) continue;
            std::vector<float> sv;
            if (read_meta_f32(shard_paths, it2->second, sv) &&
                sv.size() == 1) {
                ple_scale = sv[0];
                break;
            }
        }
    }
    const uint64_t total = (uint64_t)rows * (uint64_t)cols;
    std::vector<int64_t> mshape = {rows, cols};
    // 目标类型按首个分片的源类型 + -dtype 解析（与普通张量同一规则）
    Target tgt = resolve_target(map_dtype(tindex.at(ple_shards[0]).dtype).kind,
                                opts.dtype);
    if (tgt == Target::FP8 && (cols % lhm::quant::kBlockSize) != 0) {
        LHM_WARN("ple_embedding.ngram_embedding: 列宽 {} 不是 FP8 量化块 {} "
                 "的整数倍，跳过量化", cols, lhm::quant::kBlockSize);
        tgt = Target::F32;
    }

    const std::string ple_name = "ple_embedding.ngram_embedding.weight";
    bool quant_it = false;
    lhm::quant::Type qt = lhm::quant::Type::F16;
    const std::string& qpolicy = quant_policy_for(opts.quant, ple_name);
    if (!qpolicy.empty() && !name_kept(ple_name, opts.quant.keep) &&
        total >= opts.quant.min_elems) {
        quant_it = true;
        qt = lhm::quant::mix_pick(qpolicy, ple_name);
        const int bs = quant_block_elems(qt);
        if ((cols % bs) != 0) {
            if (bs == lhm::quant::kQK_K &&
                (cols % lhm::quant::kBlockSize) == 0) {
                LHM_INFO("ple_embedding.ngram_embedding: 列宽 {} 不整除超块 {}，"
                         "降级为 Q4_0 量化", cols, bs);
                qt = lhm::quant::Type::Q4_0;
            } else if (opts.quant.strict) {
                die(std::string("ple_embedding.ngram_embedding 列宽 ") +
                    std::to_string(cols) + " 不是量化块 " + std::to_string(bs) +
                    " 的整数倍");
            } else {
                LHM_WARN("ple_embedding.ngram_embedding: 列宽 {} 不是量化块 {} "
                         "的整数倍（{}），跳过量化", cols, bs,
                         lhm::quant::name(qt));
                quant_it = false;
            }
        }
    }

    uint32_t out_dtype = 0;
    uint64_t out_total = total * 4;
    if (quant_it) {
        out_dtype = (uint32_t)qt;
        out_total = (uint64_t)rows * lhm::quant::nbytes(qt, (uint64_t)cols);
    } else if (tgt == Target::F16) {
        out_dtype = 1;
        out_total = total * 2;
    } else if (tgt == Target::BF16) {
        out_dtype = lhm::kLmfDtypeBF16;
        out_total = total * 2;
    } else if (tgt == Target::FP8) {
        out_dtype = lhm::kLmfDtypeFP8;
        out_total = lhm::quant::nbytes(lhm::quant::Type::FP8, total);
    }
    w.begin_tensor(ple_name, mshape,
                   out_dtype, out_total);
    std::vector<char>     rbuf;
    std::vector<float>    frow;
    std::vector<uint16_t> hrow;
    std::vector<unsigned char> qrow;
    for (const auto& nm : ple_shards) {
        const Meta&      m = tindex.at(nm);
        const DtypeMap   pdm = map_dtype(m.dtype);
        std::ifstream    f(shard_paths[m.shard_idx],
                        std::ios::binary);
        if (!f) die("cannot open PLE shard " + nm);
        f.seekg((std::streamoff)(m.data_base + m.offset));
        rbuf.resize((size_t)((uint64_t)cols * pdm.esize));
        frow.resize((size_t)cols);
        if (tgt == Target::F16 || tgt == Target::BF16)
            hrow.resize((size_t)cols);
        if (quant_it || tgt == Target::FP8)
            qrow.resize((size_t)lhm::quant::nbytes(
                quant_it ? qt : lhm::quant::Type::FP8, (uint64_t)cols));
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
                    v = fp8_e4m3_to_f32((uint8_t)rbuf[(size_t)j]);
                    break;
                case SrcKind::FP8_E5M2:
                    v = fp8_e5m2_to_f32((uint8_t)rbuf[(size_t)j]);
                    break;
                default:
                    die("PLE 分片 dtype 不支持: " + nm);
                }
                frow[(size_t)j] = v * ple_scale;
            }
            if (quant_it) {
                lhm::quant::quantize_f32(qt, frow.data(), (uint64_t)cols,
                                         qrow.data());
                w.add_tensor_chunk(
                    qrow.data(),
                    lhm::quant::nbytes(qt, (uint64_t)cols));
            } else if (tgt == Target::F16) {
                lhm::quant::quantize_f32(lhm::quant::Type::F16,
                                         frow.data(), (uint64_t)cols,
                                         hrow.data());
                w.add_tensor_chunk(hrow.data(), (size_t)cols * 2);
            } else if (tgt == Target::BF16) {
                lhm::quant::quantize_f32(lhm::quant::Type::BF16,
                                         frow.data(), (uint64_t)cols,
                                         hrow.data());
                w.add_tensor_chunk(hrow.data(), (size_t)cols * 2);
            } else if (tgt == Target::FP8) {
                lhm::quant::quantize_f32(lhm::quant::Type::FP8,
                                         frow.data(), (uint64_t)cols,
                                         qrow.data());
                w.add_tensor_chunk(
                    qrow.data(),
                    lhm::quant::nbytes(lhm::quant::Type::FP8,
                                       (uint64_t)cols));
            } else {
                w.add_tensor_chunk(frow.data(), (size_t)cols * 4);
            }
        }
    }
    LHM_INFO("ple_embedding.ngram_embedding: {} 分片合并为 {}x{}"
             "（scale={}）",
             ple_shards.size(), rows, cols, ple_scale);
}


// ---------------------------------------------------------------------------
// Muse Glimmer DFlash2 drafter（DFlash2DraftModel，qwen3 底座）
//
// drafter 超参来源（优先级）：
//   1) -assistant <dir>：独立 drafter 目录的 config.json（architectures
//      含 DFlash2DraftModel，块扩散超参在 dflash_config 子对象）；
//   2) 主模型 config.json 内嵌 assistant_config 对象（权重随主分片，
//      张量名带 assistant 前缀）。
// 超参展平为 lmf KV `assistant.*`；权重统一写 `assistant.*` 前缀张量。
// 约定：特征 = 目标层 target_layers[i] 的输出（模型侧捕获层 i+1）；
// drafter 无自有 embed/lm_head（块输入用目标 embedding，logits 用目标
// lm_head），fc 把各目标层特征 concat 后融合到 drafter hidden。
// ---------------------------------------------------------------------------
struct AssistantCfg {
    int hidden = 0, layers = 0, heads = 0, kv_heads = 0, head_dim = 0;
    int inter = 0, block_size = 0, mask_token_id = 0, selector_top_k = 0;
    int selector_rank = 0, conv_kernel = 0, conv_group = 0;
    int sliding_window = 0, vocab = 0;
    double rms_eps = 1e-5, rope_theta = 10000.0, emb_scale = 1.0;
    std::vector<int64_t> target_layers;
};

// 解析 DFlash2DraftModel 的 config.json：块扩散超参在 dflash_config
// 子对象（block_size / mask_token_id / target_layer_ids / conv_kernel_size
// / conv_group_size / selector_rank / selector_top_k），其余为 qwen3 底座
// 超参。要求 is_causal == false（DFlash2 为双向块扩散；v1 因果 drafter
// 不支持）。
bool parse_assistant_config(const json& cfg, AssistantCfg& out,
                            std::string* err) {
    if (cfg.contains("is_causal") && cfg["is_causal"].is_boolean() &&
        cfg["is_causal"].get<bool>()) {
        if (err) *err = "drafter is_causal=true（DFlash v1）不支持，"
                        "仅支持 DFlash2（双向块扩散）";
        return false;
    }
    const json* df = nullptr;
    if (cfg.contains("dflash_config") && cfg["dflash_config"].is_object())
        df = &cfg["dflash_config"];
    auto pick = [&](const char* key) -> const json* {
        if (df && df->contains(key)) return &(*df)[key];
        if (cfg.contains(key)) return &cfg[key];
        return nullptr;
    };
    auto need_int = [&](const char* key, int& dst) {
        const json* j = pick(key);
        if (!j || !j->is_number_integer()) {
            if (err) *err = std::string("drafter config 缺少整数字段 ") + key;
            return false;
        }
        dst = j->get<int>();
        return true;
    };
    if (!need_int("hidden_size", out.hidden) ||
        !need_int("num_hidden_layers", out.layers) ||
        !need_int("num_attention_heads", out.heads) ||
        !need_int("block_size", out.block_size) ||
        !need_int("mask_token_id", out.mask_token_id) ||
        !need_int("selector_top_k", out.selector_top_k))
        return false;
    if (const json* j = pick("num_key_value_heads");
        j && j->is_number_integer())
        out.kv_heads = j->get<int>();
    if (out.kv_heads <= 0) out.kv_heads = out.heads;
    if (const json* j = pick("head_dim"); j && j->is_number_integer())
        out.head_dim = j->get<int>();
    if (out.head_dim <= 0) out.head_dim = out.hidden / out.heads;
    if (const json* j = pick("intermediate_size"); j && j->is_number_integer())
        out.inter = j->get<int>();
    if (out.inter <= 0) out.inter = 4 * out.hidden;
    if (const json* j = pick("vocab_size"); j && j->is_number_integer())
        out.vocab = j->get<int>();
    if (const json* j = pick("rms_norm_eps"); j && j->is_number())
        out.rms_eps = j->get<double>();
    if (const json* j = pick("selector_rank"); j && j->is_number_integer())
        out.selector_rank = j->get<int>();
    if (const json* j = pick("conv_kernel_size"); j && j->is_number_integer())
        out.conv_kernel = j->get<int>();
    if (const json* j = pick("conv_group_size"); j && j->is_number_integer())
        out.conv_group = j->get<int>();
    if (const json* j = pick("sliding_window"); j && j->is_number_integer())
        out.sliding_window = j->get<int>();
    if (const json* j = pick("input_embedding_scale"); j && j->is_number())
        out.emb_scale = j->get<double>();
    if (cfg.contains("rope_parameters") &&
        cfg["rope_parameters"].is_object() &&
        cfg["rope_parameters"].contains("rope_theta") &&
        cfg["rope_parameters"]["rope_theta"].is_number())
        out.rope_theta = cfg["rope_parameters"]["rope_theta"].get<double>();
    else if (cfg.contains("rope_theta") && cfg["rope_theta"].is_number())
        out.rope_theta = cfg["rope_theta"].get<double>();
    // target_layer_ids（DFlash2 命名；特征 = 目标层输出）
    const json* tl = pick("target_layer_ids");
    if (!tl) tl = pick("target_layers");
    if (!tl || !tl->is_array() || tl->empty()) {
        if (err) *err = "drafter config 缺少 target_layer_ids 数组";
        return false;
    }
    for (const auto& e : *tl) {
        if (!e.is_number_integer()) {
            if (err) *err = "drafter config.target_layer_ids 含非整数项";
            return false;
        }
        out.target_layers.push_back(e.get<int64_t>());
    }
    if ((int)out.target_layers.size() != out.layers) {
        if (err)
            *err = "target_layer_ids.size()(" +
                   std::to_string(out.target_layers.size()) +
                   ") 必须 == num_hidden_layers(" +
                   std::to_string(out.layers) + ")";
        return false;
    }
    if (out.selector_rank <= 0) out.selector_rank = 64;
    if (out.conv_kernel <= 0) out.conv_kernel = 2;
    if (out.conv_group <= 0) out.conv_group = out.hidden;
    if (out.emb_scale <= 0.0) out.emb_scale = 1.0;
    if (out.hidden <= 0 || out.layers <= 0 || out.heads <= 0 ||
        out.kv_heads <= 0 || out.head_dim <= 0 || out.inter <= 0 ||
        out.block_size <= 1 || out.mask_token_id < 0 ||
        out.selector_top_k <= 0 || out.hidden % out.conv_group != 0) {
        if (err) *err = "drafter config 数值非法（或 conv_group_size 不整除 "
                        "hidden_size）";
        return false;
    }
    if (out.heads % out.kv_heads != 0) {
        if (err) *err = "drafter config.num_attention_heads 必须是 "
                        "num_key_value_heads 的整数倍";
        return false;
    }
    return true;
}

// 写 drafter 超参 KV（必须在任何 begin_tensor 之前调用）。
void write_assistant_kv(lhm::LmfWriter& w, const AssistantCfg& ac) {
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
    add_str("assistant.arch", "dflash2");
    add_int("assistant.hidden_size", ac.hidden);
    add_int("assistant.num_hidden_layers", ac.layers);
    add_int("assistant.num_attention_heads", ac.heads);
    add_int("assistant.num_key_value_heads", ac.kv_heads);
    add_int("assistant.head_dim", ac.head_dim);
    add_int("assistant.intermediate_size", ac.inter);
    add_int("assistant.vocab_size", ac.vocab);
    add_int("assistant.block_size", ac.block_size);
    add_int("assistant.mask_token_id", ac.mask_token_id);
    add_int("assistant.selector_top_k", ac.selector_top_k);
    add_int("assistant.selector_rank", ac.selector_rank);
    add_int("assistant.conv_kernel_size", ac.conv_kernel);
    add_int("assistant.conv_group_size", ac.conv_group);
    add_int("assistant.sliding_window", ac.sliding_window);
    add_float("assistant.rms_norm_eps", ac.rms_eps);
    add_float("assistant.rope_theta", ac.rope_theta);
    add_float("assistant.input_embedding_scale", ac.emb_scale);
    lhm::LmfKV tl;
    tl.key = "assistant.target_layers";
    tl.type = lhm::LmfKVType::ARRAY_INT;
    tl.ai = ac.target_layers;
    w.add_kv(tl);
}

// 校验 drafter 权重张量齐全（names 为归一化后的 assistant.* 名集合）。
// DFlash2DraftModel：无自有 embed/lm_head（块输入用目标 embedding，
// logits 用目标 lm_head），带 fc 特征融合与双码本 selector。
void check_assistant_tensors(const AssistantCfg& ac,
                             const std::set<std::string>& names,
                             const std::map<std::string, Meta>& shapes) {
    auto need = [&](const std::string& n) {
        if (names.count(n)) return;
        die("drafter 权重缺失: " + n);
    };
    auto shape = [&](const std::string& n) -> std::vector<int64_t> {
        auto it = shapes.find(n);
        return it == shapes.end() ? std::vector<int64_t>{} : it->second.shape;
    };
    auto expect2 = [&](const std::string& n, int64_t r, int64_t c) {
        need(n);
        auto s = shape(n);
        if (s.size() != 2 || s[0] != r || s[1] != c)
            die("drafter 权重 " + n + " 形状 (" +
                [&] {
                    std::string o;
                    for (size_t i = 0; i < s.size(); ++i)
                        o += (i ? "," : "") + std::to_string(s[i]);
                    return o;
                }() + ") 与期望 (" + std::to_string(r) + "," +
                std::to_string(c) + ") 不符");
    };
    need("assistant.fc.weight");
    need("assistant.hidden_norm.weight");
    need("assistant.norm.weight");
    need("assistant.selector.hidden_projection.weight");
    need("assistant.selector.predecessor_codebook.weight");
    need("assistant.selector.successor_codebook.weight");
    const int groups = ac.hidden / ac.conv_group;
    for (int i = 0; i < ac.layers; ++i) {
        const std::string p =
            "assistant.layers." + std::to_string(i) + ".";
        need(p + "input_layernorm.weight");
        need(p + "post_attention_layernorm.weight");
        need(p + "self_attn.q_proj.weight");
        need(p + "self_attn.k_proj.weight");
        need(p + "self_attn.v_proj.weight");
        need(p + "self_attn.o_proj.weight");
        need(p + "self_attn.q_norm.weight");
        need(p + "self_attn.k_norm.weight");
        need(p + "mlp.gate_proj.weight");
        need(p + "mlp.up_proj.weight");
        need(p + "mlp.down_proj.weight");
        for (const char* cv : {"attention_conv", "mlp_conv"}) {
            const std::string cp = p + cv + ".";
            // base_kernel 形状 (2, K, H)（2 个 tap × K 步 × hidden）
            const std::string bk = cp + "base_kernel";
            need(bk);
            auto s2 = shape(bk);
            if (s2.size() != 3 || s2[0] != 2 || s2[1] != ac.conv_kernel ||
                s2[2] != ac.hidden)
                die("drafter 权重 " + bk + " 形状与 (2," +
                    std::to_string(ac.conv_kernel) + "," +
                    std::to_string(ac.hidden) + ") 不符");
            expect2(cp + "kernel_projection.weight",
                    2 * ac.conv_kernel * groups, ac.hidden);
        }
    }
    (void)shape;
}
// -assistant <dir>：转换独立 drafter 目录（config.json + safetensors）。
size_t convert_assistant_dir(lhm::LmfWriter& w, const std::string& dir,
                             const AssistantCfg& ac, const Options& opts) {
    auto shard_paths = discover_shards(dir);
    auto tindex      = scan_tensor_index(shard_paths);
    std::set<std::string> names;
    std::map<std::string, Meta> nshapes;
    for (const auto& [raw, m] : tindex) {
        if (is_scale_name(raw)) continue;
        const std::string n = assistant_tensor_name(raw);
        names.insert(n);
        nshapes.emplace(n, m);
    }
    check_assistant_tensors(ac, names, nshapes);
    return convert_tensors(w, shard_paths, tindex, opts, "muse_glimmer",
                           0, 1.f, /*assistant_mode=*/true);
}


} // namespace

bool parse_dtype_mode(const std::string& s, DtypeMode& out) {
    if (s == "auto") { out = DtypeMode::Auto; return true; }
    if (s == "f32")  { out = DtypeMode::F32;  return true; }
    if (s == "f16")  { out = DtypeMode::F16;  return true; }
    if (s == "bf16") { out = DtypeMode::BF16; return true; }
    if (s == "fp8")  { out = DtypeMode::FP8;  return true; }
    return false;
}

size_t convert_model(const std::string& model_dir, const std::string& out_path,
                     const Options& opts) {
    json config;
    try {
        config = json::parse(read_file(model_dir + "/config.json"));
    } catch (const std::exception& e) {
        die(std::string("cannot parse config.json: ") + e.what());
    }

    const std::string arch = detect_arch(config);

    // Muse Glimmer 合成 QK-norm 所需：head_dim 与 qk_scale_factor
    // （文本超参在 text_config 内，缺省回退顶层）。
    int   head_dim = 0;
    float qk_scale = 1.f;
    {
        const json& tc =
            (config.contains("text_config") &&
             config["text_config"].is_object())
                ? config["text_config"]
                : config;
        if (tc.contains("head_dim") && tc["head_dim"].is_number_integer())
            head_dim = tc["head_dim"].get<int>();
        if (tc.contains("qk_scale_factor") &&
            tc["qk_scale_factor"].is_number())
            qk_scale = (float)tc["qk_scale_factor"].get<double>();
    }

    auto shard_paths = discover_shards(model_dir);
    auto tindex      = scan_tensor_index(shard_paths);
    auto ple_shards  = collect_ple_shards(tindex);
    auto moe_groups  = collect_moe_groups(tindex);

    // ---- Muse Glimmer DFlash2 drafter（可选）------------------------------
    // 主 config 文本超参（drafter vocab 缺省跟随目标词表）。
    int target_vocab = 0;
    {
        const json& tc =
            (config.contains("text_config") &&
             config["text_config"].is_object())
                ? config["text_config"]
                : config;
        if (tc.contains("vocab_size") && tc["vocab_size"].is_number_integer())
            target_vocab = tc["vocab_size"].get<int>();
        else if (config.contains("vocab_size") &&
                 config["vocab_size"].is_number_integer())
            target_vocab = config["vocab_size"].get<int>();
    }
    // 主分片是否内嵌 drafter 权重（归一化后 assistant.* 名）。
    bool embedded_assistant = false;
    for (const auto& [raw, m] : tindex) {
        const std::string n = normalize_tensor_name(raw);
        if (n.rfind("assistant.", 0) == 0) { embedded_assistant = true; break; }
    }
    json assistant_json;
    bool has_assistant = false;
    if (!opts.assistant_dir.empty()) {
        namespace fs = std::filesystem;
        std::string cpath = opts.assistant_dir + "/config.json";
        std::error_code ec;
        if (!fs::exists(cpath, ec) || ec)
            cpath = opts.assistant_dir + "/assistant_config.json";
        try {
            assistant_json = json::parse(read_file(cpath));
        } catch (const std::exception& e) {
            die("cannot parse drafter config (" + cpath + "): " + e.what());
        }
        bool arch_ok = false;
        if (assistant_json.contains("architectures") &&
            !assistant_json["architectures"].empty()) {
            std::string a =
                assistant_json["architectures"][0].get<std::string>();
            arch_ok = a.find("DFlash2DraftModel") != std::string::npos;
        }
        if (!arch_ok)
            die("-assistant 目录的 config.json architectures 必须含 "
                "DFlash2DraftModel（DFlash2 drafter）: " + opts.assistant_dir);
        has_assistant = true;
    } else if (config.contains("assistant_config") &&
               config["assistant_config"].is_object()) {
        assistant_json = config["assistant_config"];
        has_assistant = true;
    } else if (embedded_assistant) {
        die("主分片含 drafter 权重（assistant.*）但 config.json 缺少 "
            "assistant_config 超参：补齐 assistant_config 或用 "
            "-assistant <dir> 提供独立 drafter 目录");
    }
    AssistantCfg ac;
    if (has_assistant) {
        std::string aerr;
        if (!parse_assistant_config(assistant_json, ac, &aerr))
            die("assistant_config 非法: " + aerr);
        if (ac.vocab <= 0) ac.vocab = target_vocab;
        if (ac.vocab <= 0)
            die("assistant_config.vocab_size 缺省失败：主模型 vocab 未知");
    }

    lhm::LmfWriter w;
    size_t n_tensors = 0;
    try {
        w.open(out_path);
        write_kv_metadata(w, config, model_dir, opts, arch);
        if (has_assistant) {
            write_assistant_kv(w, ac);
            if (opts.assistant_dir.empty()) {
                // 内嵌 drafter 权重：校验张量齐全（缺少时显式报错，
                // 不写半份 lmf）。
                std::set<std::string> names;
                std::map<std::string, Meta> nshapes;
                for (const auto& [raw, m] : tindex) {
                    const std::string n = normalize_tensor_name(raw);
                    if (n.rfind("assistant.", 0) == 0) {
                        names.insert(n);
                        nshapes.emplace(n, m);
                    }
                }
                check_assistant_tensors(ac, names, nshapes);
            }
        }
        n_tensors += convert_tensors(w, shard_paths, tindex, opts, arch,
                                     head_dim, qk_scale);
        if (has_assistant && !opts.assistant_dir.empty()) {
            const size_t n_assist =
                convert_assistant_dir(w, opts.assistant_dir, ac, opts);
            LHM_INFO("drafter: {} tensors from {}", n_assist,
                     opts.assistant_dir);
            n_tensors += n_assist;
        }
        write_moe_experts(w, shard_paths, tindex, moe_groups, opts,
                          n_tensors);
        write_ple_embedding(w, shard_paths, tindex, ple_shards, opts);
        w.close();
    } catch (const std::exception& e) {
        die(e.what());
    }
    return n_tensors;
}

} // namespace lhm::conv
