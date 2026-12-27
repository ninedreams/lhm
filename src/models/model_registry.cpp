#include "models/model_registry.h"

#include <algorithm>
#include <cstring>

#include "lmf/lmf.h"
#include "models/model.h"
#include "src/models/gemma/gemma4.h"
#include "src/models/muse-glimmer/muse_glimmer15.h"
#include "src/models/qwen/qwen35.h"
#include "src/models/qwen/qwen35_vl.h"
#include "src/models/qwen/qwen4.h"

namespace lhm {

ModelRegistry& ModelRegistry::instance() {
    static ModelRegistry r;
    return r;
}

void ModelRegistry::add(const std::string& arch, Factory f) {
    factories_.emplace_back(arch, std::move(f));
}

bool ModelRegistry::has(const std::string& arch) const {
    return std::any_of(factories_.begin(), factories_.end(),
                       [&](auto& kv) { return kv.first == arch; });
}

std::vector<std::string> ModelRegistry::names() const {
    std::vector<std::string> out;
    out.reserve(factories_.size());
    for (auto& kv : factories_) out.push_back(kv.first);
    return out;
}

std::unique_ptr<Model> ModelRegistry::create(const std::string& arch) const {
    for (auto& kv : factories_)
        if (kv.first == arch) return kv.second();
    return nullptr;
}

std::string parse_arch(const LmfReader& lmf) {
    std::string s;
    if (lmf.get_string("arch", s)) return s;
    if (lmf.get_string("model.model_type", s)) return s;  // fallback
    return {};
}

// register qwen3.5 on first use（Qwen3.8-27B 同属 Qwen3_5 HF 架构家族，
// 共用 Qwen35 实现；arch 名 "qwen3.8"/"qwen3_8"/"qwen38" 为同义别名）
namespace {
struct RegisterQwen35 {
    RegisterQwen35() {
        auto make = [] {
            return std::unique_ptr<Model>(new Qwen35());
        };
        auto& r = ModelRegistry::instance();
        r.add("qwen3.5", make);
        r.add("qwen3_5", make);
        r.add("qwen3.8", make);
        r.add("qwen3_8", make);
        r.add("qwen38", make);
    }
};
static RegisterQwen35 g_register;
} // namespace

// register gemma4 on first use（gemma4_text 为 multimodal 文本子模型
// 的 model_type 命名）
namespace {
struct RegisterGemma4 {
    RegisterGemma4() {
        auto make = [] {
            return std::unique_ptr<Model>(new Gemma4());
        };
        auto& r = ModelRegistry::instance();
        r.add("gemma4", make);
        r.add("gemma4_text", make);
    }
};
static RegisterGemma4 g_register_gemma4;
} // namespace

// register qwen4 on first use（llama.cpp arch "qwen4exp"）
namespace {
struct RegisterQwen4 {
    RegisterQwen4() {
        auto make = [] {
            return std::unique_ptr<Model>(new Qwen4());
        };
        auto& r = ModelRegistry::instance();
        r.add("qwen4", make);
        r.add("qwen4exp", make);
    }
};
static RegisterQwen4 g_register_qwen4;
} // namespace

// register qwen3.5-vl on first use（Qwen3.5 视觉语言变体：视觉塔
// BLIND-PORT，见 src/models/qwen/qwen35_vl.{h,cpp}）
namespace {
struct RegisterQwen35VL {
    RegisterQwen35VL() {
        auto make = [] {
            return std::unique_ptr<Model>(new Qwen35VL());
        };
        auto& r = ModelRegistry::instance();
        r.add("qwen35_vl", make);
        r.add("qwen3.5-vl", make);
        r.add("qwen3_5_vl", make);
        // Qwen3.8-27B 为 Qwen3.5 家族 VL 变体（HF 架构名
        // Qwen3_5ForConditionalGeneration + output_gate_type）
        r.add("qwen38_vl", make);
        r.add("qwen3.8-vl", make);
        r.add("qwen3_8_vl", make);
    }
};
static RegisterQwen35VL g_register_qwen35_vl;
} // namespace

// register muse-glimmer on first use（HF MuseGlimmerForConditionalGeneration，
// text_config.model_type = muse_glimmer_text）
namespace {
struct RegisterMuseGlimmer {
    RegisterMuseGlimmer() {
        auto make = [] {
            return std::unique_ptr<Model>(new MuseGlimmer());
        };
        auto& r = ModelRegistry::instance();
        r.add("muse_glimmer", make);
        r.add("muse-glimmer", make);
        r.add("muse_glimmer_text", make);
        r.add("muse-glimmer-1.5", make);
        r.add("muse_glimmer_1_5", make);
    }
};
static RegisterMuseGlimmer g_register_muse_glimmer;
} // namespace

} // namespace lhm
