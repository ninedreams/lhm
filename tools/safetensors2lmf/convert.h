// safetensors -> lmf 转换核心（lhm-safetensors2lmf / lhm-safetensors-quantize
// 共用）。支持多分片 safetensors、BF16/FP8 源、多模态超参展平、PLE 分片合并，
// 以及可选的"转换时直接量化"（-q 策略，免去中间 f16/f32 lmf）。
#pragma once

#include <cstdint>
#include <string>

namespace lhm::conv {

// 输出 dtype 模式：auto 按源张量类型落盘，其余统一目标类型。
enum class DtypeMode { Auto, F32, F16, BF16, FP8 };

bool parse_dtype_mode(const std::string& s, DtypeMode& out);

struct QuantOptions {
    std::string policy;      // 主模型量化策略（quant.h 的 mix_valid 取值）；空=只转换不量化
    std::string assistant_policy;  // assistant.*（drafter）量化策略；空=与 policy 一致
    uint64_t    min_elems = 4096;  // 低于该元素数的张量不量化（保持未量化类型）
    std::string keep;        // 逗号分隔子串：名字命中的张量保持未量化
    bool        strict = false;    // 行宽与量化块不对齐时报错退出（默认跳过并告警）
};

struct Options {
    DtypeMode     dtype = DtypeMode::Auto;
    uint64_t      max_mem_mb = 4096;
    QuantOptions  quant;     // policy 非空时逐张量按策略直接量化
    // Muse Glimmer DFlash2 drafter（MuseGlimmerAssistantModel）目录：
    // 含 drafter 自己的 config.json + safetensors。非空时把 drafter
    // 权重以 `assistant.` 前缀写入同一 lmf，并把 drafter 超参展平为
    // `assistant.*` KV（目标模型按此实现 DFlash2 投机钩子）。
    std::string   assistant_dir;
};

// 把 model_dir（config.json + *.safetensors）转换为 out_path 的 lmf。
// 出错时直接 exit(1) 并打印错误（CLI 工具语义）。返回写入的张量数。
size_t convert_model(const std::string& model_dir, const std::string& out_path,
                     const Options& opts);

} // namespace lhm::conv
