// lhm-safetensors-quantize: 直接把 HuggingFace safetensors 目录转换为量化
// lmf（一步完成 反量化/归一化 -> 块量化，免去中间 f16/f32 lmf）。
//
// Usage:
//   lhm-safetensors-quantize <model_dir> <out.lmf> -q <policy>
//       [-min_elems N] [-keep a,b] [-strict] [-dtype auto|f32|f16|bf16|fp8]
//       [-max_mem_mb N] [-assistant <dir>] [-assistant_q <policy>]
//
// -q 取值与 lhm-quantize 相同：q4_0 / q4_1 / q5_0 / q5_1 / q8_0 /
// q2_k|q2_k_s / q3_k_s|q3_k_m|q3_k_l / q4_k_s|q4_k_m / q5_k_s|q5_k_m /
// q6_k；支持 mix 策略 k_mult（如 q4_k_m）。f16/bf16 不是量化策略，请直接用
// lhm-safetensors2lmf -dtype f16|bf16。
// -assistant_q 单独指定 assistant（drafter）张量的量化策略（如主模型
// -q q4_k_m、assistant -assistant_q q8_0）；不设置时默认与 -q 一致。
//
// 未参与量化的张量（1D、元素数 < -min_elems、名字命中 -keep、行宽与量化块
// 不对齐）按 -dtype（默认 auto，按源类型落盘）写出。行宽不能整除 K-quant
// 超块 256 但能整除基础块 32 时自动降级为 Q4_0；其余不对齐情形默认跳过
// 量化并告警，-strict 下直接报错退出。
#include <cstdio>
#include <filesystem>
#include <string>

#include <gflags/gflags.h>

#include "quant/quant.h"

#include "../safetensors2lmf/convert.h"

DEFINE_string(q, "q4_k_m",
              "主模型量化策略（同 lhm-quantize -q：q4_0/q8_0/q4_k_m/... 或 k_mult "
              "等 mix 策略）");
DEFINE_string(assistant_q, "",
              "assistant（drafter）张量的量化策略（取值同 -q）；不设置时默认"
              "与 -q 一致。若希望 assistant 不量化，可传 -keep assistant.");
DEFINE_uint64(min_elems, 4096,
              "低于该元素数的张量不量化（按 -dtype 落盘）");
DEFINE_string(keep, "",
              "逗号分隔的名字子串，命中的张量不量化（按 -dtype 落盘）");
DEFINE_bool(strict, false,
            "行宽与量化块不对齐时报错退出（默认跳过量化并告警）");
DEFINE_string(dtype, "auto",
              "未量化张量的 dtype: auto | f32 | f16 | bf16 | fp8");
DEFINE_uint64(max_mem_mb, 4096,
              "单张量处理的内存预算（MB），超过则分块流式转换");
DEFINE_string(assistant, "",
              "Muse Glimmer DFlash2 drafter 目录（MuseGlimmerAssistantModel）："
              "权重以 assistant.* 前缀并入 lmf，供 -spec_type dflash2 使用");

namespace {
// 若 out_arg 是已存在的目录，按 "<模型名>-<q>[-draft_<assistant_q>].lmf" 自动
// 拼出输出文件路径。模型名取 model_dir 的目录名（兼容 ModelScope 缓存结构
// .../<org>--<model>/snapshots/master 及 HF org--model 命名，提取模型名）。
std::string resolve_out_path(const std::string& out_arg,
                             const std::string& model_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(fs::path(out_arg), ec)) return out_arg;

    fs::path p(model_dir);
    while (p.has_relative_path() && p.filename().empty())
        p = p.parent_path();
    std::string base = p.filename().string();
    if (base == "master" && p.parent_path().filename() == "snapshots") {
        p = p.parent_path().parent_path();
        base = p.filename().string();
    }
    const size_t sep = base.rfind("--");
    if (sep != std::string::npos && sep + 2 < base.size())
        base = base.substr(sep + 2);
    if (base.empty()) base = "model";

    std::string file = base + "-" + FLAGS_q;
    if (!FLAGS_assistant_q.empty())
        file += "-draft_" + FLAGS_assistant_q;
    return (fs::path(out_arg) / (file + ".lmf")).string();
}
} // namespace

int main(int argc, char** argv) {
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: lhm-safetensors-quantize <model_dir> <out.lmf|out_dir> "
                     "-q <policy> [-assistant_q <policy>] [-min_elems N] "
                     "[-keep a,b] [-strict] "
                     "[-dtype auto|f32|f16|bf16|fp8] [-max_mem_mb N] "
                     "[-assistant <drafter_dir>]\n"
                     "  <out_dir> 为已存在目录时，自动写入 "
                     "<模型名>-<q>[-draft_<assistant_q>].lmf\n");
        return 1;
    }
    if (FLAGS_q == "f16" || FLAGS_q == "bf16" || FLAGS_q == "fp8") {
        std::fprintf(stderr,
                     "lhm-safetensors-quantize: -q %s 是线性 dtype，"
                     "请使用 lhm-safetensors2lmf -dtype %s\n",
                     FLAGS_q.c_str(), FLAGS_q.c_str());
        return 1;
    }
    if (!lhm::quant::mix_valid(FLAGS_q)) {
        std::fprintf(stderr, "lhm-safetensors-quantize: 无效量化策略 %s\n",
                     FLAGS_q.c_str());
        return 1;
    }
    if (!FLAGS_assistant_q.empty() &&
        (!lhm::quant::mix_valid(FLAGS_assistant_q) ||
         FLAGS_assistant_q == "f16" || FLAGS_assistant_q == "bf16" ||
         FLAGS_assistant_q == "fp8")) {
        std::fprintf(stderr,
                     "lhm-safetensors-quantize: -assistant_q %s 不是有效的量化"
                     "策略（取值同 -q，如 q8_0 / q4_k_m）；若希望 assistant "
                     "保持浮点不量化，请用 -keep assistant.\n",
                     FLAGS_assistant_q.c_str());
        return 1;
    }

    lhm::conv::Options opts;
    if (!lhm::conv::parse_dtype_mode(FLAGS_dtype, opts.dtype)) {
        std::fprintf(stderr,
                     "lhm-safetensors-quantize: -dtype must be auto, f32, f16, "
                     "bf16 or fp8\n");
        return 1;
    }
    opts.max_mem_mb = FLAGS_max_mem_mb;
    opts.quant.policy = FLAGS_q;
    opts.quant.assistant_policy = FLAGS_assistant_q;
    opts.quant.min_elems = FLAGS_min_elems;
    opts.quant.keep = FLAGS_keep;
    opts.quant.strict = FLAGS_strict;
    opts.assistant_dir = FLAGS_assistant;

    const std::string model_dir = argv[1];
    const std::string out_path  = resolve_out_path(argv[2], model_dir);
    const size_t n_tensors =
        lhm::conv::convert_model(model_dir, out_path, opts);
    std::printf("wrote %s: %zu tensors (quant=%s%s%s)\n", out_path.c_str(),
                n_tensors, FLAGS_q.c_str(),
                FLAGS_assistant_q.empty() ? "" : ", assistant_q=",
                FLAGS_assistant_q.c_str());
    return 0;
}
