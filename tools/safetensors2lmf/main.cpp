// lhm-safetensors2lmf: convert HuggingFace safetensors weights (+config.json)
// into the lmf container. Supports multi-shard safetensors.
//
// Usage:
//   lhm-safetensors2lmf <model_dir> <out.lmf> [-dtype auto|f32|f16|bf16|fp8]
//
// <model_dir> must contain: config.json, *.safetensors (or model.safetensors).
//
// 源权重 dtype 支持 F32 / F16 / BF16 / FP8(E4M3, E5M2)。-dtype 默认 auto：
// 源是什么类型就落盘什么类型（F32→f32，F16→f16，BF16→bf16，FP8→fp8，
// 整数类原样透传）；指定 f32 / f16 / bf16 / fp8 时所有浮点张量统一转到
// 该类型（fp8 为 lmf 块缩放 E4M3FN，dtype 16；bf16 为 lmf dtype 5）。
// 多分片按文件逐个打开、逐张量流式转换，内存占用只与单个最大张量有关，
// 与分片数量无关。
//
// 若需在转换时直接量化（免去中间 f16/f32 lmf），见 lhm-safetensors-quantize。
#include <cstdio>
#include <string>

#include <gflags/gflags.h>

#include "convert.h"

DEFINE_string(dtype, "auto",
              "output tensor dtype: auto | f32 | f16 | bf16 | fp8（auto："
              "按源张量类型落盘）");
DEFINE_uint64(max_mem_mb, 4096,
              "单张量转换的内存预算（MB）。张量峰值内存（源块 + f32 中间 + "
              "输出块）超过该值时自动分块流式转换，小内存机器可转换大模型");
DEFINE_string(assistant, "",
              "Muse Glimmer DFlash2 drafter 目录（MuseGlimmerAssistantModel："
              "config.json + safetensors）。权重以 assistant.* 前缀并入 lmf，"
              "供运行时 -spec_type dflash2 使用");

int main(int argc, char** argv) {
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: lhm-safetensors2lmf <model_dir> <out.lmf> "
                     "[-dtype auto|f32|f16|bf16|fp8] "
                     "[-assistant <drafter_dir>]\n");
        return 1;
    }

    lhm::conv::Options opts;
    if (!lhm::conv::parse_dtype_mode(FLAGS_dtype, opts.dtype)) {
        std::fprintf(stderr,
                     "lhm-safetensors2lmf: -dtype must be auto, f32, f16, "
                     "bf16 or fp8\n");
        return 1;
    }
    opts.max_mem_mb = FLAGS_max_mem_mb;
    opts.assistant_dir = FLAGS_assistant;

    const std::string model_dir = argv[1];
    const std::string out_path  = argv[2];
    const size_t n_tensors =
        lhm::conv::convert_model(model_dir, out_path, opts);
    std::printf("wrote %s: %zu tensors\n", out_path.c_str(), n_tensors);
    return 0;
}
