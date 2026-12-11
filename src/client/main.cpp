// lhm-cli: interactive command line chat client.
//
// 启动流程：同步加载模型 -> 屏幕直接输出模型信息（不走日志系统，
// 日志仅写文件）-> 绿色 "> " 提示符进入对话。输入行支持退格删除
//（LineEditor）。
#include <cstdio>
#include <string>

#include <sys/stat.h>

#include <gflags/gflags.h>

#include "client/line_editor.h"
#include "common/log.h"
#include "runtime/engine.h"

DEFINE_string(m, "", "model path (lmf)");
DEFINE_string(device, "auto",
              "inference device: auto (default, cuda > metal > cpu) | "
              "cpu | metal | cuda");
DEFINE_int32(ctx, 4096, "max context length (KV cache size cap)");
DEFINE_int32(reserve_cpus, 4,
             "CPUs reserved for local/system; model compute uses the rest");
DEFINE_double(mem_size_factor, 1.2,
              "required: total RAM >= model file size x this factor");
DEFINE_uint64(max_extra_mem_mb, 2048,
              "runtime extra memory budget limit in MB (kv/state/scratch)");
DEFINE_uint64(vram_reserve_mb, 1024,
              "CUDA VRAM reserved for scratch/KV cache/driver (MB)");
DEFINE_bool(force_run, false,
            "run even when memory checks fail (swap/OOM at your own risk)");
DEFINE_bool(think, false,
            "enable think mode (default: off; ignored if model does not "
            "support it)");

DEFINE_bool(spec, true, "speculative decoding (greedy only, prompt-lookup draft)");
DEFINE_int32(spec_draft_len, 5, "speculative decoding draft length (tokens per turn)");
DEFINE_double(temp, 0.7, "sampling temperature (0 = greedy)");
DEFINE_int32(top_k, 20, "top-k sampling");
DEFINE_double(top_p, 0.8, "top-p (nucleus) sampling");
DEFINE_double(repeat_penalty, 1.1,
              "repetition penalty over recent tokens (1.0 = disabled)");
DEFINE_int32(repeat_last_n, 64,
             "apply repetition penalty to this many recent tokens");
DEFINE_int32(max, 1024, "max new tokens per turn");
DEFINE_uint64(seed, 42, "sampling seed (0 = nondeterministic)");
DEFINE_string(log_level, "info",
              "log level: trace,debug,info,warn,error,critical (default info)");
DEFINE_string(log_file, "logs/lhm_cli.log", "log file path (rotating, empty = console only)");
DEFINE_int32(log_max_files, 7, "max retained daily log files (0 = unlimited)");

// 模型信息直接输出到屏幕（青色）：cli 交互界面，不走日志系统
static void print_model_info(const lhm::Engine& eng) {
    struct stat st = {};
    double gib = 0.0;
    if (!eng.model_path().empty() && ::stat(eng.model_path().c_str(), &st) == 0)
        gib = (double)st.st_size / (1 << 30);
    std::string name = eng.model_path();
    const size_t slash = name.find_last_of("/\\");
    if (slash != std::string::npos) name = name.substr(slash + 1);
    const auto& c = eng.config();
    std::printf("\x1b[36m模型: %s (%.2f GiB)  设备: %s  架构: %s\n"
                "参数: hidden=%d layers=%d heads=%d vocab=%d ctx=%d\x1b[0m\n",
                name.c_str(), gib, eng.backend().c_str(), c.arch.c_str(),
                c.hidden_size, c.n_layers, c.n_heads, c.vocab_size, c.max_ctx);
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    gflags::SetUsageMessage("lhm-cli -m model.lmf [-device auto|cpu|metal|cuda] (run with --help for flags)");
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    // 日志只写文件，屏幕保持干净（仅交互输出）
    lhm::log::init(FLAGS_log_level, FLAGS_log_file, FLAGS_log_max_files,
                   /*console=*/false);
    if (FLAGS_m.empty()) {
        std::fprintf(stderr, "usage: lhm-cli -m model.lmf [-device auto|cpu|metal|cuda] (see --help)\n");
        return 1;
    }

    lhm::Engine::Params params;
    params.model_path    = FLAGS_m;
    params.backend       = FLAGS_device;
    params.ctx_len       = FLAGS_ctx;
    params.reserve_cpus  = FLAGS_reserve_cpus;
    params.mem_size_factor = FLAGS_mem_size_factor;
    params.max_extra_mem   = (uint64_t)FLAGS_max_extra_mem_mb * 1024 * 1024;
    params.vram_reserve_mb = FLAGS_vram_reserve_mb;
    params.force_run       = FLAGS_force_run;
    params.speculative    = FLAGS_spec;
    params.spec_draft_len = FLAGS_spec_draft_len;
    params.sample.temperature = FLAGS_temp;
    params.sample.top_k  = FLAGS_top_k;
    params.sample.top_p  = FLAGS_top_p;
    params.sample.seed   = FLAGS_seed;
    params.sample.repeat_penalty = (float)FLAGS_repeat_penalty;
    params.sample.repeat_last_n  = FLAGS_repeat_last_n;

    lhm::Engine engine;

    // ---- 同步加载：加载提示 -> 模型信息 -> 进入对话 ---------------------
    std::fputs("\x1b[33mLoading model ...\x1b[0m\n", stderr);
    if (!engine.load(params)) {
        std::fprintf(stderr, "Load model failed, detail in log file: %s\n",
                     FLAGS_log_file.c_str());
        return 1;
    }
    engine.set_think_enabled(FLAGS_think);
    print_model_info(engine);

    lhm::LineEditor editor;
    std::string line;
    while (true) {
        // 提示符与用户输入用绿色，与 decode 输出（默认色）区分
        if (!editor.read_line("> ", line, nullptr, "\x1b[32m")) break;  // Ctrl-D/C
        if (line == "exit") break;
        if (line.empty()) continue;

        engine.chat(line, FLAGS_max, [](const std::string& piece) {
            std::fputs(piece.c_str(), stdout);
            std::fflush(stdout);
        });
        std::fputc('\n', stdout);
        // 性能统计：prefill（prompt forward）与 decode（逐 token 解
        // 码）分开，stderr 输出不打断 stdout 文本流
        const auto& st = engine.last_stats();
        if (st.gen_tokens > 0)   // 速度统计：蓝色，与正文/输入区分
            std::fprintf(stderr,
                         "\n\x1b[34m[prompt %d tok, %.1f token/s | decode "
                         "%d tok, %.2f token/s]\x1b[0m\n",
                         st.prompt_tokens, st.prompt_tps(), st.gen_tokens,
                         st.gen_tps());
    }
    return 0;
}
