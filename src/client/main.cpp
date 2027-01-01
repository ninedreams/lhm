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

// ---- 模型与设备 ----
DEFINE_string(m, "", "model path (lmf)");
DEFINE_string(device, "auto",
              "inference device: auto (default, cuda > metal > cpu) | "
              "cpu | metal | cuda");

// ---- 上下文 ----
DEFINE_int32(ctx, 0,
             "max context length (KV cache size cap; 0 = unfit: model native, "
             "or auto-fit by memory when -fit_ctx)");
DEFINE_bool(fit_ctx, true,
            "when -ctx=0, adaptively fit context length to memory budget");

// ---- 内存与启动检查 ----
DEFINE_int32(reserve_cpus, 4,
             "CPUs reserved for local/system; model compute uses the rest");
DEFINE_double(mem_size_factor, 1.2,
              "required: total RAM >= model file size x this factor");
DEFINE_uint64(max_extra_mem_mb, 4096,
              "runtime extra memory budget limit in MB (kv/state/scratch)");
DEFINE_uint64(vram_reserve_mb, 1024,
              "CUDA VRAM reserved for scratch/KV cache/driver (MB)");
DEFINE_bool(force_run, false,
            "run even when memory checks fail (swap/OOM at your own risk)");

// ---- 多模态 ----
DEFINE_bool(multimodal, false,
            "load multimodal (vision) tower and weights; false = text-only "
            "(saves memory, media input disabled)");

// ---- 思考模式 ----
DEFINE_bool(think, false,
            "enable think mode (default: off; ignored if model does not "
            "support it)");

// ---- 投机解码 ----
DEFINE_bool(spec, false,
            "speculative decoding (default false; true forces greedy decode "
            "and ignores sampling params; draft algorithm selected by "
            "-spec_type)");
DEFINE_int32(spec_draft_len, -1, "speculative decoding draft length (tokens per turn; -1 = model default)");
DEFINE_string(spec_type, "auto",
              "speculative draft algorithm: auto | ngram | mtp | dflash | "
              "dflash2 (explicit type requires model hooks, else load fails)");

// ---- 采样与生成 ----
DEFINE_double(temp, 0.7, "sampling temperature (0 = greedy)");
DEFINE_int32(top_k, 20, "top-k sampling");
DEFINE_double(top_p, 0.8, "top-p (nucleus) sampling");
DEFINE_double(repeat_penalty, 1.1,
              "repetition penalty over recent tokens (1.0 = disabled)");
DEFINE_int32(repeat_last_n, 256,
             "apply repetition penalty to this many recent tokens");
DEFINE_int32(max_new_tokens, 2048, "max new tokens per turn");
DEFINE_uint64(seed, 42, "sampling seed (0 = nondeterministic)");

// ---- 日志 ----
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
    params.fit_ctx       = FLAGS_fit_ctx;
    params.reserve_cpus  = FLAGS_reserve_cpus;
    params.mem_size_factor = FLAGS_mem_size_factor;
    params.max_extra_mem   = (uint64_t)FLAGS_max_extra_mem_mb * 1024 * 1024;
    params.vram_reserve_mb = FLAGS_vram_reserve_mb;
    params.force_run       = FLAGS_force_run;
    params.multimodal      = FLAGS_multimodal;
    params.speculative    = FLAGS_spec;
    params.spec_draft_len = FLAGS_spec_draft_len;
    params.spec_type      = FLAGS_spec_type;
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

    // ---- 多模态输入队列（/image /audio /video /file 追加，
    // 下一次文本提问时一并发送）--------------------------------------
    std::vector<lhm::media::ContentPart> pending;

    // 命令帮助（模型支持多模态时显示媒体命令）
    const bool mm = engine.multimodal();
    std::fputs("\x1b[2m命令: /reset 清空对话 | exit 退出", stdout);
    if (mm)
        std::fputs(" | /image /audio /video /file <路径> 追加输入",
                   stdout);
    std::fputs("\x1b[0m\n", stdout);
    std::fflush(stdout);

    // 媒体加载（失败返回 false，错误信息已打到屏幕）
    auto load_media = [&](const std::string& arg,
                          lhm::media::ContentPart::Kind kind) -> bool {
        if (arg.empty()) {
            std::fputs("\x1b[31m用法: /image /audio /video <路径>"
                       "\x1b[0m\n",
                       stderr);
            return false;
        }
        // 模型不支持该媒体种类：入队前显式报错，不静默丢给 chat
        if (!engine.supports_media(kind)) {
            const char* name =
                kind == lhm::media::ContentPart::Kind::Image ? "image"
                : kind == lhm::media::ContentPart::Kind::Audio ? "audio"
                : "video";
            std::fprintf(stderr, "\x1b[31m当前模型不支持 %s 输入\x1b[0m\n",
                         name);
            return false;
        }
        lhm::media::ContentPart p;
        std::string err;
        bool ok = false;
        if (kind == lhm::media::ContentPart::Kind::Image) {
            p = lhm::media::ContentPart::make_image({});
            ok = lhm::media::load_image_file(arg, p.image(), &err);
        } else if (kind == lhm::media::ContentPart::Kind::Audio) {
            p = lhm::media::ContentPart::make_audio({});
            ok = lhm::media::load_audio_file(arg, 16000, p.audio(), &err);
        } else {
            p = lhm::media::ContentPart::make_video({});
            ok = lhm::media::load_video(arg, 128, p.video(), &err);
        }
        if (!ok) {
            std::fprintf(stderr, "\x1b[31m加载失败: %s\x1b[0m\n",
                         err.c_str());
            return false;
        }
        pending.push_back(std::move(p));
        // 队列大小提示（黄色）
        std::fprintf(stderr, "\x1b[33m[已加入输入队列，共 %zu 项]"
                             "\x1b[0m\n",
                     pending.size());
        return true;
    };

    lhm::LineEditor editor;
    std::string line;
    while (true) {
        // 提示符与用户输入用绿色，与 decode 输出（默认色）区分
        if (!editor.read_line("> ", line, nullptr, "\x1b[32m")) break;  // Ctrl-D/C
        if (line == "exit") break;
        if (line == "/reset") {
            engine.reset();
            pending.clear();
            std::fputs("\x1b[2m[已清空对话与输入队列]\x1b[0m\n", stdout);
            continue;
        }
        // 媒体/文本文件命令：/image /audio /video /file <路径>
        if (line.rfind("/image ", 0) == 0 || line == "/image") {
            if (!mm)
                std::fputs("\x1b[31m模型不支持多模态输入\x1b[0m\n",
                           stderr);
            else
                load_media(line.size() > 7 ? line.substr(7) : "",
                           lhm::media::ContentPart::Kind::Image);
            continue;
        }
        if (line.rfind("/audio ", 0) == 0 || line == "/audio") {
            if (!mm)
                std::fputs("\x1b[31m模型不支持多模态输入\x1b[0m\n",
                           stderr);
            else
                load_media(line.size() > 7 ? line.substr(7) : "",
                           lhm::media::ContentPart::Kind::Audio);
            continue;
        }
        if (line.rfind("/video ", 0) == 0 || line == "/video") {
            if (!mm)
                std::fputs("\x1b[31m模型不支持多模态输入\x1b[0m\n",
                           stderr);
            else
                load_media(line.size() > 7 ? line.substr(7) : "",
                           lhm::media::ContentPart::Kind::Video);
            continue;
        }
        if (line.rfind("/file ", 0) == 0) {
            lhm::media::ContentPart p;
            p = lhm::media::ContentPart::make_text({});
            std::string err;
            if (!lhm::media::load_text_file(
                    line.substr(7), p.text(), &err)) {
                std::fprintf(stderr, "\x1b[31m读取失败: %s\x1b[0m\n",
                             err.c_str());
                continue;
            }
            pending.push_back(std::move(p));
            std::fprintf(stderr,
                         "\x1b[33m[文本已入队，%zu 字节]\x1b[0m\n",
                         pending.back().text().size());
            continue;
        }
        if (line.empty()) continue;

        if (!pending.empty()) {
            // 多模态：媒体段 + 文本段一起发
            pending.push_back(lhm::media::ContentPart::make_text(line));
            engine.chat(pending, FLAGS_max_new_tokens,
                        [](const std::string& piece) {
                            std::fputs(piece.c_str(), stdout);
                            std::fflush(stdout);
                        });
            pending.clear();
        } else {
            engine.chat(line, FLAGS_max_new_tokens, [](const std::string& piece) {
                std::fputs(piece.c_str(), stdout);
                std::fflush(stdout);
            });
        }
        // 请求失败（媒体种类不支持 / prompt 超上下文 / prefill 失败等）：
        // 必须显式提示，否则表现为"没输出"而非报错
        if (!engine.last_error().empty())
            std::fprintf(stderr, "\x1b[31m请求失败: %s\x1b[0m\n",
                         engine.last_error().c_str());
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
