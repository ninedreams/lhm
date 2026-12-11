// lhm-server: OpenAI-compatible chat completions over the inference engine.
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>

#include <gflags/gflags.h>
#include <nlohmann/json.hpp>

#include "common/log.h"
#include "runtime/engine.h"
#include "server/http_server.h"

using json = nlohmann::json;
using lhm::http::Request;
using lhm::http::Response;
using lhm::http::SSEStream;
using lhm::http::Server;

namespace {

std::shared_ptr<lhm::Engine> g_engine;
// 启动期采样/服务参数快照（main 里从 flags 填充，/health 只读展示）
json g_server_params;
// 串行化引擎访问：server 是共享单引擎，并发 generate 会写坏 KV cache
std::mutex g_engine_mtx;

// 返回 s 尾部"不完整 UTF-8 序列"的字节数（0 = s 末尾是完整字符）。
// token 边界可能切在多字节字符中间（如中文 3 字节只出了 1 字节），
// 这段尾字节必须留待与下一块拼接，否则 json dump 会抛 type_error.316。
size_t utf8_incomplete_tail(const std::string& s) {
    size_t cont = 0;  // 末尾连续 continuation 字节数（10xxxxxx）
    for (size_t i = s.size(); i-- > 0;) {
        const unsigned char c = (unsigned char)s[i];
        if ((c & 0xC0) == 0x80) {           // 10xxxxxx
            if (++cont > 3) return 0;       // 超长，按完整处理（防死循环）
            continue;
        }
        if ((c & 0x80) == 0) return 0;      // ASCII：结尾完整
        // 首字节在此：本序列应有长度 vs 实有字节数
        const size_t len = ((c & 0xE0) == 0xC0) ? 2
                          : ((c & 0xF0) == 0xE0) ? 3 : 4;
        const size_t have = cont + 1;
        return have < len ? have : 0;
    }
    return 0;  // 全是 continuation（无首字节）：按完整处理
}

json err_json(const std::string& msg) {
    return json{{"error", {{"message", msg}, {"type", "invalid_request_error"}}}};
}

void handle_health(const Request& /*req*/, Response& res) {
    json out;
    out["status"] = "ok";
    out["model"]  = g_engine && g_engine->loaded() ? "loaded" : "empty";
    out["context_used"] = g_engine ? g_engine->context_used() : 0;

    // web 面板：模型信息 + 采样参数（值来自启动 flags，运行期固定）
    if (g_engine && g_engine->loaded()) {
        out["backend"] = g_engine->backend();
        out["model_path"] = g_engine->model_path();
        const auto& cfg = g_engine->config();
        out["arch"] = cfg.arch;
        out["hidden_size"] = cfg.hidden_size;
        out["n_layers"] = cfg.n_layers;
        out["n_heads"] = cfg.n_heads;
        out["n_kv_heads"] = cfg.n_kv_heads;
        out["vocab_size"] = cfg.vocab_size;
        out["max_ctx"] = cfg.max_ctx;

        json params = g_server_params;   // main() 里填充的 flags 快照
        params["think_active"] = g_engine->think_active();
        out["params"] = params;

        const auto& st = g_engine->last_stats();
        json stats;
        // prefill / decode 分统计 + 投机解码分统计（CI/回归断言用）
        stats["prompt_tokens"] = st.prompt_tokens;
        stats["gen_tokens"] = st.gen_tokens;
        stats["prompt_ms"] = st.prompt_ms;
        stats["gen_ms"] = st.gen_ms;
        stats["prompt_tps"] = st.prompt_tps();
        stats["gen_tps"] = st.gen_tps();
        stats["spec_active"] = st.spec_active;
        stats["spec_turns"] = st.spec_turns;
        stats["spec_accepted"] = st.spec_accepted;
        out["last_stats"] = stats;
    }
    res.body = out.dump();
}

// POST /v1/chat/completions
// body: {"messages":[{"role":..,"content":..}], "stream":bool, "max_tokens":int}
void handle_chat(const Request& req, Response& res) {
    if (!g_engine || !g_engine->loaded()) {
        res.status = 500;
        res.body = err_json("model not loaded").dump();
        return;
    }
    json body;
    try {
        body = json::parse(req.body);
    } catch (const std::exception&) {
        res.status = 400;
        res.body = err_json("invalid JSON body").dump();
        return;
    }
    if (!body.contains("messages") || !body["messages"].is_array() ||
        body["messages"].empty()) {
        res.status = 400;
        res.body = err_json("messages[] required").dump();
        return;
    }
    const int max_new = body.value("max_tokens", 1024);

    // flatten messages (single-turn style; template 由 Engine::chat 统一包)
    std::string prompt;
    for (auto& m : body["messages"]) {
        prompt += m.value("content", "") + "\n";
    }

    std::lock_guard<std::mutex> lock(g_engine_mtx);
    auto& eng = *g_engine;
    eng.reset(); // fresh KV cache per request (stateless server)

    if (body.value("stream", false)) {
        // handled by stream route; plain path returns full text
    }
    const std::string text = eng.chat(prompt, max_new, nullptr);
    json out;
    out["id"] = "chatcmpl-lhm";
    out["object"] = "chat.completion";
    out["model"] = "lhm";
    out["choices"] = json::array({json{
        {"index", 0},
        {"message", {{"role", "assistant"}, {"content", text}}},
        // stop = 命中停止符；length = 打满 max_tokens / 上下文上限
        {"finish_reason", eng.last_stats().finish_reason()},
    }});
    res.body = out.dump();
}

// streaming variant: SSE chunks shaped like OpenAI stream events
bool handle_chat_stream(const Request& req, SSEStream& sse) {
    if (!g_engine || !g_engine->loaded()) return false; // decline
    json body;
    try {
        body = json::parse(req.body);
    } catch (const std::exception&) {
        return false;
    }
    // only take over when the client explicitly asks to stream
    if (!body.value("stream", false)) return false;
    if (!body.contains("messages") || !body["messages"].is_array())
        return false;
    const int max_new = body.value("max_tokens", 1024);

    std::lock_guard<std::mutex> lock(g_engine_mtx);

    // flatten messages (single-turn style; template 由 Engine::chat 统一包)
    std::string prompt;
    for (auto& m : body["messages"]) {
        prompt += m.value("content", "") + "\n";
    }

    auto& eng = *g_engine;
    eng.reset();

    // token 边界可能切断多字节 UTF-8 字符（中文常见），nlohmann::json
    // dump 遇不完整序列会抛 type_error.316。按 UTF-8 边界缓冲：尾部的
    // 不完整字节并入下一块，生成结束后统一 flush。
    std::string pending;
    auto send_chunk = [&](const std::string& piece) {
        std::string s = pending + piece;
        pending.clear();
        const size_t tail = utf8_incomplete_tail(s);
        if (tail > 0) {
            pending = s.substr(s.size() - tail);
            s.resize(s.size() - tail);
        }
        if (s.empty()) return;
        json chunk;
        chunk["id"] = "chatcmpl-lhm";
        chunk["object"] = "chat.completion.chunk";
        chunk["model"] = "lhm";
        chunk["choices"] = json::array({json{
            {"index", 0},
            {"delta", {{"content", s}}},
            {"finish_reason", nullptr},
        }});
        // replace：极端情况下（模型输出本身坏字节）兜底不抛异常
        sse.send(chunk.dump(-1, ' ', false,
                            json::error_handler_t::replace));
    };
    eng.chat(prompt, max_new, send_chunk);
    send_chunk(""); // flush 残留尾字节
    // 结束块：空 delta + finish_reason（OpenAI 流式语义），最后一个
    // 正常增量块的 finish_reason 仍为 null。
    json fin;
    fin["id"] = "chatcmpl-lhm";
    fin["object"] = "chat.completion.chunk";
    fin["model"] = "lhm";
    fin["choices"] = json::array({json{
        {"index", 0},
        {"delta", json::object()},
        {"finish_reason", eng.last_stats().finish_reason()},
    }});
    sse.send(fin.dump());
    sse.done();
    return true;
}

} // namespace

DEFINE_string(m, "", "model path (lmf)");
DEFINE_string(device, "auto",
              "inference device: auto (default, cuda > metal > cpu) | "
              "cpu | metal | cuda");
DEFINE_string(log_level, "info",
              "log level: trace,debug,info,warn,error,critical (default info)");
DEFINE_string(log_file, "logs/lhm_server.log", "log file path (rotating, empty = console only)");
DEFINE_int32(log_max_files, 7, "max retained daily log files (0 = unlimited)");
DEFINE_string(host, "127.0.0.1",
              "listen IPv4 address (e.g. 127.0.0.1 / 0.0.0.0)");
DEFINE_int32(port, 8080, "listen port");
DEFINE_double(temp, 0.7, "sampling temperature (0 = greedy)");
DEFINE_int32(top_k, 20, "top-k sampling");
DEFINE_double(top_p, 0.8, "top-p (nucleus) sampling");
DEFINE_uint64(seed, 42, "sampling seed (0 = nondeterministic)");
DEFINE_double(repeat_penalty, 1.1,
              "repetition penalty over recent tokens (1.0 = disabled; "
              ">1 disables speculative decoding)");
DEFINE_int32(repeat_last_n, 64,
             "apply repetition penalty to this many recent tokens");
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
int main(int argc, char** argv) {
    gflags::SetUsageMessage("lhm-server -m model.lmf -host 127.0.0.1 -port 8080 [-device auto|cpu|metal|cuda] (see --help)");
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    lhm::log::init(FLAGS_log_level, FLAGS_log_file, FLAGS_log_max_files);

    // /health 展示用的参数快照
    g_server_params = json{
        {"temperature",     FLAGS_temp},
        {"top_k",           FLAGS_top_k},
        {"top_p",           FLAGS_top_p},
        {"seed",            (uint64_t)FLAGS_seed},
        {"repeat_penalty",  FLAGS_repeat_penalty},
        {"repeat_last_n",   FLAGS_repeat_last_n},
        {"spec",            FLAGS_spec},
        {"spec_draft_len",  FLAGS_spec_draft_len},
        {"think",           FLAGS_think},
    };
    if (FLAGS_m.empty()) {
        LHM_ERROR("usage: lhm-server -m model.lmf -host 127.0.0.1 -port 8080 [-device auto|cpu|metal|cuda] (see --help)");
        return 1;
    }

    lhm::Engine::Params params;
    params.model_path     = FLAGS_m;
    params.backend        = FLAGS_device;
    params.reserve_cpus   = FLAGS_reserve_cpus;
    params.mem_size_factor = FLAGS_mem_size_factor;
    params.max_extra_mem   = (uint64_t)FLAGS_max_extra_mem_mb * 1024 * 1024;
    params.vram_reserve_mb = FLAGS_vram_reserve_mb;
    params.force_run       = FLAGS_force_run;
    params.speculative    = FLAGS_spec;
    params.spec_draft_len = FLAGS_spec_draft_len;
    params.sample.temperature = FLAGS_temp;
    params.sample.top_k   = FLAGS_top_k;
    params.sample.top_p   = FLAGS_top_p;
    params.sample.seed    = FLAGS_seed;
    params.sample.repeat_penalty = (float)FLAGS_repeat_penalty;
    params.sample.repeat_last_n  = FLAGS_repeat_last_n;

    auto engine = std::make_shared<lhm::Engine>();
    if (!engine->load(params)) return 1;
    engine->log_model_info(true);   // server：全部详细信息
    engine->set_think_enabled(FLAGS_think);
    g_engine = engine;
    LHM_INFO("lhm-server: ready (device {})", engine->backend());

    Server srv;
    srv.route("GET", "/health", handle_health);
    srv.route("POST", "/v1/chat/completions", handle_chat);
    srv.route_stream("POST", "/v1/chat/completions", handle_chat_stream);
    if (!srv.start(FLAGS_host, FLAGS_port)) return 1;

    LHM_INFO("lhm-server: listening on {}:{}", FLAGS_host.empty() ? "127.0.0.1" : FLAGS_host, FLAGS_port);
    srv.serve();
    return 0;
}
