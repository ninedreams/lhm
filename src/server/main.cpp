// lhm-server: OpenAI-compatible chat completions over the inference engine.
#include <csignal>
#include <climits>
#include <unistd.h>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <gflags/gflags.h>
#include <nlohmann/json.hpp>

#include "common/log.h"
#include "runtime/engine.h"
#include "server/http_server.h"

// ---- 模型与设备 ----
DEFINE_string(m, "", "model path (lmf)");
DEFINE_string(device, "auto",
              "inference device: auto (default, cuda > metal > cpu) | "
              "cpu | metal | cuda");

// ---- 上下文 ----
DEFINE_int32(ctx, 0,
             "max context length (KV cache size cap; 0 = model native, or "
             "auto-fit by memory when -fit_ctx)");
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
DEFINE_int32(max_media_parts, 4,
             "max media parts (image+audio+video) per request; effective "
             "limit = min(this, model-side limit)");
DEFINE_string(media_root, "",
              "local media allowlist root: image_url/audio/video file paths "
              "must resolve inside it (empty = data: URLs only)");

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
              "repetition penalty over recent tokens (1.0 = disabled; "
              ">1 disables speculative decoding)");
DEFINE_int32(repeat_last_n, 256,
             "apply repetition penalty to this many recent tokens");
DEFINE_int32(max_new_tokens, 2048,
             "default max new tokens per request (when max_tokens omitted)");
DEFINE_uint64(seed, 42, "sampling seed (0 = nondeterministic)");

// ---- 服务 ----
DEFINE_string(host, "127.0.0.1",
              "listen IPv4 address (e.g. 127.0.0.1 / 0.0.0.0)");
DEFINE_int32(port, 8080, "listen port");

// ---- 日志 ----
DEFINE_string(log_level, "info",
              "log level: trace,debug,info,warn,error,critical (default info)");
DEFINE_string(log_file, "logs/lhm_server.log", "log file path (rotating, empty = console only)");
DEFINE_int32(log_max_files, 7, "max retained daily log files (0 = unlimited)");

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

// /health 的运行期统计快照。
// 原来 /health 直接读 g_engine->context_used() / last_stats()，而生成线程
// 同时正在写这些字段 —— 无锁读是数据竞争（读到撕裂的计数）。这里由生成
// 线程在持锁期间发布快照，/health 只读快照，既不竞争也不阻塞在生成上。
std::mutex g_stats_mtx;
json       g_stats_snapshot = json::object();
int        g_ctx_used       = 0;

// SSE 发送泵：把阻塞的 socket 写从引擎锁里挪出来。
// 原来 sse.send() 在 g_engine_mtx 里被逐 token 调用：任何一个慢客户端
// （TCP 窗口满 / 读得慢）都会把整个服务的其它请求（包括 /health）堵住
// 整个生成时长。这里让生成线程只负责入队，专门的 writer 线程做 socket
// 写；队列有上限（背压，避免慢客户端把内存吃光），客户端断开后剩余
// chunk 直接丢弃，不再阻塞生成。
class ChunkPump {
public:
    explicit ChunkPump(SSEStream& sse) : sse_(sse) {
        th_ = std::thread([this] { run(); });
    }
    ~ChunkPump() { finish(); }

    ChunkPump(const ChunkPump&)            = delete;
    ChunkPump& operator=(const ChunkPump&) = delete;

    void push(std::string chunk) {
        std::unique_lock<std::mutex> lk(m_);
        not_full_.wait(lk, [&] {
            return q_.size() < kMaxQueued || closed_ || failed_;
        });
        if (closed_ || failed_) return;   // 客户端已走：丢弃
        q_.push_back(std::move(chunk));
        not_empty_.notify_one();
    }

    // 排空队列并 join。客户端断开后队列清空即可（失败即丢）。
    void finish() {
        {
            std::lock_guard<std::mutex> lk(m_);
            if (closed_) return;
            closed_ = true;
        }
        not_empty_.notify_all();
        not_full_.notify_all();
        if (th_.joinable()) th_.join();
    }

    bool client_gone() const {
        std::lock_guard<std::mutex> lk(m_);
        return failed_;
    }

private:
    void run() {
        for (;;) {
            std::string chunk;
            {
                std::unique_lock<std::mutex> lk(m_);
                not_empty_.wait(lk, [&] { return !q_.empty() || closed_; });
                if (q_.empty()) return;          // closed 且已排空
                chunk = std::move(q_.front());
                q_.pop_front();
                not_full_.notify_one();
            }
            if (!sse_.send(chunk)) {
                std::lock_guard<std::mutex> lk(m_);
                failed_ = true;
                q_.clear();                      // 客户端已断：丢弃剩余
                not_full_.notify_all();
                return;
            }
        }
    }

    static constexpr size_t kMaxQueued = 256;   // ~数百 KB 上限
    SSEStream&              sse_;
    mutable std::mutex      m_;
    std::condition_variable not_empty_, not_full_;
    std::deque<std::string> q_;
    bool                    closed_ = false;
    bool                    failed_ = false;
    std::thread             th_;
};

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

// ---- 多模态 content 解析 ----------------------------------------------
// content 兼容两种形态：
//   1) string（现状）：纯文本
//   2) OpenAI 数组：[{"type":"text","text":..},
//                    {"type":"image_url","image_url":{"url":..}},
//                    {"type":"input_audio","input_audio":{"data":..}},
//                    {"type":"video_url","video_url":{"url":..}}]
// url/data 支持 data:<mime>;base64,<payload> 与 -media_root 下的本地路径。
// 单请求图片+视频 ≤ 4（Qwen-VL 上限约定）。
//
// 本地路径必须落在 -media_root 之内：否则任何客户端都能让服务端去打开
// 任意本地文件（/etc/passwd、~/.ssh/...），越过文件系统边界。默认
// media_root 为空 = 只接受 data: URL。
std::string g_media_root;

bool resolve_media_path(const std::string& src, std::string& out,
                        std::string& err) {
    if (g_media_root.empty()) {
        err = "local media paths disabled; use data: URL or start the "
              "server with -media_root";
        return false;
    }
    if (src.find("://") != std::string::npos) {
        err = "unsupported media URL scheme: " + src;
        return false;
    }
    const std::string cand = (!src.empty() && src[0] == '/')
                                 ? src
                                 : g_media_root + "/" + src;
    char real[PATH_MAX];
    char root[PATH_MAX];
    if (!::realpath(cand.c_str(), real)) {
        err = "media file not found: " + src;
        return false;
    }
    if (!::realpath(g_media_root.c_str(), root)) {
        err = "media root invalid: " + g_media_root;
        return false;
    }
    const std::string rroot(root);
    const std::string rfile(real);
    // 前缀比较必须带分隔符，避免 "/data/media2" 被 "/data/media" 放行
    if (rfile != rroot &&
        rfile.compare(0, rroot.size() + 1, rroot + "/") != 0) {
        err = "media path outside -media_root: " + src;
        return false;
    }
    out = rfile;
    return true;
}
// 单请求媒体输入上限（图片+音频+视频合计）：服务端 flag 与模型侧基础
// 配置（Model::max_media_parts）取较小值——模型侧更小以模型侧为准，
// 否则以 flag 为准；模型侧未声明（<=0）时以 flag 为准。flag 非正时回退 4。
int effective_max_media_parts() {
    int flag = (int)FLAGS_max_media_parts;
    if (flag <= 0) flag = 4;
    const int model_limit = (g_engine && g_engine->loaded())
                                ? g_engine->max_media_parts() : 0;
    return (model_limit > 0 && model_limit < flag) ? model_limit : flag;
}
bool parse_content(const json& content,
                   std::vector<lhm::media::ContentPart>& parts,
                   std::string& err) {
    using K = lhm::media::ContentPart::Kind;
    using P = lhm::media::ContentPart;
    if (content.is_string()) {   // 纯文本：与数组 text 形态及 cli 输入保持一致，不追加换行
        parts.push_back(P::make_text(content.get<std::string>()));
        return true;
    }
    if (!content.is_array()) {
        err = "content must be string or array";
        return false;
    }
    int n_media = 0;
    const int max_media = effective_max_media_parts();
    for (const auto& it : content) {
        const std::string type = it.value("type", std::string());
        std::string src;   // url / data / 路径
        if (type == "text") {
            parts.push_back(P::make_text(it.value("text", std::string())));
            continue;
        }
        P p;
        if (type == "image_url") {
            if (!it.contains("image_url") ||
                !it["image_url"].contains("url")) {
                err = "image_url.url required";
                return false;
            }
            src = it["image_url"]["url"].get<std::string>();
            p = P::make_image({});
        } else if (type == "input_audio") {
            if (!it.contains("input_audio") ||
                !it["input_audio"].contains("data")) {
                err = "input_audio.data required";
                return false;
            }
            src = it["input_audio"]["data"].get<std::string>();
            p = P::make_audio({});
        } else if (type == "video_url") {
            if (!it.contains("video_url") ||
                !it["video_url"].contains("url")) {
                err = "video_url.url required";
                return false;
            }
            src = it["video_url"]["url"].get<std::string>();
            p = P::make_video({});
        } else {
            err = "unsupported content type: " + type;
            return false;
        }
        if (++n_media > max_media) {
            err = "too many media parts (max " + std::to_string(max_media) +
                  " images/videos per request)";
            return false;
        }
        // data URL -> base64 -> 解码；否则按文件路径加载
        if (src.rfind("data:", 0) == 0) {
            const size_t comma = src.find(',');
            if (comma == std::string::npos) {
                err = "malformed data URL";
                return false;
            }
            std::vector<uint8_t> bin;
            if (!lhm::media::base64_decode(
                    std::string_view(src).substr(comma + 1), bin) ||
                bin.empty()) {
                err = "invalid base64 payload";
                return false;
            }
            std::string derr;
            bool ok = false;
            if (p.kind == K::Image)
                ok = lhm::media::decode_image(bin.data(), bin.size(),
                                              p.image(), &derr);
            else if (p.kind == K::Audio)
                ok = lhm::media::decode_audio(bin.data(), bin.size(), 16000,
                                              p.audio(), &derr);
            else
                ok = lhm::media::decode_video(bin.data(), bin.size(), 128,
                                              p.video(), &derr);
            if (!ok) {
                err = "media decode failed: " + derr;
                return false;
            }
        } else {
            std::string path;
            if (!resolve_media_path(src, path, err)) return false;
            std::string derr;
            bool ok = false;
            if (p.kind == K::Image)
                ok = lhm::media::load_image_file(path, p.image(), &derr);
            else if (p.kind == K::Audio)
                ok = lhm::media::load_audio_file(path, 16000, p.audio(),
                                                 &derr);
            else
                ok = lhm::media::load_video(path, 128, p.video(), &derr);
            if (!ok) {
                err = "media load failed: " + derr;
                return false;
            }
        }
        parts.push_back(std::move(p));
    }
    return true;
}

// messages -> (纯文本 prompt | 多模态 parts)。has_media 为 true 时走
// chat(parts)。
bool flatten_messages(const json& body, std::string& prompt,
                      std::vector<lhm::media::ContentPart>& parts,
                      bool& has_media, std::string& err) {
    has_media = false;
    bool have_text = false;   // 多消息间以换行分隔，单条消息不追加尾换行
    for (const auto& m : body["messages"]) {
        if (!m.contains("content")) continue;
        std::vector<lhm::media::ContentPart> chunk;
        if (!parse_content(m["content"], chunk, err)) return false;
        std::string msg_text;
        for (auto& p : chunk) {
            if (p.kind == lhm::media::ContentPart::Kind::Text && !has_media)
                msg_text += p.text();
            else {
                has_media = true;
                parts.push_back(std::move(p));
            }
        }
        if (!msg_text.empty()) {
            if (have_text) prompt += "\n";
            prompt += msg_text;
            have_text = true;
        }
    }
    // has_media 时把此前的纯文本前移为首个 text part
    if (has_media && !prompt.empty()) {
        parts.insert(parts.begin(),
                     lhm::media::ContentPart::make_text(prompt));
        prompt.clear();
    }
    return true;
}

void handle_health(const Request& /*req*/, Response& res) {
    json out;
    out["status"] = "ok";
    out["model"]  = g_engine && g_engine->loaded() ? "loaded" : "empty";
    {
        // 只读生成线程发布的快照（见 g_stats_snapshot 注释）
        std::lock_guard<std::mutex> lk(g_stats_mtx);
        out["context_used"] = g_ctx_used;
        if (!g_stats_snapshot.is_null()) out["last_stats"] = g_stats_snapshot;
    }

    // web 面板：模型信息 + 采样参数（值来自启动 flags，运行期固定）
    if (g_engine && g_engine->loaded()) {
        out["backend"] = g_engine->backend();
        out["model_path"] = g_engine->model_path();
        // 多模态激活状态（模型声明了媒体编码路径且已加载媒体塔）
        out["multimodal"] = g_engine->multimodal();
        // 后端模型实际支持哪些媒体种类（web 面板展示 + 前端粘贴预检）
        using MK = lhm::media::ContentPart::Kind;
        out["media_support"] = json{
            {"image", g_engine->supports_media(MK::Image)},
            {"video", g_engine->supports_media(MK::Video)},
            {"audio", g_engine->supports_media(MK::Audio)},
        };
        // 单次请求媒体输入数量上限（图片+音频+视频合计）= min(flag, 模型侧)
        out["media_max_parts"] = effective_max_media_parts();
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
    }
    res.body = out.dump();
}

// 生成线程在持 g_engine_mtx 期间调用：把 last_stats / context_used 发布
// 成快照，供 /health 无竞争读取。
void publish_stats(lhm::Engine& eng) {
    const auto& st = eng.last_stats();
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
    const int used = eng.context_used();
    std::lock_guard<std::mutex> lk(g_stats_mtx);
    g_stats_snapshot = std::move(stats);
    g_ctx_used       = used;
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
    const int max_new = body.value("max_tokens", FLAGS_max_new_tokens);

    // flatten messages (single-turn style; template 由 Engine::chat 统一包)
    std::string prompt;
    std::vector<lhm::media::ContentPart> parts;
    bool has_media = false;
    std::string perr;
    if (!flatten_messages(body, prompt, parts, has_media, perr)) {
        res.status = 400;
        res.body = err_json(perr).dump();
        return;
    }

    std::lock_guard<std::mutex> lock(g_engine_mtx);
    auto& eng = *g_engine;
    eng.reset(); // fresh KV cache per request (stateless server)

    // 写响应头之前预检：prompt 放不下上下文时必须返回 400，而不是
    // 200 + 空 content（后者客户端无法区分"模型没话说"与"请求没跑"）。
    std::string perr2;
    const bool fits = has_media ? eng.precheck(parts, perr2)
                                : eng.precheck(prompt, perr2);
    if (!fits) {
        res.status = 400;
        res.body = err_json(perr2.empty() ? "request rejected" : perr2)
                       .dump();
        return;
    }

    const std::string text =
        has_media ? eng.chat(parts, max_new, nullptr)
                  : eng.chat(prompt, max_new, nullptr);
    // 生成期失败（prefill 失败等）：同样显式报错，不返回空答案。
    const std::string& gen_err = eng.last_error();
    if (!gen_err.empty()) {
        publish_stats(eng);
        res.status = 500;
        res.body = err_json(gen_err).dump();
        return;
    }
    publish_stats(eng);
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
    const int max_new = body.value("max_tokens", FLAGS_max_new_tokens);

    // flatten messages (single-turn style; template 由 Engine::chat 统一包)
    std::string prompt;
    std::vector<lhm::media::ContentPart> parts;
    bool has_media = false;
    std::string perr;
    if (!flatten_messages(body, prompt, parts, has_media, perr))
        return false;   // 多模态解析失败：按普通 404 处理交回 plain 路由

    std::lock_guard<std::mutex> lock(g_engine_mtx);

    auto& eng = *g_engine;
    eng.reset();

    // 预检失败（prompt 超上下文 / 多模态不支持）：此时还没写 SSE 头，
    // 直接放弃流式，交回 plain 路由以 400 + 错误 JSON 响应。
    {
        std::string perr2;
        const bool fits = has_media ? eng.precheck(parts, perr2)
                                    : eng.precheck(prompt, perr2);
        if (!fits) return false;
    }

    // socket 写交给 ChunkPump 的 writer 线程：引擎锁里只剩生成本身，
    // 慢客户端不再阻塞其它请求（尤其 /health）。
    ChunkPump pump(sse);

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
        pump.push(chunk.dump(-1, ' ', false,
                             json::error_handler_t::replace));
    };
    if (has_media)
        eng.chat(parts, max_new, send_chunk);
    else
        eng.chat(prompt, max_new, send_chunk);
    send_chunk(""); // flush 残留尾字节
    // 生成期失败（prefill 失败等）：流已经建立，用 OpenAI 风格的
    // error 事件显式告知（不能让客户端以为模型只输出了一句话）。
    if (!eng.last_error().empty()) {
        json e;
        e["error"] = {{"message", eng.last_error()}, {"type", "server_error"}};
        pump.push(e.dump());
    }
    publish_stats(eng);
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
    // 结束块也走 pump（保持 chunk 顺序），随后排空、发 [DONE]。
    pump.push(fin.dump());
    pump.finish();
    if (!pump.client_gone()) sse.done();
    return true;
}

} // namespace

// Ctrl+C / SIGTERM：只做"置位 + 唤醒 accept"，真正的 drain 在 serve()
// 返回后由 stop() 完成（5s 有界等待）。信号先到两次则直接退出。
static Server* g_srv_for_signal = nullptr;
static void on_stop_signal(int) {
    if (!g_srv_for_signal) { ::_exit(130); }
    static volatile std::sig_atomic_t once = 0;
    if (once++) { ::_exit(130); }          // 第二次 Ctrl+C：立即退
    g_srv_for_signal->request_stop();
}

int main(int argc, char** argv) {
    gflags::SetUsageMessage("lhm-server -m model.lmf -host 127.0.0.1 -port 8080 [-device auto|cpu|metal|cuda] (see --help)");
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    lhm::log::init(FLAGS_log_level, FLAGS_log_file, FLAGS_log_max_files);
    g_media_root = FLAGS_media_root;
    if (!g_media_root.empty())
        LHM_INFO("media: local paths allowed under {}", g_media_root);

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
        {"spec_type",       FLAGS_spec_type},
        {"think",           FLAGS_think},
        {"multimodal",      FLAGS_multimodal},
        {"max_media_parts", FLAGS_max_media_parts},
        {"media_root",      FLAGS_media_root},
        {"ctx",             FLAGS_ctx},
        {"fit_ctx",         FLAGS_fit_ctx},
        {"max_new_tokens",  FLAGS_max_new_tokens},
    };
    if (FLAGS_m.empty()) {
        LHM_ERROR("usage: lhm-server -m model.lmf -host 127.0.0.1 -port 8080 [-device auto|cpu|metal|cuda] (see --help)");
        return 1;
    }

    // 客户端在响应过程中断开（浏览器关标签页 / curl | head）会让 send
    // 收到 EPIPE，默认动作是终止进程并把整个服务带走。忽略 SIGPIPE，
    // 让 send 返回 -1 由 send_all 处理（连接级错误，不影响其它请求）。
    std::signal(SIGPIPE, SIG_IGN);

    lhm::Engine::Params params;
    params.model_path     = FLAGS_m;
    params.backend        = FLAGS_device;
    params.ctx_len        = FLAGS_ctx;
    params.fit_ctx        = FLAGS_fit_ctx;
    params.reserve_cpus   = FLAGS_reserve_cpus;
    params.mem_size_factor = FLAGS_mem_size_factor;
    params.max_extra_mem   = (uint64_t)FLAGS_max_extra_mem_mb * 1024 * 1024;
    params.vram_reserve_mb = FLAGS_vram_reserve_mb;
    params.force_run       = FLAGS_force_run;
    params.multimodal      = FLAGS_multimodal;
    params.speculative    = FLAGS_spec;
    params.spec_draft_len = FLAGS_spec_draft_len;
    params.spec_type      = FLAGS_spec_type;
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
    g_srv_for_signal = &srv;
    std::signal(SIGINT, on_stop_signal);
    std::signal(SIGTERM, on_stop_signal);

    LHM_INFO("lhm-server: listening on {}:{}", FLAGS_host.empty() ? "127.0.0.1" : FLAGS_host, FLAGS_port);
    srv.serve();
    srv.stop();   // 有界 drain（≤5s），保证 detached 线程不再碰 engine
    // serve() 返回 = stop() 已置位。stop() 内部最多等在飞连接 5s；
    // 仍有余留（长生成）说明有人还握着 engine，直接 _exit 跳过析构，
    // 避免"全局 engine 析构 + 工作线程仍在用"的退出期崩溃。
    if (srv.live_connections() > 0) {
        LHM_WARN("lhm-server: {} connection(s) still active, exit_now",
                 srv.live_connections());
        std::fflush(nullptr);
        _exit(0);
    }
    return 0;
}
