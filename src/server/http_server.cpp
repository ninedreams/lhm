#include "server/http_server.h"

#include "common/log.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

namespace lhm::http {

namespace {

// ---- 请求体上限 ----------------------------------------------------------
// 无上限时 strtoull 会把 Content-Length 饱和到 ULLONG_MAX，配合阻塞
// recv 即可让单条连接吃掉全部内存（DoS）。32 MiB 足够容纳多模态
// base64 图片 + JSON 包装。
constexpr size_t kMaxBodyBytes = 32u << 20;

// ---- 读写超时 ------------------------------------------------------------
// 半开连接（不发完请求也不断开）若没有超时，会永久占用一个连接线程。
// recv 空闲 30s / send 阻塞 30s 即判定客户端失联并关闭。
constexpr int kRecvTimeoutSec = 30;
constexpr int kSendTimeoutSec = 30;

// 并发连接上限（thread-per-connection）：超限直接 503，不再 spawn 线程。
constexpr size_t kMaxConnections = 128;

bool send_all(int fd, const char* data, size_t len) {
    while (len > 0) {
        // 对端已关闭时 send 会触发 SIGPIPE。进程级已忽略 SIGPIPE，
        // 这里再带 MSG_NOSIGNAL（Linux）双保险；macOS 用 accept 时设置的
        // SO_NOSIGPIPE。
#ifdef MSG_NOSIGNAL
        const ssize_t n = ::send(fd, data, len, MSG_NOSIGNAL);
#else
        const ssize_t n = ::send(fd, data, len, 0);
#endif
        if (n <= 0) return false;
        data += n;
        len -= (size_t)n;
    }
    return true;
}

// 早退错误响应（参数错误 / 超限 / 超时）：带 CORS 头，写完即关。
bool send_simple(int fd, int code, const char* text, const char* body) {
    const std::string out =
        "HTTP/1.1 " + std::to_string(code) + " " + text + "\r\n" +
        "Content-Type: application/json\r\n"
        "Content-Length: " + std::to_string(std::strlen(body)) + "\r\n"
        "Connection: close\r\n" +
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type\r\n" + "\r\n" + body;
    return send_all(fd, out.data(), out.size());
}

// CORS: web 前端（web/index.html 或任意静态页）跨源访问 lhm-server 所需。
// 所有响应（含 SSE 与 OPTIONS 预检）都带上这三个头即可。
std::string cors_headers() {
    return "Access-Control-Allow-Origin: *\r\n"
           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
           "Access-Control-Allow-Headers: Content-Type\r\n";
}

std::string status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default:  return "Status";
    }
}

class ConnectionSSE final : public SSEStream {
public:
    explicit ConnectionSSE(int fd) : fd_(fd) {}

    bool send(const std::string& payload) override {
        if (!ok_) return false;
        if (!sent_head_) {
            // headers go out with the first event so a declined stream
            // handler can still answer with a regular response
            const std::string kHead =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Connection: keep-alive\r\n" +
                cors_headers() + "\r\n";
            ok_ = send_all(fd_, kHead.data(), kHead.size());
            sent_head_ = true;
            if (!ok_) return false;
        }
        const std::string ev = "data: " + payload + "\n\n";
        ok_ = send_all(fd_, ev.data(), ev.size());
        return ok_;
    }

    bool done(const std::string& sentinel) override {
        return send(sentinel);
    }

private:
    int  fd_;
    bool ok_ = true;
    bool sent_head_ = false;
};

} // namespace

Server::~Server() { stop(); }

void Server::route(const std::string& method, const std::string& path,
                   Handler h) {
    routes_.push_back({method, path, std::move(h), nullptr});
}

void Server::route_stream(const std::string& method,
                          const std::string& path, StreamHandler h) {
    routes_.push_back({method, path, nullptr, std::move(h)});
}

bool Server::start(const std::string& host, int port) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd_ < 0) return false;
    int one = 1;
    ::setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    const std::string host_ip = host.empty() ? "127.0.0.1" : host;
    if (::inet_pton(AF_INET, host_ip.c_str(), &addr.sin_addr) != 1) {
        LHM_ERROR("http: invalid host '{}'", host_ip);
        ::close(fd_);
        fd_ = -1;
        return false;
    }
    addr.sin_port = htons((uint16_t)port);
    if (::bind(fd_, (sockaddr*)&addr, sizeof(addr)) != 0 ||
        ::listen(fd_, 16) != 0) {
        LHM_ERROR("http: cannot bind {}:{}", host_ip, port);
        ::close(fd_);
        fd_ = -1;
        return false;
    }
    // 非阻塞 + poll：阻塞 accept 在 macOS 上不会被 shutdown() 唤醒，
    // 信号退出就只能靠"进程被杀"。改成 200ms 轮询 stopping_ 后，
    // Ctrl+C / stop() 都能在 200ms 内让 serve() 返回。
    const int fl = ::fcntl(fd_, F_GETFL, 0);
    if (fl >= 0) ::fcntl(fd_, F_SETFL, fl | O_NONBLOCK);
    port_ = port;
    return true;
}

void Server::serve() {
    while (!stopping_.load()) {
        if (fd_ < 0) break;
        pollfd pfd{fd_, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, 200);
        if (pr == 0) continue;                  // 超时：回到循环检查停止标志
        if (pr < 0) {
            if (errno == EINTR || stopping_.load()) continue;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }
        const int cfd = ::accept(fd_, nullptr, nullptr);
        if (cfd < 0) {
            if (stopping_.load()) break;
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
            // EMFILE/ENFILE/ENOBUFS：fd 或内核资源耗尽。直接 continue
            // 会变成 100% CPU 的忙等，这里退避并限速告警。
            static std::atomic<int64_t> last_warn_ms{0};
            const auto now_ms = std::chrono::duration_cast<
                                    std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now()
                                        .time_since_epoch())
                                    .count();
            int64_t prev = last_warn_ms.load(std::memory_order_relaxed);
            if (now_ms - prev > 5000 &&
                last_warn_ms.compare_exchange_strong(prev, now_ms)) {
                LHM_WARN("http: accept failed: {} (backing off 50ms)",
                         std::strerror(errno));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }
        // accept 出来的 fd 不保证是阻塞态（继承规则随平台而异），
        // 下面依赖 SO_RCVTIMEO/SO_SNDTIMEO 语义，显式清掉 O_NONBLOCK。
        {
            const int cf = ::fcntl(cfd, F_GETFL, 0);
            if (cf >= 0) ::fcntl(cfd, F_SETFL, cf & ~O_NONBLOCK);
        }
        // 每连接：对端消失时不要让 send 变成 SIGPIPE 信号（macOS），
        // 并设置读写超时，防止半开连接永久占住线程。
#ifdef SO_NOSIGPIPE
        {
            int on = 1;
            ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
        }
#endif
        timeval rtv{};
        rtv.tv_sec  = kRecvTimeoutSec;
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
        timeval stv{};
        stv.tv_sec  = kSendTimeoutSec;
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
        // 连接数上限：thread-per-connection 下不设上限 = 一条慢速
        // 连接洪水就能把线程/栈（每线程 8MB 虚拟内存）吃光。
        {
            std::lock_guard<std::mutex> lk(conn_mtx_);
            if (live_ >= kMaxConnections) {
                send_simple(cfd, 503, "Service Unavailable",
                            "{\"error\":\"too many connections\"}");
                ::close(cfd);
                continue;
            }
            ++live_;
        }
        std::thread([this, cfd] {
            handle_connection(cfd);
            {
                std::lock_guard<std::mutex> lk(conn_mtx_);
                --live_;
            }
            conn_cv_.notify_all();
        }).detach();
    }
}

void Server::request_stop() {
    // serve() 是 poll(200ms) 轮询停止标志，这里只需置位（异步信号安全）。
    stopping_.store(true);
}

void Server::stop() {
    stopping_.store(true);
    if (fd_ >= 0) {
        ::shutdown(fd_, SHUT_RDWR);
        ::close(fd_);
        fd_ = -1;
    }
    // detach 的连接线程没有 join 点：只能等计数归零。有长生成时不能
    // 无限等（Ctrl+C 要能退出），5s 后由调用方决定如何处理。
    std::unique_lock<std::mutex> lk(conn_mtx_);
    if (!conn_cv_.wait_for(lk, std::chrono::seconds(5),
                           [&] { return live_ == 0; }))
        LHM_WARN("http: {} connection(s) still running after 5s", live_);
}

size_t Server::live_connections() const {
    std::lock_guard<std::mutex> lk(conn_mtx_);
    return live_;
}

void Server::handle_connection(int fd) {
    std::string raw;
    char buf[8192];
    size_t header_end = std::string::npos;

    // read until end of headers
    while (header_end == std::string::npos) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) { ::close(fd); return; }
        raw.append(buf, (size_t)n);
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > (1u << 20)) { ::close(fd); return; } // headers too big
    }
    LHM_DEBUG("http: new connection fd={}", fd);

    Request req;
    {
        const std::string head = raw.substr(0, header_end);
        size_t line_end = head.find("\r\n");
        const std::string req_line = head.substr(0, line_end);
        size_t sp1 = req_line.find(' ');
        size_t sp2 = req_line.find(' ', sp1 + 1);
        req.method = req_line.substr(0, sp1);
        std::string target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
        const size_t q = target.find('?');
        req.path = q == std::string::npos ? target : target.substr(0, q);
        req.query =
            q == std::string::npos ? "" : target.substr(q + 1);

        size_t pos = line_end + 2;
        while (pos < head.size()) {
            line_end = head.find("\r\n", pos);
            if (line_end == std::string::npos) line_end = head.size();
            const std::string line = head.substr(pos, line_end - pos);
            pos = line_end + 2;
            const size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string key = line.substr(0, colon);
            for (auto& c : key) c = (char)tolower(c);
            const size_t vstart = line.find_first_not_of(' ', colon + 1);
            req.headers[key] =
                vstart == std::string::npos ? "" : line.substr(vstart);
        }
    }

    // body
    {
        size_t content_len = 0;
        auto it = req.headers.find("content-length");
        if (it != req.headers.end())
            content_len = (size_t)strtoull(it->second.c_str(), nullptr, 10);
        // 声明值超限直接拒绝：不进入 recv 循环，避免把内存交给客户端决定。
        if (content_len > kMaxBodyBytes) {
            LHM_WARN("http: content-length {} > cap {}, rejecting",
                     content_len, kMaxBodyBytes);
            send_simple(fd, 413, "Payload Too Large",
                        "{\"error\":\"request body too large\"}");
            ::close(fd);
            return;
        }
        req.body = raw.substr(header_end + 4);
        while (req.body.size() < content_len) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;   // 对端关闭 / 超时
            req.body.append(buf, (size_t)n);
            // 无 Content-Length（或声明值撒谎）时按累计量兜底限流。
            if (req.body.size() > kMaxBodyBytes) {
                LHM_WARN("http: body exceeds cap {}, rejecting", kMaxBodyBytes);
                send_simple(fd, 413, "Payload Too Large",
                            "{\"error\":\"request body too large\"}");
                ::close(fd);
                return;
            }
        }
        // 客户端提前断开时 body 可能短于声明长度：交给 handler 按 JSON
        // 解析失败返回 400，不在此处静默补齐。
        if (req.body.size() > content_len)
            req.body.resize(content_len);
    }

    LHM_DEBUG("http: {} {} (body {} bytes)", req.method, req.path,
              req.body.size());
    // CORS 预检：浏览器跨源 POST（带 Content-Type: application/json）
    // 会先发 OPTIONS，直接 204 + CORS 头应答。
    if (req.method == "OPTIONS") {
        static const char kPreflight[] =
            "HTTP/1.1 204 No Content\r\n"
            "Content-Length: 0\r\n"
            "Connection: close\r\n";
        const std::string out = std::string(kPreflight) + cors_headers() + "\r\n";
        send_all(fd, out.data(), out.size());
        ::close(fd);
        return;
    }

    // dispatch: try streaming routes first; if none accepts, run the
    // regular handler (e.g. stream=false requests hit the JSON route).
    Response res;
    bool matched = false;
    for (auto& r : routes_) {
        if (r.path != req.path || r.method != req.method || !r.stream)
            continue;
        matched = true;
        ConnectionSSE sse(fd);
        bool streamed = false;
        try {
            streamed = r.stream(req, sse);
        } catch (const std::exception& e) {
            // 流式 handler 异常绝不能杀死整个 server 进程
            LHM_ERROR("http: stream handler error: {}", e.what());
        }
        if (streamed) {
            LHM_TRACE("http: {} {} -> SSE stream done", req.method, req.path);
            ::close(fd);
            return;
        }
        break; // stream declined -> fall through to regular handler
    }
    for (auto& r : routes_) {
        if (r.path != req.path || r.method != req.method || !r.handler)
            continue;
        matched = true;
        try {
            r.handler(req, res);
        } catch (const std::exception& e) {
            res.status = 500;
            res.body = std::string("{\"error\":\"") + e.what() + "\"}";
        }
        break;
    }
    if (!matched) {
        res.status = 404;
        res.body = "{\"error\":\"not found\"}";
    }
    LHM_TRACE("http: {} {} -> {} ({} bytes)", req.method, req.path,
              res.status, res.body.size());

    const std::string out =
        "HTTP/1.1 " + std::to_string(res.status) + " " +
        status_text(res.status) + "\r\n" +
        "Content-Type: " + res.content_type + "\r\n" +
        "Content-Length: " + std::to_string(res.body.size()) + "\r\n" +
        "Connection: close\r\n" +
        cors_headers() + "\r\n" + res.body;
    send_all(fd, out.data(), out.size());
    ::close(fd);
}

} // namespace lhm::http
