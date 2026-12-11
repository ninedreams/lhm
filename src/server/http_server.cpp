#include "server/http_server.h"

#include "common/log.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <thread>

namespace lhm::http {

namespace {

bool send_all(int fd, const char* data, size_t len) {
    while (len > 0) {
        const ssize_t n = ::send(fd, data, len, 0);
        if (n <= 0) return false;
        data += n;
        len -= (size_t)n;
    }
    return true;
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
        case 500: return "Internal Server Error";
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
    port_ = port;
    return true;
}

void Server::serve() {
    while (!stopping_.load()) {
        const int cfd = ::accept(fd_, nullptr, nullptr);
        if (cfd < 0) {
            if (stopping_.load()) break;
            continue;
        }
        std::thread(&Server::handle_connection, this, cfd).detach();
    }
}

void Server::stop() {
    stopping_.store(true);
    if (fd_ >= 0) {
        ::shutdown(fd_, SHUT_RDWR);
        ::close(fd_);
        fd_ = -1;
    }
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
        req.body = raw.substr(header_end + 4);
        while (req.body.size() < content_len) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.body.append(buf, (size_t)n);
        }
        req.body.resize(std::min(req.body.size(), content_len));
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
