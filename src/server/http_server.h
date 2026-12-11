// Minimal HTTP/1.1 server: blocking accept + thread-per-connection.
// Supports JSON bodies (Content-Length) and SSE streaming responses.
#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace lhm::http {

struct Request {
    std::string method;
    std::string path;   // without query string
    std::string query;
    std::map<std::string, std::string> headers; // lower-cased keys
    std::string body;
};

struct Response {
    int         status = 200;
    std::string content_type = "application/json";
    std::string body;
};

// SSE streaming: handler writes chunks; write() returns false once the
// client disconnected.
class SSEStream {
public:
    virtual ~SSEStream() = default;
    // Send one event: "data: <payload>\n\n"
    virtual bool send(const std::string& payload) = 0;
    // Final sentinel event (e.g. "data: [DONE]").
    virtual bool done(const std::string& sentinel = "[DONE]") = 0;
};

using Handler = std::function<void(const Request&, Response&)>;
// Return true if the request was handled as a stream; false to fall back
// to the normal Handler above.
using StreamHandler = std::function<bool(const Request&, SSEStream&)>;

class Server {
public:
    Server() = default;
    ~Server();

    void route(const std::string& method, const std::string& path,
               Handler h);
    void route_stream(const std::string& method, const std::string& path,
                      StreamHandler h);

    // Bind + listen. `host` 为绑定的 IPv4 地址（如 "127.0.0.1" 或
    // "0.0.0.0"），空串按 127.0.0.1 处理。Returns false on error.
    bool start(const std::string& host, int port);

    // Serve until stop() is called (blocking).
    void serve();

    // 停止 accept，并等待在飞连接结束（最多 5s）。可重复调用。
    void stop();

    // 信号处理器专用：只置位 + shutdown 监听 fd 唤醒 accept()，
    // 不做加锁/等待（async-signal-safe 子集）。serve() 随后返回，
    // 由调用方再走 stop() 完成 drain。
    void request_stop();

    // 当前在飞连接数（stop() 返回后仍 >0 = 有长请求没跑完）
    size_t live_connections() const;

    int port() const { return port_; }

private:
    void handle_connection(int fd);

    int         fd_   = -1;
    int         port_ = 0;
    std::atomic<bool> stopping_{false};

    // 在飞连接计数：thread-per-connection 用的是 detach 线程，没有
    // join 点，只能靠计数 + cv 做关闭期 drain。
    mutable std::mutex      conn_mtx_;
    std::condition_variable conn_cv_;
    size_t                  live_ = 0;

    struct Route {
        std::string   method;
        std::string   path;
        Handler       handler;
        StreamHandler stream;
    };
    std::vector<Route> routes_;
};

} // namespace lhm::http
