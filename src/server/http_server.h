// Minimal HTTP/1.1 server: blocking accept + thread-per-connection.
// Supports JSON bodies (Content-Length) and SSE streaming responses.
#pragma once

#include <atomic>
#include <functional>
#include <map>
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

    void stop();

    int port() const { return port_; }

private:
    void handle_connection(int fd);

    int         fd_   = -1;
    int         port_ = 0;
    std::atomic<bool> stopping_{false};

    struct Route {
        std::string   method;
        std::string   path;
        Handler       handler;
        StreamHandler stream;
    };
    std::vector<Route> routes_;
};

} // namespace lhm::http
