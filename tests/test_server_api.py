#!/usr/bin/env python3
"""End-to-end server API test.

Usage: test_server_api.py <server_bin> <model.lmf> [port]

Starts lhm-server, then checks:
  1. GET /health returns {"status":"ok",...} with model info + params
  2. CORS headers on OPTIONS preflight and normal responses
  3. error codes: 400 (invalid JSON / missing messages), 404 (unknown route)
  4. POST /v1/chat/completions (non-stream) returns a JSON completion
  5. POST /v1/chat/completions (stream) yields SSE "data:" chunks
"""
import json
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read().decode()


def post(url, body, timeout=60):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode()


def request(url, method="GET", data=None, timeout=10):
    """Raw request: returns (status, headers, body) even for 4xx/5xx."""
    req = urllib.request.Request(url, data=data, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.headers, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read().decode()


def post_stream(url, body, timeout=60):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    events = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        assert "text/event-stream" in r.headers.get("Content-Type", ""), \
            "stream response must be text/event-stream, got %s" % \
            r.headers.get("Content-Type")
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("data:"):
                events.append(line[5:].strip())
    return events


def raw_request(port, payload, timeout=5):
    """Send raw bytes, return (status_code, headers, body) or (None, ...)."""
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as s:
        s.sendall(payload)
        s.shutdown(socket.SHUT_WR)
        data = b""
        try:
            while True:
                buf = s.recv(4096)
                if not buf:
                    break
                data += buf
        except socket.timeout:
            pass
    head, _, body = data.partition(b"\r\n\r\n")
    lines = head.split(b"\r\n")
    status = None
    if lines and lines[0].startswith(b"HTTP/"):
        try:
            status = int(lines[0].split()[1])
        except (IndexError, ValueError):
            status = None
    return status, lines, body.decode("utf-8", "replace")


def abortive_client(port, payload):
    """Send `payload` then close with RST (SO_LINGER 0) so `send` in the
    server hits EPIPE/SIGPIPE."""
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    s.sendall(payload)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                 struct.pack("ii", 1, 0))
    s.close()


def free_port():
    """取一个当前空闲的端口，避免固定端口被上一次泄漏的进程占住。

    端口被占时新 server 会 bind 失败退出，而测试仍能连上旧进程，
    于是拿旧二进制去断言新行为（假失败）。
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    server_bin, model = sys.argv[1], sys.argv[2]
    port = int(sys.argv[3]) if len(sys.argv) > 3 else free_port()

    log = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(
        [server_bin, "-m", model, "-host", "127.0.0.1", "-port", str(port)],
        stdout=log, stderr=subprocess.STDOUT)
    try:
        base = "http://127.0.0.1:%d" % port
        # wait for server
        for _ in range(50):
            if proc.poll() is not None:
                log.seek(0)
                print("FAIL: server exited (rc=%s), log:\n%s" %
                      (proc.returncode, log.read()[-2000:]))
                return 1
            try:
                status, body = get(base + "/health")
                break
            except Exception:
                time.sleep(0.2)
        else:
            print("FAIL: server did not come up on port %d" % port)
            return 1
        # 端口必须是本次启动的进程在听：子进程已退出说明端口被别人占着，
        # 后面所有断言都在测另一个进程。
        assert proc.poll() is None, (
            "server on port %d is not the process we spawned" % port)
        assert status == 200, "health status %s" % status
        health = json.loads(body)
        assert health["status"] == "ok", health
        assert health["model"] == "loaded", health
        # /health 必须暴露模型信息与参数快照（web 面板数据源）
        for key in ("arch", "backend", "params", "last_stats"):
            assert key in health, "health missing %r: %s" % (key, health)
        print("ok: /health -> arch=%s backend=%s" %
              (health.get("arch"), health.get("backend")))

        # --- CORS：web 前端跨源访问所需（OPTIONS 预检 + 响应头） ---
        st, hdrs, _ = request(base + "/health", method="OPTIONS")
        assert st == 204, "preflight status %s" % st
        assert hdrs.get("Access-Control-Allow-Origin") == "*", hdrs
        st, hdrs, _ = request(base + "/health")
        assert hdrs.get("Access-Control-Allow-Origin") == "*", hdrs
        print("ok: CORS headers (OPTIONS preflight + response)")

        # --- 错误码：非法 JSON / 缺 messages -> 400，未知路由 -> 404 ---
        st, _, body = request(base + "/v1/chat/completions", method="POST",
                              data=b"{not valid json")
        assert st == 400, "invalid JSON should be 400, got %s" % st
        assert "error" in json.loads(body), body
        st, _, body = request(base + "/v1/chat/completions", method="POST",
                              data=json.dumps({"stream": False}).encode())
        assert st == 400, "missing messages should be 400, got %s" % st
        st, _, body = request(base + "/no/such/route")
        assert st == 404, "unknown route should be 404, got %s" % st
        print("ok: error codes (400 invalid JSON / 400 no messages / 404)")

        status, body = post(base + "/v1/chat/completions",
                            {"messages": [{"role": "user",
                                           "content": "hello world"}],
                             "max_tokens": 5})
        assert status == 200, "chat status %s" % status
        chat = json.loads(body)
        assert chat["object"] == "chat.completion", chat
        assert "content" in chat["choices"][0]["message"], chat
        print("ok: /v1/chat/completions ->",
              repr(chat["choices"][0]["message"]["content"]))

        events = post_stream(base + "/v1/chat/completions",
                             {"messages": [{"role": "user",
                                            "content": "hello world"}],
                              "max_tokens": 5, "stream": True})
        assert events, "no SSE events"
        assert events[-1] == "[DONE]", "last event must be [DONE]: %r" % events[-1]
        chunks = [json.loads(e) for e in events[:-1]]
        assert all(c["object"] == "chat.completion.chunk" for c in chunks)
        text = "".join(c["choices"][0]["delta"].get("content", "")
                       for c in chunks)
        assert text, "streamed text must be non-empty"
        print("ok: stream -> %d chunks, text=%r" % (len(chunks), text))

        # --- 硬化：超大 body 必须 413（不能按 Content-Length 分配内存）---
        st, _, body = raw_request(
            port,
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\nContent-Length: 99999999999\r\n\r\n")
        assert st == 413, "huge Content-Length should be 413, got %s (%r)" % (
            st, body[:80])
        print("ok: oversized body -> 413")

        # --- 硬化：客户端中途断开（RST）不得杀掉服务器 ---
        # ::send 未忽略 SIGPIPE 时，这里会让整个进程收到 SIGPIPE 退出。
        abortive_client(port, b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
        time.sleep(0.2)
        status, body = get(base + "/health")
        assert status == 200 and json.loads(body)["status"] == "ok", \
            "server died after client abort"
        print("ok: client abort (RST) -> server alive")

        print("test_server_api: ALL OK")
        return 0
    finally:
        # 有的环境（sandbox / 忽略 SIGTERM 的父进程）里子进程收不到 TERM，
        # 只 terminate 会留下监听端口的僵尸进程，下一轮测试可能连到它上面。
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log.close()


if __name__ == "__main__":
    sys.exit(main())
