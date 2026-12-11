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
import subprocess
import sys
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


def main():
    server_bin, model = sys.argv[1], sys.argv[2]
    port = int(sys.argv[3]) if len(sys.argv) > 3 else 18090

    proc = subprocess.Popen(
        [server_bin, "-m", model, "-host", "127.0.0.1", "-port", str(port)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base = "http://127.0.0.1:%d" % port
        # wait for server
        for _ in range(50):
            try:
                status, body = get(base + "/health")
                break
            except Exception:
                time.sleep(0.2)
        else:
            print("FAIL: server did not come up")
            return 1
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
        print("test_server_api: ALL OK")
        return 0
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    sys.exit(main())
