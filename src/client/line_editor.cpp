#include "client/line_editor.h"

#include <cstdio>
#include <iostream>

#ifdef _WIN32
#include <conio.h>
#include <windows.h>
#else
#include <poll.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace lhm {

namespace {

// ---- 键读取（带超时，timeout_ms<0 = 阻塞；超时返回 -1）----------------
#ifdef _WIN32
int get_key(int timeout_ms) {
    int waited = 0;
    while (!::_kbhit()) {
        if (timeout_ms >= 0 && waited >= timeout_ms) return -1;
        ::Sleep(10);
        waited += 10;
    }
    return ::_getch();
}

// Windows 10+：stderr 开启 VT 转义处理（\r / \x1b[K 清行重绘用）。
// 失败（旧控制台）也无妨：重绘退化为覆盖，功能仍正确。
void enable_vt() {
    static bool done = false;
    if (done) return;
    done = true;
    const HANDLE h = ::GetStdHandle(STD_ERROR_HANDLE);
    DWORD mode = 0;
    if (h != INVALID_HANDLE_VALUE && ::GetConsoleMode(h, &mode))
        ::SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
}
#else
int get_key(int timeout_ms) {
    struct pollfd p = {STDIN_FILENO, POLLIN, 0};
    const int r = ::poll(&p, 1, timeout_ms);
    if (r <= 0) return -1;   // 超时 / EINTR
    unsigned char byte = 0;
    return (::read(STDIN_FILENO, &byte, 1) == 1) ? byte : -1;
}

// POSIX：终端 raw 模式 RAII（关回显/行缓冲，逐字节读取）。
class RawTerm {
public:
    RawTerm() {
        if (::tcgetattr(STDIN_FILENO, &old_) != 0) ok_ = false;
        else {
            termios raw = old_;
            raw.c_lflag &= ~(ICANON | ECHO);
            raw.c_cc[VMIN]  = 1;
            raw.c_cc[VTIME] = 0;
            ok_ = ::tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0;
        }
    }
    ~RawTerm() {
        if (ok_) ::tcsetattr(STDIN_FILENO, TCSANOW, &old_);
    }
    bool ok() const { return ok_; }

private:
    termios old_{};
    bool    ok_ = false;
};
#endif

// 删除缓冲区末尾一个 UTF-8 字符（含续字节）。
void pop_utf8(std::string& buf) {
    size_t n = 1;
    while (n < buf.size()) {
        const unsigned char c = (unsigned char)buf[buf.size() - n];
        if (c >= 0x80 && c < 0xC0) ++n;   // UTF-8 续字节
        else break;
    }
    buf.resize(buf.size() - n);
}

} // namespace

bool LineEditor::read_line(const std::string& prompt, std::string& out,
                           const std::function<bool(bool&)>& on_idle,
                           const std::string& style) {
    out.clear();
    std::string buf;

#ifdef _WIN32
    enable_vt();
#else
    RawTerm raw;
    if (!raw.ok()) {   // 非交互终端（管道）：退化为标准 getline
        std::string line;
        if (!std::getline(std::cin, line)) return false;
        out = line;
        return true;
    }
#endif

    // 整行重绘：\r 回行首 + \x1b[K 清整行，再重画 prompt + buf。
    // 比 "\b \b" 逐格退格可靠——中文等双宽字符退格、on_idle 输出
    // （模型加载日志）造成的行内容变化都能正确清除重画。
    auto redraw = [&] {
        std::fputs("\r\x1b[K", stderr);
        if (!style.empty()) std::fputs(style.c_str(), stderr);
        std::fputs((prompt + buf).c_str(), stderr);
        if (!style.empty()) std::fputs("\x1b[0m", stderr);
        std::fflush(stderr);
    };
    redraw();

    while (true) {
        const int c = get_key(on_idle ? 100 : -1);
        if (c < 0) {   // 空闲超时：跑 on_idle（模型加载完成提示等）
            bool repaint = false;
            if (!on_idle(repaint)) return false;
            if (repaint) redraw();   // 清掉 on_idle 残留，恢复输入行
            continue;
        }
        switch (c) {
        case '\r':
        case '\n':
            redraw();   // 回显最终行
            std::fputc('\n', stderr);
            std::fflush(stderr);
            out = buf;
            return true;
        case 3:    // Ctrl-C
        case 4:    // Ctrl-D：空行 = EOF；非空忽略
            if (buf.empty()) return false;
            break;
        case '\b':
        case 127:  // Backspace / Delete
            if (!buf.empty()) {
                pop_utf8(buf);
                redraw();
            }
            break;
#ifdef _WIN32
        case 0:
        case 224:  // Windows 扩展键（方向键/Delete 等）：吃掉第二字节
            ::_getch();
            break;
#else
        case 27: {  // ESC：吞掉 CSI 转义序列（方向键等，暂不支持移动）
            struct pollfd q = {STDIN_FILENO, POLLIN, 0};
            if (::poll(&q, 1, 0) > 0) {
                unsigned char b = 0;
                if (::read(STDIN_FILENO, &b, 1) == 1 && b == '[') {
                    while (::poll(&q, 1, 0) > 0) {
                        if (::read(STDIN_FILENO, &b, 1) != 1) break;
                        if (b >= 0x40 && b <= 0x7E) break;
                    }
                }
            }
            break;
        }
#endif
        default:
            if (c >= 32 || (c & 0x80)) {   // 可打印 / UTF-8 字节
                buf += (char)c;
                redraw();
            }
            break;
        }
    }
}

} // namespace lhm
