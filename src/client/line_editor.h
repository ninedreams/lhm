// lhm-cli 单行交互编辑器：支持退格/Delete 删除、UTF-8 输入、
// 空闲轮询回调（用于模型预加载完成提示等场景）。
#pragma once

#include <functional>
#include <string>

namespace lhm {

class LineEditor {
public:
    // style：非空时为 ANSI 颜色前缀（如 "\x1b[32m" 绿色），回显的
    // prompt+整行输入套色、行尾自动 \x1b[0m 复位。仅交互终端生效。
    // 读取一行（保留原始 UTF-8 字节）。prompt 由编辑器负责打印与重绘。
    //
    // on_idle(repaint)：每次 poll 空闲周期（约 100ms 一次）被调用，
    // 用于在阻塞等待输入期间响应外部事件（如模型加载完成）。约定：
    //   - 回调内可向 stderr 输出信息，且应以 '\n' 开头换行离开当前
    //     prompt 行；若本次确有终端输出，置 repaint=true，编辑器会在
    //     回调返回后重绘 prompt 与已输入内容（无输出时保持原样）；
    //   - 返回 false 表示请求中止本次读取（如模型加载失败需退出），
    //     read_line 立即返回 false。
    // 返回 false = 读取中止 / EOF（空行时 Ctrl-D / Ctrl-C），out 为空。
    bool read_line(const std::string& prompt, std::string& out,
                   const std::function<bool(bool&)>& on_idle = nullptr,
                   const std::string& style = "");
};

} // namespace lhm
