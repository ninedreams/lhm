// lhm: 日志统一入口（spdlog 封装）。
//
// 六级日志：trace / debug / info / warn / error / critical，默认 info。
// 统一通过 LHM_* 宏打印，自带源码位置（文件:行号）：
//   LHM_INFO("engine: ready (backend {})", backend);
//   LHM_DEBUG("step {} next={}", i, next);
//
// 配置（仅 gflags --log_level / --log_file / --log_max_files，默认值由各程序 gflags 定义给出）：
//   - 级别：--log_level=trace|debug|info|warn|error|critical（默认 info）
//   - 文件：--log_file=xxx.log 设置后日志额外写入滚动文件
//     （按天滚动，每天 0 点切新文件；默认空，即仅控制台输出）
//   - 保留：--log_max_files=N 滚动日志保留的最大天数（默认 7，0 = 不限制）
#pragma once

#include <cstdio>
#include <memory>
#include <string>

// 必须在包含 spdlog 头之前定义：编译期放开到 trace，运行期再按级别过滤
#ifndef SPDLOG_ACTIVE_LEVEL
#define SPDLOG_ACTIVE_LEVEL SPDLOG_LEVEL_TRACE
#endif

#include <spdlog/sinks/daily_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

// lhm 自有日志宏：对接 spdlog（带 __FILE__:__LINE__ 源码位置）
#define LHM_TRACE(...)    SPDLOG_TRACE(__VA_ARGS__)
#define LHM_DEBUG(...)    SPDLOG_DEBUG(__VA_ARGS__)
#define LHM_INFO(...)     SPDLOG_INFO(__VA_ARGS__)
#define LHM_WARN(...)     SPDLOG_WARN(__VA_ARGS__)
#define LHM_ERROR(...)    SPDLOG_ERROR(__VA_ARGS__)
#define LHM_CRITICAL(...) SPDLOG_CRITICAL(__VA_ARGS__)

namespace lhm::log {

// 运行期级别判断（绕过编译期宏裁剪时的场景使用）
inline bool should_trace() { return spdlog::should_log(spdlog::level::trace); }
inline bool should_debug() { return spdlog::should_log(spdlog::level::debug); }

// 初始化默认 logger。在各 main() 入口调用一次。
//   level:     trace|debug|info|warn|error|critical，空串则默认 info
//   file:      日志文件路径，设置后额外写入滚动文件，空串则仅控制台输出
//   max_files: 滚动日志保留的最大天数（0 = 不限制），默认 7
//   console:   是否输出到控制台（默认 true）。交互式程序（lhm-cli）
//              传 false 保持屏幕干净，日志仅写文件。
// 返回 false 表示日志文件无法打开（此时退回仅控制台输出）。
inline bool init(const std::string& level = "", const std::string& file = "",
                 int max_files = 7, bool console = true) {
    static const char* kPattern =
        "[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] [%s:%#] %v";

    std::string lv = level;
    if (lv == "warn") lv = "warning";  // spdlog 使用 "warning" 作为级别名
    std::string fl = file;

    spdlog::logger logger("lhm", spdlog::sinks_init_list{});
    bool ok = true;
    if (console)
        logger.sinks().push_back(
            std::make_shared<spdlog::sinks::stdout_color_sink_mt>());
    if (!fl.empty()) {
        try {
            // 滚动日志：按天滚动，每天 0 点切新文件（文件名插入日期），
            // 最多保留 max_files 天，超过自动清理最旧的（0 = 不限制）
            constexpr int kRotationHour   = 0;
            constexpr int kRotationMinute = 0;
            logger.sinks().push_back(std::make_shared<spdlog::sinks::daily_file_sink_mt>(
                fl, kRotationHour, kRotationMinute, false, max_files));
        } catch (const spdlog::spdlog_ex& e) {
            fprintf(stderr, "lhm: cannot open log file '%s': %s\n", fl.c_str(), e.what());
            ok = false;
        }
    }

    logger.set_pattern(kPattern);
    auto lvl = lv.empty() ? spdlog::level::info : spdlog::level::from_str(lv);
    if (lv != "off" && lvl == spdlog::level::off) {
        fprintf(stderr, "lhm: unknown log level '%s', fallback to info\n", lv.c_str());
        lvl = spdlog::level::info;  // from_str 对未知字符串返回 off
    }
    logger.set_level(lvl);
    logger.flush_on(spdlog::level::warn);

    spdlog::set_default_logger(std::make_shared<spdlog::logger>(std::move(logger)));
    spdlog::set_level(lvl);
    return ok;
}

}  // namespace lhm::log
