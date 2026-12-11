// 媒体解码资源预算（内部头，仅 media/*.cpp 使用）。
//
// 所有上限针对的都是「客户端提交的不可信字节」：宽高/时长/帧数都写在
// 文件头里，解码前不做预算就等于把进程内存交给上传方决定。
// 上限取值按「正常素材放行、异常素材早退」：
//   - 单幅 32M 像素（约 4K×8K，RGB 输出 ~96 MiB）
//   - 一段视频全部帧合计 512M 像素（1080p × 128 帧 = 265M，放行）
//   - 音频 600 秒（16kHz 单声道 ≈ 38 MiB）
#pragma once

#include <cstdint>

namespace lhm::media::limits {

constexpr int64_t kMaxImagePixels = 32ll * 1024 * 1024;
constexpr int64_t kMaxVideoPixels = 512ll * 1024 * 1024;
constexpr int    kMaxAudioSeconds = 600;

// w/h 均为正且总量在预算内。w*h 用 int64 计算，避免 int 溢出绕过判断。
inline bool image_ok(int64_t w, int64_t h) {
    return w > 0 && h > 0 && w * h <= kMaxImagePixels;
}

} // namespace lhm::media::limits
