// 视频解码：GIF（87a/89a，自研 LZW）+ AVI/MJPEG（RIFF movi 最小解析）
// + 帧图片目录（按文件名序逐帧解码）。
//
// 设计边界（自研可承受范围）：
//   - GIF：多帧、全局/局部调色板、隔行扫描行重排、帧合并为 Video。
//     透明索引按「上一帧保留」处理（GIF 混合语义）。
//   - AVI/MJPEG：只解析 RIFF 结构找到 'movi' list 里的 '##dc' JPEG 帧，
//     逐帧喂 JPEG 解码器（帧必须是完整 baseline JPEG）。
//   - MP4 / MKV / H.264 / HEVC：自研熵解码 + 帧间预测不现实，显式
//     报错并指引转 GIF / MJPEG-AVI / 帧目录。
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "media/limits.h"
#include "media/media.h"

namespace lhm::media {
namespace {

uint16_t rd16(const uint8_t* p) {
    return (uint16_t)(p[0] | p[1] << 8);
}
uint32_t rd32(const uint8_t* p) {
    return (uint32_t)(p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24);
}

// ---------------- GIF LZW 解码 --------------------------------------------
// 返回本帧的**像素索引流**（w*h）；失败返回空。
std::vector<uint8_t> gif_lzw(const uint8_t* data, size_t n, size_t& pos,
                             int min_code_size, size_t pixel_count) {
    if (min_code_size < 2 || min_code_size > 11) return {};
    const int clear_code = 1 << min_code_size;
    const int eoi_code   = clear_code + 1;

    // 块拼接（子块长度前缀）
    std::vector<uint8_t> stream;
    while (pos < n) {
        const int len = data[pos++];
        if (len == 0) break;
        if (pos + (size_t)len > n) return {};
        stream.insert(stream.end(), data + pos, data + pos + len);
        pos += (size_t)len;
    }

    // LZW 字典：code -> (prefix_code, suffix)
    const int            max_codes = 1 << 12;
    std::vector<int16_t> prefix(max_codes);
    std::vector<uint8_t> suffix(max_codes);
    int                  next_code = eoi_code + 1;
    int                  code_size = min_code_size + 1;
    // GIF 的 LZW 是「变长码本」：next_code 达 2^code_size 时增位，
    // 但 12 位封顶（不再增长，等 clear）
    auto reset_dict = [&]() {
        next_code = eoi_code + 1;
        code_size = min_code_size + 1;
    };

    std::vector<uint8_t> pixels;
    pixels.reserve(pixel_count);
    size_t bit_pos = 0;
    const size_t total_bits = stream.size() * 8;
    // 前一码的字节串解码栈（LZW 逆推）
    std::vector<uint8_t> stack;

    auto read_code = [&]() -> int {
        if (bit_pos + (size_t)code_size > total_bits) return -1;
        int code = 0;
        for (int i = 0; i < code_size; ++i) {
            const size_t b = bit_pos + (size_t)i;
            code |= ((stream[b >> 3] >> (b & 7)) & 1) << i;
        }
        bit_pos += (size_t)code_size;
        return code;
    };

    int prev = -1;
    while ((int)pixels.size() < (int)pixel_count) {
        const int code = read_code();
        if (code < 0) break;   // 截断：按已有像素继续（GIF 容错）
        if (code == clear_code) {
            reset_dict();
            prev = -1;
            continue;
        }
        if (code == eoi_code) break;

        // 解出 code 的字节串（逆推到栈再翻转）
        stack.clear();
        int cur = code;
        if (cur < clear_code) {
            stack.push_back((uint8_t)cur);
        } else {
            // 字典内的码：逆推 prefix 链
            if (cur >= next_code) {
                // KwKwK 特例：cur == next_code（prev 首字节接在 prev 后）
                if (prev < 0) return {};   // 非法
                // 逆推 prev（emit 处统一 reverse），末尾补 prev 首字节
                int t = prev;
                while (t >= clear_code) {
                    if (t >= next_code) return {};
                    stack.push_back(suffix[t]);
                    t = prefix[t];
                }
                stack.push_back((uint8_t)t);
                stack.push_back((uint8_t)t);   // KwKwK：首字节重复一次
                goto emit;
            }
            while (cur >= clear_code) {
                stack.push_back(suffix[cur]);
                cur = prefix[cur];
                if ((int)stack.size() > 4096) return {};
            }
            stack.push_back((uint8_t)cur);
        }
    emit:
        std::reverse(stack.begin(), stack.end());
        pixels.insert(pixels.end(), stack.begin(), stack.end());
        // 字典扩展：prev + 新串首字节
        if (prev >= 0 && next_code < max_codes) {
            prefix[next_code] = (int16_t)prev;
            suffix[next_code] = stack.front();
            ++next_code;
            if (next_code == (1 << code_size) && code_size < 12)
                ++code_size;
        }
        prev = code;
    }
    if (pixels.size() > pixel_count) pixels.resize(pixel_count);
    return pixels;
}

// 隔行扫描行序（GIF 四趟）：隔流行号 -> 顺序行号 的映射。
// 四趟依次是 y%8==0 / y%8==4 / y%4==2 / y%2==1 的行。
int interlace_src_row(int y, int h) {
    const int p0 = (h + 7) / 8;
    const int p1 = (h - 4 + 7) / 8;
    const int p2 = (h - 2 + 3) / 4;
    if (y % 8 == 0 && y / 8 < p0) return y / 8;
    if (y % 8 == 4 && (y - 4) / 8 < p1) return p0 + (y - 4) / 8;
    if (y % 4 == 2 && (y - 2) / 4 < p2) return p0 + p1 + (y - 2) / 4;
    return p0 + p1 + p2 + (y - 1) / 2;   // y%2==1（末趟）
}

} // namespace

// ---------------- GIF ------------------------------------------------------
bool decode_gif(const uint8_t* data, size_t n, int max_frames, Video& out,
                std::string* err) {
    if (n < 13 || (std::memcmp(data, "GIF87a", 6) != 0 &&
                   std::memcmp(data, "GIF89a", 6) != 0)) {
        if (err) *err = "gif: bad header";
        return false;
    }
    const int    sw = rd16(data + 6), sh = rd16(data + 8);
    const uint8_t flags = data[10];
    size_t       pos   = 13;
    if (sw <= 0 || sh <= 0 || sw > 8192 || sh > 8192) {
        if (err) *err = "gif: bad dimensions";
        return false;
    }
    // 每帧都要整幅 RGB 拷贝（canvas 快照），单帧像素必须有上限，
    // 否则 8192x8192 x 128 帧 ≈ 24GB。
    if (!limits::image_ok(sw, sh)) {
        if (err) *err = "gif: frame too large (" + std::to_string(sw) + "x" +
                        std::to_string(sh) + ")";
        return false;
    }
    // 全部帧的像素总预算（含后续帧矩形）：超过即拒绝而不是"解到 OOM"。
    const int64_t frame_pixels = (int64_t)sw * sh;
    int64_t       total_pixels = 0;
    std::vector<uint8_t> gct;
    if (flags & 0x80) {
        const size_t ncolors = 2ull << (flags & 7);
        if (pos + ncolors * 3 > n) {
            if (err) *err = "gif: global color table short";
            return false;
        }
        gct.assign(data + pos, data + pos + ncolors * 3);
        pos += ncolors * 3;
    }

    // 累积画布（GIF 帧间透明 = 保留上一帧像素）
    std::vector<uint8_t> canvas((size_t)sw * sh * 3, 0);
    uint16_t             delay_cs = 8;   // 默认 80ms

    while (pos < n && (int)out.frames.size() < max_frames) {
        const uint8_t b = data[pos++];
        if (b == 0x3B) break;   // trailer
        if (b == 0x21) {   // 扩展块
            if (pos >= n) break;
            const uint8_t label = data[pos++];
            if (label == 0xF9 && pos < n && data[pos] >= 4) {
                const int blen = data[pos];
                if (pos + 1 + (size_t)blen > n) break;
                delay_cs = rd16(data + pos + 2);
                pos += 1 + (size_t)blen;
                // 子块终结符
                while (pos < n && data[pos] != 0) pos += 1 + data[pos];
                if (pos < n) ++pos;
            } else {
                // 其它扩展（注释 / 应用 / 文本）：跳过全部子块
                while (pos < n && data[pos] != 0)
                    pos += 1 + (size_t)data[pos];
                if (pos < n) ++pos;
            }
            continue;
        }
        if (b != 0x2C) continue;   // 未知块：跳过（容错）

        // 图像描述符
        if (pos + 9 > n) break;
        const int      ix  = rd16(data + pos), iy  = rd16(data + pos + 2);
        const int      iw  = rd16(data + pos + 4), ih = rd16(data + pos + 6);
        const uint8_t   iflags = data[pos + 8];
        pos += 9;
        if (iw <= 0 || ih <= 0 || ix < 0 || iy < 0 ||
            ix + iw > sw || iy + ih > sh) {
            if (err) *err = "gif: bad frame rect";
            return false;
        }
        std::vector<uint8_t> lct;
        const uint8_t*       pal = gct.data();
        size_t               pal_size = gct.size() / 3;
        if (iflags & 0x80) {
            const size_t ncolors = 2ull << (iflags & 7);
            if (pos + ncolors * 3 > n) {
                if (err) *err = "gif: local color table short";
                return false;
            }
            lct.assign(data + pos, data + pos + ncolors * 3);
            pal      = lct.data();
            pal_size = ncolors;
            pos += ncolors * 3;
        }
        if (pal_size == 0) {
            if (err) *err = "gif: no color table";
            return false;
        }
        const bool    interlaced = (iflags & 0x40) != 0;
        const uint8_t min_cs     = data[pos++];
        const auto    idx = gif_lzw(data, n, pos, min_cs, (size_t)iw * ih);
        if (idx.empty()) {
            if (err) *err = "gif: LZW decode failed";
            return false;
        }
        // gif_lzw 对截断流按已有像素返回（容错），结果可能短于 iw*ih。
        // 下面按整帧遍历，短流会读越 idx 缓冲区，故必须在此拒绝。
        if (idx.size() < (size_t)iw * ih) {
            if (err) *err = "gif: truncated LZW stream";
            return false;
        }
        // 写入画布
        for (int y = 0; y < ih; ++y) {
            const int src_row = interlaced
                                    ? interlace_src_row(y, ih) : y;
            const uint8_t* srow = idx.data() + (size_t)src_row * iw;
            uint8_t*       drow = canvas.data() +
                                (size_t)(iy + y) * sw * 3 + (size_t)ix * 3;
            for (int x = 0; x < iw; ++x) {
                const size_t c = (size_t)srow[x];
                if (c >= pal_size) continue;
                std::memcpy(drow + (size_t)x * 3, pal + c * 3, 3);
            }
        }
        Image frame;
        frame.w   = sw;
        frame.h   = sh;
        frame.rgb = canvas;   // 拷贝快照
        out.frames.push_back(std::move(frame));
        total_pixels += frame_pixels;
        if (total_pixels > limits::kMaxVideoPixels) {
            if (err) *err = "gif: frame budget exceeded (" +
                            std::to_string(out.frames.size()) + " frames of " +
                            std::to_string(sw) + "x" + std::to_string(sh) + ")";
            return false;
        }
        if (out.frames.size() == 1)
            out.fps = delay_cs > 0 ? 100.0 / (double)delay_cs : 8.0;
    }
    if (out.frames.empty()) {
        if (err) *err = "gif: no frames";
        return false;
    }
    return true;
}

// ---------------- AVI / MJPEG ----------------------------------------------
// 只解析 RIFF 结构，找 'movi' list 中的 '##dc'（压缩视频帧）子块，
// 逐块喂 JPEG 解码器。AVI 头（strh/strf）不解析。
bool decode_avi_mjpeg(const uint8_t* data, size_t n, int max_frames,
                      Video& out, std::string* err) {
    if (n < 12 || std::memcmp(data, "RIFF", 4) != 0 ||
        std::memcmp(data + 8, "AVI ", 4) != 0) {
        if (err) *err = "avi: bad RIFF/AVI header";
        return false;
    }
    // 递归进 LIST 'movi'
    size_t  pos = 12;
    bool    in_movi = false;
    int64_t total_pixels = 0;
    while (pos + 8 <= n) {
        const char     tag[5] = {(char)data[pos], (char)data[pos + 1],
                                 (char)data[pos + 2], (char)data[pos + 3], 0};
        const uint32_t sz     = rd32(data + pos + 4);
        const uint8_t* body   = data + pos + 8;
        if ((size_t)(pos + 8) + sz > n) break;
        if (std::memcmp(tag, "LIST", 4) == 0 && sz >= 4) {
            const bool movi = std::memcmp(body, "movi", 4) == 0;
            if (!in_movi) {
                in_movi = movi;
                pos += 12;   // 进 list 体（跳过 list type）
                continue;
            }
        }
        if (in_movi && tag[2] == 'd' && tag[3] == 'c' && sz > 0) {
            // '##dc'：压缩帧（MJPEG = 完整 JPEG；跳过可能的前导填充）
            size_t foff = 0;
            while (foff + 1 < sz &&
                   !(body[foff] == 0xFF && body[foff + 1] == 0xD8))
                ++foff;
            if (foff + 2 <= sz) {
                Image img;
                std::string jerr;
                if (decode_image(body + foff, sz - foff, img, &jerr)) {
                    // 单帧已由图像解码器限到 32M 像素；这里再限总量，
                    // 防止 128 帧 × 32M 像素把内存吃穿。
                    total_pixels += (int64_t)img.w * img.h;
                    if (total_pixels > limits::kMaxVideoPixels) {
                        if (err) *err = "avi: frame budget exceeded (" +
                                        std::to_string(out.frames.size() + 1) +
                                        " frames)";
                        return false;
                    }
                    out.frames.push_back(std::move(img));
                }   // 坏帧跳过（容错）：不影响后续帧
            }
            if ((int)out.frames.size() >= max_frames) break;
        }
        pos += 8 + (size_t)sz + (sz & 1);
    }
    if (out.frames.empty()) {
        if (err) *err = "avi: no decodable MJPEG frames";
        return false;
    }
    out.fps = 25.0;   // 帧率在 strh 里，默认 PAL 帧率
    return true;
}

} // namespace lhm::media
