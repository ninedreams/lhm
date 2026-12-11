// BMP（24/32bit 无压缩，BITMAPINFOHEADER）与 PPM/PGM（P5/P6）解码。
// BMP：自底向上行序（biHeight>0）与自顶向下（<0）都支持；
//       8bit 调色板 BMP 也支持（BITMAPINFOHEADER + 调色板）。
#include <cstring>
#include <string>

#include "media/limits.h"
#include "media/media.h"

namespace lhm::media {

bool decode_bmp(const uint8_t* data, size_t n, Image& out,
                std::string* err) {
    if (n < 54 || data[0] != 'B' || data[1] != 'M') {
        if (err) *err = "bmp: bad header";
        return false;
    }
    const uint32_t pix_off = (uint32_t)(data[10] | data[11] << 8 |
                                        data[12] << 16 | data[13] << 24);
    const int32_t  w32     = (int32_t)(data[18] | data[19] << 8 |
                                       data[20] << 16 | data[21] << 24);
    int32_t        h32     = (int32_t)(data[22] | data[23] << 8 |
                                       data[24] << 16 | data[25] << 24);
    const uint32_t bpp     = data[28] | data[29] << 8;
    const uint32_t comp    = data[30] | data[31] << 8;
    const bool     flip    = h32 > 0;   // 正高度 = 自底向上
    if (h32 < 0) h32 = -h32;
    if (w32 <= 0 || h32 <= 0 || w32 > 65535 || h32 > 65535 ||
        !limits::image_ok(w32, h32)) {
        if (err) *err = "bmp: bad dimensions";
        return false;
    }
    if (comp != 0 || (bpp != 24 && bpp != 32 && bpp != 8)) {
        if (err) *err = "bmp: only uncompressed 8/24/32bpp supported";
        return false;
    }
    const int w = (int)w32, h = (int)h32;

    // 8bit：调色板在像素数据前（BGRA 四字节项）
    std::vector<uint8_t> pal;
    if (bpp == 8) {
        const uint32_t colors = data[46] | data[47] << 8 |
                                data[48] << 16 | data[49] << 24;
        const size_t npal = colors ? (size_t)colors : 256;
        if (pix_off < 54 || (size_t)pix_off < 54 + npal * 4 ||
            54 + npal * 4 > n) {
            if (err) *err = "bmp: bad palette";
            return false;
        }
        pal.assign(data + 54, data + 54 + npal * 4);
    }
    if (pix_off > n) {
        if (err) *err = "bmp: pixel offset beyond file";
        return false;
    }
    const size_t stride = (((size_t)w * bpp + 31) / 32) * 4;   // 4 字节对齐
    if (pix_off + stride * (size_t)h > n) {
        if (err) *err = "bmp: pixel data short";
        return false;
    }
    out.w = w;
    out.h = h;
    out.rgb.assign((size_t)w * h * 3, 0);
    const uint8_t* px = data + pix_off;
    for (int y = 0; y < h; ++y) {
        const int         dy = flip ? h - 1 - y : y;
        const uint8_t*    s  = px + (size_t)y * stride;
        uint8_t*          d  = out.rgb.data() + (size_t)dy * w * 3;
        if (bpp == 8) {
            // 像素索引可能超出调色板条目数（colors 字段常为 16/64 等
            // 小于 256 的值），越界索引会读到 pal 之外。钳到 0。
            const size_t npal = pal.size() / 4;
            for (int x = 0; x < w; ++x) {
                size_t pi = s[x];
                if (pi >= npal) pi = 0;
                const size_t idx = pi * 4;
                d[x * 3 + 0] = pal[idx + 2];
                d[x * 3 + 1] = pal[idx + 1];
                d[x * 3 + 2] = pal[idx + 0];
            }
        } else {
            const int ch = bpp / 8;
            for (int x = 0; x < w; ++x) {
                d[x * 3 + 0] = s[(size_t)x * ch + 2];
                d[x * 3 + 1] = s[(size_t)x * ch + 1];
                d[x * 3 + 2] = s[(size_t)x * ch + 0];
            }
        }
    }
    return true;
}

bool decode_ppm(const uint8_t* data, size_t n, Image& out,
                std::string* err) {
    // P5（PGM）/ P6（PPM）：头 = magic + whitespace 分隔的
    // w h maxval（注释 # 到行尾）
    if (n < 2 || data[0] != 'P' ||
        (data[1] != '5' && data[1] != '6')) {
        if (err) *err = "ppm: bad magic";
        return false;
    }
    const bool  is_rgb = data[1] == '6';
    size_t      p      = 2;
    int         vals[3] = {0, 0, 0};
    int         vi     = 0;
    auto skip_ws = [&]() {
        while (p < n) {
            const char c = (char)data[p];
            if (c == '#') {
                while (p < n && data[p] != '\n') ++p;
            } else if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++p;
            } else {
                break;
            }
        }
    };
    while (vi < 3) {
        skip_ws();
        if (p >= n || data[p] < '0' || data[p] > '9') {
            if (err) *err = "ppm: bad header";
            return false;
        }
        int v = 0;
        while (p < n && data[p] >= '0' && data[p] <= '9') {
            // 头部数字串可以任意长：不钳位会 int 溢出（UB）。
            if (v < 1000000) v = v * 10 + (data[p] - '0');
            ++p;
        }
        vals[vi++] = v;
    }
    ++p;   // maxval 后的单个 whitespace
    const int w = vals[0], h = vals[1], maxval = vals[2];
    if (w <= 0 || h <= 0 || maxval <= 0 || maxval > 255) {
        if (err) *err = "ppm: unsupported header values";
        return false;
    }
    if (!limits::image_ok(w, h)) {
        if (err) *err = "ppm: image too large (" + std::to_string(w) + "x" +
                        std::to_string(h) + ")";
        return false;
    }
    const int   ch = is_rgb ? 3 : 1;
    const size_t need = (size_t)w * h * ch;
    if (p + need > n) {
        if (err) *err = "ppm: pixel data short";
        return false;
    }
    out.w = w;
    out.h = h;
    out.rgb.resize((size_t)w * h * 3);
    const uint8_t* s = data + p;
    if (is_rgb) {
        std::memcpy(out.rgb.data(), s, out.rgb.size());
    } else {
        for (size_t i = 0; i < need; ++i)
            out.rgb[i * 3] = out.rgb[i * 3 + 1] =
                out.rgb[i * 3 + 2] = s[i];
    }
    return true;
}

} // namespace lhm::media
