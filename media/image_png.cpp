// PNG 解码（PNG 1.2，RFC 2083）：
//   - 支持：8bit 深度的 gray / RGB / palette / gray+alpha / RGBA，
//     全部 5 种行滤波；调色板（PLTE）与透明索引（tRNS）
//   - 不支持（显式报错）：interlace（Adam7）、16bit 深度、无 IHDR/IDAT
// CRC32 不校验（截断数据由 IDAT inflate 长度检查兜底）。
#include <cstring>
#include <string>
#include <vector>

#include "media/inflate.h"
#include "media/limits.h"
#include "media/media.h"

namespace lhm::media {
namespace {

uint32_t rd_be32(const uint8_t* p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | p[3];
}

// Paeth 预测子（RFC 2083 6.6）
int paeth(int a, int b, int c) {
    const int p  = a + b - c;
    const int pa = std::abs(p - a), pb = std::abs(p - b),
              pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return a;
    return pb <= pc ? b : c;
}

} // namespace

bool decode_png(const uint8_t* data, size_t n, Image& out,
                std::string* err) {
    static const uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (n < 8 || std::memcmp(data, kSig, 8) != 0) {
        if (err) *err = "png: bad signature";
        return false;
    }
    size_t   off = 8;
    bool     have_ihdr = false;
    int      w = 0, h = 0, depth = 0, ctype = 0, interlace = 0;
    std::vector<uint8_t> plte, trns, idat;
    // ---- 解析 chunk --------------------------------------------------
    while (off + 8 <= n) {
        const uint32_t len = rd_be32(data + off);
        const uint8_t* type = data + off + 4;
        const size_t   body = off + 8;
        if (body + len + 4 > n) {
            if (err) *err = "png: truncated chunk";
            return false;
        }
        const uint8_t* t = type;
        if (std::memcmp(t, "IHDR", 4) == 0) {
            if (len != 13) {
                if (err) *err = "png: bad IHDR";
                return false;
            }
            w         = (int)rd_be32(data + body);
            h         = (int)rd_be32(data + body + 4);
            depth     = data[body + 8];
            ctype     = data[body + 9];
            interlace = data[body + 12];
            have_ihdr = true;
        } else if (std::memcmp(t, "PLTE", 4) == 0) {
            plte.assign(data + body, data + body + len);
        } else if (std::memcmp(t, "tRNS", 4) == 0) {
            trns.assign(data + body, data + body + len);
        } else if (std::memcmp(t, "IDAT", 4) == 0) {
            idat.insert(idat.end(), data + body, data + body + len);
        } else if (std::memcmp(t, "IEND", 4) == 0) {
            break;
        }
        off = body + len + 4;   // 跳过 CRC
    }
    if (!have_ihdr || idat.empty() || w <= 0 || h <= 0) {
        if (err) *err = "png: missing IHDR/IDAT";
        return false;
    }
    // 宽高直接写在 IHDR 里：无预算时 30000×30000 会让下面的 unfilter
    // 缓冲直接申请 2.7GB。
    if (!limits::image_ok(w, h)) {
        if (err) *err = "png: image too large (" + std::to_string(w) + "x" +
                        std::to_string(h) + ")";
        return false;
    }
    if (depth != 8) {
        if (err) *err = "png: unsupported bit depth " +
                        std::to_string(depth) + " (only 8)";
        return false;
    }
    if (interlace != 0) {
        if (err) *err = "png: interlace not supported";
        return false;
    }
    if (ctype == 1 || ctype == 5 || ctype > 6) {
        if (err) *err = "png: bad color type " + std::to_string(ctype);
        return false;
    }
    const int chs = ctype == 2 ? 3 : ctype == 4 ? 2 : ctype == 6 ? 4 : 1;

    // ---- inflate + unfilter ------------------------------------------
    // 期望长度 h*(stride+1)：同时作为 hint 与输出上限，压缩炸弹在
    // 解压途中即失败（不是解完再检查行数）。
    const size_t stride = (size_t)w * chs;
    const size_t want   = (size_t)h * (stride + 1);
    std::vector<uint8_t> raw;
    if (!inflate(idat.data(), idat.size(), raw, want, want)) {
        if (err) *err = "png: zlib stream corrupt";
        return false;
    }
    if (raw.size() < want) {
        if (err) *err = "png: decompressed data short";
        return false;
    }
    // unfilter（原位）：prev 行 + filter type 字节
    std::vector<uint8_t> rows((size_t)h * stride);
    const uint8_t* prev = nullptr;
    for (int y = 0; y < h; ++y) {
        const uint8_t ft = raw[(size_t)y * (stride + 1)];
        const uint8_t* src = raw.data() + (size_t)y * (stride + 1) + 1;
        uint8_t*       dst = rows.data() + (size_t)y * stride;
        for (size_t x = 0; x < stride; ++x) {
            const int a = x >= (size_t)chs ? dst[x - chs] : 0;
            const int b = prev ? prev[x] : 0;
            const int c = (prev && x >= (size_t)chs) ? prev[x - chs] : 0;
            int v = src[x];
            switch (ft) {
            case 0: break;
            case 1: v += a; break;
            case 2: v += b; break;
            case 3: v += (a + b) / 2; break;
            case 4: v += paeth(a, b, c); break;
            default:
                if (err) *err = "png: bad filter type";
                return false;
            }
            dst[x] = (uint8_t)v;
        }
        prev = dst;
    }

    // ---- 转换到 RGB ---------------------------------------------------
    out.w = w;
    out.h = h;
    out.rgb.assign((size_t)w * h * 3, 255);
    for (int y = 0; y < h; ++y) {
        const uint8_t* r = rows.data() + (size_t)y * stride;
        uint8_t*       d = out.rgb.data() + (size_t)y * w * 3;
        for (int x = 0; x < w; ++x) {
            uint8_t rgb[3] = {0, 0, 0};
            switch (ctype) {
            case 0:   // gray
                rgb[0] = rgb[1] = rgb[2] = r[x];
                break;
            case 2:
                std::memcpy(rgb, r + (size_t)x * 3, 3);
                break;
            case 3: {  // palette
                const int idx = r[x];
                if ((size_t)idx * 3 + 3 > plte.size()) {
                    if (err) *err = "png: palette index out of range";
                    return false;
                }
                std::memcpy(rgb, plte.data() + (size_t)idx * 3, 3);
                break;
            }
            case 4:   // gray + alpha（alpha 丢弃）
                rgb[0] = rgb[1] = rgb[2] = r[(size_t)x * 2];
                break;
            case 6:
                std::memcpy(rgb, r + (size_t)x * 4, 3);
                break;
            }
            std::memcpy(d + (size_t)x * 3, rgb, 3);
        }
    }
    (void)trns;   // 透明索引仅影响 alpha，RGB 输出无需处理
    return true;
}

} // namespace lhm::media
