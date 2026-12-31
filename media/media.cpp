// 多模态媒体库统一入口：
//   - 魔数探测分发（png / jpeg / bmp / ppm / gif / wav / mp3 / avi-mjpeg）
//   - 文件与目录加载
//   - base64 编解码（server data URL）
//   - 图像预处理（Qwen-VL 系 smart resize / 双线性 / CHW 归一化）
//   - MP4 等不支持容器的显式报错
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <sys/stat.h>

#include <exception>
#include <new>
#include <string>
#include <vector>

#include "media/limits.h"
#include "media/media.h"

namespace lhm::media {
namespace {

// 解码 API 的约定是「返回 false + err」，但实现里大量 std::vector 构造
// 依赖输入声明的宽高/帧数。limits::* 挡掉了绝大多数超限输入，剩下
// 的分配失败（或库内部异常）不能穿透到连接线程 —— 那里一个未捕获
// 异常就是 std::terminate / 整个进程退出。统一在此转成错误返回。
template <class F>
bool guarded_decode(const char* what, std::string* err, F&& fn) {
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        if (err) *err = std::string(what) + ": out of memory (payload too large)";
        return false;
    } catch (const std::exception& e) {
        if (err) *err = std::string(what) + ": " + e.what();
        return false;
    }
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out,
                     std::string* err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (err) *err = "cannot open file: " + path;
        return false;
    }
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz < 0) {
        std::fclose(f);
        if (err) *err = "cannot stat file: " + path;
        return false;
    }
    out.resize((size_t)sz);
    const bool ok = sz == 0 ||
                    std::fread(out.data(), 1, (size_t)sz, f) == (size_t)sz;
    std::fclose(f);
    if (!ok && err) *err = "short read: " + path;
    return ok;
}

bool is_dir(const std::string& path) {
    struct stat st = {};
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool has_ext(const std::string& path, const char* ext) {
    const size_t d = path.find_last_of('.');
    if (d == std::string::npos) return false;
    std::string e = path.substr(d + 1);
    std::transform(e.begin(), e.end(), e.begin(), ::tolower);
    return e == ext;
}

} // namespace

// ---- 图像解码入口（魔数分发）----------------------------------------------
bool decode_image(const uint8_t* data, size_t n, Image& out,
                  std::string* err) {
    return guarded_decode("image", err, [&]() -> bool {
        if (n >= 8 && data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' &&
            data[3] == 'G')
            return decode_png(data, n, out, err);
        if (n >= 2 && data[0] == 0xFF && data[1] == 0xD8)
            return decode_jpeg(data, n, out, err);
        if (n >= 2 && data[0] == 'B' && data[1] == 'M')
            return decode_bmp(data, n, out, err);
        if (n >= 2 && data[0] == 'P' && (data[1] == '5' || data[1] == '6'))
            return decode_ppm(data, n, out, err);
        if (n >= 6 && std::memcmp(data, "GIF8", 4) == 0) {
            Video v;
            if (decode_gif(data, n, 1, v, err)) {
                out = std::move(v.frames.front());
                return true;
            }
            return false;
        }
        if (err) *err = "unknown image format "
                        "(supported: png / jpeg / bmp / ppm / gif)";
        return false;
    });
}

// ---- 视频解码入口 ---------------------------------------------------------
bool decode_video(const uint8_t* data, size_t n, int max_frames, Video& out,
                  std::string* err) {
    return guarded_decode("video", err, [&]() -> bool {
        if (max_frames <= 0) max_frames = 1;
        if (n >= 6 && std::memcmp(data, "GIF8", 4) == 0)
            return decode_gif(data, n, max_frames, out, err);
        if (n >= 12 && std::memcmp(data, "RIFF", 4) == 0 &&
            std::memcmp(data + 8, "AVI ", 4) == 0)
            return decode_avi_mjpeg(data, n, max_frames, out, err);
        // MP4/MOV（ISO BMFF，avc1/avc3 视频轨）
        if ((n >= 8 && std::memcmp(data + 4, "ftyp", 4) == 0) ||
            (n >= 8 && (std::memcmp(data + 4, "moov", 4) == 0 ||
                        std::memcmp(data + 4, "wide", 4) == 0)))
            return decode_mp4_h264(data, n, max_frames, out, err);
        // 常见但不支持的封装：显式报错 + 指引
        if (n >= 4 && std::memcmp(data, "\x1A\x45\xDF\xA3", 4) == 0) {
            if (err)
                *err = "mkv/webm container not supported "
                       "(convert to GIF / MJPEG-AVI or a frame directory)";
            return false;
        }
        if (err)
            *err = "unknown video format "
                   "(supported: gif / avi-mjpeg / mp4-h264 / frame directory)";
        return false;
    });
}

// ---- 音频解码入口 ---------------------------------------------------------
bool decode_audio(const uint8_t* data, size_t n, int target_rate, Audio& out,
                  std::string* err) {
    return guarded_decode("audio", err, [&]() -> bool {
        if (n >= 12 && std::memcmp(data, "RIFF", 4) == 0 &&
            std::memcmp(data + 8, "WAVE", 4) == 0)
            return decode_wav(data, n, target_rate, out, err);
        // MP3：ID3v2 头，或直接以帧同步（11 个 1）开头。
        if ((n >= 3 && std::memcmp(data, "ID3", 3) == 0) ||
            (n >= 2 && data[0] == 0xFF && (data[1] & 0xE0) == 0xE0))
            return decode_mp3(data, n, target_rate, out, err);
        if (err) *err = "unknown audio format (supported: wav, mp3)";
        return false;
    });
}

// ---- 文件入口 -------------------------------------------------------------
bool load_image_file(const std::string& path, Image& out, std::string* err) {
    std::vector<uint8_t> bytes;
    if (!read_file_bytes(path, bytes, err)) return false;
    return decode_image(bytes.data(), bytes.size(), out, err);
}

bool load_audio_file(const std::string& path, int target_rate, Audio& out,
                     std::string* err) {
    std::vector<uint8_t> bytes;
    if (!read_file_bytes(path, bytes, err)) return false;
    return decode_audio(bytes.data(), bytes.size(), target_rate, out, err);
}

bool load_text_file(const std::string& path, std::string& out,
                    std::string* err) {
    std::vector<uint8_t> bytes;
    if (!read_file_bytes(path, bytes, err)) return false;
    out.assign(bytes.begin(), bytes.end());
    return true;
}

bool load_video(const std::string& path, int max_frames, Video& out,
                std::string* err) {
    // 帧图片目录：按文件名序逐帧解码（受 max_frames 限制）
    if (is_dir(path)) {
        DIR* d = ::opendir(path.c_str());
        if (!d) {
            if (err) *err = "cannot open dir: " + path;
            return false;
        }
        std::vector<std::string> files;
        struct dirent*           ent;
        while ((ent = ::readdir(d)) != nullptr) {
            const std::string name = ent->d_name;
            if (has_ext(name, "png") || has_ext(name, "jpg") ||
                has_ext(name, "jpeg") || has_ext(name, "bmp") ||
                has_ext(name, "ppm") || has_ext(name, "pgm"))
                files.push_back(name);
        }
        ::closedir(d);
        std::sort(files.begin(), files.end());
        int ok = 0;
        int64_t total_pixels = 0;
        for (const auto& name : files) {
            if (ok >= max_frames) break;
            Image img;
            std::string ierr;
            if (!load_image_file(path + "/" + name, img, &ierr)) {
                if (err) *err = "frame " + name + ": " + ierr;
                if (ok > 0) break;   // 已有帧：跳过坏帧继续
                return false;
            }
            // 每帧受单图预算约束，这里再限总量（帧数 × 单帧像素）。
            total_pixels += (int64_t)img.w * img.h;
            if (total_pixels > limits::kMaxVideoPixels) {
                if (err) *err = "video: frame budget exceeded (" + path + ")";
                return false;
            }
            out.frames.push_back(std::move(img));
            ++ok;
        }
        if (out.frames.empty()) {
            if (err) *err = "no image frames in dir: " + path;
            return false;
        }
        out.fps = 8.0;
        return true;
    }
    std::vector<uint8_t> bytes;
    if (!read_file_bytes(path, bytes, err)) return false;
    return decode_video(bytes.data(), bytes.size(), max_frames, out, err);
}

// ---- base64 ---------------------------------------------------------------
bool base64_decode(std::string_view in, std::vector<uint8_t>& out) {
    // 反查表用函数局部静态初始化：C++11 保证线程安全的 once 语义。
    // 原来是 static bool init 手写懒初始化，服务器多线程首请求并发
    // 时会读到半张表（解码出错误字节）。
    static const auto rev_table = [] {
        std::array<int8_t, 256> t{};
        t.fill((int8_t)-1);
        for (int i = 0; i < 26; ++i) t[(uint8_t)('A' + i)] = (int8_t)i;
        for (int i = 0; i < 26; ++i) t[(uint8_t)('a' + i)] = (int8_t)(26 + i);
        for (int i = 0; i < 10; ++i) t[(uint8_t)('0' + i)] = (int8_t)(52 + i);
        t[(uint8_t)'+'] = 62;
        t[(uint8_t)'/'] = 63;
        return t;
    }();
    const auto& rev = rev_table;
    out.clear();
    out.reserve(in.size() / 4 * 3);
    uint32_t acc  = 0;
    int      bits = 0;
    for (const char c : in) {
        if (c == '=' || c == '\n' || c == '\r' || c == ' ') continue;
        const int8_t v = rev[(uint8_t)c];
        if (v < 0) return false;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t)(acc >> bits));
        }
    }
    return true;
}

std::string base64_encode(const uint8_t* data, size_t n) {
    static const char* kChars =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((n + 2) / 3 * 4);
    uint32_t acc  = 0;
    int      bits = 0;
    for (size_t i = 0; i < n; ++i) {
        acc = (acc << 8) | data[i];
        bits += 8;
        while (bits >= 6) {
            bits -= 6;
            out.push_back(kChars[(acc >> bits) & 0x3F]);
        }
    }
    if (bits > 0) out.push_back(kChars[(acc << (6 - bits)) & 0x3F]);
    while (out.size() % 4) out.push_back('=');
    return out;
}

// ---- 图像预处理（Qwen-VL 系语义）-------------------------------------------
void smart_resize(int& w, int& h, int factor, int min_pixels,
                  int max_pixels) {
    if (factor < 1) factor = 1;
    const int w0 = w, h0 = h;
    int       wb = std::round((double)w0 / factor) * factor;
    int       hb = std::round((double)h0 / factor) * factor;
    if ((double)wb * hb > (double)max_pixels) {
        const double beta =
            std::sqrt((double)h0 * w0 / (double)max_pixels);
        hb = (int)std::floor((double)h0 / beta / factor) * factor;
        wb = (int)std::floor((double)w0 / beta / factor) * factor;
    } else if ((double)wb * hb < (double)min_pixels) {
        const double beta =
            std::sqrt((double)min_pixels / ((double)h0 * w0));
        hb = (int)std::ceil((double)h0 * beta / factor) * factor;
        wb = (int)std::ceil((double)w0 * beta / factor) * factor;
    }
    w = std::max(factor, wb);
    h = std::max(factor, hb);
}

void resize_bilinear(const uint8_t* src, int sw, int sh, int dw, int dh,
                     std::vector<uint8_t>& out) {
    out.assign((size_t)dw * dh * 3, 0);
    if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) return;
    if (sw == dw && sh == dh) {
        std::memcpy(out.data(), src, out.size());
        return;
    }
    const double sx = (double)sw / (double)dw;
    const double sy = (double)sh / (double)dh;
    for (int y = 0; y < dh; ++y) {
        const double fy  = ((double)y + 0.5) * sy - 0.5;
        const int    y0  = std::min(sh - 1, std::max(0, (int)std::floor(fy)));
        const int    y1  = std::min(sh - 1, y0 + 1);
        const double wy  = std::min(1.0, std::max(0.0, fy - y0));
        for (int x = 0; x < dw; ++x) {
            const double fx  = ((double)x + 0.5) * sx - 0.5;
            const int    x0  = std::min(sw - 1, std::max(0, (int)std::floor(fx)));
            const int    x1  = std::min(sw - 1, x0 + 1);
            const double wx  = std::min(1.0, std::max(0.0, fx - x0));
            const size_t o   = ((size_t)y * dw + x) * 3;
            for (int c = 0; c < 3; ++c) {
                const double p00 = src[((size_t)y0 * sw + x0) * 3 + c];
                const double p01 = src[((size_t)y0 * sw + x1) * 3 + c];
                const double p10 = src[((size_t)y1 * sw + x0) * 3 + c];
                const double p11 = src[((size_t)y1 * sw + x1) * 3 + c];
                const double p0  = p00 + (p01 - p00) * wx;
                const double p1  = p10 + (p11 - p10) * wx;
                out[o + c] = (uint8_t)std::lround(p0 + (p1 - p0) * wy);
            }
        }
    }
}

namespace {
// bicubic 核（PyTorch/TV 约定 a = -0.75）
inline float cubic_kernel(float x) {
    constexpr float a = -0.75f;
    x = std::fabs(x);
    if (x < 1.f) return ((a + 2.f) * x - (a + 3.f)) * x * x + 1.f;
    if (x < 2.f)
        return (((a * x - 5.f * a) * x + 8.f * a) * x - 4.f * a);
    return 0.f;
}

// 为一维缩放生成 (w_left, w_count, weights[]) 的 antialias cubic 权重表。
struct AxisWeights {
    std::vector<int>   left;
    std::vector<int>   count;
    std::vector<float> w;   // 每输出位置最多 4*filter_scale 个权重，顺序存储
    std::vector<int>   off;
};

AxisWeights build_axis_weights(int in, int out) {
    AxisWeights aw;
    const double scale = (double)in / (double)out;
    const double filter_scale = std::max(1.0, scale);
    const double support = 2.0 * filter_scale;
    aw.left.resize((size_t)out);
    aw.count.resize((size_t)out);
    aw.off.resize((size_t)out + 1, 0);
    for (int i = 0; i < out; ++i) {
        const double center = scale * ((double)i + 0.5) - 0.5;
        const int l = (int)std::ceil(center - support);
        const int r = (int)std::floor(center + support);
        const int n = r - l + 1;
        aw.left[(size_t)i] = l;
        aw.count[(size_t)i] = n;
        aw.off[(size_t)i + 1] = aw.off[(size_t)i] + n;
    }
    aw.w.resize((size_t)aw.off.back());
    for (int i = 0; i < out; ++i) {
        const double center = scale * ((double)i + 0.5) - 0.5;
        const int l = aw.left[(size_t)i];
        const int n = aw.count[(size_t)i];
        double sum = 0.0;
        float* w = aw.w.data() + aw.off[(size_t)i];
        for (int k = 0; k < n; ++k) {
            const double d = ((double)(l + k) - center) / filter_scale;
            w[k] = cubic_kernel((float)d);
            sum += w[k];
        }
        if (sum != 0.0)
            for (int k = 0; k < n; ++k) w[k] = (float)(w[k] / sum);
    }
    return aw;
}
} // namespace

void resize_bicubic_antialias(const float* src, int sw, int sh, int C,
                              int dw, int dh, std::vector<float>& out) {
    out.assign((size_t)C * (size_t)dw * (size_t)dh, 0.f);
    if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0 || C <= 0) return;
    if (sw == dw && sh == dh) {
        std::memcpy(out.data(), src, out.size() * sizeof(float));
        return;
    }
    const AxisWeights wx = build_axis_weights(sw, dw);
    const AxisWeights wy = build_axis_weights(sh, dh);
    // 先水平缩放：(C, sh, sw) -> tmp (C, sh, dw)
    std::vector<float> tmp((size_t)C * (size_t)sh * (size_t)dw, 0.f);
    for (int c = 0; c < C; ++c) {
        for (int y = 0; y < sh; ++y) {
            const float* srow =
                src + ((size_t)c * (size_t)sh + (size_t)y) * (size_t)sw;
            float* trow =
                tmp.data() +
                ((size_t)c * (size_t)sh + (size_t)y) * (size_t)dw;
            for (int x = 0; x < dw; ++x) {
                const int l = wx.left[(size_t)x];
                const int n = wx.count[(size_t)x];
                const float* w = wx.w.data() + wx.off[(size_t)x];
                double acc = 0.0;
                for (int k = 0; k < n; ++k) {
                    const int sx = std::min(sw - 1, std::max(0, l + k));
                    acc += (double)w[k] * (double)srow[sx];
                }
                trow[x] = (float)acc;
            }
        }
    }
    // 再垂直缩放：tmp (C, sh, dw) -> out (C, dh, dw)
    for (int c = 0; c < C; ++c) {
        for (int y = 0; y < dh; ++y) {
            const int l = wy.left[(size_t)y];
            const int n = wy.count[(size_t)y];
            const float* w = wy.w.data() + wy.off[(size_t)y];
            float* orow =
                out.data() + ((size_t)c * (size_t)dh + (size_t)y) * (size_t)dw;
            for (int x = 0; x < dw; ++x) {
                double acc = 0.0;
                for (int k = 0; k < n; ++k) {
                    const int sy = std::min(sh - 1, std::max(0, l + k));
                    acc += (double)w[k] *
                           (double)tmp[((size_t)c * (size_t)sh + (size_t)sy) *
                                           (size_t)dw +
                                       (size_t)x];
                }
                orow[x] = (float)acc;
            }
        }
    }
}

namespace {
// Lanczos-3 核
inline float lanczos3_kernel(float x) {
    constexpr float kPi = 3.14159265358979323846f;
    x = std::fabs(x);
    if (x < 1e-7f) return 1.f;
    if (x >= 3.f) return 0.f;
    const float px = kPi * x;
    return (std::sin(px) / px) * (std::sin(px / 3.f) / (px / 3.f));
}

AxisWeights build_axis_weights_lanczos(int in, int out) {
    AxisWeights aw;
    const double scale = (double)in / (double)out;
    const double filter_scale = std::max(1.0, scale);
    const double support = 3.0 * filter_scale;
    aw.left.resize((size_t)out);
    aw.count.resize((size_t)out);
    aw.off.resize((size_t)out + 1, 0);
    for (int i = 0; i < out; ++i) {
        const double center = scale * ((double)i + 0.5) - 0.5;
        const int l = (int)std::ceil(center - support);
        const int r = (int)std::floor(center + support);
        const int n = r - l + 1;
        aw.left[(size_t)i] = l;
        aw.count[(size_t)i] = n;
        aw.off[(size_t)i + 1] = aw.off[(size_t)i] + n;
    }
    aw.w.resize((size_t)aw.off.back());
    for (int i = 0; i < out; ++i) {
        const double center = scale * ((double)i + 0.5) - 0.5;
        const int l = aw.left[(size_t)i];
        const int n = aw.count[(size_t)i];
        double sum = 0.0;
        float* w = aw.w.data() + aw.off[(size_t)i];
        for (int k = 0; k < n; ++k) {
            const double d = ((double)(l + k) - center) / filter_scale;
            w[k] = lanczos3_kernel((float)d);
            sum += w[k];
        }
        if (sum != 0.0)
            for (int k = 0; k < n; ++k) w[k] = (float)(w[k] / sum);
    }
    return aw;
}
} // namespace

void resize_lanczos_antialias(const float* src, int sw, int sh, int C,
                              int dw, int dh, std::vector<float>& out) {
    out.assign((size_t)C * (size_t)dw * (size_t)dh, 0.f);
    if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0 || C <= 0) return;
    if (sw == dw && sh == dh) {
        std::memcpy(out.data(), src, out.size() * sizeof(float));
        return;
    }
    const AxisWeights wx = build_axis_weights_lanczos(sw, dw);
    const AxisWeights wy = build_axis_weights_lanczos(sh, dh);
    std::vector<float> tmp((size_t)C * (size_t)sh * (size_t)dw, 0.f);
    for (int c = 0; c < C; ++c) {
        for (int y = 0; y < sh; ++y) {
            const float* srow =
                src + ((size_t)c * (size_t)sh + (size_t)y) * (size_t)sw;
            float* trow = tmp.data() +
                          ((size_t)c * (size_t)sh + (size_t)y) * (size_t)dw;
            for (int x = 0; x < dw; ++x) {
                const int l = wx.left[(size_t)x];
                const int n = wx.count[(size_t)x];
                const float* w = wx.w.data() + wx.off[(size_t)x];
                double acc = 0.0;
                for (int k = 0; k < n; ++k) {
                    const int sx = std::min(sw - 1, std::max(0, l + k));
                    acc += (double)w[k] * (double)srow[sx];
                }
                trow[x] = (float)acc;
            }
        }
    }
    for (int c = 0; c < C; ++c) {
        for (int y = 0; y < dh; ++y) {
            const int l = wy.left[(size_t)y];
            const int n = wy.count[(size_t)y];
            const float* w = wy.w.data() + wy.off[(size_t)y];
            float* orow =
                out.data() + ((size_t)c * (size_t)dh + (size_t)y) * (size_t)dw;
            for (int x = 0; x < dw; ++x) {
                double acc = 0.0;
                for (int k = 0; k < n; ++k) {
                    const int sy = std::min(sh - 1, std::max(0, l + k));
                    acc += (double)w[k] *
                           (double)tmp[((size_t)c * (size_t)sh + (size_t)sy) *
                                           (size_t)dw +
                                       (size_t)x];
                }
                orow[x] = (float)acc;
            }
        }
    }
}

void normalize_chw(const uint8_t* rgb, int w, int h, const float mean[3],
                   const float stdv[3], std::vector<float>& out) {
    const size_t plane = (size_t)w * h;
    out.resize(plane * 3);
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = rgb + (size_t)y * w * 3;
        for (int x = 0; x < w; ++x) {
            const size_t idx = (size_t)y * w + x;
            for (int c = 0; c < 3; ++c)
                out[(size_t)c * plane + idx] =
                    ((float)row[(size_t)x * 3 + c] / 255.f - mean[c]) /
                    (stdv[c] > 0.f ? stdv[c] : 1.f);
        }
    }
}

} // namespace lhm::media
