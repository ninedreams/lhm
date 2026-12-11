// WAV 音频解码 + PCM 单声道化 + 线性插值重采样。
//
// 支持：PCM u8 / s16 / s24 / s32 / float32 / float64，
//       WAVE_FORMAT_EXTENSIBLE（按 SubFormat GUID 的 PCM/IEEE float），
//       任意声道（多声道取均值成单声道）。
// 不支持：压缩格式（ADPCM / MP3-in-WAV 等显式报错）。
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
    return (uint32_t)(p[0] | p[1] << 8 | p[2] << 16 |
                      (uint32_t)p[3] << 24);
}
// IEEE float SubFormat GUID 前两段（WAVE_FORMAT_EXTENSIBLE）
constexpr uint16_t kFmtPcm   = 0x0001;
constexpr uint16_t kFmtFloat = 0x0003;

} // namespace

bool decode_wav(const uint8_t* data, size_t n, int target_rate, Audio& out,
                std::string* err) {
    if (n < 12 || std::memcmp(data, "RIFF", 4) != 0 ||
        std::memcmp(data + 8, "WAVE", 4) != 0) {
        if (err) *err = "wav: bad RIFF/WAVE header";
        return false;
    }
    size_t      off          = 12;
    bool        have_fmt     = false;
    uint16_t    fmt_tag      = 0;
    uint16_t    channels     = 0;
    uint32_t    sample_rate  = 0;
    uint16_t    bits         = 0;
    const uint8_t* pcm       = nullptr;
    size_t      pcm_size     = 0;

    while (off + 8 <= n) {
        const uint32_t csize = rd32(data + off + 4);
        const uint8_t* body  = data + off + 8;
        if ((size_t)(off + 8) + csize > n) break;
        if (std::memcmp(data + off, "fmt ", 4) == 0 && csize >= 16) {
            fmt_tag     = rd16(body);
            channels    = rd16(body + 2);
            sample_rate = rd32(body + 4);
            bits        = rd16(body + 14);
            if (fmt_tag == 0xFFFE && csize >= 40) {   // extensible
                fmt_tag = rd16(body + 24);
            }
            have_fmt = true;
        } else if (std::memcmp(data + off, "data", 4) == 0) {
            pcm      = body;
            pcm_size = csize;
        }
        off += 8 + (size_t)csize + (csize & 1);   // chunk 2 字节对齐
    }
    if (!have_fmt || !pcm || pcm_size == 0) {
        if (err) *err = "wav: missing fmt/data chunk";
        return false;
    }
    if (channels == 0 || channels > 64 || sample_rate == 0) {
        if (err) *err = "wav: bad fmt fields";
        return false;
    }
    if (fmt_tag != kFmtPcm && fmt_tag != kFmtFloat) {
        if (err) *err = "wav: compressed formats not supported "
                        "(only PCM / IEEE float)";
        return false;
    }

    // ---- 逐采样解码 -> 单声道 float（多声道取均值）-----------------------
    int         sample_bytes = 0;
    const bool  is_float     = fmt_tag == kFmtFloat;
    if (is_float) {
        if (bits != 32 && bits != 64) {
            if (err) *err = "wav: bad float bit depth";
            return false;
        }
        sample_bytes = bits / 8;
    } else {
        if (bits != 8 && bits != 16 && bits != 24 && bits != 32) {
            if (err) *err = "wav: bad PCM bit depth";
            return false;
        }
        sample_bytes = bits / 8;
    }
    const size_t frame   = (size_t)sample_bytes * channels;
    const size_t nframes = pcm_size / frame;
    // 时长上限：nframes 直接用于 vector 容量，长音频（或伪造的 data
    // 块长度）会一次性申请 GB 级内存。
    const int64_t max_frames =
        (int64_t)sample_rate * limits::kMaxAudioSeconds;
    if ((int64_t)nframes > max_frames) {
        if (err) *err = "wav: audio too long (" +
                        std::to_string((double)nframes / sample_rate) +
                        "s, max " + std::to_string(limits::kMaxAudioSeconds) +
                        "s)";
        return false;
    }
    std::vector<float> mono(nframes);
    for (size_t i = 0; i < nframes; ++i) {
        const uint8_t* f = pcm + i * frame;
        double         acc = 0;
        for (int c = 0; c < channels; ++c) {
            const uint8_t* s = f + (size_t)c * sample_bytes;
            if (is_float) {
                if (bits == 32) {
                    float fv;
                    std::memcpy(&fv, s, 4);
                    acc += (double)fv;
                } else {
                    double dv;
                    std::memcpy(&dv, s, 8);
                    acc += dv;
                }
            } else if (bits == 8) {
                acc += ((double)s[0] - 128.0) / 128.0;
            } else if (bits == 16) {
                const int16_t v = (int16_t)rd16(s);
                acc += (double)v / 32768.0;
            } else if (bits == 24) {
                const int32_t v = (int32_t)(s[0] | s[1] << 8 |
                                            (int32_t)(int8_t)s[2] << 16);
                acc += (double)v / 8388608.0;
            } else {
                const int32_t v =
                    (int32_t)(s[0] | s[1] << 8 | s[2] << 16 |
                              (int32_t)(int8_t)s[3] << 24);
                acc += (double)v / 2147483648.0;
            }
        }
        mono[i] = (float)(acc / (double)channels);
    }

    out.sample_rate = (int)sample_rate;
    out.pcm_mono    = std::move(mono);
    if (target_rate > 0 && out.sample_rate != target_rate) {
        std::vector<float> resampled;
        resample_pcm(out.pcm_mono, out.sample_rate, target_rate, resampled);
        out.pcm_mono    = std::move(resampled);
        out.sample_rate = target_rate;
    }
    return true;
}

void resample_pcm(const std::vector<float>& in, int in_rate, int out_rate,
                  std::vector<float>& out) {
    out.clear();
    if (in.empty() || in_rate <= 0 || out_rate <= 0 || in_rate == out_rate) {
        out = in;
        return;
    }
    const double   ratio = (double)out_rate / (double)in_rate;
    const size_t   n_out = (size_t)((double)in.size() * ratio + 0.5);
    out.reserve(n_out);
    for (size_t i = 0; i < n_out; ++i) {
        const double t   = (double)i / ratio;
        const size_t i0  = (size_t)t;
        const size_t i1  = std::min(in.size() - 1, i0 + 1);
        const double frac = t - (double)i0;
        out.push_back((float)((1.0 - frac) * (double)in[i0] +
                              frac * (double)in[i1]));
    }
}

} // namespace lhm::media
