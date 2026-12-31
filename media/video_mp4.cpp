// MP4/MOV（ISO BMFF）容器最小解析 + H.264/AVC 解码（OpenH264）。
//
// 定位与边界：
//   - 解析常规 MP4/MOV（moov 内完整 stbl）以及分片 MP4（moof/traf/
//     tfhd+trun 描述样本、mdat 存数据；moov 的 stbl 为空表）；
//   - 只取 video 轨（hdlr handler_type == 'vide'）且编码为 avc1 / avc3
//     （样本内 NAL 长度前缀由 avcC 的 lengthSizeMinusOne 决定）；
//   - H.264 熵解码与重建交给 thirdparty/openh264（纯 C++ 回退路径编译，
//     见根 CMakeLists 的 lhm_openh264 目标）；本文件负责解复用、
//     Annex-B 组装、YUV420 -> RGB 转换与帧预算控制；
//   - 缺少 thirdparty/openh264 时（LHM_HAVE_OPENH264 未定义）显式报错；
//   - 非 avc1/avc3 视频编码等显式报错并说明原因。
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "media/limits.h"
#include "media/media.h"

#ifdef LHM_HAVE_OPENH264
#include "codec_api.h"
#endif

namespace lhm::media {
namespace {

inline uint16_t rd16be(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] << 8 | p[1]);
}
inline uint32_t rd32be(const uint8_t* p) {
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 |
           (uint32_t)p[2] << 8 | (uint32_t)p[3];
}
inline uint64_t rd64be(const uint8_t* p) {
    return (uint64_t)rd32be(p) << 32 | rd32be(p + 4);
}
constexpr uint32_t fourcc(char a, char b, char c, char d) {
    return (uint32_t)(uint8_t)a << 24 | (uint32_t)(uint8_t)b << 16 |
           (uint32_t)(uint8_t)c << 8 | (uint32_t)(uint8_t)d;
}

struct Box {
    uint32_t type  = 0;
    size_t   begin = 0;   // body 起点（相对文件）
    size_t   size  = 0;   // body 长度
};

// 顺序遍历 [begin, end) 内的同级 box；越界/畸形直接停止（按失败处理）。
bool next_box(const uint8_t* data, size_t end, size_t& pos, Box& out) {
    if (pos + 8 > end) return false;
    uint64_t sz   = rd32be(data + pos);
    uint32_t type = rd32be(data + pos + 4);
    size_t   hdr  = 8;
    if (sz == 1) {
        if (pos + 16 > end) return false;
        sz  = rd64be(data + pos + 8);
        hdr = 16;
    } else if (sz == 0) {
        sz = end - pos;
    }
    if (sz < hdr || (uint64_t)pos + sz > end) return false;
    out.type  = type;
    out.begin = pos + hdr;
    out.size  = (size_t)sz - hdr;
    pos += (size_t)sz;
    return true;
}

// 在 [begin, end) 的同级 box 中查找第一个指定 type 的 box。
bool find_box(const uint8_t* data, size_t begin, size_t end, uint32_t type,
              Box& out) {
    size_t pos = begin;
    Box    b;
    while (next_box(data, end, pos, b)) {
        if (b.type == type) {
            out = b;
            return true;
        }
    }
    return false;
}

// 沿路径查找嵌套 box（如 moov/trak/mdia/minf/stbl）。
bool find_path(const uint8_t* data, Box start, const uint32_t* path, int n,
               Box& out) {
    Box cur = start;
    for (int i = 0; i < n; ++i) {
        Box next;
        if (!find_box(data, cur.begin, cur.begin + cur.size, path[i], next))
            return false;
        cur = next;
    }
    out = cur;
    return true;
}

struct Mp4VideoTrack {
    uint32_t timescale = 0;
    uint32_t track_id = 1;
    int      width = 0, height = 0;
    int      nal_len_size = 4;
    std::vector<uint8_t> sps, pps;
    std::vector<uint32_t> sizes;         // 每个样本字节数
    std::vector<uint64_t> offsets;       // 每个样本文件内偏移
    double fps = 25.0;
};

bool parse_stsd(const uint8_t* data, const Box& stsd, Mp4VideoTrack& track,
                std::string* err) {
    const size_t end = stsd.begin + stsd.size;
    if (stsd.begin + 8 > end) {
        if (err) *err = "mp4: stsd truncated";
        return false;
    }
    const uint32_t entry_count = rd32be(data + stsd.begin + 4);
    size_t         pos         = stsd.begin + 8;
    for (uint32_t i = 0; i < entry_count; ++i) {
        if (pos + 8 > end) break;
        const uint32_t esz = rd32be(data + pos);
        const uint32_t fmt = rd32be(data + pos + 4);
        if (esz < 8 || pos + esz > end) {
            if (err) *err = "mp4: bad stsd entry";
            return false;
        }
        if (fmt == fourcc('a', 'v', 'c', '1') ||
            fmt == fourcc('a', 'v', 'c', '3')) {
            // visual sample entry：entry header 之后固定 78 字节再跟子 box
            const size_t body = pos + 8;
            if (esz < 8 + 78) {
                if (err) *err = "mp4: avc1 sample entry too short";
                return false;
            }
            track.width  = rd16be(data + body + 24);
            track.height = rd16be(data + body + 26);
            Box avcc;
            if (!find_box(data, body + 78, pos + esz,
                          fourcc('a', 'v', 'c', 'C'), avcc)) {
                if (err) *err = "mp4: avcC box missing";
                return false;
            }
            const uint8_t* c   = data + avcc.begin;
            const size_t   len = avcc.size;
            if (len < 7) {
                if (err) *err = "mp4: avcC too short";
                return false;
            }
            track.nal_len_size = (int)(c[4] & 0x03) + 1;
            size_t p = 6;
            const int nsps = c[5] & 0x1F;
            for (int k = 0; k < nsps; ++k) {
                if (p + 2 > len) {
                    if (err) *err = "mp4: avcC sps truncated";
                    return false;
                }
                const size_t slen = rd16be(c + p);
                p += 2;
                if (p + slen > len) {
                    if (err) *err = "mp4: avcC sps truncated";
                    return false;
                }
                if (k == 0) track.sps.assign(c + p, c + p + slen);
                p += slen;
            }
            if (p >= len) {
                if (err) *err = "mp4: avcC pps missing";
                return false;
            }
            const int npps = c[p++];
            for (int k = 0; k < npps; ++k) {
                if (p + 2 > len) {
                    if (err) *err = "mp4: avcC pps truncated";
                    return false;
                }
                const size_t plen = rd16be(c + p);
                p += 2;
                if (p + plen > len) {
                    if (err) *err = "mp4: avcC pps truncated";
                    return false;
                }
                if (k == 0) track.pps.assign(c + p, c + p + plen);
                p += plen;
            }
            if (track.sps.empty() || track.pps.empty()) {
                if (err) *err = "mp4: avcC has no sps/pps";
                return false;
            }
            return true;   // 取第一个 avc1/avc3 描述
        }
        pos += esz;
    }
    if (err)
        *err = "mp4: video codec not supported "
               "(only avc1/avc3 H.264 is supported)";
    return false;
}

bool parse_stbl_samples(const uint8_t* data, size_t file_size, const Box& stbl,
                        Mp4VideoTrack& track, std::string* err) {
    Box b;
    // stsz：样本大小（含 uniform 与逐样本两种）
    std::vector<uint32_t> sample_sizes;
    if (!find_box(data, stbl.begin, stbl.begin + stbl.size,
                  fourcc('s', 't', 's', 'z'), b)) {
        if (err) *err = "mp4: stsz missing";
        return false;
    }
    {
        const size_t end = b.begin + b.size;
        if (b.begin + 12 > end) {
            if (err) *err = "mp4: stsz truncated";
            return false;
        }
        const uint32_t uniform = rd32be(data + b.begin + 4);
        const uint32_t count   = rd32be(data + b.begin + 8);
        // 样本数上限：count 来自不可信文件头，直接 assign 等于让上传方
        // 决定进程分配量（uniform 分支没有 payload 长度可以反推）。
        // 正常素材每样本 ≥ 1 字节，故样本数不可能超过文件字节数，
        // 再加一个硬上限兜底。
        if ((uint64_t)count > file_size || count > (1u << 22)) {
            if (err) *err = "mp4: sample count out of range";
            return false;
        }
        if (uniform != 0) {
            if ((uint64_t)count * uniform > file_size) {
                if (err) *err = "mp4: uniform sample sizes exceed file";
                return false;
            }
            sample_sizes.assign(count, uniform);
        } else {
            if ((uint64_t)b.begin + 12 + (uint64_t)count * 4 > end) {
                if (err) *err = "mp4: stsz truncated";
                return false;
            }
            sample_sizes.resize(count);
            for (uint32_t i = 0; i < count; ++i)
                sample_sizes[i] = rd32be(data + b.begin + 12 + (size_t)i * 4);
        }
    }
    if (sample_sizes.empty()) return true;   // 分片 MP4：样本在 moof 中

    // stco / co64：chunk 文件偏移
    std::vector<uint64_t> chunk_offsets;
    bool have_co = false;
    if (find_box(data, stbl.begin, stbl.begin + stbl.size,
                 fourcc('s', 't', 'c', 'o'), b)) {
        const size_t end = b.begin + b.size;
        if (b.begin + 8 > end) {
            if (err) *err = "mp4: stco truncated";
            return false;
        }
        const uint32_t n = rd32be(data + b.begin + 4);
        if ((uint64_t)b.begin + 8 + (uint64_t)n * 4 > end) {
            if (err) *err = "mp4: stco truncated";
            return false;
        }
        chunk_offsets.resize(n);
        for (uint32_t i = 0; i < n; ++i)
            chunk_offsets[i] = rd32be(data + b.begin + 8 + (size_t)i * 4);
        have_co = true;
    } else if (find_box(data, stbl.begin, stbl.begin + stbl.size,
                        fourcc('c', 'o', '6', '4'), b)) {
        const size_t end = b.begin + b.size;
        if (b.begin + 8 > end) {
            if (err) *err = "mp4: co64 truncated";
            return false;
        }
        const uint32_t n = rd32be(data + b.begin + 4);
        if ((uint64_t)b.begin + 8 + (uint64_t)n * 8 > end) {
            if (err) *err = "mp4: co64 truncated";
            return false;
        }
        chunk_offsets.resize(n);
        for (uint32_t i = 0; i < n; ++i)
            chunk_offsets[i] = rd64be(data + b.begin + 8 + (size_t)i * 8);
        have_co = true;
    }
    if (!have_co) {
        if (err) *err = "mp4: stco/co64 missing";
        return false;
    }

    // stsc：chunk -> 每个 chunk 的样本数
    if (!find_box(data, stbl.begin, stbl.begin + stbl.size,
                  fourcc('s', 't', 's', 'c'), b)) {
        if (err) *err = "mp4: stsc missing";
        return false;
    }
    struct StscEntry {
        uint32_t first_chunk = 0;
        uint32_t per_chunk = 0;
    };
    std::vector<StscEntry> stsc;
    {
        const size_t end = b.begin + b.size;
        if (b.begin + 8 > end) {
            if (err) *err = "mp4: stsc truncated";
            return false;
        }
        const uint32_t n = rd32be(data + b.begin + 4);
        if ((uint64_t)b.begin + 8 + (uint64_t)n * 12 > end) {
            if (err) *err = "mp4: stsc truncated";
            return false;
        }
        stsc.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            stsc[i].first_chunk = rd32be(data + b.begin + 8 + (size_t)i * 12);
            stsc[i].per_chunk   = rd32be(data + b.begin + 12 + (size_t)i * 12);
        }
    }

    // stts：样本时长 -> 平均帧率
    if (find_box(data, stbl.begin, stbl.begin + stbl.size,
                 fourcc('s', 't', 't', 's'), b)) {
        const size_t end = b.begin + b.size;
        if (b.begin + 8 <= end) {
            const uint32_t n = rd32be(data + b.begin + 4);
            if ((uint64_t)b.begin + 8 + (uint64_t)n * 8 <= end && n > 0) {
                uint64_t total_samples = 0, total_delta = 0;
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t cnt = rd32be(data + b.begin + 8 + (size_t)i * 8);
                    const uint32_t dlt = rd32be(data + b.begin + 12 + (size_t)i * 8);
                    total_samples += cnt;
                    total_delta += (uint64_t)cnt * dlt;
                }
                if (total_delta > 0 && track.timescale > 0) {
                    track.fps = (double)total_samples * (double)track.timescale /
                                (double)total_delta;
                }
            }
        }
    }

    // 展开样本偏移（stsc 区间映射 + chunk 偏移 + 样本大小累加）
    const size_t count = sample_sizes.size();
    track.sizes.resize(count);
    track.offsets.resize(count);
    size_t idx = 0;
    for (size_t si = 0; si < stsc.size() && idx < count; ++si) {
        const uint32_t first = stsc[si].first_chunk;
        if (si + 1 < stsc.size() && stsc[si + 1].first_chunk <= first) {
            if (err) *err = "mp4: stsc first_chunk not increasing";
            return false;
        }
        uint32_t last  = (si + 1 < stsc.size())
                             ? stsc[si + 1].first_chunk - 1
                             : (uint32_t)chunk_offsets.size();
        if (first == 0 || first > chunk_offsets.size()) {
            if (err) *err = "mp4: stsc first_chunk out of range";
            return false;
        }
        // 畸形 stsc 的下一段 first_chunk 可能超出 chunk 总数：夹紧到
        // chunk_offsets 末尾，避免 chunk_offsets[ch-1] 越界读。
        if (last > (uint32_t)chunk_offsets.size())
            last = (uint32_t)chunk_offsets.size();
        for (uint32_t ch = first; ch <= last && idx < count; ++ch) {
            uint64_t off = chunk_offsets[ch - 1];
            for (uint32_t k = 0; k < stsc[si].per_chunk && idx < count; ++k) {
                const uint32_t sz = sample_sizes[idx];
                if (off > file_size || off + sz > file_size) {
                    if (err) *err = "mp4: sample offset out of file bounds";
                    return false;
                }
                track.offsets[idx] = off;
                track.sizes[idx]   = sz;
                off += sz;
                ++idx;
            }
        }
    }
    if (idx != count) {
        if (err) *err = "mp4: sample table inconsistent";
        return false;
    }
    if (count == 0) {
        // 空 stbl：可能是分片 MP4（样本在 moof 里），由调用方尝试分片解析
        return true;
    }
    return true;
}

// 分片 MP4（fMP4）：顺序扫描顶层 moof，解析匹配视频轨的 traf。
// 支持 tfhd（base_data_offset / default-base-is-moof / 默认时长、大小、
// flags）与 trun（data_offset、样本时长/大小/flags/cts）。样本偏移按
// 文件内绝对字节记录，后续解码路径与常规 MP4 完全共用。
bool parse_fragment_samples(const uint8_t* data, size_t n,
                            Mp4VideoTrack& track, std::string* err) {
    const size_t kMaxSamples = 1u << 22;
    uint64_t total_duration = 0;
    size_t   pos = 0;
    Box      b;
    while (pos < n) {
        const size_t box_start = pos;
        if (!next_box(data, n, pos, b)) break;
        if (b.type != fourcc('m', 'o', 'o', 'f')) continue;

        // moof 内的 traf
        size_t tpos = b.begin;
        Box    traf;
        while (tpos < b.begin + b.size) {
            if (!next_box(data, b.begin + b.size, tpos, traf)) break;
            if (traf.type != fourcc('t', 'r', 'a', 'f')) continue;

            Box tfhd;
            if (!find_box(data, traf.begin, traf.begin + traf.size,
                          fourcc('t', 'f', 'h', 'd'), tfhd) ||
                tfhd.size < 8) {
                continue;
            }
            const size_t   tend = tfhd.begin + tfhd.size;
            const uint32_t hflags = rd32be(data + tfhd.begin) & 0xFFFFFFu;
            const uint32_t tid    = rd32be(data + tfhd.begin + 4);
            if (tid != track.track_id) continue;
            size_t p = tfhd.begin + 8;
            uint64_t base = box_start;
            uint32_t def_dur = 0, def_size = 0;
            if (hflags & 0x000001) {   // base-data-offset
                if (p + 8 > tend) {
                    if (err) *err = "mp4: tfhd truncated";
                    return false;
                }
                base = rd64be(data + p);
                p += 8;
            }
            if (hflags & 0x000002) {   // sample-description-index
                if (p + 4 > tend) {
                    if (err) *err = "mp4: tfhd truncated";
                    return false;
                }
                p += 4;
            }
            if (hflags & 0x000008) {   // default-sample-duration
                if (p + 4 > tend) {
                    if (err) *err = "mp4: tfhd truncated";
                    return false;
                }
                def_dur = rd32be(data + p);
                p += 4;
            }
            if (hflags & 0x000010) {   // default-sample-size
                if (p + 4 > tend) {
                    if (err) *err = "mp4: tfhd truncated";
                    return false;
                }
                def_size = rd32be(data + p);
                p += 4;
            }
            if (hflags & 0x000020) {   // default-sample-flags
                if (p + 4 > tend) {
                    if (err) *err = "mp4: tfhd truncated";
                    return false;
                }
                p += 4;
            }

            // traf 内的 trun（通常 1 个；多个时顺序连续存放样本）
            uint64_t cursor = base;
            size_t   rpos   = traf.begin;
            Box      trun;
            while (rpos < traf.begin + traf.size) {
                if (!next_box(data, traf.begin + traf.size, rpos, trun))
                    break;
                if (trun.type != fourcc('t', 'r', 'u', 'n')) continue;
                const size_t rend = trun.begin + trun.size;
                if (trun.size < 8) {
                    if (err) *err = "mp4: trun truncated";
                    return false;
                }
                const uint32_t tflags = rd32be(data + trun.begin) & 0xFFFFFFu;
                const uint32_t count  = rd32be(data + trun.begin + 4);
                size_t q = trun.begin + 8;
                bool has_off = false;
                int32_t data_off = 0;
                if (tflags & 0x000001) {
                    if (q + 4 > rend) {
                        if (err) *err = "mp4: trun truncated";
                        return false;
                    }
                    data_off = (int32_t)rd32be(data + q);
                    has_off  = true;
                    q += 4;
                }
                if (tflags & 0x000004) {   // first-sample-flags
                    if (q + 4 > rend) {
                        if (err) *err = "mp4: trun truncated";
                        return false;
                    }
                    q += 4;
                }
                const uint64_t per =
                    ((tflags & 0x000100) ? 4u : 0u) +
                    ((tflags & 0x000200) ? 4u : 0u) +
                    ((tflags & 0x000400) ? 4u : 0u) +
                    ((tflags & 0x000800) ? 4u : 0u);
                if (count > kMaxSamples ||
                    (uint64_t)count * per > (uint64_t)(rend - q)) {
                    if (err) *err = "mp4: trun truncated or sample count out "
                                    "of range";
                    return false;
                }
                if (track.sizes.size() + count > kMaxSamples ||
                    track.sizes.size() + count > n) {
                    if (err) *err = "mp4: sample count out of range";
                    return false;
                }
                if (has_off)
                    cursor = (uint64_t)((int64_t)base + (int64_t)data_off);
                const bool size_known =
                    (tflags & 0x000200) || (hflags & 0x000010);
                if (!size_known) {
                    if (err) *err = "mp4: fragmented sample size missing";
                    return false;
                }
                for (uint32_t i = 0; i < count; ++i) {
                    uint32_t dur = def_dur;
                    uint32_t sz  = def_size;
                    if (tflags & 0x000100) {
                        dur = rd32be(data + q);
                        q += 4;
                    }
                    if (tflags & 0x000200) {
                        sz = rd32be(data + q);
                        q += 4;
                    }
                    if (tflags & 0x000400) q += 4;   // sample_flags
                    if (tflags & 0x000800) q += 4;   // sample_cts
                    if (cursor > n || (uint64_t)sz > n - cursor) {
                        if (err) *err = "mp4: sample offset out of file bounds";
                        return false;
                    }
                    track.sizes.push_back(sz);
                    track.offsets.push_back(cursor);
                    cursor += sz;
                    total_duration += dur;
                }
            }
        }
    }
    if (track.sizes.empty()) {
        if (err) *err = "mp4: no video samples";
        return false;
    }
    if (total_duration > 0 && track.timescale > 0) {
        track.fps = (double)track.sizes.size() * (double)track.timescale /
                    (double)total_duration;
    }
    return true;
}

// 在 moov 的子 trak 里找 video 轨并解析出解码所需信息。
bool parse_mp4(const uint8_t* data, size_t n, Mp4VideoTrack& track,
               std::string* err) {
    Box moov;
    if (!find_box(data, 0, n, fourcc('m', 'o', 'o', 'v'), moov)) {
        if (err) *err = "mp4: moov box missing";
        return false;
    }
    // 顺序遍历 moov 内的 trak
    size_t pos = moov.begin;
    Box    trak;
    while (pos < moov.begin + moov.size) {
        if (!next_box(data, moov.begin + moov.size, pos, trak)) break;
        if (trak.type != fourcc('t', 'r', 'a', 'k')) continue;

        Box hdlr;
        const uint32_t hdlr_path[2] = {fourcc('m', 'd', 'i', 'a'),
                                       fourcc('h', 'd', 'l', 'r')};
        if (!find_path(data, trak, hdlr_path, 2, hdlr)) continue;
        if (hdlr.begin + 12 > hdlr.begin + hdlr.size) continue;
        // hdlr: version/flags(4) + pre_defined(4) + handler_type(4)
        if (rd32be(data + hdlr.begin + 8) != fourcc('v', 'i', 'd', 'e'))
            continue;

        // mdhd：timescale
        Box mdhd;
        const uint32_t mdhd_path[2] = {fourcc('m', 'd', 'i', 'a'),
                                       fourcc('m', 'd', 'h', 'd')};
        if (!find_path(data, trak, mdhd_path, 2, mdhd)) continue;
        if (mdhd.size < 24) continue;
        const uint8_t version = data[mdhd.begin];
        if (version == 1) {
            if (mdhd.size < 32) continue;
            track.timescale = rd32be(data + mdhd.begin + 20);
        } else {
            track.timescale = rd32be(data + mdhd.begin + 12);
        }

        // tkhd：track_ID（分片 MP4 的 traf/tfhd 按它匹配轨道）
        Box tkhd;
        if (find_box(data, trak.begin, trak.begin + trak.size,
                     fourcc('t', 'k', 'h', 'd'), tkhd)) {
            const size_t idoff = data[tkhd.begin] == 1 ? 20 : 12;
            if (tkhd.size >= idoff + 4)
                track.track_id = rd32be(data + tkhd.begin + idoff);
        }

        // stbl
        Box stbl;
        const uint32_t stbl_path[3] = {fourcc('m', 'd', 'i', 'a'),
                                       fourcc('m', 'i', 'n', 'f'),
                                       fourcc('s', 't', 'b', 'l')};
        if (!find_path(data, trak, stbl_path, 3, stbl)) continue;

        Box stsd;
        if (!find_box(data, stbl.begin, stbl.begin + stbl.size,
                      fourcc('s', 't', 's', 'd'), stsd)) {
            if (err) *err = "mp4: stsd missing";
            return false;
        }
        if (!parse_stsd(data, stsd, track, err)) return false;
        if (!parse_stbl_samples(data, n, stbl, track, err)) return false;
        if (track.sizes.empty() &&
            !parse_fragment_samples(data, n, track, err))
            return false;
        return true;
    }
    if (err) *err = "mp4: no video track (avc1/avc3) found";
    return false;
}

#ifdef LHM_HAVE_OPENH264
inline uint8_t clip8(int v) {
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

// I420 -> 交织 RGB（BT.601 有限范围系数，整数定点）。
void i420_to_rgb(const uint8_t* yp, const uint8_t* up, const uint8_t* vp,
                 int w, int h, int sy, int sc, std::vector<uint8_t>& rgb) {
    rgb.resize((size_t)w * h * 3);
    uint8_t* out = rgb.data();
    for (int y = 0; y < h; ++y) {
        const uint8_t* yr = yp + (size_t)y * sy;
        const uint8_t* ur = up + (size_t)(y >> 1) * sc;
        const uint8_t* vr = vp + (size_t)(y >> 1) * sc;
        uint8_t*       orow = out + (size_t)y * w * 3;
        for (int x = 0; x < w; ++x) {
            const int Y = (int)yr[x] - 16;
            const int U = (int)ur[x >> 1] - 128;
            const int V = (int)vr[x >> 1] - 128;
            orow[x * 3 + 0] = clip8((298 * Y + 409 * V + 128) >> 8);
            orow[x * 3 + 1] = clip8((298 * Y - 100 * U - 208 * V + 128) >> 8);
            orow[x * 3 + 2] = clip8((298 * Y + 516 * U + 128) >> 8);
        }
    }
}

// 把一个样本（长度前缀 NAL）转成 Annex-B，追加到 out。
bool append_sample_annexb(const uint8_t* data, const Mp4VideoTrack& track,
                          size_t sample_index, bool with_ps,
                          std::vector<uint8_t>& out, std::string* err) {
    auto put_start = [&]() {
        out.push_back(0);
        out.push_back(0);
        out.push_back(0);
        out.push_back(1);
    };
    if (with_ps) {
        if (!track.sps.empty()) {
            put_start();
            out.insert(out.end(), track.sps.begin(), track.sps.end());
        }
        if (!track.pps.empty()) {
            put_start();
            out.insert(out.end(), track.pps.begin(), track.pps.end());
        }
    }
    const uint64_t off = track.offsets[sample_index];
    const size_t   sz  = track.sizes[sample_index];
    const int      ls  = track.nal_len_size;
    size_t         p   = 0;
    while (p + (size_t)ls <= sz) {
        uint32_t nal_len = 0;
        for (int i = 0; i < ls; ++i)
            nal_len = (nal_len << 8) | data[off + p + (size_t)i];
        p += (size_t)ls;
        if (nal_len == 0) continue;
        if (p + nal_len > sz) {
            if (err) *err = "mp4: truncated NAL in sample";
            return false;
        }
        put_start();
        out.insert(out.end(), data + off + p, data + off + p + nal_len);
        p += nal_len;
    }
    return true;
}

#endif // LHM_HAVE_OPENH264

} // namespace

bool decode_mp4_h264(const uint8_t* data, size_t n, int max_frames, Video& out,
                     std::string* err) {
    if (max_frames <= 0) max_frames = 1;
    Mp4VideoTrack track;
    if (!parse_mp4(data, n, track, err)) return false;
#ifndef LHM_HAVE_OPENH264
    (void)data;
    (void)n;
    if (err)
        *err = "mp4/h264 support requires thirdparty/openh264 "
               "(rebuild with thirdparty/openh264 present)";
    return false;
#else
    if (track.width > 0 && track.height > 0 &&
        !limits::image_ok(track.width, track.height)) {
        if (err)
            *err = "mp4: frame too large (" + std::to_string(track.width) +
                   "x" + std::to_string(track.height) + ")";
        return false;
    }

    ISVCDecoder* dec = nullptr;
    if (WelsCreateDecoder(&dec) != 0 || !dec) {
        if (err) *err = "mp4: failed to create h264 decoder";
        return false;
    }
    bool dec_inited = false;
    bool ok         = false;
    int64_t total_pixels = 0;
    do {
        SDecodingParam param = {};
        param.uiTargetDqLayer = (uint8_t)-1;
        param.eEcActiveIdc    = ERROR_CON_SLICE_COPY;
        param.sVideoProperty.size = sizeof(param.sVideoProperty);
        param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_AVC;
        param.bParseOnly      = false;
        if (dec->Initialize(&param) != 0) {
            if (err) *err = "mp4: failed to initialize h264 decoder";
            break;
        }
        dec_inited = true;

        // max_frames < 样本数：按全片时长均匀抽样（覆盖整段视频而不是
        // 只看开头），fps 折算为有效显示帧率。keep[i]=1 表示保留第 i 帧。
        const size_t      sample_count = track.sizes.size();
        std::vector<char> keep(sample_count, 1);
        size_t            kept = sample_count;
        if (sample_count > (size_t)max_frames) {
            keep.assign(sample_count, 0);
            kept = (size_t)max_frames;
            for (size_t k = 0; k < kept; ++k) {
                const size_t idx =
                    (kept == 1)
                        ? 0
                        : (size_t)std::lround((double)k *
                                              (double)(sample_count - 1) /
                                              (double)(kept - 1));
                keep[idx] = 1;
            }
        }

        size_t emitted = 0;   // 解码器输出（显示序）帧计数
        auto emit_frame = [&](unsigned char** pDst, const SBufferInfo& info,
                              std::string* e) -> bool {
            if (info.iBufferStatus != 1) return true;
            const size_t out_idx = emitted++;
            if (out_idx >= sample_count || !keep[out_idx]) return true;
            const SSysMEMBuffer& buf = info.UsrData.sSystemBuffer;
            const int w = buf.iWidth, h = buf.iHeight;
            if (!limits::image_ok(w, h)) {
                if (e) *e = "mp4: decoded frame has bad dimensions";
                return false;
            }
            if (buf.iFormat != videoFormatI420) {
                if (e) *e = "mp4: unexpected decoded pixel format";
                return false;
            }
            total_pixels += (int64_t)w * h;
            if (total_pixels > limits::kMaxVideoPixels) {
                if (e) *e = "mp4: frame budget exceeded";
                return false;
            }
            Image img;
            img.w = w;
            img.h = h;
            i420_to_rgb(pDst[0], pDst[1], pDst[2], w, h, buf.iStride[0],
                        buf.iStride[1], img.rgb);
            out.frames.push_back(std::move(img));
            return true;
        };

        bool emit_ok = true;
        for (size_t i = 0; i < sample_count; ++i) {
            if (out.frames.size() >= kept) break;
            std::vector<uint8_t> annexb;
            if (!append_sample_annexb(data, track, i, i == 0, annexb, err)) {
                emit_ok = false;
                break;
            }
            SBufferInfo info;
            std::memset(&info, 0, sizeof(info));
            unsigned char* pDst[3] = {nullptr, nullptr, nullptr};
            const DECODING_STATE st = dec->DecodeFrameNoDelay(
                annexb.data(), (int)annexb.size(), pDst, &info);
            if (st != dsErrorFree && out.frames.empty()) {
                if (err)
                    *err = "mp4: h264 decode error (state=" +
                           std::to_string((int)st) + ")";
                emit_ok = false;
                break;
            }
            if (!emit_frame(pDst, info, err)) {
                emit_ok = false;
                break;
            }
        }
        if (!emit_ok) break;

        // 排空解码器内部重排序队列里剩余的帧（B 帧重排延迟）
        if (out.frames.size() < kept) {
            const size_t guard = sample_count + 32;
            for (size_t k = 0; k < guard; ++k) {
                if (out.frames.size() >= kept) break;
                SBufferInfo info;
                std::memset(&info, 0, sizeof(info));
                unsigned char* pDst[3] = {nullptr, nullptr, nullptr};
                dec->DecodeFrameNoDelay(nullptr, 0, pDst, &info);
                if (info.iBufferStatus != 1) break;
                if (!emit_frame(pDst, info, err)) {
                    emit_ok = false;
                    break;
                }
            }
            if (!emit_ok) break;
        }

        if (out.frames.empty()) {
            if (err) *err = "mp4: no decodable h264 frames";
            break;
        }
        const double eff_fps = track.fps > 0.0 ? track.fps : 25.0;
        out.fps = (kept < sample_count && kept > 0)
                      ? eff_fps * (double)kept / (double)sample_count
                      : eff_fps;
        ok = true;
    } while (false);

    if (dec_inited) dec->Uninitialize();
    WelsDestroyDecoder(dec);
    if (!ok) out.frames.clear();
    return ok;
#endif
}

} // namespace lhm::media
