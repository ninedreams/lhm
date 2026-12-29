// MP3（MPEG-1 / MPEG-2 LSF / MPEG-2.5 Layer III）解码。
//
// 自研实现，仅使用 ISO/IEC 11172-3 / 13818-3 的常量表（Huffman 码表、
// scalefactor 频带、合成窗 D[512]，见 audio_mp3_tables.h），不含第三方
// 解码库代码。
//
// 管线（每个 granule、每声道）：
//   side info -> scalefactor -> Huffman（big_values + count1）
//   -> 反量化 -> 联合立体声（I/S、M/S）-> 短块重排 -> 混叠消除
//   -> IMDCT + 窗 + 重叠相加 + 频率反转 -> 多相合成滤波 -> 单声道 float
// 输出统一为单声道 float，按目标采样率线性重采样。
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "media/audio_mp3_tables.h"
#include "media/limits.h"
#include "media/media.h"

namespace lhm::media {
namespace {

using mp3_tables::HuffEntry;
using mp3_tables::TableInfo;

constexpr double kPi = 3.14159265358979323846;
constexpr double kInvSqrt2 = 0.70710678118654752440;

// ---- 位读取（MSB 优先）----------------------------------------------------
class BitReader {
public:
    BitReader(const uint8_t* data, size_t bytes, size_t bit_pos, size_t bit_end)
        : data_(data), bit_end_(std::min(bit_end, bytes * 8)), pos_(bit_pos),
          failed_(false) {}

    size_t pos() const { return pos_; }
    size_t remaining() const {
        return bit_end_ > pos_ ? bit_end_ - pos_ : 0;
    }
    bool failed() const { return failed_; }

    uint32_t read(int n) {
        if (n == 0) return 0;
        if (remaining() < (size_t)n) {
            failed_ = true;
            pos_ = bit_end_;
            return 0;
        }
        uint32_t v = 0;
        for (int i = 0; i < n; ++i) {
            const size_t p = pos_ + (size_t)i;
            v = (v << 1) | uint32_t((data_[p >> 3] >> (7 - (p & 7))) & 1u);
        }
        pos_ += (size_t)n;
        return v;
    }
    bool bit() { return read(1) != 0; }
    void skip(size_t n) { pos_ = std::min(bit_end_, pos_ + n); }

private:
    const uint8_t* data_;
    size_t         bit_end_;
    size_t         pos_;
    bool           failed_;
};

// ---- Huffman 解码树（由常量表构建一次）------------------------------------
struct HuffTree {
    struct Node {
        int32_t child[2];   // 0=空, >0=子节点下标, <0=叶子: -(entry_index+1)
    };
    std::vector<Node> nodes;
    const HuffEntry*  entries = nullptr;
    int               count   = 0;

    void build(const HuffEntry* e, int n) {
        entries = e;
        count   = n;
        nodes.clear();
        nodes.push_back(Node{{0, 0}});
        for (int i = 0; i < n; ++i) {
            int32_t node = 0;
            for (int b = e[i].len - 1; b >= 0; --b) {
                const int bit = int((e[i].code >> b) & 1u);
                if (b == 0) {
                    nodes[(size_t)node].child[bit] = -(i + 1);
                } else {
                    int32_t c = nodes[(size_t)node].child[bit];
                    if (c == 0) {
                        nodes.push_back(Node{{0, 0}});
                        c = (int32_t)nodes.size() - 1;
                        // push_back 可能重分配，赋值放在 push 之后按索引写。
                        nodes[(size_t)node].child[bit] = c;
                    }
                    node = c;
                }
            }
        }
    }

    // 解出一个符号（entry 下标）；失败返回 -1。
    int decode(BitReader& r) const {
        int32_t node = 0;
        while (true) {
            if (r.remaining() == 0) return -1;
            const int bit = int(r.read(1));
            const int32_t c = nodes[(size_t)node].child[bit];
            if (c < 0) return -c - 1;
            if (c == 0) return -1;
            node = c;
        }
    }
};

// base 表号 -> 表指针
const HuffEntry* huff_entries(uint8_t base, int* count) {
    switch (base) {
        case 1: *count = mp3_tables::kHuff1Count; return mp3_tables::kHuff1;
        case 2: *count = mp3_tables::kHuff2Count; return mp3_tables::kHuff2;
        case 3: *count = mp3_tables::kHuff3Count; return mp3_tables::kHuff3;
        case 5: *count = mp3_tables::kHuff5Count; return mp3_tables::kHuff5;
        case 6: *count = mp3_tables::kHuff6Count; return mp3_tables::kHuff6;
        case 7: *count = mp3_tables::kHuff7Count; return mp3_tables::kHuff7;
        case 8: *count = mp3_tables::kHuff8Count; return mp3_tables::kHuff8;
        case 9: *count = mp3_tables::kHuff9Count; return mp3_tables::kHuff9;
        case 10: *count = mp3_tables::kHuff10Count; return mp3_tables::kHuff10;
        case 11: *count = mp3_tables::kHuff11Count; return mp3_tables::kHuff11;
        case 12: *count = mp3_tables::kHuff12Count; return mp3_tables::kHuff12;
        case 13: *count = mp3_tables::kHuff13Count; return mp3_tables::kHuff13;
        case 15: *count = mp3_tables::kHuff15Count; return mp3_tables::kHuff15;
        case 16: *count = mp3_tables::kHuff16Count; return mp3_tables::kHuff16;
        case 24: *count = mp3_tables::kHuff24Count; return mp3_tables::kHuff24;
        default: *count = 0; return nullptr;
    }
}

struct HuffTables {
    HuffTree pair[32];
    HuffTree quad_a;
    HuffTree quad_b;

    HuffTables() {
        for (int t = 0; t < 32; ++t) {
            const uint8_t base = mp3_tables::kTableInfo[t].base;
            if (base == 0 || base == 255) continue;
            int n = 0;
            const HuffEntry* e = huff_entries(base, &n);
            pair[t].build(e, n);
        }
        quad_a.build(mp3_tables::kQuadA, mp3_tables::kQuadACount);
        quad_b.build(mp3_tables::kQuadB, mp3_tables::kQuadBCount);
    }
};

const HuffTables& huff_tables() {
    static const HuffTables t;
    return t;
}

// ---- 帧头 -----------------------------------------------------------------
struct FrameHeader {
    bool mpeg1  = true;
    int  version_index = 0;   // 0=MPEG1, 1=MPEG2, 2=MPEG2.5
    int  sample_rate_index = 0;
    int  sample_rate = 0;
    int  bitrate = 0;         // bit/s
    int  frame_bytes = 0;
    int  mode = 0;            // 0 stereo, 1 joint, 2 dual, 3 mono
    int  mode_ext = 0;
    bool crc = false;

    int channels() const { return mode == 3 ? 1 : 2; }
    int rate_row() const { return version_index * 3 + sample_rate_index; }
};

// 解析 4 字节帧头；不是合法 Layer III 帧返回 false。
bool parse_header(const uint8_t* p, FrameHeader& h) {
    if (!(p[0] == 0xFF && (p[1] & 0xE0) == 0xE0)) return false;
    const int version_bits = (p[1] >> 3) & 3;
    if (version_bits == 1) return false;               // reserved
    const int layer_bits = (p[1] >> 1) & 3;
    if (layer_bits != 1) return false;                 // 仅 Layer III
    const int bitrate_index = (p[2] >> 4) & 0xF;
    if (bitrate_index == 0 || bitrate_index == 15) return false;
    const int sr_index = (p[2] >> 2) & 3;
    if (sr_index == 3) return false;

    static const int kBitrateMpeg1[16] = {
        0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0};
    static const int kBitrateLsf[16] = {
        0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0};
    static const int kSampleRate[3][3] = {
        {44100, 48000, 32000},     // MPEG1
        {22050, 24000, 16000},     // MPEG2
        {11025, 12000, 8000},      // MPEG2.5
    };

    const bool mpeg1 = version_bits == 3;
    const int vi = mpeg1 ? 0 : (version_bits == 2 ? 1 : 2);
    h.mpeg1 = mpeg1;
    h.version_index = vi;
    h.sample_rate_index = sr_index;
    h.sample_rate = kSampleRate[vi][sr_index];
    h.bitrate = (mpeg1 ? kBitrateMpeg1[bitrate_index]
                       : kBitrateLsf[bitrate_index]) * 1000;
    const int padding = (p[2] >> 1) & 1;
    h.frame_bytes = (mpeg1 ? 144 : 72) * h.bitrate / h.sample_rate + padding;
    if (h.frame_bytes < 24) return false;
    h.mode = (p[3] >> 6) & 3;
    h.mode_ext = (p[3] >> 4) & 3;
    h.crc = ((p[1] & 1) == 0);
    return true;
}

// ---- side info ------------------------------------------------------------
struct GranuleInfo {
    int  part2_3_length = 0;
    int  big_values = 0;
    int  global_gain = 0;
    int  scalefac_compress = 0;
    bool window_switching = false;
    int  block_type = 0;
    bool mixed_block = false;
    int  table_select[3] = {0, 0, 0};
    int  subblock_gain[3] = {0, 0, 0};
    int  region0_count = 0;
    int  region1_count = 0;
    bool preflag = false;
    bool scalefac_scale = false;
    bool count1_table_b = false;
};

struct SideInfo {
    int         main_data_begin = 0;
    bool        scfsi[2][4] = {};
    GranuleInfo gr[2][2];
};

bool parse_side_info(const uint8_t* p, const FrameHeader& h, SideInfo& si) {
    BitReader r(p, 32, 0, 32 * 8);
    const bool lsf = !h.mpeg1;
    const int nch = h.channels();
    if (lsf) {
        si.main_data_begin = (int)r.read(8);
        r.read(nch == 1 ? 1 : 2);
    } else {
        si.main_data_begin = (int)r.read(9);
        r.read(nch == 1 ? 5 : 3);
        for (int ch = 0; ch < nch; ++ch)
            for (int g = 0; g < 4; ++g) si.scfsi[ch][g] = r.bit();
    }
    const int ngr = lsf ? 1 : 2;
    for (int gr = 0; gr < ngr; ++gr) {
        for (int ch = 0; ch < nch; ++ch) {
            GranuleInfo& g = si.gr[gr][ch];
            g.part2_3_length = (int)r.read(12);
            g.big_values = (int)r.read(9);
            g.global_gain = (int)r.read(8);
            g.scalefac_compress = (int)r.read(lsf ? 9 : 4);
            g.window_switching = r.bit();
            if (g.big_values > 288) return false;
            if (g.window_switching) {
                g.block_type = (int)r.read(2);
                if (g.block_type == 0) return false;
                g.mixed_block = r.bit();
                for (int t = 0; t < 2; ++t) g.table_select[t] = (int)r.read(5);
                for (int w = 0; w < 3; ++w) g.subblock_gain[w] = (int)r.read(3);
                g.region0_count = (g.block_type == 2 && !g.mixed_block) ? 8 : 7;
                g.region1_count = 36;
            } else {
                for (int t = 0; t < 3; ++t) g.table_select[t] = (int)r.read(5);
                g.region0_count = (int)r.read(4);
                g.region1_count = (int)r.read(3);
            }
            if (lsf) {
                const bool intensity_right =
                    ch == 1 && h.mode == 1 && (h.mode_ext & 1) == 1;
                g.preflag = !intensity_right && g.scalefac_compress >= 500;
            } else {
                g.preflag = r.bit();
            }
            g.scalefac_scale = r.bit();
            g.count1_table_b = r.bit();
            for (int t = 0; t < 3; ++t) {
                if (g.table_select[t] == 4 || g.table_select[t] == 14)
                    return false;
            }
            if (r.failed()) return false;
        }
    }
    return true;
}

// ---- scalefactor ----------------------------------------------------------
struct Scalefactors {
    uint8_t l[22] = {};
    uint8_t s[13][3] = {};
    uint8_t max_l[22] = {};
    uint8_t max_s[13] = {};
};

void read_scalefactors_mpeg1(BitReader& r, const GranuleInfo& gi,
                             const bool scfsi[4], int gr,
                             const Scalefactors& prev, Scalefactors& sf) {
    const int slen1 = mp3_tables::kSlen[gi.scalefac_compress][0];
    const int slen2 = mp3_tables::kSlen[gi.scalefac_compress][1];
    if (gi.block_type == 2) {
        if (gi.mixed_block) {
            for (int b = 0; b < 8; ++b) sf.l[b] = (uint8_t)r.read(slen1);
            for (int b = 3; b < 6; ++b)
                for (int w = 0; w < 3; ++w) sf.s[b][w] = (uint8_t)r.read(slen1);
        } else {
            for (int b = 0; b < 6; ++b)
                for (int w = 0; w < 3; ++w) sf.s[b][w] = (uint8_t)r.read(slen1);
        }
        for (int b = 6; b < 12; ++b)
            for (int w = 0; w < 3; ++w) sf.s[b][w] = (uint8_t)r.read(slen2);
    } else {
        static const int kGroups[4][2] = {{0, 6}, {6, 11}, {11, 16}, {16, 21}};
        for (int g = 0; g < 4; ++g) {
            const int len = g < 2 ? slen1 : slen2;
            for (int b = kGroups[g][0]; b < kGroups[g][1]; ++b) {
                if (gr == 1 && scfsi[g])
                    sf.l[b] = prev.l[b];
                else
                    sf.l[b] = (uint8_t)r.read(len);
            }
        }
    }
}

void read_scalefactors_lsf(BitReader& r, const GranuleInfo& gi,
                           bool intensity_right, Scalefactors& sf) {
    const int sfc = gi.scalefac_compress;
    int slen[4] = {0, 0, 0, 0};
    int row = 0;
    if (!intensity_right) {
        if (sfc < 400) {
            slen[0] = (sfc >> 4) / 5; slen[1] = (sfc >> 4) % 5;
            slen[2] = (sfc % 16) >> 2; slen[3] = sfc % 4;
            row = 0;
        } else if (sfc < 500) {
            const int s = sfc - 400;
            slen[0] = (s >> 2) / 5; slen[1] = (s >> 2) % 5;
            slen[2] = s % 4; slen[3] = 0;
            row = 1;
        } else {
            const int s = sfc - 500;
            slen[0] = s / 3; slen[1] = s % 3; slen[2] = 0; slen[3] = 0;
            row = 2;
        }
    } else {
        const int s = sfc >> 1;
        if (s < 180) {
            slen[0] = s / 36; slen[1] = (s % 36) / 6;
            slen[2] = (s % 36) % 6; slen[3] = 0;
            row = 3;
        } else if (s < 244) {
            const int t = s - 180;
            slen[0] = (t % 64) >> 4; slen[1] = (t % 16) >> 2;
            slen[2] = t % 4; slen[3] = 0;
            row = 4;
        } else {
            const int t = s - 244;
            slen[0] = t / 3; slen[1] = t % 3; slen[2] = 0; slen[3] = 0;
            row = 5;
        }
    }
    const int block_index = gi.block_type == 2 ? (gi.mixed_block ? 2 : 1) : 0;
    const uint8_t* counts = mp3_tables::kNrOfSfb[row][block_index];

    uint8_t vals[40] = {};
    uint8_t maxs[40] = {};
    int n = 0;
    for (int g = 0; g < 4; ++g) {
        const int len = slen[g];
        const int mx = len == 0 ? 0 : (1 << len) - 1;
        for (int k = 0; k < counts[g]; ++k) {
            vals[n] = (uint8_t)r.read(len);
            maxs[n] = (uint8_t)mx;
            ++n;
        }
    }
    int idx = 0;
    auto next = [&](uint8_t& v, uint8_t& m) {
        if (idx < n) { v = vals[idx]; m = maxs[idx]; } else { v = 0; m = 0; }
        ++idx;
    };
    if (block_index == 0) {
        for (int b = 0; b < 21; ++b) next(sf.l[b], sf.max_l[b]);
    } else if (block_index == 1) {
        for (int b = 0; b < 12; ++b)
            for (int w = 0; w < 3; ++w) {
                next(sf.s[b][w], sf.max_s[b]);
            }
    } else {
        for (int b = 0; b < 6; ++b) next(sf.l[b], sf.max_l[b]);
        for (int b = 3; b < 12; ++b)
            for (int w = 0; w < 3; ++w) {
                next(sf.s[b][w], sf.max_s[b]);
            }
    }
    sf.max_l[21] = sf.max_l[20];
    sf.max_s[12] = sf.max_s[11];
}

// ---- 频带边界工具 ---------------------------------------------------------
int mixed_long_bands(int rate) {
    int n = 0;
    while (n < 22 && mp3_tables::kSfbLong[rate][n + 1] <= 36) ++n;
    return n;
}

int mixed_first_short(int rate) {
    for (int b = 0; b < 13; ++b)
        if (3 * mp3_tables::kSfbShort[rate][b] >= 36) return b;
    return 3;
}

void region_bounds(const GranuleInfo& gi, int rate, int& r1, int& r2) {
    if (gi.window_switching) {
        r1 = (gi.block_type == 2 && !gi.mixed_block)
                 ? 3 * (int)mp3_tables::kSfbShort[rate][3]
                 : (int)mp3_tables::kSfbLong[rate][8];
        r2 = 576;
    } else {
        const int a = std::min(gi.region0_count + 1, 22);
        const int b = std::min(gi.region0_count + gi.region1_count + 2, 22);
        r1 = mp3_tables::kSfbLong[rate][a];
        r2 = mp3_tables::kSfbLong[rate][b];
    }
}

// ---- Huffman 解码 ---------------------------------------------------------
// 解 pairs 区域到 out[0..n)，返回是否成功。
bool decode_pairs(BitReader& r, int table_select, int* out, int n,
                  const HuffTables& ht) {
    if (n <= 0) return true;
    const TableInfo info = mp3_tables::kTableInfo[table_select];
    if (info.base == 255) return false;
    if (info.base == 0) {
        for (int i = 0; i < n; ++i) out[i] = 0;
        return true;
    }
    const HuffTree& tree = ht.pair[table_select];
    for (int i = 0; i < n; i += 2) {
        const int sym = tree.decode(r);
        if (sym < 0) return false;
        const HuffEntry& e = tree.entries[sym];
        int x = e.x;
        int y = e.y;
        if (info.linbits > 0 && x == 15) x += (int)r.read(info.linbits);
        if (x != 0 && r.bit()) x = -x;
        if (info.linbits > 0 && y == 15) y += (int)r.read(info.linbits);
        if (y != 0 && r.bit()) y = -y;
        out[i] = x;
        if (i + 1 < n) out[i + 1] = y;
        if (r.failed()) return false;
    }
    return true;
}

// 解一个 count1 四元组到 q[4]。
bool decode_quad(BitReader& r, bool table_b, const HuffTables& ht, int q[4]) {
    const HuffTree& tree = table_b ? ht.quad_b : ht.quad_a;
    const int sym = tree.decode(r);
    if (sym < 0) return false;
    const uint8_t mask = tree.entries[sym].x;
    for (int s = 0; s < 4; ++s) {
        if (mask & (8u >> s)) {
            q[s] = r.bit() ? -1 : 1;
        } else {
            q[s] = 0;
        }
    }
    return !r.failed();
}

// ---- 反量化 / 立体声 / 重排 / IMDCT ----------------------------------------

double pow43(int v) {
    static const std::vector<double> table = [] {
        std::vector<double> t(8207);
        for (int i = 0; i < 8207; ++i) t[(size_t)i] = std::pow((double)i, 4.0 / 3.0);
        return t;
    }();
    const int m = v < 0 ? -v : v;
    const double a = m < 8207 ? table[(size_t)m] : std::pow((double)m, 4.0 / 3.0);
    return v < 0 ? -a : a;
}

struct ScalefactorState {
    int  shift = 1;   // 2*sfm：scalefac_scale ? 2 : 1
    int  gg = 0;      // global_gain - 210
};

void requantise(const int* is, int nonzero, const GranuleInfo& gi,
                const Scalefactors& sf, int rate, double* xr) {
    std::fill(xr, xr + 576, 0.0);
    const int shift = gi.scalefac_scale ? 2 : 1;
    const int gg = gi.global_gain - 210;
    const int long_end = gi.block_type == 2
                             ? (gi.mixed_block ? mixed_long_bands(rate) : 0)
                             : 22;
    for (int b = 0; b < long_end; ++b) {
        const int lo = mp3_tables::kSfbLong[rate][b];
        const int hi = std::min<int>(mp3_tables::kSfbLong[rate][b + 1], nonzero);
        if (lo >= hi) continue;
        const int pre = gi.preflag ? (int)mp3_tables::kPretab[b] : 0;
        const int q = gg - 2 * shift * ((int)sf.l[b] + pre);
        const double g = std::exp2(0.25 * q);
        for (int i = lo; i < hi; ++i) xr[i] = pow43(is[i]) * g;
    }
    if (gi.block_type != 2) return;
    const int first = gi.mixed_block ? mixed_first_short(rate) : 0;
    int i = gi.mixed_block ? (int)mp3_tables::kSfbLong[rate][long_end] : 0;
    for (int b = first; b < 13; ++b) {
        const int width = mp3_tables::kSfbShort[rate][b + 1] -
                          mp3_tables::kSfbShort[rate][b];
        for (int w = 0; w < 3; ++w) {
            const int q = gg - 8 * gi.subblock_gain[w] -
                          2 * shift * (int)sf.s[b][w];
            const double g = std::exp2(0.25 * q);
            for (int j = 0; j < width; ++j) {
                if (i < nonzero && i < 576) xr[i] = pow43(is[i]) * g;
                ++i;
            }
        }
    }
}

// 联合立体声：先 intensity（覆盖右声道派生），再 M/S。
void stereo_process(double xr[2][576], const int nonzero[2],
                    const GranuleInfo gi[2], const Scalefactors sf[2],
                    const FrameHeader& h, int rate) {
    const bool ms = (h.mode_ext & 2) != 0;
    const bool intensity = (h.mode_ext & 1) != 0;
    const bool lsf = !h.mpeg1;

    uint8_t is_on[576] = {};
    double  is_kl[576] = {};
    double  is_kr[576] = {};

    auto k_at = [&](int pos, int maxv, double* kl, double* kr) -> bool {
        if (lsf) {
            if (pos == maxv) return false;
            const double io =
                (gi[1].scalefac_compress & 1) ? std::sqrt(0.5)
                                              : std::sqrt(std::sqrt(0.5));
            if (pos == 0) { *kl = 1.0; *kr = 1.0; }
            else if (pos & 1) { *kl = std::pow(io, (pos + 1) / 2); *kr = 1.0; }
            else { *kl = 1.0; *kr = std::pow(io, pos / 2); }
            return true;
        }
        if (pos >= 7) return false;
        if (pos == 6) { *kl = 1.0; *kr = 0.0; return true; }
        const double ratio = std::tan(pos * kPi / 12.0);
        *kl = ratio / (1.0 + ratio);
        *kr = 1.0 / (1.0 + ratio);
        return true;
    };

    if (intensity) {
        const GranuleInfo& rg = gi[1];
        const Scalefactors& rsf = sf[1];
        if (rg.block_type == 2) {
            const int first = rg.mixed_block ? mixed_first_short(rate) : 0;
            int start = rg.mixed_block
                            ? (int)mp3_tables::kSfbLong[rate][mixed_long_bands(rate)]
                            : 0;
            int pos[13][3] = {};
            for (int b = first; b < 13; ++b) {
                const int width = mp3_tables::kSfbShort[rate][b + 1] -
                                  mp3_tables::kSfbShort[rate][b];
                for (int w = 0; w < 3; ++w) {
                    pos[b][w] = start;
                    start += width;
                }
            }
            bool any_short_nonzero = false;
            for (int w = 0; w < 3; ++w) {
                int last = -1;
                for (int b = first; b < 13; ++b) {
                    const int width = mp3_tables::kSfbShort[rate][b + 1] -
                                      mp3_tables::kSfbShort[rate][b];
                    const int p = pos[b][w];
                    bool nz = false;
                    for (int l = p; l < std::min(p + width, 576); ++l)
                        if (xr[1][l] != 0.0) nz = true;
                    if (nz) last = b;
                }
                any_short_nonzero |= last >= 0;
                const int from = last >= 0 ? last + 1 : first;
                for (int b = from; b < 13; ++b) {
                    const int width = mp3_tables::kSfbShort[rate][b + 1] -
                                      mp3_tables::kSfbShort[rate][b];
                    double kl = 1.0, kr = 1.0;
                    bool on = false;
                    if (b == 12) {
                        if (from <= 11)
                            on = k_at(rsf.s[11][w], rsf.max_s[11], &kl, &kr);
                        else
                            on = k_at(0, 255, &kl, &kr);
                    } else {
                        on = k_at(rsf.s[b][w], rsf.max_s[b], &kl, &kr);
                    }
                    if (!on) continue;
                    const int p = pos[b][w];
                    for (int l = p; l < std::min(p + width, 576); ++l) {
                        is_on[l] = 1;
                        is_kl[l] = kl;
                        is_kr[l] = kr;
                    }
                }
            }
            if (rg.mixed_block && !any_short_nonzero) {
                const int long_bands = mixed_long_bands(rate);
                const int nz = std::min<int>(nonzero[1],
                                             mp3_tables::kSfbLong[rate][long_bands]);
                int from = long_bands;
                for (int b = 0; b < long_bands; ++b)
                    if ((int)mp3_tables::kSfbLong[rate][b] >= nz) { from = b; break; }
                for (int b = from; b < long_bands; ++b) {
                    double kl = 1.0, kr = 1.0;
                    if (!k_at(rsf.l[b], rsf.max_l[b], &kl, &kr)) continue;
                    for (int l = mp3_tables::kSfbLong[rate][b];
                         l < mp3_tables::kSfbLong[rate][b + 1]; ++l) {
                        is_on[l] = 1;
                        is_kl[l] = kl;
                        is_kr[l] = kr;
                    }
                }
            }
        } else {
            const int nz = nonzero[1];
            int from = 22;
            for (int b = 0; b < 22; ++b)
                if ((int)mp3_tables::kSfbLong[rate][b] >= nz) { from = b; break; }
            for (int b = from; b < 22; ++b) {
                double kl = 1.0, kr = 1.0;
                bool on = false;
                if (b == 21) {
                    if (from <= 20)
                        on = k_at(rsf.l[20], rsf.max_l[20], &kl, &kr);
                    else
                        on = k_at(0, 255, &kl, &kr);
                } else {
                    on = k_at(rsf.l[b], rsf.max_l[b], &kl, &kr);
                }
                if (!on) continue;
                for (int l = mp3_tables::kSfbLong[rate][b];
                     l < mp3_tables::kSfbLong[rate][b + 1]; ++l) {
                    is_on[l] = 1;
                    is_kl[l] = kl;
                    is_kr[l] = kr;
                }
            }
        }
    }

    for (int i = 0; i < 576; ++i) {
        if (is_on[i]) {
            const double x = xr[0][i];
            xr[0][i] = x * is_kl[i];
            xr[1][i] = x * is_kr[i];
        } else if (ms) {
            const double m = xr[0][i];
            const double s = xr[1][i];
            xr[0][i] = (m + s) * kInvSqrt2;
            xr[1][i] = (m - s) * kInvSqrt2;
        }
    }
}

void reorder_short(double* x, bool mixed, int rate) {
    double src[576];
    std::memcpy(src, x, sizeof(src));
    const int first = mixed ? mixed_first_short(rate) : 0;
    int i = mixed ? (int)mp3_tables::kSfbLong[rate][mixed_long_bands(rate)] : 0;
    for (int b = first; b < 13; ++b) {
        const int lo = mp3_tables::kSfbShort[rate][b];
        const int width = (int)mp3_tables::kSfbShort[rate][b + 1] - lo;
        for (int w = 0; w < 3; ++w) {
            for (int j = 0; j < width; ++j) {
                const int f = lo + j;
                const int dest = (f / 6) * 18 + w * 6 + f % 6;
                if (i < 576 && dest < 576) x[dest] = src[i];
                ++i;
            }
        }
    }
}

void antialias(double* x, int bounds) {
    static const double kCi[8] = {-0.6, -0.535, -0.33, -0.185,
                                  -0.095, -0.041, -0.0142, -0.0037};
    double cs[8], ca[8];
    for (int i = 0; i < 8; ++i) {
        const double inv = 1.0 / std::sqrt(1.0 + kCi[i] * kCi[i]);
        cs[i] = inv;
        ca[i] = kCi[i] * inv;
    }
    for (int sb = 1; sb <= bounds; ++sb) {
        for (int i = 0; i < 8; ++i) {
            const double bu = x[18 * sb - 1 - i];
            const double bd = x[18 * sb + i];
            x[18 * sb - 1 - i] = bu * cs[i] - bd * ca[i];
            x[18 * sb + i] = bd * cs[i] + bu * ca[i];
        }
    }
}

// ---- IMDCT 表 -------------------------------------------------------------
struct ImdctTables {
    double cos36[36][18];
    double cos12[12][6];
    double win[4][36];
    double win_short[12];

    ImdctTables() {
        for (int i = 0; i < 36; ++i)
            for (int k = 0; k < 18; ++k)
                cos36[i][k] = std::cos(kPi / 72.0 * (2 * i + 1 + 18) * (2 * k + 1));
        for (int i = 0; i < 12; ++i)
            for (int k = 0; k < 6; ++k)
                cos12[i][k] = std::cos(kPi / 24.0 * (2 * i + 1 + 6) * (2 * k + 1));
        for (int i = 0; i < 36; ++i) {
            win[0][i] = std::sin(kPi / 36.0 * (i + 0.5));
            if (i <= 17)
                win[1][i] = std::sin(kPi / 36.0 * (i + 0.5));
            else if (i <= 23)
                win[1][i] = 1.0;
            else if (i <= 29)
                win[1][i] = std::sin(kPi / 12.0 * (i - 18 + 0.5));
            else
                win[1][i] = 0.0;

            if (i <= 5)
                win[3][i] = 0.0;
            else if (i <= 11)
                win[3][i] = std::sin(kPi / 12.0 * (i - 6 + 0.5));
            else if (i <= 17)
                win[3][i] = 1.0;
            else
                win[3][i] = std::sin(kPi / 36.0 * (i + 0.5));
        }
        for (int i = 0; i < 12; ++i)
            win_short[i] = std::sin(kPi / 12.0 * (i + 0.5));
    }
};

const ImdctTables& imdct_tables() {
    static const ImdctTables t;
    return t;
}

void imdct(const double* x, int block_type, double out[36]) {
    const ImdctTables& t = imdct_tables();
    if (block_type == 2) {
        for (int i = 0; i < 36; ++i) out[i] = 0.0;
        for (int w = 0; w < 3; ++w) {
            const double* xs = x + w * 6;
            for (int i = 0; i < 12; ++i) {
                double s = 0.0;
                for (int k = 0; k < 6; ++k) s += t.cos12[i][k] * xs[k];
                out[6 + 6 * w + i] += s * t.win_short[i];
            }
        }
    } else {
        const double* win = t.win[block_type & 3];
        for (int i = 0; i < 36; ++i) {
            double s = 0.0;
            for (int k = 0; k < 18; ++k) s += t.cos36[i][k] * x[k];
            out[i] = s * win[i];
        }
    }
}

// ---- 多相合成滤波 ---------------------------------------------------------
struct Synth {
    double v[1024] = {};
    bool   inited = false;

    // 24 个声道状态 × 预计算矩阵
    static const std::vector<double>& cos_matrix() {
        // 33 行（i=16..48）× 32 列
        static const std::vector<double> m = [] {
            std::vector<double> v(33 * 32);
            for (int r = 0; r < 33; ++r)
                for (int k = 0; k < 32; ++k)
                    v[(size_t)(r * 32 + k)] =
                        std::cos((16 + (r + 16)) * (2 * k + 1) * kPi / 64.0);
            return v;
        }();
        return m;
    }

    void run(const float s[32], double pcm[32]) {
        for (int i = 1023; i >= 64; --i) v[i] = v[i - 64];
        const auto& m = cos_matrix();
        double mid[33];
        for (int r = 0; r < 33; ++r) {
            double acc = 0.0;
            const double* row = &m[(size_t)r * 32];
            for (int k = 0; k < 32; ++k) acc += row[k] * (double)s[k];
            mid[r] = acc;
        }
        for (int i = 0; i < 64; ++i) {
            if (i <= 15)
                v[i] = -mid[16 - i];
            else if (i <= 48)
                v[i] = mid[i - 16];
            else
                v[i] = mid[80 - i];
        }
        double acc[32] = {};
        for (int i = 0; i < 8; ++i) {
            const int da = 64 * i;
            const int db = 64 * i + 32;
            for (int j = 0; j < 32; ++j) {
                acc[j] += v[128 * i + j] * mp3_tables::kSynthesisWindow[da + j] +
                          v[128 * i + 96 + j] * mp3_tables::kSynthesisWindow[db + j];
            }
        }
        for (int j = 0; j < 32; ++j) pcm[j] = acc[j];
    }
};

} // namespace

bool decode_mp3(const uint8_t* data, size_t n, int target_rate, Audio& out,
                std::string* err) {
    // ---- 跳过 ID3v2 ---------------------------------------------------------
    size_t pos = 0;
    while (pos + 10 <= n && std::memcmp(data + pos, "ID3", 3) == 0) {
        const size_t sz = ((size_t)(data[pos + 6] & 0x7F) << 21) |
                          ((size_t)(data[pos + 7] & 0x7F) << 14) |
                          ((size_t)(data[pos + 8] & 0x7F) << 7) |
                          ((size_t)(data[pos + 9] & 0x7F));
        pos += 10 + sz;
        if (data[pos - 10 + 5] & 0x10) pos += 10;   // footer
        if (pos > n) break;
    }

    // ---- 找第一个合法帧 -------------------------------------------------------
    FrameHeader hdr;
    bool found = false;
    while (pos + 4 <= n) {
        if (parse_header(data + pos, hdr) &&
            (pos + (size_t)hdr.frame_bytes <= n)) {
            found = true;
            break;
        }
        ++pos;
    }
    if (!found) {
        if (err) *err = "mp3: no valid Layer III frame found";
        return false;
    }

    const HuffTables& ht = huff_tables();
    std::vector<uint8_t> reservoir;   // 主数据历史（最多 511 字节）
    std::vector<float>   mono;
    const int src_rate = hdr.sample_rate;
    const size_t max_samples = (size_t)src_rate * limits::kMaxAudioSeconds;

    // 每声道状态
    double overlap[2][32][18] = {};
    Synth synths[2];
    Scalefactors prev_sf[2];

    while (pos + 4 <= n) {
        if (!parse_header(data + pos, hdr)) { ++pos; continue; }
        if (pos + (size_t)hdr.frame_bytes > n) break;

        const uint8_t* frame = data + pos;
        const int frame_bytes = hdr.frame_bytes;
        pos += (size_t)frame_bytes;

        const int nch = hdr.channels();
        const int ngr = hdr.mpeg1 ? 2 : 1;
        const bool lsf = !hdr.mpeg1;
        const int si_start = hdr.crc ? 6 : 4;
        const int si_len = lsf ? (nch == 1 ? 9 : 17) : (nch == 1 ? 17 : 32);
        if (si_start + si_len > frame_bytes) continue;

        SideInfo si;
        if (!parse_side_info(frame + si_start, hdr, si)) continue;

        const size_t main_off = (size_t)(si_start + si_len);
        const size_t main_len = (size_t)frame_bytes - main_off;

        // 组装本帧主数据：reservoir 尾部 main_data_begin 字节 + 本帧主数据
        std::vector<uint8_t> maindata;
        const size_t have = reservoir.size();
        const bool reserv_ok = (size_t)si.main_data_begin <= have;
        if (reserv_ok && si.main_data_begin > 0) {
            maindata.insert(maindata.end(),
                            reservoir.begin() + (ptrdiff_t)(have - (size_t)si.main_data_begin),
                            reservoir.end());
        }
        maindata.insert(maindata.end(), frame + main_off, frame + main_off + main_len);

        reservoir.insert(reservoir.end(), frame + main_off, frame + main_off + main_len);
        if (reservoir.size() > 511)
            reservoir.erase(reservoir.begin(),
                            reservoir.begin() + (ptrdiff_t)(reservoir.size() - 511));

        const int rate = hdr.rate_row();
        double subband[2][2][18][32] = {};   // [gr][ch][slot][subband]

        if (reserv_ok) {
            size_t bitpos = 0;
            for (int gr = 0; gr < ngr; ++gr) {
                double xr[2][576] = {};
                int    nonzero[2] = {0, 0};
                Scalefactors sf[2];
                for (int ch = 0; ch < nch; ++ch) {
                    const GranuleInfo& gi = si.gr[gr][ch];
                    const size_t end = bitpos + (size_t)gi.part2_3_length;
                    if (end > maindata.size() * 8) { bitpos = end; continue; }
                    BitReader r(maindata.data(), maindata.size(), bitpos, end);

                    const bool intensity_right =
                        ch == 1 && hdr.mode == 1 && (hdr.mode_ext & 1) == 1;
                    if (lsf) {
                        read_scalefactors_lsf(r, gi, intensity_right, sf[ch]);
                    } else {
                        read_scalefactors_mpeg1(r, gi, si.scfsi[ch], gr,
                                                prev_sf[ch], sf[ch]);
                        prev_sf[ch] = sf[ch];
                    }
                    int is[576] = {};
                    const int big = std::min(gi.big_values * 2, 576);
                    int r1 = 0, r2 = 0;
                    region_bounds(gi, rate, r1, r2);
                    r1 = std::min(r1, big);
                    r2 = std::min(std::max(r2, r1), big);
                    if (!decode_pairs(r, gi.table_select[0], is, r1, ht) ||
                        !decode_pairs(r, gi.table_select[1], is + r1, r2 - r1, ht) ||
                        !decode_pairs(r, gi.table_select[2], is + r2, big - r2, ht)) {
                        // 损坏：视为全零
                        std::fill(is, is + 576, 0);
                    }
                    int i = big;
                    while (i + 4 <= 576 && r.remaining() > 0) {
                        int q[4];
                        if (!decode_quad(r, gi.count1_table_b, ht, q)) {
                            r.skip(r.remaining());
                            break;
                        }
                        for (int s = 0; s < 4; ++s) is[i + s] = q[s];
                        i += 4;
                    }
                    int nz = i;
                    while (nz > 0 && is[nz - 1] == 0) --nz;
                    nonzero[ch] = nz;
                    requantise(is, nz, gi, sf[ch], rate, xr[ch]);
                    bitpos = end;
                }

                if (hdr.mode == 1 && nch == 2)
                    stereo_process(xr, nonzero, si.gr[gr], sf, hdr, rate);

                for (int ch = 0; ch < nch; ++ch) {
                    const GranuleInfo& gi = si.gr[gr][ch];
                    double* x = xr[ch];
                    if (gi.block_type == 2)
                        reorder_short(x, gi.mixed_block, rate);
                    const int bounds = gi.block_type != 2
                                           ? 31
                                           : (gi.mixed_block ? 1 : 0);
                    antialias(x, bounds);

                    for (int sb = 0; sb < 32; ++sb) {
                        const int bt = (gi.mixed_block && sb < 2)
                                           ? 0
                                           : gi.block_type;
                        double y[36];
                        imdct(x + sb * 18, bt, y);
                        double* ov = overlap[ch][sb];
                        for (int i = 0; i < 18; ++i) {
                            double val = y[i] + ov[i];
                            ov[i] = y[18 + i];
                            if ((sb & 1) && (i & 1)) val = -val;
                            subband[gr][ch][i][sb] = val;
                        }
                    }
                }
            }
        }

        // 合成滤波：逐 slot（每 granule 18 个）输出 32 采样
        const int nslots = ngr * 18;
        for (int slot = 0; slot < nslots; ++slot) {
            const int gr = slot / 18;
            const int t = slot % 18;
            double acc[32] = {};
            for (int ch = 0; ch < nch; ++ch) {
                float sb[32];
                for (int k = 0; k < 32; ++k)
                    sb[k] = (float)subband[gr][ch][t][k];
                double pcm[32];
                synths[ch].run(sb, pcm);
                for (int j = 0; j < 32; ++j) acc[j] += pcm[j];
            }
            const double inv_ch = 1.0 / (double)nch;
            for (int j = 0; j < 32; ++j)
                mono.push_back((float)(acc[j] * inv_ch));
            if (mono.size() >= max_samples) break;
        }
        if (mono.size() >= max_samples) break;
    }

    if (mono.empty()) {
        if (err) *err = "mp3: no decodable frames";
        return false;
    }

    out.sample_rate = src_rate;
    out.pcm_mono = std::move(mono);
    if (target_rate > 0 && out.sample_rate != target_rate) {
        std::vector<float> resampled;
        resample_pcm(out.pcm_mono, out.sample_rate, target_rate, resampled);
        out.pcm_mono = std::move(resampled);
        out.sample_rate = target_rate;
    }
    return true;
}

} // namespace lhm::media
