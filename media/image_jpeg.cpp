// JPEG 解码（baseline SOF0 + progressive SOF2，ISO/IEC 10918-1 / ITU T.81）。
//
// 支持：
//   - SOF0（baseline 顺序 DCT）/ SOF2（progressive 逐次逼近，DC/AC 多扫描）：
//     1（灰度）/ 3（YCbCr）分量，任意 2x1/1x2/2x2/
//     4x1 等采样因子组合（通用 upsample：水平/垂直复制，兼容 420/422）
//   - DQT（任意 precision 0；多表）、DHT（多表）、SOS 多扫描段、RSTn 重启标记
//   - 无损（SOF3）/ 算术编码 / 差分（SOF5-15）显式报错
//
// 实现要点：
//   - Huffman 解码逐位（正确性优先；图像量级 < 4K 时性能够用）
//   - IDCT 用分离 1D float DCT（8 点），量化后直接重建
//   - 色度上采样：采样格内最近邻复制（422/420 下与主流解码器
//     有 <=1 LSB 级差异，视觉无损）
//   - YCbCr -> RGB：ITU-R BT.601 全范围（JPEG 标准）
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "media/limits.h"
#include "media/media.h"

namespace lhm::media {
namespace {

constexpr int kDCTBlockSize = 8;

// ---------------- 位读取器（MSB-first，JPEG 语义）------------------------
struct JBitReader {
    const uint8_t* p;
    size_t         n;
    size_t         byte = 0;
    int            bit  = 0;    // 已消费位数（0..7，从 MSB 起）
    bool           eof  = false;

    JBitReader(const uint8_t* data, size_t size) : p(data), n(size) {}

    // 读 1 位；0xFF00 填充处理；越界返回 0（并置 eof，由长度校验兜底）
    int bit_read() {
        if (bit == 0) {
            if (byte >= n) { eof = true; return 0; }
            cur_ = p[byte++];
            if (cur_ == 0xFF) {
                if (byte >= n) { eof = true; return 0; }
                if (p[byte] == 0x00) { ++byte; }
                else {
                    // RSTn / EOI 等标记：解码长度由 MCU 计数校验，
                    // 这里停在标记前
                    --byte;
                    eof = true;
                    return 0;
                }
            }
        }
        const int b = (cur_ >> (7 - bit)) & 1;
        bit          = (bit + 1) & 7;
        return b;
    }
    // 读 k 位 MSB-first
    int read(int k) {
        int v = 0;
        for (int i = 0; i < k; ++i) v = (v << 1) | bit_read();
        return v;
    }
    // 跳到字节边界（RSTn 后对齐）
    void align() { bit = 0; }

private:
    uint8_t cur_ = 0;
};

// ---------------- Huffman 表（JPEG canonical：BITS/HUFFVAL）--------------
struct JHuff {
    uint8_t           bits[17] = {};   // bits[i]：长度 i 的码字数
    std::vector<uint8_t> vals;
    // 解码加速：逐位匹配（mincode/maxcode/valptr 传统实现）
    int mincode[17], maxcode[17], valptr[17];
    bool ready = false;

    void build() {
        int code = 0, k = 0;
        for (int len = 1; len <= 16; ++len) {
            valptr[len]   = k;
            mincode[len]  = code;
            code         += bits[len];
            k            += bits[len];
            maxcode[len]  = code - 1;
            code         <<= 1;
        }
        ready = true;
    }

    // 解码一个符号；eof 时返回 -1
    int decode(JBitReader& br) const {
        int code = 0;
        for (int len = 1; len <= 16; ++len) {
            code = (code << 1) | br.bit_read();
            if (br.eof) return -1;
            if (code <= maxcode[len]) {
                const int idx = valptr[len] + code - mincode[len];
                return idx < (int)vals.size() ? vals[idx] : -1;
            }
        }
        return -1;
    }
};

// ---------------- 分量与扫描状态 -----------------------------------------
struct JComponent {
    int id = 0, hs = 1, vs = 1;     // 采样因子
    int tq = 0, td = 0, ta = 0;     // 量化表 / DC 表 / AC 表
    int dc_pred = 0;
    // 频域系数缓冲（对齐到 MCU 网格）
    int bw = 0, bh = 0;             // 以块为单位的宽度/高度（已含对齐）
    std::vector<int16_t> coeffs;    // (bw*bh*64) zigzag 序
    // 空域重建（对齐块）
    std::vector<uint8_t> pix;       // (bw*8 * bh*8)
};

struct JpegState {
    int w = 0, h = 0;
    int ncomp = 0;
    JComponent comp[3];
    // 必须值初始化：缺 DQT 的帧会按 tq 直接取表，未初始化时会把栈上
    // 残留当成量化表算像素（结果错误且不确定）。
    uint16_t qtab[4][64] = {};
    bool     qtab_defined[4] = {};
    JHuff      huff_dc[4], huff_ac[4];
    int        restart_interval = 0;
    bool       progressive = false;   // SOF2
};

// zigzag 序 -> 自然序
constexpr int kZigZag[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63};

// ---------------- 1D IDCT 基（分离行列 float IDCT）-----------------------
void idct_1d(const float* in, float* out) {
    // 标准 8 点 IDCT-II：out[x] = 0.5 * Σ C(u) in[u] cos((2x+1)uπ/16)
    for (int x = 0; x < 8; ++x) {
        float s = in[0] * 0.7071067811865476f;   // C(0) = sqrt(0.5)
        for (int u = 1; u < 8; ++u) {
            const float c = std::cos((2 * x + 1) * u *
                                     3.14159265358979323846f / 16.f);
            s += in[u] * c;
        }
        out[x] = s * 0.5f;
    }
}

// 8x8 块 IDCT：`nat` 是**自然序**的已去量化系数（float，无电平移位），
// 输出 [0,255] 空域像素。
void idct_block(const float* nat, uint8_t* dst, int stride) {
    float cols[64];   // 逐列 IDCT 结果
    for (int x = 0; x < 8; ++x) {
        float in[8], out[8];
        for (int u = 0; u < 8; ++u) in[u] = nat[u * 8 + x];
        idct_1d(in, out);
        for (int u = 0; u < 8; ++u) cols[u * 8 + x] = out[u];
    }
    for (int y = 0; y < 8; ++y) {
        float in[8], out[8];
        std::memcpy(in, cols + y * 8, sizeof(float) * 8);
        idct_1d(in, out);
        for (int x = 0; x < 8; ++x) {
            const int v = (int)std::lround(out[x] + 128.f);
            dst[y * stride + x] = (uint8_t)std::min(255, std::max(0, v));
        }
    }
}

// ---------------- 一块的 Huffman 解码（baseline 顺序）--------------------
// 输出**原始**（未去量化）zigzag 系数；去量化在重建时用 float 做，
// 避免 int16 溢出（量化值 x 系数最大可达 ±52 万）。
// 返回 false：流截断 / 非法码。
bool decode_block(JBitReader& br, const JHuff& dc, const JHuff& ac,
                  int& dc_pred, int16_t* out_zz) {
    std::memset(out_zz, 0, 64 * sizeof(int16_t));
    const int t = dc.decode(br);
    if (t < 0 || t > 15) return false;
    int diff = 0;
    if (t > 0) {
        diff = br.read(t);
        if (br.eof) return false;
        if (diff < (1 << (t - 1))) diff -= (1 << t) - 1;   // 负数扩展
    }
    dc_pred += diff;
    out_zz[0] = (int16_t)dc_pred;
    int k = 1;
    while (k < 64) {
        const int rs = ac.decode(br);
        if (rs < 0) return false;
        const int r = rs >> 4, s = rs & 15;
        if (s == 0) {
            if (r == 15) { k += 16; continue; }   // ZRL
            break;                               // EOB
        }
        k += r;
        if (k > 63) return false;
        int v = br.read(s);
        if (br.eof) return false;
        if (v < (1 << (s - 1))) v -= (1 << s) - 1;
        out_zz[k] = (int16_t)v;
        ++k;
    }
    return true;
}

// ---------------- 渐进式（SOF2）逐次逼近解码 ----------------------------
// 熵编码段结束位置：跳过 0xFF00 填充与 RSTn，遇到其它标记即止。
size_t find_entropy_end(const uint8_t* d, size_t n, size_t p) {
    size_t i = p;
    while (i + 1 < n) {
        if (d[i] != 0xFF) { ++i; continue; }
        const uint8_t m = d[i + 1];
        if (m == 0x00 || (m >= 0xD0 && m <= 0xD7)) { i += 2; continue; }
        if (m == 0xFF) { ++i; continue; }
        return i;
    }
    return n;
}

// 修正位：非零系数追加一个低位幅度位（符号沿用已有符号）
inline void refine_coeff(JBitReader& br, int16_t& c, int p1) {
    if (c == 0) return;
    if (br.bit_read()) c = (int16_t)(c + (c > 0 ? p1 : -p1));
}

// AC 首次扫描（Ah == 0）：符号-幅度编码，值左移 Al 存入 zigzag 序系数
bool prog_ac_first(JBitReader& br, const JHuff& ac, int16_t* blk, int ss,
                   int se, int al, int& eobrun) {
    if (eobrun > 0) { --eobrun; return !br.eof; }
    int k = ss;
    while (k <= se) {
        const int rs = ac.decode(br);
        if (rs < 0) return false;
        const int r = rs >> 4, s = rs & 15;
        if (s == 0) {
            if (r == 15) { k += 16; continue; }   // ZRL
            int run = 1 << r;
            if (r > 0) {
                run += br.read(r);
                if (br.eof) return false;
            }
            eobrun = run - 1;
            return true;
        }
        k += r;
        if (k > se) return false;
        int v = br.read(s);
        if (br.eof) return false;
        if (v < (1 << (s - 1))) v -= (1 << s) - 1;
        blk[k] = (int16_t)(v << al);
        ++k;
    }
    return !br.eof;
}

// AC 修正扫描（Ah > 0）：不发送新符号，只追加幅度位与新置位系数
bool prog_ac_refine(JBitReader& br, const JHuff& ac, int16_t* blk, int ss,
                    int se, int al, int& eobrun) {
    const int p1 = 1 << al;
    int k = ss;
    if (eobrun > 0) {
        for (; k <= se; ++k) refine_coeff(br, blk[k], p1);
        --eobrun;
        return !br.eof;
    }
    while (k <= se) {
        const int rs = ac.decode(br);
        if (rs < 0) return false;
        int r = rs >> 4;
        const int s = rs & 15;
        if (s == 0) {
            if (r == 15) {   // ZRL：跳过 16 个零系数（非零系数只做修正）
                int zeros = 16;
                while (k <= se && zeros > 0) {
                    if (blk[k] != 0) refine_coeff(br, blk[k], p1);
                    else --zeros;
                    ++k;
                }
                if (br.eof) return false;
                continue;
            }
            int run = 1 << r;
            if (r > 0) {
                run += br.read(r);
                if (br.eof) return false;
            }
            for (; k <= se; ++k) refine_coeff(br, blk[k], p1);
            eobrun = run - 1;
            return !br.eof;
        }
        if (s != 1) return false;   // 修正扫描的新系数幅度位宽只能为 1
        const int b = br.bit_read();
        if (br.eof) return false;
        // 跳过 r 个零系数，途中非零系数只做修正
        while (k <= se) {
            if (blk[k] != 0) { refine_coeff(br, blk[k], p1); ++k; continue; }
            if (r > 0) { --r; ++k; continue; }
            break;
        }
        if (k > se) return false;
        blk[k] = (int16_t)(b ? p1 : -p1);
        ++k;
        if (br.eof) return false;
    }
    return !br.eof;
}

// ---------------- upsample（最近邻，采样格内复制）-------------------------
// 采样因子语义：hmax/vmax 是 MCU 内的块网格；分量平面分辨率是全图的
// (c.hs/hmax, c.vs/vmax)。Y（hs=hmax）本来就是全分辨率，无需上采样；
// 色度（hs=1, hmax=2）需要 2x 上采样。
void upsample_plane(const JComponent& c, int hmax, int vmax, int w, int h,
                    std::vector<uint8_t>& out) {
    out.assign((size_t)w * h, 0);
    const int cw   = c.bw * kDCTBlockSize;
    const int chh  = c.bh * kDCTBlockSize;
    const int fx   = std::max(1, hmax / c.hs);   // 水平上采样倍数
    const int fy   = std::max(1, vmax / c.vs);   // 垂直上采样倍数
    for (int y = 0; y < h; ++y) {
        const int sy = std::min(chh - 1, y / fy);
        const uint8_t* s = c.pix.data() + (size_t)sy * cw;
        uint8_t*       d = out.data() + (size_t)y * w;
        for (int x = 0; x < w; ++x)
            d[x] = s[std::min(cw - 1, x / fx)];
    }
}

} // namespace

// 主入口：解析标记段 + 扫描段解码 + 重建 RGB
bool decode_jpeg(const uint8_t* data, size_t n, Image& out,
                 std::string* err) {
    JpegState st;
    if (n < 4 || data[0] != 0xFF || data[1] != 0xD8) {
        if (err) *err = "jpeg: bad SOI";
        return false;
    }
    size_t off           = 2;
    bool   sof_seen      = false;
    bool   scan_done     = false;
    // 扫描段解码 lambda：`body` 是 SOS 段体起点，`seg_end` 是段尾
    // （off + seglen），`ent_end` 是随后的熵编码数据结束位置（下一个
    // 标记的偏移）。段内所有字段都必须先验证在 [body, seg_end) 内：
    // 只校验 seglen >= 2 时，ns / 分量表 / SsSeAhAl 会把 p 推过文件尾，
    // 随后 `n - p` 作为 size_t 下溢成天文数字 → 位读取器越界读。
    auto decode_scan = [&](size_t body, size_t seg_end,
                           size_t ent_end) -> bool {
        if (body >= seg_end) {
            if (err) *err = "jpeg: empty SOS segment";
            return false;
        }
        const int ns = data[body];
        if (ns < 1 || ns > st.ncomp) {
            if (err) *err = "jpeg: bad scan component count";
            return false;
        }
        // ns + 每个分量 2 字节 + Ss/Se/AhAl 3 字节
        if (seg_end - body < 1 + 2 * (size_t)ns + 3) {
            if (err) *err = "jpeg: SOS segment too short";
            return false;
        }
        JComponent* scan_comp[3] = {};
        size_t p = body + 1;
        for (int i = 0; i < ns; ++i, p += 2) {
            const int cid = data[p];
            const int tt  = data[p + 1];
            JComponent* c = nullptr;
            for (int j = 0; j < st.ncomp; ++j)
                if (st.comp[j].id == cid) c = &st.comp[j];
            if (!c) {
                if (err) *err = "jpeg: scan references unknown component";
                return false;
            }
            c->td = tt >> 4;
            c->ta = tt & 15;
            if (c->td > 3 || c->ta > 3) {
                if (err) *err = "jpeg: bad huffman table id";
                return false;
            }
            scan_comp[i] = c;
        }
        // Ss, Se, Ah/Al
        const int ss = data[p], se = data[p + 1];
        const int ah = data[p + 2] >> 4, al = data[p + 2] & 15;
        p += 3;
        if (st.progressive) {
            if (ss > se || se > 63 || ah > 13 || al > 13 ||
                (ss == 0 && se != 0)) {
                if (err) *err = "jpeg: bad progressive scan parameters";
                return false;
            }
            // 渐进式各扫描段只要求本次用到的表已定义
            for (int i = 0; i < ns; ++i) {
                JComponent* pc = scan_comp[i];
                if (ss == 0) {
                    if (ah == 0 && !st.huff_dc[pc->td].ready) {
                        if (err) *err = "jpeg: huffman table not defined";
                        return false;
                    }
                } else if (!st.huff_ac[pc->ta].ready) {
                    if (err) *err = "jpeg: huffman table not defined";
                    return false;
                }
            }
        } else {
            for (int i = 0; i < ns; ++i) {
                JComponent* bc = scan_comp[i];
                if (!st.huff_dc[bc->td].ready ||
                    !st.huff_ac[bc->ta].ready) {
                    if (err) *err = "jpeg: huffman table not defined";
                    return false;
                }
            }
        }
        // 压缩数据：[p, ent_end)（RSTn 标记在位流内由填充逻辑处理）。
        // 必须保证 p <= ent_end 且 p < n：否则长度下溢，位读取器越界读。
        if (p >= n || ent_end > n || p > ent_end) {
            if (err) *err = "jpeg: no entropy-coded data after SOS";
            return false;
        }
        JBitReader br(data + p, ent_end - p);
        // MCU 网格
        int hmax = 1, vmax = 1;
        for (int i = 0; i < st.ncomp; ++i) {
            hmax = std::max(hmax, st.comp[i].hs);
            vmax = std::max(vmax, st.comp[i].vs);
        }
        const int mcux = (st.w + hmax * 8 - 1) / (hmax * 8);
        const int mcuy = (st.h + vmax * 8 - 1) / (vmax * 8);
        // 系数缓冲在 SOF 解析后已一次性分配（渐进式多扫描段必须保留
        // 此前扫描累积的系数）；这里只重置本扫描段的 DC 预测与 EOBRUN。
        for (int i = 0; i < ns; ++i) scan_comp[i]->dc_pred = 0;
        int eobrun = 0;
        // 重启间隔：倒计时归零时跳过 RSTn 并重置预测器
        int rst_countdown = st.restart_interval;
        auto restart = [&](bool is_last) -> bool {
            if (st.restart_interval <= 0) return true;
            if (--rst_countdown > 0) return true;
            rst_countdown = st.restart_interval;
            if (is_last) return true;
            // 跳到标记：位读取器停在标记前（eof）
            br.align();
            // 寻找 RSTn（找不到 = 流截断，显式失败）
            bool found = false;
            while (br.byte + 1 < br.n) {
                if (br.p[br.byte] == 0xFF && br.p[br.byte + 1] >= 0xD0 &&
                    br.p[br.byte + 1] <= 0xD7) {
                    br.byte += 2;
                    found = true;
                    break;
                }
                ++br.byte;
            }
            if (!found) return false;
            br.eof = false;
            for (int i = 0; i < ns; ++i) scan_comp[i]->dc_pred = 0;
            eobrun = 0;
            return true;
        };
        if (st.progressive) {
            // ---- 渐进式（SOF2）逐次逼近 ----
            auto do_block = [&](JComponent& cc, int bx, int by) -> bool {
                int16_t* blk = &cc.coeffs[(size_t)(by * cc.bw + bx) * 64];
                if (ss == 0) {
                    if (ah == 0) {
                        const int t = st.huff_dc[cc.td].decode(br);
                        if (t < 0 || t > 15) return false;
                        int diff = 0;
                        if (t > 0) {
                            diff = br.read(t);
                            if (br.eof) return false;
                            if (diff < (1 << (t - 1)))
                                diff -= (1 << t) - 1;
                        }
                        cc.dc_pred += diff;
                        blk[0] = (int16_t)(cc.dc_pred << al);
                    } else if (br.bit_read()) {
                        // DC 修正：算术右移逐次逼近，残差恒加正
                        blk[0] = (int16_t)(blk[0] + (1 << al));
                    }
                } else if (ah == 0) {
                    if (!prog_ac_first(br, st.huff_ac[cc.ta], blk, ss, se,
                                       al, eobrun))
                        return false;
                } else if (!prog_ac_refine(br, st.huff_ac[cc.ta], blk, ss,
                                           se, al, eobrun)) {
                    return false;
                }
                return !br.eof;
            };
            if (ns == 1) {
                // 非交织扫描：只遍历本分量实际块（不按 MCU 网格补齐）
                JComponent& cc = *scan_comp[0];
                const int cw  = (st.w * cc.hs + hmax - 1) / hmax;
                const int chh = (st.h * cc.vs + vmax - 1) / vmax;
                const int bwc = (cw + 7) / 8;
                const int bhc = (chh + 7) / 8;
                for (int by = 0; by < bhc; ++by) {
                    for (int bx = 0; bx < bwc; ++bx) {
                        if (!do_block(cc, bx, by)) return false;
                        if (!restart(by == bhc - 1 && bx == bwc - 1))
                            return false;
                    }
                }
            } else {
                for (int my = 0; my < mcuy; ++my) {
                    for (int mx = 0; mx < mcux; ++mx) {
                        for (int i = 0; i < ns; ++i) {
                            JComponent& cc = *scan_comp[i];
                            for (int v = 0; v < cc.vs; ++v) {
                                for (int u = 0; u < cc.hs; ++u) {
                                    if (!do_block(cc, mx * cc.hs + u,
                                                  my * cc.vs + v))
                                        return false;
                                }
                            }
                        }
                        if (!restart(my == mcuy - 1 && mx == mcux - 1))
                            return false;
                    }
                }
            }
        } else {
            // ---- baseline：单扫描段覆盖全部分量 ----
            int16_t zz[64];
            for (int my = 0; my < mcuy; ++my) {
                for (int mx = 0; mx < mcux; ++mx) {
                    if (ns == 1) {
                        JComponent& cc = *scan_comp[0];
                        const int bx = mx, by = my;
                        if (!decode_block(br, st.huff_dc[cc.td],
                                          st.huff_ac[cc.ta],
                                          cc.dc_pred, zz))
                            return false;
                        std::memcpy(
                            &cc.coeffs[(size_t)(by * cc.bw + bx) * 64],
                            zz, 64 * sizeof(int16_t));
                    } else {
                        for (int ci = 0; ci < ns; ++ci) {
                            JComponent& cc = *scan_comp[ci];
                            for (int v = 0; v < cc.vs; ++v) {
                                for (int u = 0; u < cc.hs; ++u) {
                                    const int bx = mx * cc.hs + u;
                                    const int by = my * cc.vs + v;
                                    if (!decode_block(
                                            br, st.huff_dc[cc.td],
                                            st.huff_ac[cc.ta],
                                            cc.dc_pred, zz))
                                        return false;
                                    std::memcpy(
                                        &cc.coeffs
                                            [(size_t)(by * cc.bw + bx) * 64],
                                        zz, 64 * sizeof(int16_t));
                                }
                            }
                        }
                    }
                    if (!restart(my == mcuy - 1 && mx == mcux - 1))
                        return false;
                }
            }
        }
        return true;
    };

    while (off + 4 <= n) {
        if (data[off] != 0xFF) { ++off; continue; }
        uint8_t marker = data[off + 1];
        if (marker == 0xFF) { ++off; continue; }
        off += 2;
        if (marker == 0xD9) break;   // EOI
        if (marker == 0xD8 || (marker >= 0xD0 && marker <= 0xD7)) continue;
        const size_t seglen = (size_t)data[off] << 8 | data[off + 1];
        if (seglen < 2 || off + seglen > n) {
            if (err) *err = "jpeg: bad segment length";
            return false;
        }
        const size_t body = off + 2;
        switch (marker) {
        case 0xC0: case 0xC2: {   // SOF0 baseline / SOF2 progressive
            st.progressive = (marker == 0xC2);
            // 段体固定 6 字节（precision + h + w + ncomp）+ 每分量 3 字节。
            // 只查 seglen < 8 时，ncomp=3 会读到段体之后（可能是文件尾），
            // 所以先保证能读到 ncomp，再按 ncomp 精确校验段长。
            if (seglen < 8) return false;
            st.h     = (int)(data[body + 1] << 8 | data[body + 2]);
            st.w     = (int)(data[body + 3] << 8 | data[body + 4]);
            st.ncomp = data[body + 5];
            if (st.w <= 0 || st.h <= 0 ||
                (st.ncomp != 1 && st.ncomp != 3)) {
                if (err) *err = "jpeg: bad SOF0 dimensions";
                return false;
            }
            // 系数缓冲是 bw*bh*64 个 int16：65535² 的帧会申请到 TB 级。
            if (!limits::image_ok(st.w, st.h)) {
                if (err) *err = "jpeg: image too large (" +
                                std::to_string(st.w) + "x" +
                                std::to_string(st.h) + ")";
                return false;
            }
            if (seglen < 8 + 3 * (size_t)st.ncomp) {
                if (err) *err = "jpeg: SOF0 segment too short";
                return false;
            }
            size_t p = body + 6;
            for (int i = 0; i < st.ncomp; ++i, p += 3) {
                st.comp[i].id = data[p];
                st.comp[i].hs = data[p + 1] >> 4;
                st.comp[i].vs = data[p + 1] & 15;
                st.comp[i].tq = data[p + 2];
                if (st.comp[i].hs < 1 || st.comp[i].hs > 4 ||
                    st.comp[i].vs < 1 || st.comp[i].vs > 4 ||
                    st.comp[i].tq > 3) {
                    if (err) *err = "jpeg: bad sampling factor";
                    return false;
                }
            }
            // 系数缓冲一次性分配（渐进式多扫描段在同一下标上累积系数）
            int hmax = 1, vmax = 1;
            for (int i = 0; i < st.ncomp; ++i) {
                hmax = std::max(hmax, st.comp[i].hs);
                vmax = std::max(vmax, st.comp[i].vs);
            }
            const int mcux = (st.w + hmax * 8 - 1) / (hmax * 8);
            const int mcuy = (st.h + vmax * 8 - 1) / (vmax * 8);
            for (int i = 0; i < st.ncomp; ++i) {
                JComponent& cc = st.comp[i];
                cc.bw = mcux * cc.hs;
                cc.bh = mcuy * cc.vs;
                cc.coeffs.assign((size_t)cc.bw * cc.bh * 64, 0);
                cc.dc_pred = 0;
            }
            sof_seen = true;
            break;
        }
        case 0xC1: case 0xC3:
        case 0xC5: case 0xC6: case 0xC7:
        case 0xC9: case 0xCA: case 0xCB:
        case 0xCD: case 0xCE: case 0xCF: {
            if (err)
                *err = "jpeg: only SOF0/SOF2 supported "
                       "(lossless/arithmetic/differential rejected)";
            return false;
        }
        case 0xC4: {   // DHT
            size_t p = body;
            while (p < off + seglen) {
                // 每个表 = 1 字节 (tc|th) + 16 字节计数 + N 字节符号表。
                // 先确认 17 字节头部在段内，再去 memcpy（原实现先拷贝后
                // 校验，段尾最多越界读 16 字节，可能越过文件缓冲）。
                if (p + 17 > off + seglen) return false;
                const int tc = data[p] >> 4, th = data[p] & 15;
                if (tc > 1 || th > 3) return false;
                JHuff& h = tc ? st.huff_ac[th] : st.huff_dc[th];
                std::memcpy(h.bits + 1, data + p + 1, 16);
                h.bits[0] = 0;
                int total = 0;
                for (int i = 1; i <= 16; ++i) total += h.bits[i];
                if (total <= 0 || total > 256 ||
                    p + 17 + (size_t)total > off + seglen)
                    return false;
                h.vals.assign(data + p + 17,
                              data + p + 17 + total);
                h.build();
                p += 17 + (size_t)total;
            }
            break;
        }
        case 0xDB: {   // DQT
            size_t p = body;
            while (p < off + seglen) {
                const int pq = data[p] >> 4, tq = data[p] & 15;
                if (pq > 1 || tq > 3) return false;
                if (pq == 0) {
                    if (p + 65 > off + seglen) return false;
                    for (int i = 0; i < 64; ++i)
                        st.qtab[tq][kZigZag[i]] = data[p + 1 + i];
                    p += 65;
                } else {
                    if (p + 129 > off + seglen) return false;
                    for (int i = 0; i < 64; ++i)
                        st.qtab[tq][kZigZag[i]] =
                            (uint16_t)(data[p + 1 + 2 * i] << 8 |
                                       data[p + 1 + 2 * i + 1]);
                    p += 129;
                }
                st.qtab_defined[tq] = true;
            }
            break;
        }
        case 0xDD:   // DRI
            if (seglen < 4) {
                if (err) *err = "jpeg: DRI segment too short";
                return false;
            }
            st.restart_interval = (int)(data[body] << 8 | data[body + 1]);
            break;
        case 0xDA: {   // SOS
            if (!sof_seen) {
                if (err) *err = "jpeg: SOS before SOF";
                return false;
            }
            const size_t ent_start = off + seglen;
            const size_t ent_end   = find_entropy_end(data, n, ent_start);
            if (!decode_scan(body, ent_start, ent_end)) return false;
            scan_done = true;
            // 跳到本次扫描熵编码数据之后的标记（支持多扫描段）
            off = ent_end;
            continue;
        }
        default:
            break;   // APPn / COM / 其它：跳过
        }
        off += seglen;
    }
    if (!scan_done) {
        if (err) *err = "jpeg: no scan data";
        return false;
    }
    // 系数 -> 空域（float 去量化 + zigzag -> 自然序 + IDCT）
    for (int ci = 0; ci < st.ncomp; ++ci) {
        JComponent& cc = st.comp[ci];
        if (cc.tq > 3 || !st.qtab_defined[cc.tq]) {
            if (err) *err = "jpeg: undefined quantization table";
            return false;
        }
        const int  cw  = cc.bw * kDCTBlockSize;
        const int  chh = cc.bh * kDCTBlockSize;
        cc.pix.assign((size_t)cw * chh, 0);
        const uint16_t* qt = st.qtab[cc.tq];
        for (int by = 0; by < cc.bh; ++by) {
            for (int bx = 0; bx < cc.bw; ++bx) {
                const int16_t* q = &cc.coeffs
                    [(size_t)(by * cc.bw + bx) * 64];
                float nat[64];
                for (int zz = 0; zz < 64; ++zz) {
                    const int nz = kZigZag[zz];   // 自然序下标
                    nat[nz] = (float)q[zz] * (float)qt[nz];
                }
                idct_block(nat,
                           cc.pix.data() + (size_t)(by * 8) * cw + bx * 8,
                           cw);
            }
        }
    }
    // ---- 重建 RGB ------------------------------------------------------
    out.w = st.w;
    out.h = st.h;
    out.rgb.assign((size_t)st.w * st.h * 3, 0);
    std::vector<uint8_t> planes[3];
    int hmax = 1, vmax = 1;
    for (int i = 0; i < st.ncomp; ++i) {
        hmax = std::max(hmax, st.comp[i].hs);
        vmax = std::max(vmax, st.comp[i].vs);
    }
    for (int i = 0; i < st.ncomp; ++i)
        upsample_plane(st.comp[i], hmax, vmax, st.w, st.h, planes[i]);
    if (st.ncomp == 1) {
        // 灰度：单平面复制到三通道（禁止 memcpy 越界读 planes 缓冲）
        for (size_t i = 0; i < out.rgb.size() / 3; ++i) {
            const uint8_t g = planes[0][i];
            out.rgb[i * 3 + 0] = g;
            out.rgb[i * 3 + 1] = g;
            out.rgb[i * 3 + 2] = g;
        }
    } else {
        for (size_t i = 0; i < out.rgb.size() / 3; ++i) {
            const float y  = planes[0][i] - 128.f;
            const float cb = planes[1][i] - 128.f;
            const float cr = planes[2][i] - 128.f;
            const float r  = y + 1.402f * cr;
            const float g  = y - 0.344136f * cb - 0.714136f * cr;
            const float b  = y + 1.772f * cb;
            out.rgb[i * 3 + 0] = (uint8_t)std::min(
                255.f, std::max(0.f, r + 128.f));
            out.rgb[i * 3 + 1] = (uint8_t)std::min(
                255.f, std::max(0.f, g + 128.f));
            out.rgb[i * 3 + 2] = (uint8_t)std::min(
                255.f, std::max(0.f, b + 128.f));
        }
    }
    return true;
}

} // namespace lhm::media
