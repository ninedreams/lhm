#include "media/inflate.h"

namespace lhm::media {
namespace {

// 位读取器：LSB-first（deflate 语义）
struct BitReader {
    const uint8_t* p;
    size_t         n;
    size_t         byte = 0;
    uint32_t       bit  = 0;   // 当前字节内已消费的位数

    BitReader(const uint8_t* data, size_t size) : p(data), n(size) {}

    // 读 1 位；越界返回 -1
    int bit_read() {
        if (byte >= n) return -1;
        const int b = (p[byte] >> bit) & 1;
        if (++bit == 8) { bit = 0; ++byte; }
        return b;
    }
    // 读 k 位（k <= 16），LSB-first；越界返回 -1
    int read(int k) {
        uint32_t v = 0;
        for (int i = 0; i < k; ++i) {
            const int b = bit_read();
            if (b < 0) return -1;
            v |= (uint32_t)b << i;
        }
        return (int)v;
    }
    // 字节对齐（stored block 前丢弃半字节）
    void align() {
        if (bit != 0) { bit = 0; ++byte; }
    }
};

// Huffman 解码表：canonical（RFC 1951 3.2.2）
//   counts[s]   = 长度为 s 的码字个数
//   symbols     = 按码长升序排列的符号表
struct HuffTable {
    uint16_t counts[16] = {};
    std::vector<uint16_t> symbols;

    bool build(const uint8_t* lengths, int n) {
        for (int i = 0; i < 16; ++i) counts[i] = 0;
        symbols.clear();
        for (int i = 0; i < n; ++i) {
            if (lengths[i] > 15) return false;
            ++counts[lengths[i]];
        }
        if (counts[0] == n) return false;   // 空表（所有长度 0）非法
        counts[0] = 0;
        // 校验 Kraft 不等式（恰好填满才合法；超满立即失败）
        int left = 1;
        for (int s = 1; s < 16; ++s) {
            left <<= 1;
            left -= (int)counts[s];
            if (left < 0) return false;
        }
        symbols.resize((size_t)n);
        uint16_t offs[16] = {};
        for (int s = 1; s < 16; ++s) offs[s] = (uint16_t)(offs[s - 1] + counts[s - 1]);
        for (int i = 0; i < n; ++i)
            if (lengths[i] != 0) symbols[offs[lengths[i]]++] = (uint16_t)i;
        return true;
    }

    // 逐位解码（MSB 累积匹配 canonical 码）。失败（非法码 / 输入越界）
    // 返回 -1。
    int decode(BitReader& br) const {
        int code = 0, first = 0, index = 0;
        for (int len = 1; len < 16; ++len) {
            const int b = br.bit_read();
            if (b < 0) return -1;
            code |= b;
            const int cnt = counts[len];
            if (code - first < cnt)
                return (int)symbols[(size_t)(index + (code - first))];
            index += cnt;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        return -1;
    }
};

// 长度码 -> (基础长度, 附加位数)；距离码 -> (基础距离, 附加位数)
struct LenBase { int base, extra; };

const LenBase kLenTable[29] = {
    {3, 0}, {4, 0}, {5, 0}, {6, 0}, {7, 0}, {8, 0}, {9, 0}, {10, 0},
    {11, 1}, {13, 1}, {15, 1}, {17, 1}, {19, 2}, {23, 2}, {27, 2}, {31, 2},
    {35, 3}, {43, 3}, {51, 3}, {59, 3}, {67, 4}, {83, 4}, {99, 4}, {115, 4},
    {131, 5}, {163, 5}, {195, 5}, {227, 5}, {258, 0}};

const LenBase kDistTable[30] = {
    {1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 1}, {7, 1}, {9, 2}, {13, 2},
    {17, 3}, {25, 3}, {33, 4}, {49, 4}, {65, 5}, {97, 5}, {129, 6}, {193, 6},
    {257, 7}, {385, 7}, {513, 8}, {769, 8}, {1025, 9}, {1537, 9},
    {2049, 10}, {3073, 10}, {4097, 11}, {6145, 11}, {8193, 12},
    {12289, 12}, {16385, 13}, {24577, 13}};

bool inflate_raw(BitReader& br, std::vector<uint8_t>& out,
                 size_t max_out) {
    HuffTable fixed_lit, fixed_dist;
    {
        uint8_t lens[288];
        for (int i = 0; i < 144; ++i) lens[i] = 8;
        for (int i = 144; i < 256; ++i) lens[i] = 9;
        for (int i = 256; i < 280; ++i) lens[i] = 7;
        for (int i = 280; i < 288; ++i) lens[i] = 8;
        if (!fixed_lit.build(lens, 288)) return false;
        uint8_t dlens[30];
        for (int i = 0; i < 30; ++i) dlens[i] = 5;
        if (!fixed_dist.build(dlens, 30)) return false;
    }

    while (true) {
        const int fin = br.bit_read();
        if (fin < 0) return false;
        const int type = br.read(2);
        if (type < 0) return false;

        if (type == 0) {   // stored
            br.align();
            if (br.byte + 4 > br.n) return false;
            const int len = br.p[br.byte] | (br.p[br.byte + 1] << 8);
            const int nlen = br.p[br.byte + 2] | (br.p[br.byte + 3] << 8);
            br.byte += 4;
            if ((len ^ 0xFFFF) != nlen) return false;
            if (br.byte + (size_t)len > br.n) return false;
            if (max_out && out.size() + (size_t)len > max_out) return false;
            out.insert(out.end(), br.p + br.byte, br.p + br.byte + len);
            br.byte += (size_t)len;
        } else {
            HuffTable lit, dist;
            if (type == 1) {
                lit = fixed_lit, dist = fixed_dist;
            } else if (type == 2) {   // dynamic 表
                const int hlit  = br.read(5);
                const int hdist = br.read(5);
                const int hclen = br.read(4);
                if (hlit < 0 || hdist < 0 || hclen < 0) return false;
                const int nlit  = hlit + 257;
                const int ndist = hdist + 1;
                static const uint8_t kOrder[19] = {
                    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2,
                    14, 1, 15};
                uint8_t clens[19] = {};
                for (int i = 0; i < hclen + 4; ++i) {
                    const int v = br.read(3);
                    if (v < 0) return false;
                    clens[kOrder[i]] = (uint8_t)v;
                }
                HuffTable clh;
                if (!clh.build(clens, 19)) return false;
                // 码长序列（含 16/17/18 重复码）
                uint8_t lens[320] = {};
                int pos = 0;
                while (pos < nlit + ndist) {
                    const int sym = clh.decode(br);
                    if (sym < 0) return false;
                    if (sym < 16) {
                        lens[pos++] = (uint8_t)sym;
                    } else {
                        int rep = 0, val = 0;
                        if (sym == 16) {
                            if (pos == 0) return false;
                            val = lens[pos - 1];
                            const int extra = br.read(2);
                            if (extra < 0) return false;
                            rep = 3 + extra;
                        } else if (sym == 17) {
                            const int extra = br.read(3);
                            if (extra < 0) return false;
                            rep = 3 + extra;
                        } else {
                            const int extra = br.read(7);
                            if (extra < 0) return false;
                            rep = 11 + extra;
                        }
                        if (pos + rep > nlit + ndist) return false;
                        while (rep-- > 0) lens[pos++] = (uint8_t)val;
                    }
                }
                if (lens[256] == 0) return false;   // 必须有 EOB 码
                if (!lit.build(lens, nlit)) return false;
                // 距离表允许全空（无重复的流）；全空时用占位单符号
                bool any = false;
                for (int i = 0; i < ndist; ++i)
                    if (lens[nlit + i] != 0) any = true;
                if (any) {
                    if (!dist.build(lens + nlit, ndist)) return false;
                } else {
                    uint8_t one[1] = {1};
                    if (!dist.build(one, 1)) return false;
                }
            } else {
                return false;   // type 3 非法
            }

            // 解码数据块
            while (true) {
                const int sym = lit.decode(br);
                if (sym < 0) return false;
                if (sym < 256) {
                    if (max_out && out.size() >= max_out) return false;
                    out.push_back((uint8_t)sym);
                } else if (sym == 256) {
                    break;   // EOB
                } else {
                    const int li = sym - 257;
                    if (li >= 29) return false;
                    const LenBase& lb = kLenTable[li];
                    const int extra = lb.extra ? br.read(lb.extra) : 0;
                    if (extra < 0) return false;
                    const int len = lb.base + extra;
                    const int dsym = dist.decode(br);
                    if (dsym < 0 || dsym >= 30) return false;
                    const LenBase& db = kDistTable[dsym];
                    const int dextra = db.extra ? br.read(db.extra) : 0;
                    if (dextra < 0) return false;
                    const int d = db.base + dextra;
                    if ((size_t)d > out.size()) return false;   // 越界回引
                    if (max_out && out.size() + (size_t)len > max_out)
                        return false;                            // 解压炸弹
                    size_t src = out.size() - (size_t)d;
                    for (int i = 0; i < len; ++i)
                        out.push_back(out[src++]);   // 允许重叠拷贝
                }
            }
        }
        if (fin == 1) break;
    }
    return true;   // fin=1 即成功（尾随填充字节忽略）
}

} // namespace

bool inflate(const uint8_t* data, size_t n, std::vector<uint8_t>& out,
             size_t hint, size_t max_out) {
    if (!data || n == 0) return false;
    if (hint) out.reserve(out.size() + hint);
    // zlib 包装探测（RFC 1950：CM=8，FLG 使 (CMF<<8|FLG)%31==0）
    const bool zlib = n >= 2 && (data[0] & 0x0F) == 8 &&
                      (((int)data[0] << 8 | data[1]) % 31) == 0;
    if (zlib) {
        BitReader br(data + 2, n - 2);
        return inflate_raw(br, out, max_out);
    }
    BitReader br(data, n);
    return inflate_raw(br, out, max_out);
}

} // namespace lhm::media
