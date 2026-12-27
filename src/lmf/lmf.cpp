#include "lmf/lmf.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#include "common/log.h"
#include "common/sysinfo.h"
#include <cstring>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>

namespace lhm {

namespace {

constexpr char     kMagic[4]  = {'L', 'M', 'F', 'U'};
// 版本号紧跟 magic（u32）。当前 1：v2 布局已并入唯一格式——
// 32B 头（含 n_assets）、资产区内嵌 tokenizer、张量条目带显式 size。
constexpr uint32_t kVersion   = 1;
constexpr uint64_t kDataAlign = 32; // data section alignment

// 元数据上限：键名/别名张量名不可能超过 64KB，维度数不可能超过 8。
// 这两个值都直接来自文件，不设上限即可被畸形文件驱动出 GB 级分配。
constexpr uint32_t kMaxKeyBytes = 64u * 1024;
constexpr uint32_t kMaxDims     = 8;

void fail(const std::string& msg) {
    throw std::runtime_error("lmf: " + msg);
}

void w_u32(FILE* f, uint32_t v) { fwrite(&v, 4, 1, f); }
void w_i64(FILE* f, int64_t v) { fwrite(&v, 8, 1, f); }
void w_u64(FILE* f, uint64_t v) { fwrite(&v, 8, 1, f); }

} // namespace

uint32_t lmf_dtype_size(uint32_t dtype) {
    switch (dtype) {
                case 0: return 4;  // F32
                case 1: return 2;  // F16
                case 2: return 4;  // I32
                case 3: return 8;  // I64
                case 4: return 1;  // U8
                case 5: return 2;  // BF16
        default: return 0; // 块量化 dtype 无单元素大小
    }
}

// 块量化布局（与 src/quant/quant.cpp 的集中标准一致）：
//   Q8_0: 34 字节/32 元素    Q4_0: 18 字节/32 元素   FP8: 34 字节/32 元素
uint64_t lmf_tensor_nbytes(uint32_t dtype, uint64_t numel) {
    constexpr uint64_t kBlock = 32;
    constexpr uint64_t kQK    = 256;  // K-quant 超块
    const uint64_t     nqk    = (numel + kQK - 1) / kQK;
    switch (dtype) {
        case 8:  return ((numel + kBlock - 1) / kBlock) * 34;  // Q8_0
        case 9:  return ((numel + kBlock - 1) / kBlock) * 18;  // Q4_0
        case 10: return nqk * 74;   // Q2_K = 10(d fp16+scales)+64(2-bit)
        case 11: return nqk * 106;  // Q3_K = 10+96
        case 12: return nqk * 138;  // Q4_K = 10+128
        case 13: return nqk * 170;  // Q5_K = 10+160
        case 14: return nqk * 202;  // Q6_K = 10+192
        case 15: return nqk * 258;  // Q8_K = 2(d fp16)+256(int8)
        case 16: return ((numel + kBlock - 1) / kBlock) * 34;  // FP8
        default: return numel * lmf_dtype_size(dtype);
    }
}

// Writer ------------------------------------------------------------------
//
// Layout (streaming-friendly, single pass):
//   header: magic | version | n_tensors | n_kv   (counts back-patched)
//   KV table (all metadata; must be added before any tensor)
//   per tensor: entry header | pad-to-32 | data
// where the entry's `offset` field stores the ABSOLUTE file offset of the
// tensor's data, so readers can mmap + jump directly.

struct LmfWriterImpl {
    FILE* f = nullptr;
    std::vector<LmfKV> kvs;
    // assets buffered in memory; flushed with the KV table before the
    // first tensor (tokenizer.json is a few MB, buffering is fine)
    std::vector<std::pair<std::string, std::string>> assets;
    bool     kv_flushed = false;
    uint64_t n_tensors  = 0;
    uint64_t cur_off    = 0; // absolute write cursor
    // 分块流式写：begin_tensor 后剩余待写字节数（须归零再 begin 下一个）
    uint64_t tensor_bytes_left = 0;
};

LmfWriter::LmfWriter() : impl_(new LmfWriterImpl) {}

LmfWriter::~LmfWriter() {
    if (!impl_->f) return;
    // close() 内部用 fail() 抛 runtime_error 上报 I/O 错误；但析构函数
    // 里异常逃逸就是 std::terminate（尤其栈展开中），而「忘记显式
    // close()」恰恰是最常见的用法。这里吞掉异常并保证 FILE* 关闭。
    try {
        close();
    } catch (...) {
        std::fclose(impl_->f);
        impl_->f = nullptr;
    }
}

void LmfWriter::open(const std::string& path) {
    if (impl_->f) fail("writer already open");
    impl_->f = std::fopen(path.c_str(), "wb+");
    if (!impl_->f) fail("cannot open '" + path + "' for writing");
    impl_->cur_off = std::fwrite(kMagic, 1, 4, impl_->f);
    w_u32(impl_->f, kVersion); impl_->cur_off += 4;
    w_u64(impl_->f, 0); impl_->cur_off += 8; // n_tensors placeholder
    w_u64(impl_->f, 0); impl_->cur_off += 8; // n_kv placeholder
    w_u64(impl_->f, 0); impl_->cur_off += 8; // n_assets placeholder
}

namespace {
void patch_u64(FILE* f, uint64_t abs_off, uint64_t value) {
    std::fseek(f, (long)abs_off, SEEK_SET);
    w_u64(f, value);
    std::fseek(f, 0, SEEK_END);
}
} // namespace

void LmfWriter::add_kv(const LmfKV& kv) {
    if (!impl_->f) fail("writer not open");
    if (impl_->kv_flushed)
        fail("all add_kv() calls must precede add_tensor()");
    impl_->kvs.push_back(kv);
}

void LmfWriter::add_asset(const std::string& key, const void* data,
                          uint64_t nbytes) {
    if (!impl_->f) fail("writer not open");
    if (impl_->kv_flushed)
        fail("all add_asset() calls must precede add_tensor()");
    if (key.empty()) fail("asset key must not be empty");
    for (auto& [k, _] : impl_->assets)
        if (k == key) fail("duplicate asset key '" + key + "'");
    std::string blob((const char*)data, (size_t)nbytes);
    impl_->assets.emplace_back(key, std::move(blob));
}

void LmfWriter::add_tensor(const std::string& name,
                           const std::vector<int64_t>& dims, uint32_t dtype,
                           const void* data, uint64_t nbytes) {
    begin_tensor(name, dims, dtype, nbytes);
    add_tensor_chunk(data, nbytes);
}

// 分块流式写：条目头（size 显式落盘）先写，数据由 add_tensor_chunk
// 逐块追加。大张量转换/量化工具据此控制内存上限（块大小 <= 预算）。
void LmfWriter::begin_tensor(const std::string& name,
                             const std::vector<int64_t>& dims,
                             uint32_t dtype, uint64_t total_nbytes) {
    FILE* f = impl_->f;
    if (!f) fail("writer not open");
    if (impl_->tensor_bytes_left != 0)
        fail("previous streaming tensor not fully written");
    // 8=Q8_0, 9=Q4_0, 10..15 = K-quant, 16 = FP8（块量化，无单元素大小）
    if (lmf_dtype_size(dtype) == 0 && (dtype < 8 || dtype > 16))
        fail("bad dtype " + std::to_string(dtype));
    if (total_nbytes == 0) fail("empty tensor '" + name + "'");

    // Flush the KV table once, right before the first tensor.
    if (!impl_->kv_flushed) flush_kvs();

    const uint32_t nlen = (uint32_t)name.size();
    w_u32(f, nlen);
    impl_->cur_off += std::fwrite(name.data(), 1, nlen, f) + 4;
    const uint32_t ndims = (uint32_t)dims.size();
    w_u32(f, ndims);
    impl_->cur_off += 4;
    for (auto d : dims) { w_i64(f, d); impl_->cur_off += 8; }
    w_u32(f, dtype);
    impl_->cur_off += 4;
    // 显式字节数：读取端/工具无需了解 dtype 块布局
    // the block-quant layout from dtype (quantizer can copy/rewrite blobs
    // verbatim and stay forward-compatible with new dtypes)
    w_u64(f, total_nbytes);
    impl_->cur_off += 8;

    // data offset (absolute, includes the pad below so entries stay
    // contiguous: [name][ndims][dims][dtype][size][offset][pad][data])
    const uint64_t data_start =
        (impl_->cur_off + 8 + kDataAlign - 1) / kDataAlign * kDataAlign;
    w_u64(f, data_start);
    impl_->cur_off += 8;
    for (uint64_t i = 0; i < data_start - impl_->cur_off; ++i)
        std::fputc(0, f);
    impl_->cur_off = data_start;
    impl_->tensor_bytes_left = total_nbytes;
    ++impl_->n_tensors;
}

void LmfWriter::add_tensor_chunk(const void* data, uint64_t nbytes) {
    FILE* f = impl_->f;
    if (!f) fail("writer not open");
    if (nbytes == 0) return;
    if (impl_->tensor_bytes_left == 0)
        fail("add_tensor_chunk without begin_tensor");
    if (nbytes > impl_->tensor_bytes_left)
        fail("tensor chunk overflows declared size");
    impl_->cur_off += std::fwrite(data, 1, nbytes, f);
    impl_->tensor_bytes_left -= nbytes;
}

// Flush buffered KVs to disk exactly once; back-patches the header count.
void LmfWriter::flush_kvs() {
    FILE* f = impl_->f;
    if (!f || impl_->kv_flushed) return;
    for (auto& kv : impl_->kvs) {
        const uint32_t klen = (uint32_t)kv.key.size();
        w_u32(f, klen);
        impl_->cur_off += std::fwrite(kv.key.data(), 1, klen, f) + 4;
        w_u32(f, (uint32_t)kv.type);
        impl_->cur_off += 4;
        auto w_str = [&](const std::string& s) {
            w_u64(f, (uint64_t)s.size());
            impl_->cur_off += std::fwrite(s.data(), 1, s.size(), f) + 8;
        };
        switch (kv.type) {
            case LmfKVType::STRING: w_str(kv.s); break;
            case LmfKVType::INT:    w_i64(f, kv.i); impl_->cur_off += 8; break;
            case LmfKVType::FLOAT: {
                double d = kv.f;
                fwrite(&d, 8, 1, f); impl_->cur_off += 8;
                break;
            }
            case LmfKVType::BOOL:
                w_i64(f, kv.b ? 1 : 0); impl_->cur_off += 8; break;
            case LmfKVType::ARRAY_STRING:
                w_u64(f, kv.as.size()); impl_->cur_off += 8;
                for (auto& s : kv.as) w_str(s);
                break;
            case LmfKVType::ARRAY_INT:
                w_u64(f, kv.ai.size()); impl_->cur_off += 8;
                for (auto v : kv.ai) { w_i64(f, v); impl_->cur_off += 8; }
                break;
            case LmfKVType::ARRAY_FLOAT:
                w_u64(f, kv.af.size()); impl_->cur_off += 8;
                for (double v : kv.af) { fwrite(&v, 8, 1, f); impl_->cur_off += 8; }
                break;
            default: fail("bad kv type");
        }
    }
    impl_->kv_flushed = true;
    patch_u64(f, 16, impl_->kvs.size()); // header n_kv (16 = 4+4)

    // --- 资产表 + 资产数据 --------------------------------------
    // Table entries first (offset placeholders), then contiguous blobs,
    // offsets back-patched once positions are known. Records each entry's
    // `offset` field position while writing the table.
    std::vector<uint64_t> entry_off_pos;
    for (auto& [key, blob] : impl_->assets) {
        const uint32_t klen = (uint32_t)key.size();
        w_u32(f, klen);
        impl_->cur_off += std::fwrite(key.data(), 1, klen, f) + 4;
        w_u64(f, (uint64_t)blob.size());
        impl_->cur_off += 8;
        entry_off_pos.push_back(impl_->cur_off);
        w_u64(f, 0); // offset placeholder
        impl_->cur_off += 8;
    }
    for (size_t i = 0; i < impl_->assets.size(); ++i) {
        const std::string& blob = impl_->assets[i].second;
        const uint64_t start =
            (impl_->cur_off + kDataAlign - 1) / kDataAlign * kDataAlign;
        for (uint64_t j = 0; j < start - impl_->cur_off; ++j)
            std::fputc(0, f);
        impl_->cur_off = start;
        impl_->cur_off += std::fwrite(blob.data(), 1, blob.size(), f);
        patch_u64(f, entry_off_pos[i], start);
    }
    patch_u64(f, 24, impl_->assets.size()); // header n_assets (24 = 4+4+8+8)
}

void LmfWriter::close() {
    FILE* f = impl_->f;
    if (!f) return;
    if (impl_->tensor_bytes_left != 0)
        fail("streaming tensor not fully written before close");
    if (!impl_->kv_flushed) flush_kvs(); // zero-tensor files keep metadata
    patch_u64(f, 8, impl_->n_tensors); // header n_tensors (8 = 4+4)
    if (std::fflush(f) != 0) fail("flush failed");
    std::fclose(f);
    impl_->f = nullptr;
    impl_->cur_off = 0;
    impl_->kv_flushed = false;
    impl_->n_tensors = 0;
    impl_->tensor_bytes_left = 0;   // 允许复用同一 writer 再 open()
    impl_->kvs.clear();
}

// Reader ------------------------------------------------------------------

struct LmfReaderImpl {
    int         fd = -1;
    std::string path;
    void*       map = nullptr;
    size_t      map_size = 0;
    std::vector<LmfKV> kvs;
    std::vector<LmfTensorInfo> tensors;
    std::vector<LmfAssetInfo> assets;
    const char* data_base = nullptr; // start of data section
    uint64_t    data_size = 0;
};

LmfReader::LmfReader() : impl_(new LmfReaderImpl) {}
LmfReader::~LmfReader() { close(); }

void LmfReader::close() {
    if (impl_->map) { munmap(impl_->map, impl_->map_size); impl_->map = nullptr; }
    if (impl_->fd >= 0) { ::close(impl_->fd); impl_->fd = -1; }
    // data_base 指向已 munmap 的区域：必须一并清空，否则 asset_data()
    // 会返回悬垂指针（open() 中途失败时更隐蔽——它还指向上一个文件）。
    impl_->data_base = nullptr;
    impl_->data_size = 0;
    impl_->map_size  = 0;
    impl_->kvs.clear();
    impl_->tensors.clear();
    impl_->assets.clear();
}

void LmfReader::open(const std::string& path) {
    close();
    impl_->path = path;
    impl_->fd = ::open(path.c_str(), O_RDONLY);
    if (impl_->fd < 0) fail("cannot open '" + path + "'");
    struct stat st{};
    if (fstat(impl_->fd, &st) != 0 || st.st_size == 0)
        fail("stat failed for '" + path + "'");
    impl_->map_size = (size_t)st.st_size;
    impl_->map = mmap(nullptr, impl_->map_size, PROT_READ, MAP_PRIVATE,
                      impl_->fd, 0);
    if (impl_->map == MAP_FAILED) { impl_->map = nullptr; fail("mmap failed"); }

    const uint8_t* p = (const uint8_t*)impl_->map;
    const uint8_t* end = p + impl_->map_size;
    auto need = [&](size_t n) {
        if (p + n > end) fail("truncated file");
    };

    need(4 + 4 + 8 + 8 + 8); // 32B header
    if (std::memcmp(p, kMagic, 4) != 0) fail("bad magic");
    p += 4;
    uint32_t version;
    std::memcpy(&version, p, 4); p += 4;
    if (version != kVersion)
        fail("unsupported version " + std::to_string(version));
    uint64_t n_tensors, n_kv, n_assets;
    std::memcpy(&n_tensors, p, 8); p += 8;
    std::memcpy(&n_kv, p, 8); p += 8;
    std::memcpy(&n_assets, p, 8); p += 8;
    // 条目数来自文件头部，直接用于 reserve()。任何条目至少占 4 字节，
    // 因此合法上限是「剩余字节数 / 4」；超过即为伪造，提前失败而不是
    // 让 vector 去申请几十 GB。
    const uint64_t kMaxEntries = (uint64_t)impl_->map_size / 4 + 1;
    if (n_tensors > kMaxEntries || n_kv > kMaxEntries ||
        n_assets > kMaxEntries)
        fail("entry count exceeds file size");

    // KV table
    impl_->kvs.reserve((size_t)n_kv);
    for (uint64_t i = 0; i < n_kv; ++i) {
        need(4);
        uint32_t klen;
        std::memcpy(&klen, p, 4); p += 4;
        // klen 是 uint32：klen + 4 在 unsigned 里会回绕（0xFFFFFFFC + 4
        // == 0），need(0) 通过后 assign 会读 4GB。先转 size_t 再算，
        // 并按「键名不可能超过 64KB」设上限。
        if (klen > kMaxKeyBytes) fail("kv key too long");
        need((size_t)klen + 4);
        LmfKV kv;
        kv.key.assign((const char*)p, klen); p += klen;
        uint32_t t;
        std::memcpy(&t, p, 4); p += 4;
        kv.type = (LmfKVType)t;
        auto rd_i64 = [&] { need(8); int64_t v; std::memcpy(&v, p, 8); p += 8; return v; };
        auto rd_f64 = [&] { need(8); double v; std::memcpy(&v, p, 8); p += 8; return v; };
        switch (kv.type) {
            case LmfKVType::STRING: {
                uint32_t len = (uint32_t)rd_i64();
                need(len);
                kv.s.assign((const char*)p, len); p += len;
                break;
            }
            case LmfKVType::INT:  kv.i = rd_i64(); break;
            case LmfKVType::FLOAT:kv.f = rd_f64(); break;
            case LmfKVType::BOOL: kv.b = rd_i64() != 0; break;
            case LmfKVType::ARRAY_STRING: {
                int64_t n = rd_i64();
                for (int64_t j = 0; j < n; ++j) {
                    uint32_t len = (uint32_t)rd_i64();
                    need(len);
                    kv.as.emplace_back((const char*)p, len); p += len;
                }
                break;
            }
            case LmfKVType::ARRAY_INT:
                for (int64_t j = 0, n = rd_i64(); j < n; ++j) kv.ai.push_back(rd_i64());
                break;
            case LmfKVType::ARRAY_FLOAT:
                for (int64_t j = 0, n = rd_i64(); j < n; ++j) kv.af.push_back(rd_f64());
                break;
            default: fail("bad kv type " + std::to_string(t));
        }
        impl_->kvs.push_back(std::move(kv));
    }

    // 资产表（懒加载：只记录 key/offset/size，数据留在 mmap 内）
    for (uint64_t i = 0; i < n_assets; ++i) {
        need(4);
        uint32_t klen;
        std::memcpy(&klen, p, 4); p += 4;
        // 同上：klen + 16 的 unsigned 回绕会绕过 need()。
        if (klen > kMaxKeyBytes) fail("asset key too long");
        need((size_t)klen + 16);
        LmfAssetInfo ai;
        ai.key.assign((const char*)p, klen); p += klen;
        std::memcpy(&ai.size, p, 8); p += 8;
        std::memcpy(&ai.offset, p, 8); p += 8;
        // offset/size 都来自文件，相加可能回绕从而绕过边界检查。
        if (ai.offset > impl_->map_size ||
            ai.size > (uint64_t)impl_->map_size - ai.offset)
            fail("asset '" + ai.key + "' out of range");
        impl_->assets.push_back(std::move(ai));
    }
    // skip past the asset blobs: the first tensor entry follows them
    // (writer flushes KV table -> asset table -> blobs, then tensors)
    {
        uint64_t blob_end = 0;
        for (auto& ai : impl_->assets)
            blob_end = std::max(blob_end, ai.offset + ai.size);
        if ((size_t)blob_end > impl_->map_size) fail("truncated file");
        if (blob_end) p = (const uint8_t*)impl_->map + blob_end;
    }

    // Tensor table
    impl_->tensors.reserve((size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        need(4);
        uint32_t nlen;
        std::memcpy(&nlen, p, 4); p += 4;
        if (nlen > kMaxKeyBytes) fail("tensor name too long");
        need(nlen);
        LmfTensorInfo ti;
        ti.name.assign((const char*)p, nlen); p += nlen;
        need(4);
        uint32_t ndims;
        std::memcpy(&ndims, p, 4); p += 4;
        // ndims 直接驱动 resize：不设上限时 4e9 会让 dims 申请 32GB。
        if (ndims > kMaxDims) fail("tensor ndims too large");
        need(8 * (size_t)ndims);
        ti.dims.resize(ndims);
        for (uint32_t d = 0; d < ndims; ++d) {
            std::memcpy(&ti.dims[d], p, 8); p += 8;
        }
        // 显式 size + 绝对 offset：读端无需了解任何 dtype 的块布局，
        // 未知 dtype 的张量可原样跳过/拷贝（量化工具前向兼容）
        need(4 + 16);
        std::memcpy(&ti.dtype, p, 4); p += 4;
        std::memcpy(&ti.size, p, 8); p += 8;
        std::memcpy(&ti.offset, p, 8); p += 8;
        // `offset` is an ABSOLUTE file offset; tensor data is interleaved
        // after each entry (see LmfWriter). Jump over it to the next entry.
        // offset + size 同为文件里的 u64，先相加再比较会回绕（wrap 到
        // 小值即可绕过边界检查），必须做减法式校验。
        const uint64_t map_size = (uint64_t)impl_->map_size;
        if (ti.offset > map_size || ti.size > map_size - ti.offset)
            fail("truncated file");
        const uint8_t* data_end =
            (const uint8_t*)impl_->map + ti.offset + ti.size;
        p = data_end;
        impl_->tensors.push_back(std::move(ti));
    }

    // Offsets are absolute into the mmap region.
    impl_->data_base = (const char*)impl_->map;
    impl_->data_size = impl_->map_size;
    LHM_DEBUG("lmf: mmap {} MB, {} kv, {} tensors, {} assets",
              impl_->map_size >> 20, impl_->kvs.size(),
              impl_->tensors.size(), impl_->assets.size());
}

const std::vector<LmfKV>& LmfReader::kv() const { return impl_->kvs; }
const std::vector<LmfTensorInfo>& LmfReader::tensors() const { return impl_->tensors; }
const std::vector<LmfAssetInfo>& LmfReader::assets() const { return impl_->assets; }
const void* LmfReader::mmap_base() const { return impl_->map; }
const std::string& LmfReader::path() const { return impl_->path; }

uint64_t LmfReader::mmap_size() const { return impl_->map_size; }

uint64_t LmfReader::prefetch_page_cache() const {
    const uint64_t size = mmap_size();
    if (size == 0 || impl_->path.empty()) return 0;
    // 物理内存余量保护：不因页缓存把小内存机器挤进 swap
    const int64_t phys = sysinfo::total_physical_memory();
    constexpr uint64_t kMemReserve = 8ull << 30;
    if (phys > 0 && (uint64_t)phys < size + kMemReserve) return 0;
    const int fd = ::open(impl_->path.c_str(), O_RDONLY);
    if (fd < 0) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    constexpr size_t kChunk = 4u << 20;
    std::vector<char> buf(kChunk);
    uint64_t total = 0;
    while (true) {
        const ssize_t n = ::read(fd, buf.data(), kChunk);
        if (n <= 0) break;
        total += (uint64_t)n;
    }
    ::close(fd);
    LHM_DEBUG("lmf: prefetch {} MB in {:.1f} ms", total >> 20,
              std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0).count());
    return total;
}

const void* LmfReader::asset_data(const std::string& key,
                                  uint64_t* bytes) const {
    for (auto& ai : impl_->assets) {
        if (ai.key != key) continue;
        if (bytes) *bytes = ai.size;
        return impl_->data_base + ai.offset;
    }
    if (bytes) *bytes = 0;
    return nullptr;
}

bool LmfReader::read_asset(const std::string& key, std::string& out) const {
    uint64_t bytes = 0;
    const void* p = asset_data(key, &bytes);
    if (!p) return false;
    out.assign((const char*)p, (size_t)bytes);
    return true;
}

bool LmfReader::get_string(const std::string& key, std::string& out) const {
    for (auto& kv : impl_->kvs)
        if (kv.key == key && kv.type == LmfKVType::STRING) { out = kv.s; return true; }
    return false;
}
bool LmfReader::get_int(const std::string& key, int64_t& out) const {
    for (auto& kv : impl_->kvs)
        if (kv.key == key && kv.type == LmfKVType::INT) { out = kv.i; return true; }
    return false;
}
bool LmfReader::get_float(const std::string& key, double& out) const {
    for (auto& kv : impl_->kvs)
        if (kv.key == key && kv.type == LmfKVType::FLOAT) { out = kv.f; return true; }
    return false;
}
const void* LmfReader::tensor_data(const std::string& name,
                                   uint64_t* bytes) const {
    for (auto& ti : impl_->tensors) {
        if (ti.name != name) continue;
        if (ti.offset + ti.size > impl_->data_size) fail("tensor data out of range");
        if (bytes) *bytes = ti.size;
        return impl_->data_base + ti.offset;
    }
    fail("tensor '" + name + "' not found");
    return nullptr;
}

} // namespace lhm
