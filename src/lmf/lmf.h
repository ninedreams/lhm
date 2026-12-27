// lmf - lhm model format: gguf-style binary container.
//
// Layout (little-endian, see docs/lmf_format.md), version = 1:
//   header (32B): magic "LMFU" | version u32 = 1 | n_tensors u64 |
//                 n_kv u64 | n_assets u64
//   KV table:     n_kv x (key_len u32 | key | type u32 | value)
//   asset table:  n_assets x (key_len u32 | key | len u64 | offset u64)
//   asset data:   blobs (tokenizer.json, tokenizer_config.json, ...),
//                 first blob 32B-aligned; `offset` absolute
//   tensor entries interleaved with data, each data 32B-aligned:
//     name_len u32 | name | ndims u32 | dims[ndims] i64 |
//     dtype u32 | size u64 | offset u64 (absolute)
//
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lhm {

enum class LmfKVType : uint32_t {
    STRING = 0,
    INT    = 1,
    FLOAT  = 2,
    BOOL   = 3,
    ARRAY_STRING = 4,
    ARRAY_INT    = 5,
    ARRAY_FLOAT  = 6,
};

struct LmfKV {
    std::string key;
    LmfKVType   type = LmfKVType::STRING;
    std::string s;
    int64_t     i = 0;
    double      f = 0;
    bool        b = false;
    std::vector<std::string> as;
    std::vector<int64_t>     ai;
    std::vector<double>      af;
};

struct LmfTensorInfo {
    std::string        name;
    std::vector<int64_t> dims;
    uint32_t           dtype = 0;  // duma::DType value
    uint64_t           offset = 0; // absolute file offset of tensor data
    uint64_t           size   = 0; // 显式字节数（随条目落盘）
};

// Attached blob (tokenizer.json etc.). Data stays in the mmap region;
// accessed lazily via LmfReader::asset_data / read_asset.
struct LmfAssetInfo {
    std::string key;
    uint64_t    offset = 0; // absolute file offset
    uint64_t    size   = 0; // bytes
};

struct LmfWriterImpl;

// Streaming writer: open file, add metadata, add tensors, close.
class LmfWriter {
public:
    LmfWriter();
    ~LmfWriter();

    void open(const std::string& path);
    void add_kv(const LmfKV& kv);
    // Attach a named blob (e.g. tokenizer.json). Must precede add_tensor().
    void add_asset(const std::string& key, const void* data, uint64_t nbytes);
    // Copies `nbytes` from `data` into the data section (aligned).
    void add_tensor(const std::string& name,
                    const std::vector<int64_t>& dims, uint32_t dtype,
                    const void* data, uint64_t nbytes);
    // 分块流式写张量：begin 先落条目（size=total_nbytes），随后按数据
    // 顺序 add_tensor_chunk 追加，累计字节数必须等于 total_nbytes。
    // 大张量（超过内存预算）无需整体驻留内存，逐块读/转/写即可。
    void begin_tensor(const std::string& name,
                      const std::vector<int64_t>& dims, uint32_t dtype,
                      uint64_t total_nbytes);
    void add_tensor_chunk(const void* data, uint64_t nbytes);
    void close();

private:
    // Flush the buffered KV table to disk exactly once.
    void flush_kvs();

    std::unique_ptr<LmfWriterImpl> impl_;
};

// mmap-backed reader.
struct LmfReaderImpl;

class LmfReader {
public:
    LmfReader();
    ~LmfReader();

    void open(const std::string& path);
    void close();

    const std::vector<LmfKV>&         kv() const;
    const std::vector<LmfTensorInfo>& tensors() const;
    const std::vector<LmfAssetInfo>&  assets() const;

    // Zero-copy pointer into the mmap region for asset `key`.
    // Returns nullptr and sets *bytes = 0 when absent.
    const void* asset_data(const std::string& key, uint64_t* bytes) const;
    // Copy asset contents into `out`. False when absent.
    bool read_asset(const std::string& key, std::string& out) const;

    // Typed KV accessors. ok=false when key absent or type mismatch.
    bool get_string(const std::string& key, std::string& out) const;
    bool get_int(const std::string& key, int64_t& out) const;
    bool get_float(const std::string& key, double& out) const;

    // Pointer to tensor data (into mmap) + byte size.
    const void* tensor_data(const std::string& name, uint64_t* bytes) const;

    // mmap 区域基址与大小（页对齐基址；GPU 零拷贝注册用）。
    const void* mmap_base() const;
    uint64_t    mmap_size() const;
    // 文件路径（load 期顺序预读/诊断用）。
    const std::string& path() const;
    // 顺序预读整个 lmf 文件填充页缓存：大模型 mmap 权重首次访问若逐页
    // 触发 major fault 会把首轮 prefill 拖慢到磁盘带宽；顺序大块读可
    // 跑满磁盘带宽，把冷启动成本前移到加载阶段。仅在物理内存足以容纳
    // 整个文件（留 8GB 余量）时执行，失败无副作用。
    // 返回实际预读字节数（0 = 未执行/无数据）。
    uint64_t prefetch_page_cache() const;


private:
    std::unique_ptr<LmfReaderImpl> impl_;
};

// dtype 代码：F32=0 F16=1 I32=2 I64=3 U8=4 BF16=5，
// 块量化（集中量化标准，见 src/quant/quant.h）：Q8_0=8，Q4_0=9，
// K-quant=10..15，FP8（块缩放 E4M3FN）=16。
constexpr uint32_t kLmfDtypeBF16 = 5;
constexpr uint32_t kLmfDtypeQ8_0 = 8;
constexpr uint32_t kLmfDtypeQ4_0 = 9;
constexpr uint32_t kLmfDtypeFP8  = 16;

// 单元素字节大小（块量化 dtype 无意义，返回 0）。
uint32_t lmf_dtype_size(uint32_t dtype);

// n 个元素的张量实际占用字节数（块量化含块填充）。
uint64_t lmf_tensor_nbytes(uint32_t dtype, uint64_t numel);

} // namespace lhm
