// quantize - lmf 模型量化工具。
//
// 用法：
//   quantize <in.lmf> <out.lmf> [-q q8_0|q4_0] [-min-elems N]
//
// 按 src/quant/quant.h 的集中量化标准，把 f32/f16 权重张量量化为
// Q8_0（约 3.6x）或 Q4_0（约 6.7x）。小于 -min-elems 的张量
// （norm/gate 等小张量）保持原 dtype 不动，精度损失不划算。
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <gflags/gflags.h>

#include "common/log.h"
#include "lmf/lmf.h"
#include "quant/quant.h"

using lhm::LmfKV;
using lhm::LmfReader;
using lhm::LmfTensorInfo;
using lhm::LmfWriter;
using lhm::quant::Type;

DEFINE_string(q, "q8_0", "量化类型: q8_0 | q4_0");
DEFINE_int64(min_elems, 4096, "小于该元素数的张量跳过量化");
DEFINE_uint64(max_mem_mb, 4096,
              "单张量量化内存预算（MB）。f32 视图 + 量化输出的峰值超过该值"
              "时按 256 元素对齐分块流式量化（块局部编码，分块与整体逐字节"
              "一致），小内存机器可量化大模型");
DEFINE_string(keep, "",
              "逗号分隔子串列表：张量名包含任一子串则保持原 dtype 不量化"
              "（对照实验用，如 conv1d）");

namespace {

[[noreturn]] void die(const std::string& msg) {
    LHM_CRITICAL("quantize: {}", msg);
    std::exit(1);
}

} // namespace

int main(int argc, char** argv) {
    gflags::SetUsageMessage("quantize <in.lmf> <out.lmf> "
                            "[-q 类型|策略] [-min_elems 4096] (see --help)");
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    if (argc < 3) die("用法: quantize <in.lmf> <out.lmf> [-q q8_0|q4_0|"
                      "q2_k..q8_k|qX_k_s|qX_k_m]");

    const std::string in_path  = argv[1];
    const std::string out_path = argv[2];

    if (!lhm::quant::mix_valid(FLAGS_q))
        die("-q 非法: " + FLAGS_q + "（可用: f16 q8_0 q4_0 q2_k q3_k q4_k "
            "q5_k q6_k q8_k 及 qX_k_s/qX_k_m 混合策略）");
    if (FLAGS_q == "f16") die("-q f16 请使用 safetensors2lmf -dtype f16");
    Type qtype;
    lhm::quant::parse(FLAGS_q, qtype);  // 纯策略时有效；混合策略逐张量取

    LmfReader in;
    try {
        in.open(in_path);
    } catch (const std::exception& e) {
        die(std::string("打开 ") + in_path + " 失败: " + e.what());
    }

    LmfWriter out;
    try {
        out.open(out_path);

        // 1) 复制全部 KV 元数据（跳过旧的量化标记，避免重复量化时重复）
        for (const auto& kv : in.kv())
            if (kv.key != "quant") out.add_kv(kv);
        {
            LmfKV tag;
            tag.key = "quant";
            tag.type = lhm::LmfKVType::STRING;
            tag.s = FLAGS_q;
            out.add_kv(tag);
        }

        // 1b) 透传内嵌资产（tokenizer.json 等），量化不丢失 tokenizer
        for (const auto& ai : in.assets()) {
            uint64_t bytes = 0;
            const void* data = in.asset_data(ai.key, &bytes);
            if (data) out.add_asset(ai.key, data, bytes);
        }

        // 2) 逐张量：够大的 f32/f16 -> 量化；其余原样拷贝
        uint64_t bytes_in = 0, bytes_out = 0;
        int n_quant = 0, n_keep = 0;
        std::vector<float> f32buf;
        std::vector<uint8_t> qbuf;
        for (const auto& t : in.tensors()) {
            uint64_t tb = 0;
            const void* data = in.tensor_data(t.name, &tb);
            uint64_t elems = 1;
            for (auto d : t.dims) elems *= (uint64_t)d;
            bytes_in += tb;

            // -keep：名字含任一子串的张量保持原 dtype（对照实验）
            bool keep_it = false;
            if (!FLAGS_keep.empty()) {
                std::string klist = FLAGS_keep;
                size_t pos = 0;
                while (pos <= klist.size()) {
                    const size_t comma = klist.find(',', pos);
                    const std::string sub =
                        klist.substr(pos, comma == std::string::npos
                                             ? std::string::npos
                                             : comma - pos);
                    if (!sub.empty() &&
                        t.name.find(sub) != std::string::npos) {
                        keep_it = true;
                        break;
                    }
                    if (comma == std::string::npos) break;
                    pos = comma + 1;
                }
            }

            const bool quantizable =
                !keep_it &&
                (t.dtype == 0 || t.dtype == 1) &&   // f32 / f16
                elems >= (uint64_t)FLAGS_min_elems;
            if (quantizable) {
                // 混合策略：按张量名选择类型（v_proj/down_proj 提档）。
                // 量化编码是纯块局部（基础块 32 / K-quant 超块 256），
                // 分块（256 对齐）量化与整体量化逐字节一致，因此超过
                // -max_mem_mb 预算的大张量可按块流式"反量化→量化→写"。
                const Type qt = lhm::quant::mix_pick(FLAGS_q, t.name);
                const uint64_t qbytes = lhm::quant::nbytes(qt, elems);
                const uint64_t per_elem = 4 + qbytes / elems;  // f32 + 量化输出
                const uint64_t budget =
                    FLAGS_max_mem_mb * uint64_t(1024) * uint64_t(1024);
                uint64_t chunk = elems;
                if (per_elem > 0 && per_elem * elems > budget) {
                    chunk = budget / per_elem / 256 * 256;
                    if (chunk == 0) chunk = 256;
                }
                if (chunk < elems)
                    LHM_INFO("{}: {} elems 超过 {}MB 预算，按 {} elems/块"
                             "流式量化",
                             t.name, elems, FLAGS_max_mem_mb, chunk);
                f32buf.resize((size_t)chunk);
                qbuf.resize((size_t)lhm::quant::nbytes(qt, chunk));
                out.begin_tensor(t.name, t.dims, (uint32_t)qt, qbytes);
                for (uint64_t off = 0; off < elems; off += chunk) {
                    const uint64_t n = std::min<uint64_t>(chunk, elems - off);
                    // f32 视图（源是 mmap 零拷贝，按元素段取）
                    if (t.dtype == 0) {
                        std::memcpy(f32buf.data(),
                                    (const char*)data + off * 4, (size_t)n * 4);
                    } else {
                        lhm::quant::dequant_f32(Type::F16,
                                                (const char*)data + off * 2, n,
                                                f32buf.data());
                    }
                    lhm::quant::quantize_f32(qt, f32buf.data(), n,
                                             qbuf.data());
                    out.add_tensor_chunk(qbuf.data(),
                                         lhm::quant::nbytes(qt, n));
                }
                bytes_out += qbytes;
                ++n_quant;
            } else {
                out.add_tensor(t.name, t.dims, t.dtype, data, tb);
                bytes_out += tb;
                ++n_keep;
            }
        }
        out.close();

        std::printf("quantize: %s -> %s [-q %s]\n"
                    "  quantized: %d tensors, kept: %d tensors\n"
                    "  weights: %.2f MB -> %.2f MB (%.1f%%)\n",
                    in_path.c_str(), out_path.c_str(), FLAGS_q.c_str(),
                    n_quant, n_keep,
                    bytes_in / 1048576.0, bytes_out / 1048576.0,
                    100.0 * (double)bytes_out / (double)bytes_in);
        in.close();
    } catch (const std::exception& e) {
        die(e.what());
    }
    return 0;
}
