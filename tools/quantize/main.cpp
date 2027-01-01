// lhm-quantize - lmf 模型量化工具。
//
// 用法：
//   lhm-quantize <in.lmf> <out.lmf> [-q q8_0|q4_0] [-min-elems N]
//
// 按 quant/quant.h 的集中量化标准，把 f32/f16 权重张量量化为
// Q8_0（约 3.6x）或 Q4_0（约 6.7x）。小于 -min-elems 的张量
// （norm/gate 等小张量）保持原 dtype 不动，精度损失不划算。
#include <cstdio>
#include <cstring>
#include <filesystem>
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

DEFINE_string(q, "q8_0", "主模型量化类型/策略: q8_0 | q4_0 | q4_k_m 等");
// 位置参数 <out.lmf> 也可传已存在的目录，此时自动在目录下生成
// "<输入模型名>-<q>[-draft_<assistant_q>].lmf"。
DEFINE_string(assistant_q, "",
              "assistant.* 前缀张量（drafter）的量化策略（取值同 -q，如 q8_0）；"
              "不设置时默认与 -q 一致。若希望 assistant 保持原 dtype 不量化，"
              "可传 -keep assistant.");
DEFINE_int64(min_elems, 4096, "小于该元素数的张量跳过量化");
DEFINE_uint64(max_mem_mb, 4096,
              "单张量量化内存预算（MB）。f32 视图 + 量化输出的峰值超过该值"
              "时按 256 元素对齐分块流式量化（块局部编码，分块与整体逐字节"
              "一致），小内存机器可量化大模型");
DEFINE_string(keep, "",
              "逗号分隔子串列表：张量名包含任一子串则保持原 dtype 不量化"
              "（对照实验用，如 conv1d）");
DEFINE_string(src, "",
              "可选 f32/f16 源 lmf：输入文件里张量已是量化 dtype、而本次策略"
              "要求不同 dtype（如把 1D norm 恢复 f16，或把某类张量升档）时，"
              "从源文件取 f32/f16 同名张量重新编码；其余张量直接拷贝。用于"
              "快速补丁式再量化，避免从 f16 全量重跑");
DEFINE_string(type_override, "",
              "逗号分隔 <子串>:<类型> 列表：张量名含该子串时强制指定类型"
              "（如 .experts.down_proj:q5_k；类型 f16 表示保持原精度）。"
              "优先于 -q 混合策略的自动提档");
DEFINE_string(drop, "",
              "逗号分隔子串列表：张量名包含任一子串则整张量不写入产物"
              "（如 mtp.,visual.；用于剥离本实现不使用的权重，源文件不受影响）");
DEFINE_bool(strict, false,
            "行宽与量化块不对齐的张量报错退出（默认跳过并告警：跳过的张量"
            "保持原 dtype，产物仍可加载）");

namespace {

[[noreturn]] void die(const std::string& msg) {
    LHM_CRITICAL("lhm-quantize: {}", msg);
    std::exit(1);
}

// 张量是否只按「连续元素流」反量化（不受行宽块对齐约束）。
//   - 1D：norm / bias / A_log / dt_bias 等，load_f32vec 直接 dequant 整段；
//   - [C, 1, K]：conv1d（Qwen3.5 Gated DeltaNet），同样走 load_f32vec 连续
//     反量化。它被量化时 256 超块跨 64 通道共享 scale（误差偏大），因此
//     才是混合策略里的敏感层，而不是量化块对齐问题。
// 其余 ndim >= 2 的张量都按 (rows, cols=prod(dims[1:])) 进 find_wmat，
// 行宽必须是块大小整数倍，否则整行反量化跨块错位。
bool vector_only(const LmfTensorInfo& t) {
    if (t.dims.size() <= 1) return true;
    if (t.dims.size() == 3 && t.dims[1] == 1) return true;
    return false;
}

int block_of(Type t) {
    return (t == Type::Q8_0 || t == Type::Q4_0)
               ? lhm::quant::kBlockSize
               : lhm::quant::kQK_K;
}

const char* dtype_str(uint32_t dt) {
    switch (dt) {
        case 0: return "f32";
        case 1: return "f16";
        case 5: return "bf16";
        default:
            if (dt >= 8 && dt <= 16)
                return lhm::quant::name(static_cast<Type>(dt));
            return "?";
    }
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t comma = s.find(',', pos);
        std::string sub = s.substr(pos, comma == std::string::npos
                                           ? std::string::npos
                                           : comma - pos);
        if (!sub.empty()) out.push_back(sub);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

// 名字是否包含 drop 列表任一子串
bool name_dropped(const std::string& name,
                  const std::vector<std::string>& drops) {
    for (const auto& d : drops)
        if (name.find(d) != std::string::npos) return true;
    return false;
}

struct TypeOverride {
    std::string substr;
    Type        type = Type::F16;
    bool        to_f16 = false;
};

// 若 out_arg 是已存在的目录，按 "<输入模型名>-<q>[-draft_<assistant_q>].lmf"
// 自动拼出输出文件路径（未指定 -assistant_q 时不追加 draft 段）。
std::string resolve_out_path(const std::string& out_arg,
                             const std::string& in_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(fs::path(out_arg), ec)) return out_arg;
    std::string name = fs::path(in_path).filename().string();
    const std::string ext = ".lmf";
    if (name.size() > ext.size() &&
        name.compare(name.size() - ext.size(), ext.size(), ext) == 0)
        name.resize(name.size() - ext.size());
    std::string file = name + "-" + FLAGS_q;
    if (!FLAGS_assistant_q.empty())
        file += "-draft_" + FLAGS_assistant_q;
    return (fs::path(out_arg) / (file + ".lmf")).string();
}

} // namespace

int main(int argc, char** argv) {
    gflags::SetUsageMessage("lhm-quantize <in.lmf> <out.lmf|out_dir> "
                            "[-q 类型|策略] [-min_elems 4096] (see --help)");
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    if (argc < 3) die("用法: lhm-quantize <in.lmf> <out.lmf|out_dir> [-q q8_0|q4_0|"
                      "q2_k..q8_k|qX_k_s|qX_k_m]（out_dir 为已存在目录时自动"
                      "生成 <模型名>-<q>[-draft_<assistant_q>].lmf）");

    const std::string in_path  = argv[1];
    const std::string out_path = resolve_out_path(argv[2], in_path);

    if (!lhm::quant::mix_valid(FLAGS_q))
        die("-q 非法: " + FLAGS_q + "（可用: f16 q8_0 q4_0 q2_k q3_k q4_k "
            "q5_k q6_k q8_k 及 qX_k_s/qX_k_m 混合策略）");
        if (FLAGS_q == "f16" || FLAGS_q == "bf16")
            die("-q " + FLAGS_q +
                " 请使用 lhm-safetensors2lmf -dtype " + FLAGS_q);
    if (!FLAGS_assistant_q.empty() &&
        (!lhm::quant::mix_valid(FLAGS_assistant_q) ||
         FLAGS_assistant_q == "f16" || FLAGS_assistant_q == "bf16" ||
         FLAGS_assistant_q == "fp8"))
        die("-assistant_q 非法: " + FLAGS_assistant_q +
            "（取值同 -q 的量化策略，如 q8_0 / q4_k_m；若希望 assistant "
            "保持原 dtype 不量化，请用 -keep assistant.）");
    Type qtype;
    lhm::quant::parse(FLAGS_q, qtype);  // 纯策略时有效；混合策略逐张量取

    std::vector<TypeOverride> overrides;
    for (const auto& item : split_csv(FLAGS_type_override)) {
        const size_t colon = item.rfind(':');
        if (colon == std::string::npos || colon == 0 ||
            colon + 1 >= item.size())
            die("-type_override 项格式应为 <子串>:<类型>，收到: " + item);
        TypeOverride ov;
        ov.substr = item.substr(0, colon);
        const std::string ts = item.substr(colon + 1);
        if (ts == "f16") {
            ov.to_f16 = true;
        } else if (!lhm::quant::parse(ts, ov.type)) {
            die("-type_override 类型非法: " + ts + "（项: " + item + "）");
        }
        overrides.push_back(std::move(ov));
    }
    const std::vector<std::string> drops = split_csv(FLAGS_drop);

    LmfReader in;
    try {
        in.open(in_path);
    } catch (const std::exception& e) {
        die(std::string("打开 ") + in_path + " 失败: " + e.what());
    }

    // 0) 拒绝已量化输入：只量化 f32/f16 源张量，对量化文件再跑一次只会
    //    输出 "quantized: 0" 并把 quant KV 改写成新策略名——产物没变、
    //    标签骗人，属于必须显式失败的情况（换档请回到 f32/f16 源重量化）。
    {
        int n_q = 0;
        std::string sample;
                for (const auto& t : in.tensors()) {
                    if (t.dtype < 8 || t.dtype > 16) continue;
            if (n_q < 3)
                sample += (sample.empty() ? "" : ", ") + t.name + " (" +
                          dtype_str(t.dtype) + ")";
            ++n_q;
        }
        if (n_q > 0 && FLAGS_src.empty())
            die("输入已是量化文件：" + std::to_string(n_q) +
                " 个张量已是量化 dtype（如 " + sample +
                "）。lhm-quantize 只从 f32/f16 源张量编码；若要补丁式再量化"
                "（例如把 1D norm 恢复 f16 / 换档），加 -src <f16.lmf>");
        if (n_q > 0)
            LHM_INFO("输入含 {} 个已量化张量（如 {}）：除策略目标 dtype 与现 "
                     "dtype 不同的张量从 -src 重编码外，其余直接透传",
                     n_q, sample);
    }

    LmfReader src;
    if (!FLAGS_src.empty()) {
        try {
            src.open(FLAGS_src);
        } catch (const std::exception& e) {
            die(std::string("打开源文件 ") + FLAGS_src + " 失败: " + e.what());
        }
    }

    LmfWriter out;
    try {
        out.open(out_path);

        // 1) 复制全部 KV 元数据（跳过旧的量化标记，避免重复量化时重复）
        for (const auto& kv : in.kv())
            if (kv.key != "quant" && kv.key != "quant.assistant")
                out.add_kv(kv);
        {
            LmfKV tag;
            tag.key = "quant";
            tag.type = lhm::LmfKVType::STRING;
            tag.s = FLAGS_q;
            out.add_kv(tag);
        }
        if (!FLAGS_assistant_q.empty() && FLAGS_assistant_q != FLAGS_q) {
            LmfKV tag;
            tag.key = "quant.assistant";
            tag.type = lhm::LmfKVType::STRING;
            tag.s = FLAGS_assistant_q;
            out.add_kv(tag);
        }

        // 1b) 透传内嵌资产（tokenizer.json 等），量化不丢失 tokenizer
        for (const auto& ai : in.assets()) {
            uint64_t bytes = 0;
            const void* data = in.asset_data(ai.key, &bytes);
            if (data) out.add_asset(ai.key, data, bytes);
        }

        // 2) 逐张量：够大的 f32/f16 -> 量化；其余原样拷贝
        uint64_t bytes_in = 0, bytes_out = 0, bytes_dropped = 0;
        int n_quant = 0, n_keep = 0, n_unaligned = 0, n_dropped = 0;
        std::string unaligned_sample;
        std::vector<float> f32buf;
        std::vector<uint8_t> qbuf;
        for (const auto& t : in.tensors()) {
            uint64_t tb = 0;
            const void* data = in.tensor_data(t.name, &tb);
            if (name_dropped(t.name, drops)) {
                bytes_dropped += tb;
                ++n_dropped;
                continue;
            }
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

            // -type_override：按子串强制指定类型（f16 等价 keep）
            bool has_forced = false;
            Type forced_t = Type::F16;
            for (const auto& ov : overrides) {
                if (t.name.find(ov.substr) == std::string::npos) continue;
                if (ov.to_f16) keep_it = true;
                else { has_forced = true; forced_t = ov.type; }
                break;
            }

            // 量化资格只由形状/大小/名称决定，与输入文件当前 dtype 无关：
            // 带 -src 的补丁式再量化因此能把已量化张量恢复 f16 或换档位。
            // 1D 张量（norm / bias 等）一律不量化：q4_k 在 8192 长度向量
            // 上按 256 超块共享 scale，遇离群值时相对误差可到 ~19%（Qwen4
            // hc_norm 实测），参考实现（llama.cpp）也保持它们高精度。
            const bool quantizable =
                !keep_it &&
                t.dims.size() >= 2 &&
                elems >= (uint64_t)FLAGS_min_elems;

            // 混合策略：按张量名选择类型（v_proj/down_proj 提档）。
            // assistant.* 前缀张量优先使用 -assistant_q（未设置时回退 -q）。
            const std::string& qpolicy =
                (t.name.rfind("assistant.", 0) == 0 &&
                 !FLAGS_assistant_q.empty())
                    ? FLAGS_assistant_q
                    : FLAGS_q;
            Type  qt       = Type::F16;
            bool  quant_it = quantizable;
            if (quantizable) {
                qt = lhm::quant::mix_pick(qpolicy, t.name);
                if (has_forced) qt = forced_t;
                // 行宽块对齐预检：cols' 不是块大小整数倍时，dequant_row 按
                // row*cols 定位块会跨块错位，文件写得出来但加载期
                // find_wmat 必然拒绝（整个模型加载失败）。必须在写盘前拦住。
                const int     bs = block_of(qt);
                int64_t       cols = 1;
                for (size_t d = 1; d < t.dims.size(); ++d) cols *= t.dims[d];
                if (!vector_only(t) && (cols % bs) != 0) {
                    // 降级：K-quant 超块 256 不整除行宽时，若基础块 32
                    // 整除行宽，则改用 Q4_0 量化（如 Qwen4 PLE 表
                    // 160003584x128：q4_k 放不下，Q4_0 可量化且体积
                    // 与 q4_k 相当，避免大表回落 f16 撑爆模型体积）。
                    if (bs == lhm::quant::kQK_K &&
                        (cols % lhm::quant::kBlockSize) == 0) {
                        LHM_INFO("{}: 行宽 {} 不整除超块 {}，降级为 Q4_0"
                                 "（基础块 {}）量化",
                                 t.name, cols, bs,
                                 lhm::quant::kBlockSize);
                        qt = Type::Q4_0;
                    } else if (FLAGS_strict) {
                        die(t.name + " 行宽 " + std::to_string(cols) +
                            " 不是量化块 " + std::to_string(bs) +
                            " 的整数倍（hidden_size/intermediate_size 与 " +
                            lhm::quant::name(qt) +
                            " 不匹配）：该权重会被 find_wmat 拒绝，整个模型"
                            "加载失败。请改用 f16/f32，或去掉 -strict 让它"
                            "保持原 dtype");
                    } else {
                        LHM_WARN("{}: 行宽 {} 不是量化块 {} 的整数倍（{}），"
                                 "跳过量化保持原 dtype（否则加载期必失败）",
                                 t.name, cols, bs, lhm::quant::name(qt));
                        quant_it = false;
                        ++n_unaligned;
                        if (n_unaligned <= 3)
                            unaligned_sample +=
                                (unaligned_sample.empty() ? "" : ", ") +
                                t.name + "(" + std::to_string(cols) + "/" +
                                std::to_string(bs) + ")";
                    }
                }
            }
            // 输入张量已是量化 dtype 时：目标 dtype 与现 dtype 一致就原样
            // 透传；不同则必须从 -src 的 f32/f16 同名张量重新编码。
            const void* sdata  = data;
            uint32_t    sdtype = t.dtype;
            uint64_t    sbytes = tb;
                        const bool  in_quant = (t.dtype >= 8 && t.dtype <= 16);
            if (in_quant) {
                if (quant_it && (uint32_t)qt == t.dtype) {
                    quant_it = false;   // 目标一致：按原量化数据直接拷贝
                } else {
                    const LmfTensorInfo* st = nullptr;
                    for (const auto& x : src.tensors())
                        if (x.name == t.name) { st = &x; break; }
                    uint64_t sb = 0;
                    const void* sp = st ? src.tensor_data(t.name, &sb) : nullptr;
                                        if (!st || !sp || (st->dtype != 0 && st->dtype != 1 &&
                                                           st->dtype != 5)) {
                        if (quant_it)
                            die(t.name + " 需要重新编码为 " +
                                lhm::quant::name(qt) + "（现有 dtype " +
                                dtype_str(t.dtype) + "），但 -src 中没有可用的 "
                                "f32/f16 同名张量");
                        LHM_WARN("{}: 策略要求保持原 dtype，但 -src 中无同名 "
                                 "f32/f16 张量，保留输入 dtype {}", t.name,
                                 dtype_str(t.dtype));
                    } else {
                        sdata  = sp;
                        sdtype = st->dtype;
                        sbytes = sb;
                    }
                }
            }
            if (quant_it) {
                // 量化编码是纯块局部（基础块 32 / K-quant 超块 256），
                // 分块（256 对齐）量化与整体量化逐字节一致，因此超过
                // -max_mem_mb 预算的大张量可按块流式"反量化→量化→写"。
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
                    // f32 视图（源是 mmap 零拷贝，按元素段取）；数据可能
                    // 来自输入文件（f16 源）或 -src（补丁式再量化）
                                        if (sdtype == 0) {
                                            std::memcpy(f32buf.data(),
                                                        (const char*)sdata + off * 4,
                                                        (size_t)n * 4);
                                        } else {
                                            const Type st = sdtype == 5 ? Type::BF16 : Type::F16;
                                            lhm::quant::dequant_f32(
                                                st, (const char*)sdata + off * 2, n, f32buf.data());
                                        }
                    lhm::quant::quantize_f32(qt, f32buf.data(), n,
                                             qbuf.data());
                    out.add_tensor_chunk(qbuf.data(),
                                         lhm::quant::nbytes(qt, n));
                }
                bytes_out += qbytes;
                ++n_quant;
            } else {
                out.add_tensor(t.name, t.dims, sdtype, sdata, sbytes);
                bytes_out += sbytes;
                ++n_keep;
            }
        }
        out.close();

        std::string skipped;
        if (n_unaligned > 0)
            skipped = "（其中 " + std::to_string(n_unaligned) +
                      " 个行宽未对齐被跳过: " + unaligned_sample +
                      (n_unaligned > 3 ? ", ..." : "") + "）";
        std::printf("lhm-quantize: %s -> %s [-q %s%s%s]\n"
                    "  quantized: %d tensors, kept: %d tensors%s\n"
                    "  weights: %.2f MB -> %.2f MB (%.1f%%)\n",
                    in_path.c_str(), out_path.c_str(), FLAGS_q.c_str(),
                    FLAGS_assistant_q.empty() ? "" : " assistant_q=",
                    FLAGS_assistant_q.c_str(),
                    n_quant, n_keep, skipped.c_str(),
                    bytes_in / 1048576.0, bytes_out / 1048576.0,
                    100.0 * (double)bytes_out / (double)bytes_in);
        if (n_quant == 0)
            LHM_WARN("没有任何张量被量化（未达 -min_elems 或行宽未对齐）："
                     "产物权重与输入等价，只是多了 quant 标签");
        in.close();
    } catch (const std::exception& e) {
        die(e.what());
    }
    return 0;
}
