// dbg_kcheck：融合 K-quant 内核 vs 标量参考，在真实权重块上对比。
//
// 单元测试用随机编码数据；真实权重的 d/scale/位流可能触发未覆盖的
// 内核分支。本工具直接从量化 lmf 的张量数据取前 N 块，对比：
//   dot_q4k_block_v / dot_q6k_block_v（AVX2 快速路径，wgemv 热路径）
//   vs
//   dot_q4k_block / dot_q6k_block（标量参考）
// 超阈值的块打印诊断（d、scales、首字节）。
//
// 用法：
//   ./build/bin/dbg_kcheck -q models/qwen3.5-4b-q4_k_m.lmf \
//       [-t tensor.name] [-blocks 64] [-thresh 1e-4]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "lmf/lmf.h"
#include "models/kquant_dot.h"
#include "quant/quant.h"

#if !defined(__AVX2__) || !defined(__FMA__)
#error "dbg_kcheck requires AVX2+FMA build"
#endif

using namespace lhm;

namespace {

int check_tensor(const LmfReader& lmf, const std::string& name,
                 int nblocks, double thresh) {
    const LmfTensorInfo* info = nullptr;
    for (const auto& t : lmf.tensors())
        if (t.name == name) { info = &t; break; }
    if (!info) { std::printf("%-56s MISSING\n", name.c_str()); return 0; }
    const uint8_t* p = (const uint8_t*)lmf.tensor_data(name, nullptr);
    if (!p) return 0;
    const quant::Type t = (quant::Type)info->dtype;
    const int64_t elems = [&] {
        int64_t n = 1;
        for (auto d : info->dims) n *= d;
        return n;
    }();
    const int64_t avail_blocks = elems / 256;
    if (nblocks > avail_blocks) nblocks = (int)avail_blocks;
    if (nblocks <= 0) return 0;

    // 随机 x（固定 seed，可复现）
    std::mt19937 rng(20261213);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> x((size_t)nblocks * 256);
    for (auto& v : x) v = dist(rng);

    int    bad = 0;
    double max_rel = 0, max_abs = 0;
    int    worst_blk = -1;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* blk = p + (size_t)b * (t == quant::Type::Q6_K ? 202 : 138);
        const float*   xb  = x.data() + (size_t)b * 256;
        // 每块独立算：参考 vs 快速（快速内核按 64 元素组推进 x 的
        // 预排列，Q4_K；Q6_K 按 16 元素段）
        double ref, fast;
        if (t == quant::Type::Q6_K) {
            ref = dot_q6k_block(blk, xb, 0.f);
            float xp[256];
            for (int s = 0; s < 16; ++s)
                q6k_permute_x16(xb + s * 16, xp + s * 16);
            __m128 acc[4] = {_mm_setzero_ps(), _mm_setzero_ps(),
                             _mm_setzero_ps(), _mm_setzero_ps()};
            dot_q6k_block_v(blk, xp, acc);
            fast = q6k_hsum(acc);
        } else if (t == quant::Type::Q4_K) {
            ref = dot_q4k_block(blk, xb, 0.f);
            float xp[256];
            for (int g = 0; g < 4; ++g)
                q4k_permute_x64(xb + g * 64, xp + g * 64);
            __m256 acc[8];
            for (auto& a : acc) a = _mm256_setzero_ps();
            dot_q4k_block_v(blk, xp, acc);
            fast = q4k_hsum(acc);
        } else {
            continue;  // 非块量化类型跳过
        }
        const double denom = std::max(1e-9, std::fabs(ref));
        const double r     = std::fabs(ref - fast) / denom;
        if (r > max_rel) { max_rel = r; worst_blk = b; }
        max_abs = std::max(max_abs, std::fabs(ref - fast));
        if (r > thresh) {
            ++bad;
            if (bad <= 3) {
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                std::printf("  BAD blk %d: ref=%.6f fast=%.6f rel=%.2e "
                            "d_f16=0x%04x sc=%02x %02x data0=%02x\n",
                            b, ref, fast, r, dh, blk[2], blk[3], blk[10]);
            }
        }
    }
    std::printf("%-56s dtype=%2u blocks=%5d bad=%d max_rel=%.3e "
                "max_abs=%.3e (blk %d)\n",
                name.c_str(), (unsigned)t, nblocks, bad, max_rel, max_abs,
                worst_blk);
    return bad;
}

} // namespace

int main(int argc, char** argv) {
    std::string q_path, tensor;
    int nblocks = 256;
    double thresh = 1e-4;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "-q") && i + 1 < argc) q_path = argv[++i];
        else if (!std::strcmp(argv[i], "-t") && i + 1 < argc) tensor = argv[++i];
        else if (!std::strcmp(argv[i], "-blocks") && i + 1 < argc)
            nblocks = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "-thresh") && i + 1 < argc)
            thresh = std::atof(argv[++i]);
    }
    if (q_path.empty()) {
        std::fprintf(stderr, "usage: dbg_kcheck -q quant.lmf "
                             "[-t tensor.name] [-blocks 256] [-thresh 1e-4]\n");
        return 1;
    }
    LmfReader lmf;
    lmf.open(q_path);
    if (!tensor.empty()) {
        const int bad = check_tensor(lmf, tensor, nblocks, thresh);
        return bad > 0 ? 2 : 0;
    }
    const char* names[] = {
        "model.layers.0.mlp.gate_proj.weight",   // Q4_K
        "model.layers.0.mlp.up_proj.weight",     // Q4_K
        "model.layers.0.mlp.down_proj.weight",   // Q6_K（敏感档）
        "model.layers.0.linear_attn.out_proj.weight",
        "model.layers.3.self_attn.q_proj.weight",
        "model.layers.3.self_attn.v_proj.weight",  // Q6_K
        "model.layers.3.self_attn.o_proj.weight",
        "model.embed_tokens.weight",
    };
    int total_bad = 0;
    for (const char* n : names) total_bad += check_tensor(lmf, n, nblocks, thresh);
    std::printf("total bad blocks: %d\n", total_bad);
    return total_bad > 0 ? 2 : 0;
}
