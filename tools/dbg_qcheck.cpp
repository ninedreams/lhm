// dbg_qcheck：量化模型数值校验。
//
// 对同一张量在 f16 源 lmf 与量化 lmf 中分别反量化为 f32，
// 统计 max/mean 绝对误差与相对误差，判别“量化产物坏了”还是
// “推理路径坏了”。默认抽查混合策略各档代表张量，-t 指定张量名。
//
// 用法：
//   ./build/bin/dbg_qcheck -f models/qwen3.5-4b-f16.lmf \
//       -q models/qwen3.5-4b-q4_k_m.lmf [-t tensor.name] [-rows 4]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "lmf/lmf.h"
#include "quant/quant.h"

using namespace lhm;

namespace {

uint32_t q_dtype(const std::string& name, const LmfReader& lmf) {
    for (const auto& t : lmf.tensors())
        if (t.name == name) return t.dtype;
    return 0;
}

// 反量化前 rows 行（块量化的行按块反量化，行数取块行数）。
// 张量缺失时返回空（调用方跳过），不抛异常。
std::vector<float> dequant_rows(const LmfReader& lmf, const std::string& name,
                                int64_t rows) {
    std::vector<float> out;
    const LmfTensorInfo* info = nullptr;
    for (const auto& t : lmf.tensors())
        if (t.name == name) { info = &t; break; }
    if (!info) return out;
    const uint8_t* p = (const uint8_t*)lmf.tensor_data(name, nullptr);
    if (!p) return out;
    int64_t cols = 1;
    for (auto d : info->dims) cols *= d;
    const int64_t total = cols;
    cols = info->dims.size() >= 2 ? info->dims.back() : total;
    const int64_t nrows = info->dims.size() >= 2 ? total / cols : 1;
    if (rows > nrows) rows = nrows;
    const quant::Type t = (quant::Type)info->dtype;
    const uint64_t rb = quant::nbytes(t, (uint64_t)cols);
    out.resize((size_t)rows * (size_t)cols);
    quant::dequant_f32(t, p, (uint64_t)(rows * cols), out.data());
    (void)rb;
    return out;
}

int check_pair(const LmfReader& f16, const LmfReader& q,
               const std::string& name, int64_t rows) {
    auto a = dequant_rows(f16, name, rows);
    auto b = dequant_rows(q, name, rows);
    if (a.empty() || b.empty() || a.size() != b.size()) {
        std::printf("%-58s MISSING (f16=%zu q=%zu)\n", name.c_str(),
                    a.size(), b.size());
        return 1;
    }
    double max_abs = 0, sum_abs = 0, sum_ref = 0;
    int    max_i = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double)a[i] - (double)b[i]);
        sum_abs += d;
        sum_ref += std::fabs((double)a[i]);
        if (d > max_abs) { max_abs = d; max_i = (int)i; }
    }
    const double mean_abs = sum_abs / (double)a.size();
    const double denom = sum_ref / (double)a.size();
    std::printf("%-58s n=%8zu dtype_q=%3u  max_abs=%.5f (elem %d: "
                "%.4f vs %.4f)  mean_abs=%.6f  rel=%.4f\n",
                name.c_str(), a.size(), q_dtype(name, q), max_abs, max_i,
                (double)a[(size_t)max_i], (double)b[(size_t)max_i],
                mean_abs, denom > 0 ? mean_abs / denom : 0.0);
    return 0;
}

} // namespace

// 全量校验：q4 文件中每个张量与 f16 源逐元素对比，按相对误差排序
// 打印最差的前 12 个（发现局部损坏的层/张量）。
int check_full(const LmfReader& f16r, const LmfReader& qr, int top_n) {
    struct Item { std::string name; uint32_t dtype; double rel; double max_abs; };
    std::vector<Item> items;
    std::vector<float> a, b;
    for (const auto& t : qr.tensors()) {
        // 跳过非权重张量（int 型等）：dims 为空或 dtype 未知
        if (t.dims.empty()) continue;
        const LmfTensorInfo* src = nullptr;
        for (const auto& s : f16r.tensors())
            if (s.name == t.name) { src = &s; break; }
        if (!src) continue;
        const uint8_t* pa = (const uint8_t*)f16r.tensor_data(t.name, nullptr);
        const uint8_t* pb = (const uint8_t*)qr.tensor_data(t.name, nullptr);
        if (!pa || !pb) continue;
        int64_t n = 1;
        for (auto d : t.dims) n *= d;
        if (n < 4096) continue;  // 小张量（norm 等）意义不大
        a.resize((size_t)n); b.resize((size_t)n);
        quant::dequant_f32((quant::Type)src->dtype, pa, (uint64_t)n, a.data());
        quant::dequant_f32((quant::Type)t.dtype, pb, (uint64_t)n, b.data());
        double sabs = 0, sref = 0, mabs = 0;
        for (int64_t i = 0; i < n; ++i) {
            const double d = std::fabs((double)a[(size_t)i] - (double)b[(size_t)i]);
            sabs += d; sref += std::fabs((double)a[(size_t)i]);
            if (d > mabs) mabs = d;
        }
        const double rel = sref > 0 ? sabs / sref : 0;
        items.push_back({t.name, t.dtype, rel, mabs});
    }
    std::sort(items.begin(), items.end(),
              [](const Item& x, const Item& y) { return x.rel > y.rel; });
    std::printf("checked %zu tensors; worst by mean-rel error:\n", items.size());
    for (size_t i = 0; i < items.size() && (int)i < top_n; ++i)
        std::printf("  %-58s dtype=%2u rel=%.4f max_abs=%.5f\n",
                    items[i].name.c_str(), items[i].dtype,
                    items[i].rel, items[i].max_abs);
    // 统计分布
    double s = 0;
    for (auto& it : items) s += it.rel;
    if (!items.empty())
        std::printf("mean rel across tensors: %.4f\n", s / items.size());
    return 0;
}

int main(int argc, char** argv) {
    std::string f16_path, q_path, tensor;
    int64_t rows = 8;
    bool full = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "-f") && i + 1 < argc) f16_path = argv[++i];
        else if (!std::strcmp(argv[i], "-q") && i + 1 < argc) q_path = argv[++i];
        else if (!std::strcmp(argv[i], "-t") && i + 1 < argc) tensor = argv[++i];
        else if (!std::strcmp(argv[i], "-rows") && i + 1 < argc) rows = std::atoll(argv[++i]);
        else if (!std::strcmp(argv[i], "-full")) full = true;
    }
    if (f16_path.empty() || q_path.empty()) {
        std::fprintf(stderr, "usage: dbg_qcheck -f f16.lmf -q quant.lmf "
                             "[-t tensor.name] [-rows 8]\n");
        return 1;
    }
    LmfReader f16, q;
    f16.open(f16_path);
    q.open(q_path);

    if (full) {
        check_full(f16, q, 15);
        return 0;
    }
    if (!tensor.empty()) {
        check_pair(f16, q, tensor, rows);
        return 0;
    }
    // 抽查各档代表张量：Q4_K 主档 / Q6_K 敏感档 / 小张量
    const char* names[] = {
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.0.linear_attn.in_qkv.weight",
        "model.layers.0.linear_attn.in_z.weight",
        "model.layers.0.linear_attn.in_a.weight",
        "model.layers.0.linear_attn.in_b.weight",
        "model.layers.0.linear_attn.out_proj.weight",
        "model.layers.3.self_attn.q_proj.weight",
        "model.layers.3.self_attn.k_proj.weight",
        "model.layers.3.self_attn.v_proj.weight",
        "model.layers.3.self_attn.o_proj.weight",
        "model.embed_tokens.weight",
        "lm_head.weight",
    };
    for (const char* n : names) check_pair(f16, q, n, rows);
    return 0;
}
