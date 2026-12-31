// lhm-dbg-logits：模型 logits 指纹工具（迁移对照用）。
//
// 目的：把「同一个 lmf + 同一个 token 序列」的 logits 全量打印出来，供
// 迁移前后二进制逐位对拍（手写 step → 计算图）。只调用公开的
// Model::forward / forward_all，不含任何模型内部依赖。
//
// 用法：
//   ./build/bin/lhm-dbg-logits -m model.lmf [-device cpu] [-seq 10,11,5,7]
// 输出（stdout，可直接 diff）：
//   pos=<p> logits=<v0> <v1> ...
//   verify n_last=<k> logits=<...>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "lmf/lmf.h"
#include "models/model.h"
#include "models/model_registry.h"

using namespace lhm;

static std::vector<int> parse_seq(const char* s) {
    std::vector<int> v;
    std::string cur;
    for (const char* p = s; *p; ++p) {
        if (*p == ',') {
            if (!cur.empty()) v.push_back(std::atoi(cur.c_str()));
            cur.clear();
        } else if (*p >= '0' && *p <= '9') {
            cur.push_back(*p);
        }
    }
    if (!cur.empty()) v.push_back(std::atoi(cur.c_str()));
    return v;
}

static void dump(const char* tag, const std::vector<float>& lg) {
    std::printf("%s logits=", tag);
    for (float x : lg) std::printf("%.9g ", (double)x);
    std::printf("\n");
}

int main(int argc, char** argv) {
    std::string model_path, backend = "cpu";
    std::vector<int> seq{10, 11, 5, 7, 22, 10, 11, 5, 7, 22, 10, 11};
    int n_last = 3;
    bool multimodal = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "-m") && i + 1 < argc) model_path = argv[++i];
        else if (!std::strcmp(argv[i], "-device") && i + 1 < argc)
            backend = argv[++i];
        else if (!std::strcmp(argv[i], "-seq") && i + 1 < argc)
            seq = parse_seq(argv[++i]);
        else if (!std::strcmp(argv[i], "-n_last") && i + 1 < argc)
            n_last = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "-multimodal")) multimodal = true;
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "usage: lhm-dbg-logits -m model.lmf "
                             "[-device cpu] [-seq 1,2,3] [-n_last 3]\n");
        return 1;
    }
    LmfReader lmf;
    lmf.open(model_path);
    if (lmf.tensors().empty()) {
        std::fprintf(stderr, "open failed\n");
        return 1;
    }
    auto model = ModelRegistry::instance().create(parse_arch(lmf));
    if (!model) { std::fprintf(stderr, "no model for arch\n"); return 1; }
    ModelConfig cfg = model->parse_config(lmf);
    cfg.multimodal = multimodal;   // 默认与 lhm-cli 一致：不加载视觉塔
    // 本工具只跑短序列：像 engine 的 fit_ctx 一样压小上下文，避免按模型
    // 原生 max_ctx 分配超大 KV cache（大模型在 Metal 上会 Insufficient Memory）。
    if (cfg.max_ctx > 512) cfg.max_ctx = 512;
    if (!model->init(cfg, backend)) { std::fprintf(stderr, "init failed\n"); return 1; }
    if (!model->load_weights(lmf)) { std::fprintf(stderr, "load failed\n"); return 1; }

    std::printf("# arch=%s vocab=%d seq=%zu\n", cfg.arch.c_str(),
                cfg.vocab_size, seq.size());
    // 逐 token decode（每步都取 logits）
    for (size_t i = 0; i < seq.size(); ++i) {
        char tag[64];
        std::snprintf(tag, sizeof(tag), "pos=%d", (int)i);
        dump(tag, model->forward({seq[i]}, (int)i));
    }
    // 批量 verify（forward_all）：最后 n_last 个位置的 logits
    {
        char tag[64];
        std::snprintf(tag, sizeof(tag), "verify n_last=%d", n_last);
        dump(tag, model->forward_all(seq, 0, n_last));
    }
    return 0;
}