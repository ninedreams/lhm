// dbg_greedy：真实模型逐 token greedy 调试工具。
//
// 目的：定位“生成中途伪 EOS（回答截断/重复）”问题——
//   - 逐 token 打印 pos / top-2 token id 与 logit 值
//   - 检查 logits 是否出现 NaN/Inf（数值污染）
//   - 在指定位置（-pause）重复执行同一 token 三次，检查确定性
//   - 打印生成 token id 序列，便于对照 tokenizer 检查截断点
//
// 用法：
//   ./build/bin/dbg_greedy -m models/qwen3.5-4b-q4_k_m.lmf \
//       -prompt "写一首关于秋天的诗" -device cpu -max 200
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "duma/duma.h"
#include "lmf/lmf.h"
#include "models/model.h"
#include "models/model_registry.h"
#include "tokenizer/tokenizer.h"
#include "common/log.h"

using namespace lhm;

int main(int argc, char** argv) {
    std::string model_path, prompt = "写一首关于秋天的诗", backend = "cpu";
    bool use_chat = false, think_on = false;
    int max_new = 200, reserve = 1, ctx_len = 4096, pause = -1;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "-m") && i + 1 < argc) model_path = argv[++i];
        else if (!std::strcmp(argv[i], "-prompt") && i + 1 < argc) prompt = argv[++i];
        else if (!std::strcmp(argv[i], "-device") && i + 1 < argc) backend = argv[++i];
        else if (!std::strcmp(argv[i], "-max") && i + 1 < argc) max_new = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "-reserve") && i + 1 < argc) reserve = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "-ctx") && i + 1 < argc) ctx_len = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "-pause") && i + 1 < argc) pause = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "-chat")) use_chat = true;
        else if (!std::strcmp(argv[i], "-think")) { use_chat = true; think_on = true; }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "usage: dbg_greedy -m model.lmf [-prompt ..] "
                             "[-device cpu] [-max 200] [-pause pos]\n");
        return 1;
    }
    log::init("debug", "", 7, /*console=*/false);

    LmfReader lmf;
    lmf.open(model_path);
    std::string tok_json;
    if (!lmf.read_asset("tokenizer.json", tok_json)) {
        std::fprintf(stderr, "no embedded tokenizer\n");
        return 1;
    }
    Tokenizer tok;
    tok.load_from_memory(tok_json);

    auto model = ModelRegistry::instance().create(parse_arch(lmf));
    if (!model) { std::fprintf(stderr, "no model for arch\n"); return 1; }
    auto cfg = model->parse_config(lmf);
    cfg.reserve_cpus = reserve;
    if (ctx_len > 0 && cfg.max_ctx > ctx_len) cfg.max_ctx = ctx_len;
    duma::Context ctx(backend);
    if (!model->init(cfg, ctx)) { std::fprintf(stderr, "init failed\n"); return 1; }
    if (!model->load_weights(lmf)) { std::fprintf(stderr, "load failed\n"); return 1; }
    std::fprintf(stderr, "loaded: vocab=%d ctx=%d layers=%d\n",
                 cfg.vocab_size, cfg.max_ctx, cfg.n_layers);

    if (use_chat) {
        model->set_think_enabled(think_on && model->supports_think());
        prompt = model->build_chat_prompt(prompt);
    }
    auto ids = tok.encode(prompt);
    std::fprintf(stderr, "prompt tokens (%zu):", ids.size());
    for (int t : ids) std::fprintf(stderr, " %d", t);
    std::fprintf(stderr, "\n");

    // prefill：逐 token 递推（与 forward 一致）
    std::vector<float> logits;
    int pos = 0;
    for (int t : ids) {
        logits = model->forward({t}, pos++);
        if (logits.empty()) { std::fprintf(stderr, "prefill fail\n"); return 1; }
    }

    const int V = (int)logits.size();
    auto top2 = [&](const std::vector<float>& lg, int& a, int& b) {
        a = b = -1;
        for (int v = 0; v < V; ++v) {
            if (a < 0 || lg[v] > lg[a]) { b = a; a = v; }
            else if (b < 0 || lg[v] > lg[b]) b = v;
        }
    };
    auto report_nan = [&](const std::vector<float>& lg) {
        int n = 0;
        for (float x : lg) if (!std::isfinite(x)) ++n;
        if (n > 0)
            std::fprintf(stderr, "*** NaN/Inf in logits at pos=%d: %d/%d\n",
                         pos - 1, n, V);
        return n;
    };

    std::vector<int> gen;
    for (int i = 0; i < max_new && pos < cfg.max_ctx; ++i) {
        report_nan(logits);
        int a, b;
        top2(logits, a, b);
        const int next = a;
        if (pause >= 0 && pos == pause) {
            // 确定性检查：同一 (token, pos) 执行三次比对 logits
            std::fprintf(stderr, "pause at pos=%d: det check token=%d\n",
                         pos, next);
            auto l1 = model->forward({next}, pos);
            auto l2 = model->forward({next}, pos);
            double d = 0;
            for (int v = 0; v < V; ++v)
                d = std::max(d, (double)std::fabs(l1[v] - l2[v]));
            std::fprintf(stderr, "det: max |l1-l2| = %g\n", d);
        }
        std::fprintf(stderr,
                     "[%3d] pos=%4d next=%7d logit=%9.4f | 2nd=%7d %9.4f\n",
                     i, pos, next, logits[a], b, logits[b]);
        if (next == tok.eot_id() || next == tok.im_end_id()) {
            std::fprintf(stderr, "STOP token %d at step %d (pos=%d)\n",
                         next, i, pos);
            break;
        }
        gen.push_back(next);
        logits = model->forward({next}, pos++);
        if (logits.empty()) break;
    }
    std::fprintf(stderr, "gen ids (%zu):", gen.size());
    for (int t : gen) std::fprintf(stderr, " %d", t);
    std::fprintf(stderr, "\ntext: %s\n", tok.decode(gen, true).c_str());
    return 0;
}
