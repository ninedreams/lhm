// graph_dump: 打印已加载模型 decode 计算图的稳定快照。
//
// 用途：在重构前后对同一 .lmf 产出的 dump 逐行比对，确保图结构未变。
// 输出不含指针地址；-device 只影响设备指针是否绑定，cpu 下最稳定。
//
// Usage: graph_dump -m <model.lmf> [-device cpu|metal|auto]
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

#include "common/log.h"
#include "duma/duma.h"
#include "lmf/lmf.h"
#include "models/model.h"
#include "models/model_registry.h"
#include "models/qwen/qwen35.h"

namespace {

void usage() {
    std::fputs("usage: graph_dump -m <model.lmf> [-device cpu|metal|auto]\n",
               stderr);
}

} // namespace

int main(int argc, char** argv) {
    std::string path, device = "cpu";
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "-m") && i + 1 < argc) {
            path = argv[++i];
        } else if (!std::strcmp(argv[i], "-device") && i + 1 < argc) {
            device = argv[++i];
        } else if (!std::strcmp(argv[i], "-h") ||
                   !std::strcmp(argv[i], "--help")) {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "graph_dump: unknown arg '%s'\n", argv[i]);
            usage();
            return 2;
        }
    }
    if (path.empty()) {
        usage();
        return 2;
    }
    // 日志走 off：stdout 只承载 dump，便于逐行 diff
    lhm::log::init("off");
    try {
        lhm::LmfReader lmf;
        lmf.open(path);
        auto model = lhm::ModelRegistry::instance().create(lhm::parse_arch(lmf));
        if (!model) {
            std::fprintf(stderr, "graph_dump: no model for arch '%s'\n",
                         lhm::parse_arch(lmf).c_str());
            return 1;
        }
        const lhm::ModelConfig cfg = model->parse_config(lmf);
        duma::Context ctx(device);
        if (!model->init(cfg, ctx)) {
            std::fprintf(stderr, "graph_dump: model init failed\n");
            return 1;
        }
        if (!model->load_weights(lmf)) {
            std::fprintf(stderr, "graph_dump: load_weights failed\n");
            return 1;
        }
        auto* q = dynamic_cast<lhm::Qwen35*>(model.get());
        if (!q || !q->graph_exec()) {
            std::fprintf(stderr, "graph_dump: compute graph unavailable\n");
            return 1;
        }
        std::fputs(q->decode_graph().dump().c_str(), stdout);
        lmf.close();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "graph_dump: %s\n", e.what());
        return 1;
    }
}
