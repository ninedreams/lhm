// lhm-lmf-inspect: print KV metadata and the tensor table of an lmf file.
#include <cstdio>
#include <string>

#include <gflags/gflags.h>

#include "common/log.h"
#include "lmf/lmf.h"

DEFINE_bool(kv, false, "print only the KV metadata section");
DEFINE_bool(tensors, false, "print only the tensor table");

namespace {

const char* dtype_name(uint32_t dt) {
    switch (dt) {
        case 0: return "f32";
        case 1: return "f16";
        case 2: return "i32";
        case 3: return "i64";
        case 4: return "u8";
        case 5: return "bf16";
        case 8: return "q8_0";
        case 9: return "q4_0";
        case 10: return "q2_k";
        case 11: return "q3_k";
        case 12: return "q4_k";
        case 13: return "q5_k";
        case 14: return "q6_k";
        case 15: return "q8_k";
        case 16: return "fp8";
        default: return "?";
    }
}

[[noreturn]] void die(const std::string& msg) {
    LHM_CRITICAL("lhm-lmf-inspect: {}", msg);
    std::exit(1);
}

} // namespace

int main(int argc, char** argv) {
    gflags::ParseCommandLineFlags(&argc, &argv, true);
    if (argc < 2) die("usage: lhm-lmf-inspect <model.lmf> [-kv | -tensors]");

    const std::string path = argv[1];
    // default: print both; -kv / -tensors select one section
    bool want_kv      = !FLAGS_tensors;
    bool want_tensors = !FLAGS_kv;

    lhm::LmfReader r;
    try {
        r.open(path);
    } catch (const std::exception& e) {
        die(e.what());
    }

    uint64_t total_bytes = 0;
    for (auto& t : r.tensors()) total_bytes += t.size;

    std::printf("file: %s\n", path.c_str());
    std::printf("tensors: %zu  data bytes: %llu\n", r.tensors().size(),
                (unsigned long long)total_bytes);

    if (want_kv && !r.assets().empty()) {
        std::printf("\n== assets ==\n");
        for (auto& a : r.assets())
            std::printf("%-24s %10llu bytes @ %llu\n", a.key.c_str(),
                        (unsigned long long)a.size,
                        (unsigned long long)a.offset);
    }

    if (want_kv) {
        std::printf("\n== metadata ==\n");
        for (auto& kv : r.kv()) {
            switch (kv.type) {
                case lhm::LmfKVType::STRING: std::printf("%s = \"%s\"\n", kv.key.c_str(), kv.s.c_str()); break;
                case lhm::LmfKVType::INT:    std::printf("%s = %lld\n", kv.key.c_str(), (long long)kv.i); break;
                case lhm::LmfKVType::FLOAT:  std::printf("%s = %g\n", kv.key.c_str(), kv.f); break;
                case lhm::LmfKVType::BOOL:   std::printf("%s = %s\n", kv.key.c_str(), kv.b ? "true" : "false"); break;
                case lhm::LmfKVType::ARRAY_STRING:
                    std::printf("%s = [ %zu strings ]\n", kv.key.c_str(), kv.as.size());
                    break;
                case lhm::LmfKVType::ARRAY_INT:
                    std::printf("%s = [ %zu ints ]\n", kv.key.c_str(), kv.ai.size());
                    break;
                case lhm::LmfKVType::ARRAY_FLOAT:
                    std::printf("%s = [ %zu floats ]\n", kv.key.c_str(), kv.af.size());
                    break;
            }
        }
    }

    if (want_tensors) {
        std::printf("\n== tensors ==\n");
        std::printf("%-55s %-8s %-10s %10s\n", "name", "dtype", "shape", "bytes");
        for (auto& t : r.tensors()) {
            std::string shape = "[";
            for (size_t i = 0; i < t.dims.size(); ++i) {
                if (i) shape += ",";
                shape += std::to_string(t.dims[i]);
            }
            shape += "]";
            std::printf("%-55s %-8s %-10s %10llu\n", t.name.c_str(),
                        dtype_name(t.dtype), shape.c_str(),
                        (unsigned long long)t.size);
        }
    }
    return 0;
}
