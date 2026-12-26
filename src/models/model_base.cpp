// ModelBase 实现：权重访问 / 反量化 / 多线程 gemv / CPU 预算。
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cstring>
#include <thread>

#include "models/model_base.h"
#include "models/kquant_dot.h"

#include "common/log.h"

namespace lhm {

using lhm::quant::Type;

namespace {

// lmf dtype 码 -> 集中量化标准 Type。未知码必须报错：静默回退 F16 会让
// "文件损坏/新格式"表现为读错长度的垃圾数值，而不是加载失败。
bool dtype_to_type(uint32_t dt, Type& out) {
    switch (dt) {
        case 1:  out = Type::F16;  return true;
        case 5:  out = Type::BF16; return true;
        case 8:  out = Type::Q8_0; return true;
        case 9:  out = Type::Q4_0; return true;
        case 10: out = Type::Q2_K; return true;
        case 11: out = Type::Q3_K; return true;
        case 12: out = Type::Q4_K; return true;
        case 13: out = Type::Q5_K; return true;
        case 14: out = Type::Q6_K; return true;
        case 15: out = Type::Q8_K; return true;
        case 16: out = Type::FP8;  return true;
        default: return false;
    }
}

// n 个元素在该 dtype 码下的期望字节数；0 表示 dtype 码非法。
uint64_t tensor_nbytes(uint32_t dtype, uint64_t elems) {
    if (dtype == 0)  return elems * sizeof(float);   // f32
    Type t;
    if (!dtype_to_type(dtype, t)) return 0;
    return lhm::quant::nbytes(t, elems);
}

} // namespace

// K-quant 融合反量化 + 点积内核（Q4_K / Q6_K 单块）：
// arm64 NEON / x86-64 AVX2+FMA / 标量参考三路实现，见 kquant_dot.h。
// wgemv / wgemv2 热路径：寄存器内完成解包-减 mid-乘因子-FMA，
// 免去整行反量化写回 rowbuf 再重读的访存往返。

// 融合路径启用条件：SIMD 可用（arm64 NEON 或 x86-64 AVX2+FMA）。
// x86 需 -march=x86-64-v3（CMake 自动加）；否则标量回退不融合。
#if defined(__aarch64__) || (defined(__AVX2__) && defined(__FMA__))
#define LHM_KQ_FUSED 1
#endif

// 调试开关：LHM_NO_KQ_FUSED=1 时禁用融合路径，走反量化+dot 通用
// 路径（A/B 数值对照用；q4k/q6k_fused_ok 每次调用查询，static 缓存）。
static inline bool kq_fused_disabled() {
#if defined(LHM_KQ_FUSED)
    static const bool v = std::getenv("LHM_NO_KQ_FUSED") != nullptr;
    return v;
#else
    return true;
#endif
}

// Q4_K 融合路径可用性：块对齐（cols % 256 == 0）且 SIMD 可用。
static inline bool q4k_fused_ok(const ModelBase::WMat& w) {
#if defined(LHM_KQ_FUSED)
    return w.dtype == 12 && w.cols > 0 && (w.cols % 256) == 0 &&
           !kq_fused_disabled();
#else
    (void)w;
    return false;
#endif
}

// Q4_K 行字节数（cols 已保证 256 对齐时 = 块数 x 138）。
static inline int64_t q4k_rowbytes(const ModelBase::WMat& w) {
    return (w.cols / 256) * 138;
}

// Q6_K 融合路径（v_proj/down_proj 敏感层，约占 20% 参数量）。
static inline bool q6k_fused_ok(const ModelBase::WMat& w) {
#if defined(LHM_KQ_FUSED)
    return w.dtype == 14 && w.cols > 0 && (w.cols % 256) == 0 &&
           !kq_fused_disabled();
#else
    (void)w;
    return false;
#endif
}

static inline int64_t q6k_rowbytes(const ModelBase::WMat& w) {
    return (w.cols / 256) * 202;  // nbytes(Q6_K, cols) = 块数 x 202
}

// ---------------------------------------------------------------------------
// weight helpers
// ---------------------------------------------------------------------------

ModelBase::WMat ModelBase::find_wmat(const LmfReader& lmf,
                                     const std::string& name) const {
    WMat w;
    for (const auto& t : lmf.tensors()) {
        if (t.name != name) continue;
        if (t.dims.size() < 2) {
            LHM_ERROR("find_wmat: {} ndim={}（期望 >=2D 权重矩阵）", name,
                      t.dims.size());
            return w;
        }
        // ndim>2（如视觉塔 conv3d 权重 [out,in,kT,kH,kW]）按行主序
        // 展平为 (rows, cols)：行内连续，gemm 语义不变
        const int64_t rows = t.dims[0];
        int64_t       cols = 1;
        for (size_t d = 1; d < t.dims.size(); ++d) cols *= t.dims[d];
        if (rows <= 0 || cols <= 0) {
            LHM_ERROR("find_wmat: {} 形状非法 [{} x {}]", name, rows, cols);
            return w;
        }
        uint64_t bytes = 0;
        const void* data = lmf.tensor_data(name, &bytes);
        if (!data) {
            LHM_ERROR("find_wmat: {} 数据缺失", name);
            return w;
        }
        // 形状 x dtype 的字节数必须与文件内实际长度一致：否则后续
        // gemv/反量化会按 rows*cols 越界读（checkpoint 与 config 错配、
        // 文件损坏、未支持的新 dtype 都走这条路）。
        const uint64_t elems  = (uint64_t)rows * (uint64_t)cols;
        const uint64_t expect = tensor_nbytes(t.dtype, elems);
        if (expect == 0) {
            LHM_ERROR("find_wmat: {} dtype 码 {} 非法", name, (int)t.dtype);
            return w;
        }
                // 块量化要求行宽是块大小整数倍：dequant_row 按 row*cols 定位块，
                // 行宽不对齐时整行反量化会跨块错位。f32/f16/bf16 无块约束。
                        if (t.dtype != 0 && t.dtype != 1 && t.dtype != 5) {
                            const int bs =
                                (t.dtype == 8 || t.dtype == 9 || t.dtype == 16) ? 32 : 256;
            if ((cols % bs) != 0) {
                LHM_ERROR("find_wmat: {} 行宽 {} 不是量化块 {} 的整数倍"
                          "（hidden_size/vocab_size 与量化类型不匹配）",
                          name, cols, bs);
                return w;
            }
        }
        if (bytes < expect) {
            LHM_ERROR("find_wmat: {} [{} x {}] dtype={} 尺寸不符："
                      "期望 {} 字节，文件内 {} 字节",
                      name, rows, cols, (int)t.dtype, (unsigned long long)expect,
                      (unsigned long long)bytes);
            return w;
        }
        if (bytes > expect)
            LHM_DEBUG("find_wmat: {} 尾部多出 {} 字节（按 {} 字节读取）", name,
                      (unsigned long long)(bytes - expect),
                      (unsigned long long)expect);
        w.dtype = t.dtype;
        w.rows  = rows;
        w.cols  = cols;
        w.data  = (const uint8_t*)data;
        return w;
    }
    return w;
}

bool ModelBase::load_f32vec(const LmfReader& lmf, const std::string& name,
                            std::vector<float>& out) {
    for (const auto& t : lmf.tensors()) {
        if (t.name != name) continue;
        uint64_t bytes = 0;
        const void* p = lmf.tensor_data(name, &bytes);
        if (!p) {
            LHM_ERROR("load_f32vec: {} 数据缺失", name);
            return false;
        }
        int64_t elems = 1;
        for (auto d : t.dims) elems *= d;
        if (elems <= 0) {
            LHM_ERROR("load_f32vec: {} 元素数非法 ({})", name, elems);
            return false;
        }
        const uint64_t n    = (uint64_t)elems;
        const uint64_t need = tensor_nbytes(t.dtype, n);
        if (need == 0) {
            LHM_ERROR("load_f32vec: {} dtype 码 {} 非法", name, (int)t.dtype);
            return false;
        }
        if (bytes < need) {
            LHM_ERROR("load_f32vec: {} dtype={} 尺寸不符：期望 {} 字节，"
                      "文件内 {} 字节",
                      name, (int)t.dtype, (unsigned long long)need,
                      (unsigned long long)bytes);
            return false;
        }
        out.assign((size_t)n, 0.f);
        if (t.dtype == 0) {           // f32
            std::memcpy(out.data(), p, (size_t)n * sizeof(float));
        } else {
            Type tt;
            if (!dtype_to_type(t.dtype, tt)) return false;
            lhm::quant::dequant_f32(tt, p, n, out.data());
        }
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// dequant / wgemv
// ---------------------------------------------------------------------------

// 反量化 W 的连续 span（start_elem 起共 n 个元素，要求与块边界对齐或
// f32/f16/bf16）。F16/BF16 无块结构，走 quant::dequant_f32。
void ModelBase::dequant_span(const WMat& w, int64_t start_elem, int64_t n,
                             float* out) const {
    const uint8_t* base = w.data;
    if (w.dtype == 0) {  // f32
        std::memcpy(out, base + (size_t)start_elem * 4, (size_t)n * 4);
        return;
    }
    Type t = Type::F16;
    if (!dtype_to_type(w.dtype, t)) {
        // 加载期 find_wmat 已拒绝非法 dtype；此处仅作防御，绝不按
        // 错误长度解读内存。
        LHM_CRITICAL("model_base: 非法 dtype {} 进入反量化路径", (int)w.dtype);
        std::fill(out, out + n, 0.f);
        return;
    }
    const uint8_t* src = base;
    int64_t skip = 0;
    if (start_elem != 0) {
                if (t == Type::F16 || t == Type::BF16) {
                    // f16/bf16 无块结构：任意对齐的 span 直接按 2 字节/元素偏移
                    lhm::quant::dequant_f32(t, src + (size_t)start_elem * 2,
                                            (uint64_t)n, out);
                    return;
                }
                // 块量化：块大小 32/256，要求 start_elem 对齐块边界
                const int bs =
                    (t == Type::Q8_0 || t == Type::Q4_0 || t == Type::FP8) ? 32 : 256;
        if (start_elem % bs != 0) {
            // 对齐由配置决定（hidden/vocab 必须是块大小整数倍），加载期
            // find_wmat 已按 cols%bs 拦截；此处仅防御：不走错误偏移、
            // 不 exit(1) 杀进程，输出确定值并留痕。
            LHM_CRITICAL("model_base: 未对齐的反量化 span start={} block={}"
                         "（加载期校验缺失）",
                         (long long)start_elem, bs);
            std::fill(out, out + n, 0.f);
            return;
        }
        skip = (int64_t)lhm::quant::nbytes(t, (uint64_t)start_elem);
    }
    lhm::quant::dequant_f32(t, src + skip, (uint64_t)n, out);
}

ModelBase::WMat ModelBase::rows_slice(const WMat& w, int64_t off,
                                     int64_t rows) {
    WMat out = w;
    if (rows > 0) out.rows = rows;
    if (off > 0) out.data = w.data + tensor_nbytes(w.dtype, (uint64_t)(off * w.cols));
    return out;
}

void ModelBase::dequant_row(const WMat& w, int64_t row, float* out) const {
    dequant_span(w, row * w.cols, w.cols, out);
}

// y (rows) = W @ x；行方向张量并行（每 CPU 1/n 行，最后一段吸收余数）
void ModelBase::wgemv(const WMat& w, const float* x, float* y) const {
    const int64_t R = w.rows;
    if (R == 0) return;
    // 纯 CPU 参考实现。Metal/CUDA 路由已上移到 src/kernels 的
    // gemv_dispatch（按 KernelTable 的 BackendCapability 判定）。
#if defined(LHM_KQ_FUSED)
    // Q4_K 主权重类型：融合反量化 + 点积（免 rowbuf 中转）。
    // x86 AVX2：256-bit 移位分道解包（零 shuffle，绕开 Intel p5
    // 饱和；x 经 q4k_permute_x64 8x8 转置一次，全行复用）。
    // 其余平台：NEON/标量 unpack 管线。
    if (q4k_fused_ok(w)) {
        const int64_t rb = q4k_rowbytes(w);
#if defined(__AVX2__) && defined(__FMA__)
        std::vector<float> xp((size_t)w.cols);
        for (int64_t g = 0; g < w.cols / 64; ++g)
            q4k_permute_x64(x + g * 64, xp.data() + g * 64);
        parallel_for(R, 1024, [&](int64_t r0, int64_t r1) {
            const uint8_t* p = w.data + (size_t)r0 * rb;
            for (int64_t r = r0; r < r1; ++r) {
                __m256 acc[8];
                for (auto& a : acc) a = _mm256_setzero_ps();
                for (int64_t e = 0; e < w.cols; e += 256) {
                    dot_q4k_block_v(p, xp.data() + e, acc);
                    p += 138;
                }
                y[r] = q4k_hsum(acc);
            }
        });
        return;
#else
        parallel_for(R, 1024, [&](int64_t r0, int64_t r1) {
            const uint8_t* p = w.data + (size_t)r0 * rb;
            for (int64_t r = r0; r < r1; ++r) {
                float acc = 0.f;
                for (int64_t e = 0; e < w.cols; e += 256) {
                    acc = dot_q4k_block(p, x + e, acc);
                    p += 138;
                }
                y[r] = acc;
            }
        });
        return;
#endif
    }
    // Q6_K 敏感层（down/v_proj）：融合解包 + 点积。
    // x86 AVX2：slli/srli 移位分道解包（q6k_permute_x16 预排列 x，
    // 一次排列全行复用；标量滑窗版实测占 decode ~41% CPU，此路径
    // 约 4-5x）。其余平台：标量滑窗解包 + 向量点积。
    if (q6k_fused_ok(w)) {
        const int64_t rb = q6k_rowbytes(w);
#if defined(__AVX2__) && defined(__FMA__)
        std::vector<float> xp((size_t)w.cols);
        for (int64_t s = 0; s < w.cols / 16; ++s)
            q6k_permute_x16(x + s * 16, xp.data() + s * 16);
        parallel_for(R, 1024, [&](int64_t r0, int64_t r1) {
            const uint8_t* p = w.data + (size_t)r0 * rb;
            for (int64_t r = r0; r < r1; ++r) {
                __m128 acc[4] = {_mm_setzero_ps(), _mm_setzero_ps(),
                                 _mm_setzero_ps(), _mm_setzero_ps()};
                for (int64_t e = 0; e < w.cols; e += 256) {
                    dot_q6k_block_v(p, xp.data() + e, acc);
                    p += 202;
                }
                y[r] = q6k_hsum(acc);
            }
        });
        return;
#else
        parallel_for(R, 1024, [&](int64_t r0, int64_t r1) {
            const uint8_t* p = w.data + (size_t)r0 * rb;
            for (int64_t r = r0; r < r1; ++r) {
                float acc = 0.f;
                for (int64_t e = 0; e < w.cols; e += 256) {
                    acc = dot_q6k_block(p, x + e, acc);
                    p += 202;
                }
                y[r] = acc;
            }
        });
        return;
#endif
    }
#endif
    // 小矩阵（rows < 1024）串行，避免并行开销
    parallel_for(R, 1024, [&](int64_t r0, int64_t r1) {
        // 线程私有行缓冲：池化线程固定，thread_local 复用免分配
        static thread_local std::vector<float> rowbuf;
        rowbuf.resize((size_t)w.cols);
        for (int64_t r = r0; r < r1; ++r) {
            dequant_row(w, r, rowbuf.data());
            y[r] = dot_f32(rowbuf.data(), x, w.cols);
        }
    });
}

// 融合版：y1 = W1 @ x, y2 = W2 @ x。行交错处理：每行先算 W1 再算 W2，
// x 常驻寄存器/L1；一次 fork-join 服务两个矩阵（省一次线程池调度）。
void ModelBase::wgemv_rows_perm(const WMat& w, const int32_t* perm,
                               int64_t rows, const float* x,
                               float* y) const {
    const int64_t R = rows > 0 ? rows : w.rows;
    if (R == 0) return;
    parallel_for(R, 256, [&](int64_t r0, int64_t r1) {
        std::vector<float> row((size_t)w.cols);
        for (int64_t r = r0; r < r1; ++r) {
            dequant_row(w, perm[r], row.data());
            y[r] = dot_f32(row.data(), x, (int64_t)w.cols);
        }
    });
}

void ModelBase::wgemv2(const WMat& w1, const WMat& w2, const float* x,
                       float* y1, float* y2) const {
    if (w1.rows == 0 || w2.rows == 0) {
        if (w1.rows) wgemv(w1, x, y1);
        if (w2.rows) wgemv(w2, x, y2);
        return;
    }
    // 形状必须一一对应：下面所有融合路径都按 w1 的行数/列数推进 w2 的
    // 指针和行缓冲，形状不一致会直接越界读 w2（栈/堆破坏）。调用方
    // （gate/up、q/k 成对权重）本就该同形，不一致属配置错误——退回两次
    // 独立 gemv 保证结果正确并发声，而不是静默算错/踩内存。
    if (w1.rows != w2.rows || w1.cols != w2.cols || w1.dtype != w2.dtype) {
        LHM_WARN("wgemv2: shape mismatch ({}x{} dt{} vs {}x{} dt{}), "
                 "falling back to two wgemv",
                 w1.rows, w1.cols, w1.dtype, w2.rows, w2.cols, w2.dtype);
        wgemv(w1, x, y1);
        wgemv(w2, x, y2);
        return;
    }
    // 纯 CPU 参考实现；设备路由见 src/kernels 的 gemv2_dispatch。
#if defined(LHM_KQ_FUSED)
    // gate/up 均为 Q4_K 时走融合路径（MLP 占每层 FLOPs 大头）。
    // x86 AVX2：移位分道内核（同 wgemv Q4_K 路径），x 转置一次
    // 两矩阵复用；每行先算完 W1 再算 W2（acc 独占 8 寄存器，避免
    // 16 累加器寄存器溢出；x 常驻 L1 损失可忽略）。
    if (q4k_fused_ok(w1) && q4k_fused_ok(w2)) {
        const int64_t rb = q4k_rowbytes(w1);
#if defined(__AVX2__) && defined(__FMA__)
        std::vector<float> xp((size_t)w1.cols);
        for (int64_t g = 0; g < w1.cols / 64; ++g)
            q4k_permute_x64(x + g * 64, xp.data() + g * 64);
        parallel_for(w1.rows, 1024, [&](int64_t r0, int64_t r1) {
            const uint8_t* p1 = w1.data + (size_t)r0 * rb;
            const uint8_t* p2 = w2.data + (size_t)r0 * rb;
            for (int64_t r = r0; r < r1; ++r) {
                __m256 acc[8];
                for (auto& a : acc) a = _mm256_setzero_ps();
                for (int64_t e = 0; e < w1.cols; e += 256) {
                    dot_q4k_block_v(p1, xp.data() + e, acc);
                    p1 += 138;
                }
                y1[r] = q4k_hsum(acc);
                for (auto& a : acc) a = _mm256_setzero_ps();
                for (int64_t e = 0; e < w1.cols; e += 256) {
                    dot_q4k_block_v(p2, xp.data() + e, acc);
                    p2 += 138;
                }
                y2[r] = q4k_hsum(acc);
            }
        });
        return;
#else
        parallel_for(w1.rows, 1024, [&](int64_t r0, int64_t r1) {
            const uint8_t* p1 = w1.data + (size_t)r0 * rb;
            const uint8_t* p2 = w2.data + (size_t)r0 * rb;
            for (int64_t r = r0; r < r1; ++r) {
                float a1 = 0.f, a2 = 0.f;
                for (int64_t e = 0; e < w1.cols; e += 256) {
                    a1 = dot_q4k_block(p1, x + e, a1);
                    a2 = dot_q4k_block(p2, x + e, a2);
                    p1 += 138;
                    p2 += 138;
                }
                y1[r] = a1;
                y2[r] = a2;
            }
        });
        return;
#endif
    }
#endif
    parallel_for(w1.rows, 1024, [&](int64_t r0, int64_t r1) {
        static thread_local std::vector<float> rowbuf;
        rowbuf.resize((size_t)w1.cols);
        for (int64_t r = r0; r < r1; ++r) {
            dequant_row(w1, r, rowbuf.data());
            y1[r] = dot_f32(rowbuf.data(), x, w1.cols);
            dequant_row(w2, r, rowbuf.data());
            y2[r] = dot_f32(rowbuf.data(), x, w2.cols);
        }
    });
}


// Y (n, rows) = X (n, cols) @ W^T：投机解码 verify / prefill batch。
// X/Y 均行主序。逐 (行, token) 的数值与 wgemv 逐位一致（同一 dtype
// 分派与累加顺序）：Gemm 批量尾图的 logits 必须与 decode LMHead 的
// gemv 完全相同，否则量化权重上 greedy argmax 的验证/接受判定会出
// 现 ulp 级漂移，破坏投机解码无损性。行反量化一次服务 n 个 token。
void ModelBase::wgemm(const WMat& w, const float* X, int n,
                      float* Y) const {
    const int64_t R    = w.rows;
    const int64_t cols = w.cols;
    if (R == 0 || cols == 0 || n <= 0) return;
#if defined(LHM_KQ_FUSED)
    if (q4k_fused_ok(w)) {
        const int64_t rb = q4k_rowbytes(w);
#if defined(__AVX2__) && defined(__FMA__)
        // 每个 token 的 x 排列一次，全行复用（与 wgemv 的 xp 同构）
        std::vector<float> xp((size_t)n * (size_t)cols);
        for (int t = 0; t < n; ++t)
            for (int64_t g = 0; g < cols / 64; ++g)
                q4k_permute_x64(X + (size_t)t * cols + g * 64,
                                xp.data() + (size_t)t * cols + g * 64);
        parallel_for(R, 1024, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t* prow = w.data + (size_t)r * rb;
                for (int t = 0; t < n; ++t) {
                    const float* xpt = xp.data() + (size_t)t * cols;
                    __m256 acc[8];
                    for (auto& a : acc) a = _mm256_setzero_ps();
                    const uint8_t* p = prow;
                    for (int64_t e = 0; e < cols; e += 256) {
                        dot_q4k_block_v(p, xpt + e, acc);
                        p += 138;
                    }
                    Y[(size_t)t * R + r] = q4k_hsum(acc);
                }
            }
        });
        return;
#else
        parallel_for(R, 1024, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t* prow = w.data + (size_t)r * rb;
                for (int t = 0; t < n; ++t) {
                    const float* xt = X + (size_t)t * cols;
                    const uint8_t* p = prow;
                    float acc = 0.f;
                    for (int64_t e = 0; e < cols; e += 256) {
                        acc = dot_q4k_block(p, xt + e, acc);
                        p += 138;
                    }
                    Y[(size_t)t * R + r] = acc;
                }
            }
        });
        return;
#endif
    }
    if (q6k_fused_ok(w)) {
        const int64_t rb = q6k_rowbytes(w);
#if defined(__AVX2__) && defined(__FMA__)
        std::vector<float> xp((size_t)n * (size_t)cols);
        for (int t = 0; t < n; ++t)
            for (int64_t s = 0; s < cols / 16; ++s)
                q6k_permute_x16(X + (size_t)t * cols + s * 16,
                                xp.data() + (size_t)t * cols + s * 16);
        parallel_for(R, 1024, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t* prow = w.data + (size_t)r * rb;
                for (int t = 0; t < n; ++t) {
                    const float* xpt = xp.data() + (size_t)t * cols;
                    __m128 acc[4] = {_mm_setzero_ps(), _mm_setzero_ps(),
                                     _mm_setzero_ps(), _mm_setzero_ps()};
                    const uint8_t* p = prow;
                    for (int64_t e = 0; e < cols; e += 256) {
                        dot_q6k_block_v(p, xpt + e, acc);
                        p += 202;
                    }
                    Y[(size_t)t * R + r] = q6k_hsum(acc);
                }
            }
        });
        return;
#else
        parallel_for(R, 1024, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r) {
                const uint8_t* prow = w.data + (size_t)r * rb;
                for (int t = 0; t < n; ++t) {
                    const float* xt = X + (size_t)t * cols;
                    const uint8_t* p = prow;
                    float acc = 0.f;
                    for (int64_t e = 0; e < cols; e += 256) {
                        acc = dot_q6k_block(p, xt + e, acc);
                        p += 202;
                    }
                    Y[(size_t)t * R + r] = acc;
                }
            }
        });
        return;
#endif
    }
#endif
    // 其余 dtype：线程私有行缓冲，thread_local 复用免分配；反量化一次
    // 服务 n token。与 wgemv 的通用路径逐位一致。
    parallel_for(R, 1024, [&](int64_t r0, int64_t r1) {
        static thread_local std::vector<float> rowbuf;
        rowbuf.resize((size_t)cols);
        for (int64_t r = r0; r < r1; ++r) {
            dequant_row(w, r, rowbuf.data());  // 反量化一次，服务 n token
            for (int t = 0; t < n; ++t)
                Y[(size_t)t * R + r] =
                    dot_f32(rowbuf.data(), X + (size_t)t * cols, cols);
        }
    });
}

int ModelBase::n_threads() const {
    const int hw = (int)std::thread::hardware_concurrency();
    return std::max(1, hw - cfg_.reserve_cpus);
}

// 持久线程池：首次使用时按 n_threads() 创建（此时 cfg_ 已就绪）
ThreadPool& ModelBase::pool() const {
    if (!pool_) pool_ = std::make_unique<ThreadPool>(n_threads());
    return *pool_;
}

} // namespace lhm
