// ModelBase: 所有模型实例的公共基类。
//
// 抽象自 Qwen3.5 实现，供未来新增模型继承，提供：
//   - WMat：零拷贝权重矩阵（引用 lmf mmap 内存，保留原始 dtype
//     f32/f16/q8_0/q4_0/K-quant 常驻内存，不整体反量化）；
//   - find_wmat / load_f32vec：权重查找（矩阵）与小张量反量化（f32 向量）；
//   - dequant_row / dequant_span：任意 dtype 权重的逐行/连续段反量化；
//   - wgemv：y = W @ x，多线程按行分片（任意 dtype，逐行反量化）；
//   - n_threads：CPU 预算（hw - reserve_cpus，至少 1；
//     reserve_cpus 预留给本地/系统，默认 4，见 ModelConfig）；
//   - cfg_：解析后的 ModelConfig（init 时由子类赋值）。
//
// 内存策略（16GB 机器可跑 4B 模型）：
//   - 权重零拷贝引用 lmf mmap 数据；
//   - gemv 计算时逐行/逐块反量化（复用 src/quant/quant.h 集中标准）；
//   - 小张量（norm/gate/A_log 等）加载时反量化为 f32。
#pragma once

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <cstdint>
#include <functional>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "duma/memory_plane.h"
#include "graph/graph_ir.h"
#include "kernels/kernel_host.h"
#include "models/model.h"
#include "models/thread_pool.h"
#include "quant/quant.h"
#include "duma/kernel_table.h"
#include "duma/state_manager.h"

namespace lhm {

namespace kernels { class DeviceGraphExecutor; class HostGraphExecutor; }

// 页对齐共享 f32 缓冲由 L0 duma::SharedBuffer 承担（含 Metal 共享内存
// 注册细节）；模型层只依赖通用内存抽象，不出现裸设备 API。
using FBuf = duma::SharedBuffer;

// 点积 a[0:n) · b[0:n)：
//   - arm64：NEON 双累加器 8-lane FMA；
//   - x86-64（AVX2+FMA，-march=x86-64-v3）：4 x 8-lane FMA 双列流水，
//     一条 vfmadd 处理 16 元素，规避 FMA 延迟串行；
//   - 其他平台：标量。
// wgemv / attention 打分共用热路径。
inline float dot_f32(const float* a, const float* b, int64_t n) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 vacc0 = _mm256_setzero_ps();
    __m256 vacc1 = _mm256_setzero_ps();
    const int64_t nv = n & ~int64_t{15};
    int64_t     i  = 0;
    // 注意 _mm256_fmadd_ps(x, y, z) = x*y+z（acc 是被加数）
    for (; i < nv; i += 16) {
        vacc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),
                                _mm256_loadu_ps(b + i), vacc0);
        vacc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),
                                _mm256_loadu_ps(b + i + 8), vacc1);
    }
    __m256 s01 = _mm256_add_ps(vacc0, vacc1);
    __m128 lo  = _mm_add_ps(_mm256_castps256_ps128(s01),
                            _mm256_extractf128_ps(s01, 1));
    __m128 hi  = _mm_movehl_ps(lo, lo);
    lo         = _mm_add_ps(lo, hi);
    hi         = _mm_shuffle_ps(lo, lo, _MM_SHUFFLE(3, 3, 1, 1));
    float acc  = _mm_cvtss_f32(_mm_add_ss(lo, hi));
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
#elif defined(__aarch64__)
    float32x4_t vacc0 = vdupq_n_f32(0.f);
    float32x4_t vacc1 = vdupq_n_f32(0.f);
    int64_t     i     = 0;
    for (; i + 8 <= n; i += 8) {
        vacc0 = vfmaq_f32(vacc0, vld1q_f32(a + i), vld1q_f32(b + i));
        vacc1 = vfmaq_f32(vacc1, vld1q_f32(a + i + 4),
                          vld1q_f32(b + i + 4));
    }
    float acc = vaddvq_f32(vaddq_f32(vacc0, vacc1));
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
#else
    float acc = 0.f;
    for (int64_t i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
#endif
}

class ModelBase : public Model, public kernels::Host {
public:
    // 零拷贝权重矩阵：(rows, cols)，dtype 为 lmf 原始码（0=f32, 1=f16,
    // 8=q8_0, 9=q4_0, 10..15=K-quant）。data 指向 lmf mmap 内存。
    // 与 L1 图 IR 的 WeightRef 统一为一个类型，图节点可直接引用
    // 权重描述符，无需模型层与 IR 层各自维护一份结构。
    using WMat = WeightRef;

    // 行切片视图（零拷贝）：W 的第 [off, off+rows) 行，cols/dtype 不变。
    // 用于专家权重按行取子矩阵（MoE）等场景；off*cols 必须落在量化块
    // 边界上（load 期已保证 rows 行宽是块大小整数倍）。
    static WMat rows_slice(const WMat& w, int64_t off, int64_t rows);

    // ---- kernels::Host：注册式 kernel 的统一 host 侧能力 ---------------
    // 由 ModelBase 一次实现，所有图化模型无需再逐行转发。
    void host_gemv(const WMat& w, const float* x, float* y) const override {
        wgemv(w, x, y);
    }
    void host_gemv_perm(const WMat& w, const int32_t* perm, int64_t rows,
                        const float* x, float* y) const override {
        wgemv_rows_perm(w, perm, rows, x, y);
    }
    WMat host_wmat_rows(const WMat& w, int64_t off,
                        int64_t rows) const override {
        return rows_slice(w, off, rows);
    }
    void host_gemv2(const WMat& w1, const WMat& w2, const float* x,
                    float* y1, float* y2) const override {
        wgemv2(w1, w2, x, y1, y2);
    }
    void host_gemm(const WMat& w, const float* X, int n,
                   float* Y) const override {
        wgemm(w, X, n, Y);
    }
    ThreadPool& host_pool() const override { return pool(); }

    // think 开关由 Engine 统一下发，支持的模型覆盖 supports_think() 返回 true。
    void set_think_enabled(bool on) override { think_on_ = on; }
    // 计算图稳定快照：模型只需声明主 decode 图（未构建返回 nullptr）。
    std::string dump_compute_graph() const override;

    // ---- 多模态基础（模型公共能力；各模型只在 L3 声明能力并实现编码钩子）
    // 多模态的通用骨架属于模型基础层，由 ModelBase 统一提供，模型层不再
    // 重复实现：
    //   1) 能力声明：模型用 declare_media() 声明每类媒体（Image/Video/Audio）
    //      是否可用及其占位符 / span 包夹 token；supports_multimodal /
    //      supports_media / media_placeholder / media_span_* 由声明表驱动。
    //   2) 编码约定：encode_media 统一做「逐段编码 + 输出形状校验」，
    //      模型只需覆盖 encode_media_part() 实现自己的媒体塔。
    //   3) prefill 注入：pending_emb_ / emb_cursor_ 状态机与
    //      set_input_embeddings / clear_input_embeddings / emb_row_for
    //      统一在基类维护；forward 内用 reset_emb_cursor() 复位、
    //      input_embeddings_consumed() 校验 span 全部命中。
    bool supports_multimodal() const override { return media_enabled_; }
    bool supports_media(media::ContentPart::Kind kind) const override;
    // 模型侧单请求媒体段数上限（由 declare_max_media_parts 配置）；
    // 多模态关闭时整体为 0（未声明，交给调用方 flag 决定）。
    int max_media_parts() const override {
        return media_enabled_ ? media_max_parts_ : 0;
    }
    std::string media_placeholder(
        media::ContentPart::Kind kind) const override;
    std::string media_span_prefix(
        media::ContentPart::Kind kind) const override;
    std::string media_span_suffix(
        media::ContentPart::Kind kind) const override;
    bool supports_embedding_injection() const override { return true; }
    void set_input_embeddings(std::vector<PrecomputedEmb> embs) override;
    void clear_input_embeddings() override;
    // 逐段调用 encode_media_part 并校验每段输出为 media_token_count × hidden。
    bool encode_media(const std::vector<media::ContentPart>& parts,
                      std::vector<std::vector<float>>& out) override;

protected:
    // 每类媒体的声明（模型在 init/load_weights 时经 declare_media 填充）。
    struct MediaKindDecl {
        bool        supported   = false;
        const char* placeholder = nullptr;
        const char* span_prefix = nullptr;
        const char* span_suffix = nullptr;
    };
    // 声明某类媒体的能力与占位符（字符串须为静态字面量）。media_enabled_
    // 为假时所有能力入口整体关闭（-multimodal=false 的文本栈模式）。
    void declare_media(media::ContentPart::Kind kind, bool supported,
                       const char* placeholder,
                       const char* span_prefix = nullptr,
                       const char* span_suffix = nullptr);
    // 声明模型侧单请求媒体段数上限（基础配置变量）。<=0 = 未声明，
    // 由调用方（server flag / CLI）决定上限；server 取模型侧与 flag 的
    // 较小值。模型在 init/load 阶段调用。
    void declare_max_media_parts(int n) { media_max_parts_ = n; }
    // 模型层实现：把单个媒体段编码成 (media_token_count × hidden) 行主序
    // 向量。默认 false（不支持）。
    virtual bool encode_media_part(const media::ContentPart& part,
                                   std::vector<float>& out) {
        (void)part;
        (void)out;
        return false;
    }
    // prefill 注入：覆盖 tokens[ti] 的注入行（无则 nullptr）。
    const float* emb_row_for(int ti);
    // forward 开始前复位 span 游标（span 相对本次 tokens 下标）。
    void reset_emb_cursor() { emb_cursor_ = 0; }
    // forward 结束后校验所有注入 span 都已命中（未命中为 prompt/span 不符）。
    bool input_embeddings_consumed(const char* tag) const;

    bool media_enabled_ = false;
    MediaKindDecl media_decls_[4]{};   // 按 ContentPart::Kind 下标索引
    int  media_max_parts_ = 0;         // 模型侧单请求媒体段数上限（0=未声明）
    std::vector<PrecomputedEmb> pending_emb_;   // prefill 注入占位 span
    int emb_cursor_ = 0;                        // forward 内推进指针

    virtual const ComputeGraph* main_decode_graph() const { return nullptr; }

    // ---- 通用生命周期/加载样板 -------------------------------------------
    // init 期按后端名探测一次能力（KernelTable 唯一状态源）并打日志；
    // 设备驻留契约由各模型按自身是否提供设备执行器判定。
    duma::BackendKind probe_backend(const std::string& backend,
                                    const char* tag) const;
    // host 执行器后端：Metal 统一内存可用时走 Metal，否则 Cpu。
    duma::BackendKind select_host_kind() const;
    // load_weights 期把权重 mmap 注册/上传给当前选中的后端。
    void register_weight_mmap(const LmfReader& lmf) const;
    // host 图化模型共用的运行状态（各子类直接使用，不再重复声明）。
    duma::BackendKind host_kind_ = duma::BackendKind::Cpu;
    bool graph_ready_      = false;
    bool graph_dev_failed_ = false;
    bool think_on_         = false;

    // capture 整图并丢弃录制试运行的副作用（设备 kernel 会真实执行一次）。
    bool capture_and_discard(kernels::DeviceGraphExecutor& exec,
                             ComputeGraph& graph,
                             duma::StateManager& state,
                             const std::vector<duma::StateZeroSpan>& trial_spans,
                             const char* tag);

    // forward 主循环骨架：前缀逐 token 无 logits，末 token 出 logits；
    // step(token, pos, logits) 由派生类按自身图/设备路径提供。
    using TokenStep = std::function<bool(int token, int pos, float* logits)>;
    std::vector<float> forward_tokens(const std::vector<int>& tokens, int pos,
                                      const char* tag, const TokenStep& step);

    // ---- weight helpers ---------------------------------------------------
    // 查表返回零拷贝 WMat；未找到时 rows==0。
    // allow_3d=true 时允许 [d0, d1, cols] 展平为 (d0*d1, cols)（MoE 专家权重）。
    WMat find_wmat(const LmfReader& lmf, const std::string& name,
                   bool allow_3d = false) const;
    // 小张量：加载时反量化为 f32 向量。
    static bool load_f32vec(const LmfReader& lmf, const std::string& name,
                            std::vector<float>& out);

    // ---- compute helpers --------------------------------------------------
    // CPU 张量并行：将 [0, n) 均分为 min(n_threads, n) 段，每 CPU 处理
    // 1/n 的数据，最后一段吸收余数（可能不对齐）。fn(r0, r1) 只允许
    // 读写 [r0, r1) 内的数据，须线程安全。n < min_elems 时串行。
    //
    // 底层为持久线程池（首次调用时按 n_threads() 创建），阻塞至全部
    // 段完成。供 wgemv / 逐 head 计算 / 逐元素激活等张量并行复用。
    template <typename F>
    void parallel_for(int64_t n, int64_t min_elems, F&& fn) const {
        if (n <= 0) return;
        if (n < min_elems) {
            fn(int64_t{0}, n);
            return;
        }
        ThreadPool& tp = pool();
        tp.parallel_chunks((int)std::min<int64_t>(n_threads(), n), n,
                           std::forward<F>(fn));
    }

    // y (rows) = W @ x；W 任意 dtype，逐行反量化，多线程。
    void wgemv(const WMat& w, const float* x, float* y) const;
    // 融合版：y1 = W1 @ x, y2 = W2 @ x（共享输入 x 的 gate/up 投影）。
    // 一次 fork-join 同时算两个矩阵：省一次线程池调度（~几十 µs），
    // x 在两矩阵间复用 L1/L2 缓存。要求 W1/W2 同 dtype 同 cols。
    void wgemv2(const WMat& w1, const WMat& w2, const float* x,
                float* y1, float* y2) const;
    // 批量版（投机解码 verify / prefill batch）：
    //   X: (n, cols) 行主序（每行一个 token 的输入向量，行连续）
    //   Y: (n, rows) 行主序
    //   Y[t] = W @ X[t]。每行反量化一次服务 n 个 token（CPU gemv 的
    //   成本大头是逐行反量化，n 个 token 摊薄 n 倍），n 行输入连续。
    void wgemm(const WMat& w, const float* X, int n, float* Y) const;
    // 行间接寻址版：y[i] = W 的第 perm[i] 行 · x（Qwen4 交织 qkvz 投影，
    // 无需在加载期重排量化权重）。逐行反量化 + 点积，按行并行。
    void wgemv_rows_perm(const WMat& w, const int32_t* perm, int64_t rows,
                         const float* x, float* y) const;
    // 单线程版：反量化 W 的第 row 行到 out（cols 个 f32）。
    void dequant_row(const WMat& w, int64_t row, float* out) const;
    void dequant_span(const WMat& w, int64_t start_elem, int64_t n,
                      float* out) const;

    // 计算线程数：max(1, hw - cfg_.reserve_cpus)。reserve_cpus 预留给
    // 本地/系统，模型计算只能使用剩余核（默认预留 4）。
    int n_threads() const;

    // 持久线程池（懒创建，按 n_threads() 个 worker）
    ThreadPool& pool() const;

    // 投机解码能力判定：图内每个算子在 bk 后端都注册且声明 snapshot_safe。
    bool snapshot_safe_all(const ComputeGraph& g, duma::BackendKind bk) const;

    // 后端能力与权重注册统一由 duma::KernelTable 管理（kernels/kernel_caps.h）：
    // init 期 probe 一次、load_weights 期 register_weights 一次；本类只提供
    // CPU 参考 kernel（host_gemv*），设备路由在 src/kernels 按 Capability 做。

    mutable std::unique_ptr<ThreadPool> pool_;
    ModelConfig                         cfg_{};
};

// RoPE cos/sin 表缓存：按位置 + 维度/θ 惰性刷新，供同 token 的多个
// head/层与设备状态上传共享；角度数学唯一实现在 duma::ref::rope_angles。
class RopeCache {
public:
    // half: cos/sin 长度；rot_dim: 频率分母（通常 head_dim）；
    // partial_factor<1 时仅前 (int)(half*partial_factor) 对旋转，其余对
    // 恒等（cos=1, sin=0，用于 Gemma4 full-attn 的 partial rotary）。
    void configure(int half, int rot_dim, float theta,
                   float partial_factor = 1.f);
    void ensure(int pos);
    void invalidate() { pos_ = -1; }

    const float* cos() const { return cos_.data(); }
    const float* sin() const { return sin_.data(); }
    size_t bytes() const {
        return (cos_.size() + sin_.size()) * sizeof(float);
    }
    int pos() const { return pos_; }

private:
    int   half_ = 0, rot_dim_ = 0;
    float theta_ = 0.f, partial_factor_ = 1.f;
    int   pos_ = -1;
    std::vector<float> cos_, sin_;
};

// 批量 LMHead 尾图助手：n 行 (hidden) 隐状态 → (n, vocab) logits，
// 单 Gemm 节点（可选 logit_scale / softcap）执行，摊薄权重反量化成本。
// 供 verify/prefill 攒批投影复用（Qwen3.5 / Gemma4 / Muse Glimmer）。
class GemmTailHelper {
public:
    GemmTailHelper();
    ~GemmTailHelper();
    GemmTailHelper(const GemmTailHelper&)            = delete;
    GemmTailHelper& operator=(const GemmTailHelper&) = delete;
    GemmTailHelper(GemmTailHelper&&)                 = delete;
    GemmTailHelper& operator=(GemmTailHelper&&)      = delete;

    // 绑定权重与执行器；reuse_capacity=true 时图按峰值 n 建一次，
    // 后续更小 n 只改节点 attrs.n（容量复用变体）。
    void configure(const WeightRef& weight, int hidden, int vocab,
                   float softcap, float logit_scale,
                   std::unique_ptr<kernels::HostGraphExecutor> exec,
                   std::string tag, bool reuse_capacity = false);

    bool run(const float* X, int n, float* Y, const ExecContext& ctx,
             bool* graph_dev_failed = nullptr);
    bool run(const float* X, int n, float* Y,
             bool* graph_dev_failed = nullptr);

    bool ready() const { return exec_ != nullptr; }
    const ComputeGraph& graph() const { return graph_; }

private:
    bool build(int n);

    WeightRef weight_{};
    int       hidden_ = 0, vocab_ = 0;
    float     softcap_ = 0.f, logit_scale_ = 1.f;
    bool      reuse_capacity_ = false;
    std::string tag_;
    std::unique_ptr<kernels::HostGraphExecutor> exec_;
    ComputeGraph graph_;
    int x_slot_ = -1, out_slot_ = -1, n_ = 0;
};

} // namespace lhm
