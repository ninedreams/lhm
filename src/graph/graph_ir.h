// L1 计算图 IR：通用、后端无关、可校验的图结构。
//
// 原 src/models/compute_graph.h 拆成独立的 lhm_graph 层。
// 本层只描述"是什么"——算子词汇表、张量描述、图外持久状态声明、
// 每算子类型化 attrs、节点/边与槽位规划；不持有任何设备指针，不
// include duma/(cuda_|metal_) 设备 API，物理内存由 L0 MemoryPlane 承担。
//
// 依赖方向：L3 models → L2 runtime/kernels → L1 graph → L0 duma。
// 设备侧指针镜像由 L0 的 kernels::DeviceView 在"计划生成期"填充，
// 图 IR 里只保留一个 unsigned 的 devmask（诊断用，不含地址）。
//
// 设计原则：
//   1. 图静态：模型结构固定，decode 时复用；decode/prefill 是两张图；
//   2. 图后端无关：同一张图可由不同 Executor 执行，接口不含后端名；
//   3. 图可校验：GraphBuilder::finalize() 在 load 期一次性校验 + 拓扑 +
//      liveness，失败显式报错，绝不静默兜底；
//   4. 图外状态（KV cache / DeltaNet state）只以 StateRef 声明，
//      其生命周期由模型层管理，不属于 TensorDesc。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#include "duma/memory_plane.h"

namespace lhm {

// ---- 权重引用（纯描述，与 ModelBase::WMat 同型；不含设备指针）------------
struct WeightRef {
    const uint8_t* data  = nullptr;
    uint32_t       dtype = 0;
    int64_t        rows  = 0;
    int64_t        cols  = 0;

    int64_t numel() const { return rows * cols; }
};

// 兼容旧图头里的 lhm::WMat 别名（模型层仍以 WMat 书写权重描述符）。
using WMat = WeightRef;

// ---------------------------------------------------------------------------
// 算子词汇表（图节点 IR 粒度；L0 kernel 粒度见 duma::OpCode）
// ---------------------------------------------------------------------------
enum class OpType : uint8_t {
    RMSNorm,          // x * rsqrt(mean(x²)+eps) * (1+w) 或 plain *w
    ResidualAdd,      // x += out（in-place）
    Gemv,             // y = W @ x（decode 单 token；可选行间接寻址）
    Gemv2,            // y1 = W1@x, y2 = W2@x（融合双矩阵）
    Gemm,             // Y = W @ X（prefill 批量，n 个 token）
    AttentionDecode,  // full attention 单 token（rope + kv + softmax + gate）
    DeltaNetStep,     // conv1d + recurrent delta rule + gated norm
    SwiGLU,           // out[i] = silu(gate[i]) * up[i]
    LMHead,           // hidden → logits (vocab,)（可带 logit softcapping）
    GeGLU,            // out[i] = gelu_tanh(a[i]) * b[off_b + i]（Gemma4 MLP/PLE）
    Scale,            // x[i] *= s（in-place；layer_scalar）
    PlePrepare,       // Gemma4 PLE：hidden → 逐层 PLE 输入向量 u
    HcMix,            // Qwen4 超连接：grouped norm + 低秩门控混合
    HcCombine,        // Qwen4 超连接：块输出按 inject 权重 scatter 回各流
    MoeFfn,           // Qwen4 MoE：router top-k 专家 + shared expert
    PleStep,          // Qwen4 PLE：n-gram 嵌入 → key/value 门 → 膨胀卷积
    QsaAttn,          // Qwen4 QSA 稀疏注意力（indexer 选块 + 注意力）
};

// 算子总数（校验 / 覆盖率断言用；新增算子时必须保持与枚举同步）。
constexpr uint8_t kOpTypeCount = 17;

// 稳定的算子名（图 dump / 诊断用），与 OpType 枚举顺序一一对应。
inline const char* op_name(OpType op) {
    static const char* kNames[] = {
        "RMSNorm", "ResidualAdd", "Gemv", "Gemv2", "Gemm",
        "AttentionDecode", "DeltaNetStep", "SwiGLU", "LMHead",
        "GeGLU", "Scale", "PlePrepare", "HcMix", "HcCombine", "MoeFfn",
        "PleStep", "QsaAttn",
    };
    const auto i = static_cast<size_t>(op);
    return i < sizeof(kNames) / sizeof(kNames[0]) ? kNames[i] : "Unknown";
}

// ---------------------------------------------------------------------------
// 张量描述 / 图外持久状态声明
// ---------------------------------------------------------------------------
enum class DType : uint8_t { F32 = 0 };

struct TensorDesc {
    std::vector<int64_t> shape;    // 逻辑形状（当前图均为 1-D）
    std::vector<int64_t> stride;   // 元素步长
    DType                dtype = DType::F32;
    int                  slot  = -1;   // 对应的 MemoryPlane 槽位

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

enum class StateKind : uint8_t {
    None       = 0,
    KVCache    = 1,   // full attention 层 KV cache
    DeltaState = 2,   // DeltaNet 递推状态 + conv 历史
    PleState   = 3,   // n-gram PLE 膨胀卷积历史（Qwen4）
};

// 图外持久状态声明：只有 id/kind/规模，不携带任何指针。
// 真正的指针（host / device）分别由 typed attrs 与 L0 DeviceView 提供。
struct StateRef {
    uint32_t  id    = 0;
    StateKind kind  = StateKind::None;
    int64_t   elems = 0;
    // >=0 表示本节点复用此前节点的状态（Gemma4 YOCO 的 KV 跨层共享），
    // 值为被复用 StateRef 的 id：此时本节点不新增状态，只读同一份 cache。
    int32_t   shared_of = -1;
};

// ---------------------------------------------------------------------------
// per-op 类型化 attrs：替掉原 35 字段大联合 OpParams
// ---------------------------------------------------------------------------
struct NormAttrs {          // RMSNorm
    int         n      = 0;
    float       eps    = 1e-5f;
    const float* weight = nullptr;
    // true: out = x*rms*(1+w)（Gemma 系权重布局）；false: out = x*rms*w
    bool        plus_one = true;
};
struct ElemAttrs {          // ResidualAdd / SwiGLU
    int n = 0;
};
struct MatAttrs {           // Gemv / Gemv2 / Gemm / LMHead
    const WeightRef* weight  = nullptr;
    const WeightRef* weight2 = nullptr;  // Gemv2 第二权重
    uint32_t rows = 0, cols = 0;
    int      n    = 0;                   // Gemm 的 token 数
    // 行间接寻址：输出第 i 行取权重第 row_perm[i] 行（交错权重重排，Qwen4）
    const int32_t* row_perm = nullptr;
    // >0: LMHead 输出做 s = cap*tanh(s/cap)（final_logit_softcapping）
    float softcap = 0.f;
    // LMHead / Gemm：logits 先乘该系数（Muse Glimmer output_multiplier），
    // 再做 softcap；默认 1 表示无缩放（既有模型语义不变）
    float logit_scale = 1.f;
};
struct AttnAttrs {          // AttentionDecode
    int NH = 0, NK = 0, HD = 0, half = 0;
    float scale = 0.f, eps = 1e-5f;
    int fa_layer_idx = 0;
    const float* q_norm_w = nullptr;
    const float* k_norm_w = nullptr;
    // 该层持久 KV cache（跨 token 生命周期，布局 (max_ctx, NK*HD)）
    float* k_cache = nullptr;
    float* v_cache = nullptr;
    // --- 模型族差异（全部有默认值，保持 Qwen3.5 语义不变）---
    // 节点专属 RoPE 表（nullptr = 用 ExecContext 的逐位置表）
    const float* rope_cos = nullptr;
    const float* rope_sin = nullptr;
    int   window     = 0;      // >0: 只 attend 最近 window 个位置
    float softcap    = 0.f;    // >0: s = cap*tanh(s/cap)
    bool  q_gate     = true;   // qbuf 每 head 为 [q|gate]（Qwen3.5/Qwen4）
    bool  plain_norm = false;  // Q/K norm 用 plain w（Gemma4）而非 (1+w)
    bool  v_norm     = false;  // V 过无权 RMSNorm（Gemma4）
    bool  write_kv   = true;   // false: YOCO 共享层只读源层 cache
    // true: 额外输入槽 inputs[3] 是逐元素输出门（NH*HD，head-major），
    // attention 输出 o *= sigmoid(gate)（Muse Glimmer gated attention）
    bool  out_gate   = false;
};
struct DeltaAttrs {         // DeltaNetStep
    int nk = 0, nv = 0, dk = 0, dv = 0, kw = 0;
    int dn_layer_idx = 0;
    float eps = 1e-5f;
    const float* conv_w  = nullptr;
    const float* a_log   = nullptr;
    const float* dt_bias = nullptr;
    const float* gnorm   = nullptr;
    float* dn_state     = nullptr;
    float* dn_conv_hist = nullptr;
    // a/b 可在同一个槽内（Qwen4 单次投影输出 [beta|alpha]）
    int  a_off = 0, b_off = 0;
    // z 门激活：false = silu（Qwen3.5），true = sigmoid（Qwen4）
    bool z_sigmoid = false;
};
struct GluAttrs {           // GeGLU：out[i] = gelu_tanh(a[i]) * b[off_b+i]
    int64_t n     = 0;
    int64_t off_b = 0;      // 第二输入槽内的元素偏移（Gemma4 PLE 取 u 切片）
};
struct ScaleAttrs {         // Scale：x[i] *= s（in-place）
    int   n = 0;
    float s = 1.f;
};
struct PlePrepAttrs {       // Gemma4 PlePrepare
    int   hidden = 0, ple_dim = 0, n_layers = 0;
    float eps        = 1e-5f;
    float pe_scale   = 1.f;    // sqrt(ple_dim)
    float inv_sqrt_h = 1.f;    // 1/sqrt(hidden)
    const float* norm_w     = nullptr;  // (ple_dim,)
    const WeightRef* proj   = nullptr;  // (n_layers*ple_dim, hidden)
};
struct HcAttrs {            // Qwen4 超连接（HcMix / HcCombine）
    int hidden = 0, hc = 0, low_rank = 0;
    float eps = 1e-5f;
    const float* norm_w   = nullptr;    // (hidden*hc,)
    const WeightRef* down   = nullptr;  // (low_rank, hidden*hc)
    const WeightRef* up     = nullptr;  // (hidden*hc, low_rank)
    const WeightRef* inject = nullptr;  // (hc, hidden*hc)，可空
};
struct MoeAttrs {           // Qwen4 MoeFfn
    int hidden = 0, inter = 0, n_experts = 0, top_k = 0;
    const WeightRef* router    = nullptr;  // (E, H)
    const WeightRef* gate_up   = nullptr;  // (E*2*I, H)，可空（分离时用 gate/up）
    const WeightRef* gate      = nullptr;  // (E*I, H)
    const WeightRef* up        = nullptr;  // (E*I, H)
    const WeightRef* down      = nullptr;  // (E*I, H) 行序（第 e 个专家占 [e*I,(e+1)*I)）
    const WeightRef* sh_gate_up = nullptr; // shared expert（可空）
    const WeightRef* sh_gate   = nullptr;
    const WeightRef* sh_up     = nullptr;
    const WeightRef* sh_down   = nullptr;  // (H, SH)
    const float* sh_gate_v     = nullptr;  // (H,) 共享专家 gate（标量门）
    // ---- Gemma4 MoE 变体（默认值保持 Qwen4 语义）----------------------
    const float* router_scale      = nullptr;  // (H,) router 输入缩放
    float        router_inv_sqrt   = 0.f;      // 1/sqrt(H)
    const float* pre_norm_w        = nullptr;  // (H,) 专家输入 plain norm 权重
    float        eps               = 1e-6f;
    const float* per_expert_scale  = nullptr;  // (E,) 每专家输出缩放
    bool         gelu_gate         = false;    // true: gelu_tanh 门控
};
struct PleStepAttrs {       // Qwen4 PleStep
    int hidden = 0, hc = 0, kw = 0, dil = 0, head_dim = 0, n_heads = 0;
    float eps = 1e-5f;
    const WeightRef* key     = nullptr;  // (hc*H, n_heads*head_dim)
    const WeightRef* value   = nullptr;  // (H, n_heads*head_dim)
    const float* norm_key    = nullptr;  // (H*hc,)
    const float* norm_query  = nullptr;  // (H*hc,)
    const float* norm_conv   = nullptr;  // (H*hc,)
    const float* conv_w      = nullptr;  // (H*hc*kw,)
    float* conv_hist         = nullptr;  // (hist_len, H*hc)
    int hist_len = 0;
};
struct QsaAttrs {           // Qwen4 QsaAttn
    int NH = 0, NK = 0, HD = 0, half = 0;
    float scale = 0.f, eps = 1e-5f;
    const float* q_norm_w = nullptr;
    const float* k_norm_w = nullptr;
    float* k_cache = nullptr;
    float* v_cache = nullptr;
    const float* rope_cos = nullptr;
    const float* rope_sin = nullptr;
    const WeightRef* index_qk_proj = nullptr;  // (nih*idm + idm, hidden)
    const float* index_q_norm = nullptr;       // (idm,)
    const float* index_k_norm = nullptr;       // (idm,)
    float* idx_k_cache = nullptr;              // (max_ctx, idm)
    const float* idx_rope_cos = nullptr;
    const float* idx_rope_sin = nullptr;
    int nih = 0, idm = 0, top_k = 0, ratio = 0;
};

using Attrs = std::variant<std::monostate, NormAttrs, ElemAttrs, MatAttrs,
                           AttnAttrs, DeltaAttrs, GluAttrs, ScaleAttrs,
                           PlePrepAttrs, HcAttrs, MoeAttrs, PleStepAttrs,
                           QsaAttrs>;

// attrs 的替代类型编号（0 = 未设置），供 finalize 校验 op ↔ attrs 匹配。
constexpr int kAttrEmpty = 0, kAttrNorm = 1, kAttrElem = 2,
              kAttrMat = 3, kAttrAttn = 4, kAttrDelta = 5,
              kAttrGlu = 6, kAttrScale = 7, kAttrPlePrep = 8,
              kAttrHc = 9, kAttrMoe = 10, kAttrPleStep = 11,
              kAttrQsa = 12;
inline int expected_attrs(OpType op) {
    switch (op) {
        case OpType::RMSNorm:         return kAttrNorm;
        case OpType::ResidualAdd:
        case OpType::SwiGLU:          return kAttrElem;
        case OpType::Gemv:
        case OpType::Gemv2:
        case OpType::Gemm:
        case OpType::LMHead:          return kAttrMat;
        case OpType::AttentionDecode: return kAttrAttn;
        case OpType::DeltaNetStep:    return kAttrDelta;
        case OpType::GeGLU:           return kAttrGlu;
        case OpType::Scale:           return kAttrScale;
        case OpType::PlePrepare:      return kAttrPlePrep;
        case OpType::HcMix:
        case OpType::HcCombine:       return kAttrHc;
        case OpType::MoeFfn:          return kAttrMoe;
        case OpType::PleStep:         return kAttrPleStep;
        case OpType::QsaAttn:         return kAttrQsa;
    }
    return -1;
}

// ---------------------------------------------------------------------------
// 图节点
// ---------------------------------------------------------------------------
struct GraphNode {
    OpType            op;
    std::vector<int>  inputs;   // MemoryPlane 槽位索引
    std::vector<int>  outputs;
    Attrs             attrs;
    StateRef          state;    // 图外持久状态声明（无状态算子留 None）
};

// 执行上下文由 L2 提供（含设备侧视图），IR 层只做前向声明。
struct ExecContext;

// ---------------------------------------------------------------------------
// Executor：后端执行器接口（不含任何后端名 / 设备 API）
// ---------------------------------------------------------------------------
class Executor {
public:
    virtual ~Executor() = default;
    // 执行单个节点。图随节点一起传入：执行器据 graph.pool() 定位槽位，
    // 不得假设自己只服务模型持有那一张图。
    virtual void execute_node(class ComputeGraph& graph,
                              const GraphNode& node, ExecContext& ctx) = 0;
    // 批量执行（默认逐节点；可覆写为整图 launch）。
    virtual void execute_all(class ComputeGraph& graph, ExecContext& ctx) = 0;
    // 是否按设备指针执行（true 时读写 MemoryPlane::ptr_dev）。
    virtual bool device_backed() const { return false; }
    virtual bool supports_graph() const { return false; }
    // 整图录制 / 一次性 launch：命名与后端无关。
    virtual bool capture(class ComputeGraph& graph) { (void)graph; return false; }
    virtual void launch(class ComputeGraph& graph) { (void)graph; }
    // 图执行前的输入准备 / 执行后的输出回拷。
    virtual bool prepare(class ComputeGraph& graph, ExecContext& ctx) {
        (void)graph; (void)ctx; return true;
    }
    virtual bool finish(ExecContext& ctx) { (void)ctx; return true; }
};

// ---------------------------------------------------------------------------
// ComputeGraph：节点序列 + 槽位描述 + L0 物理内存
// ---------------------------------------------------------------------------
class ComputeGraph {
public:
    // 分配一个 f32 槽位并记录 TensorDesc，返回槽位下标。
    int alloc(size_t elems);

    // 追加节点，返回节点下标。校验统一在 GraphBuilder::finalize() 做。
    size_t add_node(OpType op, std::vector<int> inputs,
                    std::vector<int> outputs, Attrs attrs,
                    StateRef state = {});

    void mark_external_input(int slot) { external_inputs_.push_back(slot); }
    // 设备侧指针是否已绑定（诊断位，不含地址）；由 L2 在计划生成期写入。
    void set_dev_mask(size_t node, unsigned mask);

    void clear();

    // 执行一次前向：输入准备 → 逐节点/批量执行 → 输出回拷。
    bool execute(Executor& exec, ExecContext& ctx);
    bool capture(Executor& exec);
    void launch(Executor& exec);

    int num_nodes() const { return (int)nodes_.size(); }
    const std::vector<GraphNode>& nodes() const { return nodes_; }
    std::vector<GraphNode>& mutable_nodes() { return nodes_; }
    const std::vector<TensorDesc>& tensors() const { return tensors_; }
    const std::vector<int>& external_inputs() const { return external_inputs_; }
    unsigned dev_mask(size_t node) const {
        return node < dev_masks_.size() ? dev_masks_[node] : 0u;
    }
    duma::MemoryPlane& pool() { return pool_; }
    const duma::MemoryPlane& pool() const { return pool_; }
    bool finalized() const { return finalized_; }
    void mark_finalized() { finalized_ = true; }   // 仅 GraphBuilder::finalize 调用

    // 结构版本：节点增删 / 槽位重排 / clear 时自增。kernels::Plan 用它
    // 判断"冻结的 kernel 表是否仍然适用"——只比节点数会把"换算子但
    // 节点数不变"误判为幂等（沿用旧 KernelEntry 跑错内核）。
    // 仅改 attrs（如 Gemm 的 batch n）不影响 kernel 选择，故不自增。
    uint64_t version() const { return version_; }

    // 应用 liveness 复用后的槽位映射：重写节点 slot 索引、TensorDesc，
    // 并按新规划重建 L0 MemoryPlane（物理槽位数下降）。
    void apply_slot_map(const std::vector<int>& map, int num_slots);

    // 后端无关的稳定快照：节点序列、参数摘要、槽位规划。
    // 不输出任何指针地址；设备指针只以 bit 表示"是否绑定"。
    // 字段顺序固定，便于逐行 diff，且与 golden 逐行一致。
    std::string dump() const;

private:
    std::vector<GraphNode> nodes_;
    std::vector<TensorDesc> tensors_;
    std::vector<unsigned>  dev_masks_;
    std::vector<int>       external_inputs_;
    duma::MemoryPlane      pool_;
    bool                   finalized_ = false;
    uint64_t               version_   = 0;
};

// ---------------------------------------------------------------------------
// GraphBuilder：load 期构建 + finalize 校验
// ---------------------------------------------------------------------------
class GraphBuilder {
public:
    explicit GraphBuilder(ComputeGraph& graph) : graph_(&graph) {}

    int    alloc(size_t elems) { return graph_->alloc(elems); }
    void   mark_external_input(int slot) { graph_->mark_external_input(slot); }
    size_t add_node(OpType op, std::vector<int> inputs,
                    std::vector<int> outputs, Attrs attrs,
                    StateRef state = {}) {
        return graph_->add_node(op, std::move(inputs), std::move(outputs),
                                std::move(attrs), state);
    }
    void set_dev_mask(size_t node, unsigned mask) {
        graph_->set_dev_mask(node, mask);
    }

    // 校验 + 拓扑 +（可选）liveness 槽位复用。失败返回 false，
    // 错误原因见 error()；成功则图被标记为 finalized。
    // reuse_slots=true 时才会计算并应用槽位压缩（结果直接作用于图，
    // 不对外暴露中间映射）。
    bool finalize(bool reuse_slots = false);
    const std::string& error() const { return error_; }
    // 成功后的拓扑序（节点下标，当前实现即构建顺序）。
    const std::vector<size_t>& topo() const { return topo_; }

private:
    bool fail(const std::string& msg);
    bool check_structure();
    bool check_shapes();
    bool check_states();
    void compute_liveness();
    void compute_topo();

    ComputeGraph*       graph_ = nullptr;
    std::string         error_;
    std::vector<size_t> topo_;
    std::vector<int>    slot_map_;
    int                 planned_slots_ = 0;
};

} // namespace lhm
