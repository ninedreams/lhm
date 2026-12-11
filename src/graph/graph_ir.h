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
    RMSNorm,          // x * rsqrt(mean(x²)+eps) * (1+w)，n 个元素
    ResidualAdd,      // x += out（in-place）
    Gemv,             // y = W @ x（decode 单 token）
    Gemv2,            // y1 = W1@x, y2 = W2@x（融合双矩阵）
    Gemm,             // Y = W @ X（prefill 批量，n 个 token）
    AttentionDecode,  // full attention 单 token（rope + kv + softmax + gate）
    DeltaNetStep,     // conv1d + recurrent delta rule + gated norm
    SwiGLU,           // out[i] = silu(gate[i]) * up[i]
    LMHead,           // hidden → logits (vocab,)
};

// 稳定的算子名（图 dump / 诊断用），与 OpType 枚举顺序一一对应。
inline const char* op_name(OpType op) {
    static const char* kNames[] = {
        "RMSNorm", "ResidualAdd", "Gemv", "Gemv2", "Gemm",
        "AttentionDecode", "DeltaNetStep", "SwiGLU", "LMHead",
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
};

// 图外持久状态声明：只有 id/kind/规模，不携带任何指针。
// 真正的指针（host / device）分别由 typed attrs 与 L0 DeviceView 提供。
struct StateRef {
    uint32_t  id    = 0;
    StateKind kind  = StateKind::None;
    int64_t   elems = 0;
};

// ---------------------------------------------------------------------------
// per-op 类型化 attrs：替掉原 35 字段大联合 OpParams
// ---------------------------------------------------------------------------
struct NormAttrs {          // RMSNorm
    int         n      = 0;
    float       eps    = 1e-5f;
    const float* weight = nullptr;
};
struct ElemAttrs {          // ResidualAdd / SwiGLU
    int n = 0;
};
struct MatAttrs {           // Gemv / Gemv2 / Gemm / LMHead
    const WeightRef* weight  = nullptr;
    const WeightRef* weight2 = nullptr;  // Gemv2 第二权重
    uint32_t rows = 0, cols = 0;
    int      n    = 0;                   // Gemm 的 token 数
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
};

using Attrs = std::variant<std::monostate, NormAttrs, ElemAttrs, MatAttrs,
                           AttnAttrs, DeltaAttrs>;

// attrs 的替代类型编号（0 = 未设置），供 finalize 校验 op ↔ attrs 匹配。
constexpr int kAttrEmpty = 0, kAttrNorm = 1, kAttrElem = 2,
              kAttrMat = 3, kAttrAttn = 4, kAttrDelta = 5;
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
    bool finalize(bool reuse_slots = false);
    const std::string& error() const { return error_; }
    // 成功后的拓扑序（节点下标，当前实现即构建顺序）。
    const std::vector<size_t>& topo() const { return topo_; }
    // liveness 规划结果（finalize(reuse_slots=false) 时也可读取）。
    const std::vector<int>& slot_map() const { return slot_map_; }
    int planned_slots() const { return planned_slots_; }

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
