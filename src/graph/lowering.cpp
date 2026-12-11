// L1 → L0 lowering 表：OpType（图节点）→ OpCode（L0 kernel）粗粒度分解。
#include "graph/lowering.h"

namespace lhm {

std::vector<duma::OpCode> lower(OpType op) {
    using duma::OpCode;
    switch (op) {
        case OpType::RMSNorm:
            return {OpCode::RMSNORM};
        case OpType::ResidualAdd:
            return {OpCode::ADD};
        case OpType::Gemv:
            return {OpCode::GEMV};
        case OpType::Gemv2:                    // 融合双矩阵 → 两条 GEMV
            return {OpCode::GEMV, OpCode::GEMV};
        case OpType::Gemm:                     // 批量投影
            return {OpCode::MATMUL};
        case OpType::AttentionDecode:
            // QK-norm → RoPE → KV 写入 → 打分 → softmax → 加权求和 → gate
            return {OpCode::RMSNORM, OpCode::RMSNORM, OpCode::ROPE,
                    OpCode::KV_CACHE_APPEND, OpCode::GEMV, OpCode::SOFTMAX,
                    OpCode::GEMV, OpCode::MUL};
        case OpType::DeltaNetStep:
            // conv 历史 → silu → 门控 → 递推状态读写 → gated norm → z 门
            return {OpCode::COPY, OpCode::SILU, OpCode::MUL, OpCode::GEMV,
                    OpCode::ADD, OpCode::RMSNORM, OpCode::MUL};
        case OpType::SwiGLU:
            return {OpCode::SILU, OpCode::MUL};
        case OpType::LMHead:
            return {OpCode::GEMV};      // + logit softcapping（GELU/SCALE 不精确刻画）
        case OpType::GeGLU:
            // gelu_tanh(a) * b：L0 词汇表里 GELU 对应 gelu_tanh
            return {OpCode::GELU, OpCode::MUL};
        case OpType::Scale:
            return {OpCode::SCALE};
        case OpType::PlePrepare:
            // 投影 → 逐层 RMSNorm → 与 per-layer embedding 融合
            return {OpCode::GEMV, OpCode::RMSNORM, OpCode::ADD, OpCode::MUL};
        case OpType::HcMix:
            // grouped RMSNorm → 低秩下投影 → silu → 上投影 → 门控均值
            return {OpCode::RMSNORM, OpCode::GEMV, OpCode::SILU,
                    OpCode::GEMV, OpCode::MUL, OpCode::ADD};
        case OpType::HcCombine:
            return {OpCode::MUL, OpCode::ADD};
        case OpType::MoeFfn:
            // router softmax → top-k 专家 GEMM → silu 门控 → 加权求和
            return {OpCode::GEMV, OpCode::SOFTMAX, OpCode::GEMV, OpCode::SILU,
                    OpCode::MUL, OpCode::GEMV, OpCode::ADD, OpCode::MUL};
        case OpType::PleStep:
            // 嵌入投影/门控 → 膨胀卷积 → RMSNorm → 残差
            return {OpCode::GEMV, OpCode::SILU, OpCode::ADD, OpCode::MUL,
                    OpCode::RMSNORM, OpCode::COPY};
        case OpType::QsaAttn:
            // indexer 选块 → KV 写入 → 打分 → softmax → 加权求和 → gate
            return {OpCode::RMSNORM, OpCode::ROPE, OpCode::KV_CACHE_APPEND,
                    OpCode::GEMV, OpCode::SOFTMAX, OpCode::MUL,
                    OpCode::GEMV, OpCode::MUL};
    }
    return {};   // 未知 op：finalize 显式失败
}

bool fused_node(OpType op) { return lower(op).size() > 1; }

} // namespace lhm
