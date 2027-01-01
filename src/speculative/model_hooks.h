// 模型侧（L3）向 L2 投机模块暴露的可选计算原语（钩子）。
//
// 设计目标：投机算法（起草、验证、接受/回退、冷却）全部在 L2
// `src/speculative/` 实现；模型只提供“算一步 MTP 头 / 跑一次 DFlash
// block / 取出目标特征”这类纯模型计算能力，不包含任何投机调度逻辑。
//
// 所有钩子均有默认实现（返回不可用）。目标模型不实现钩子时：
//   - n-gram 投机仍可用（纯 token 级，不依赖模型额外权重）；
//   - MTP / DFlash / DFlash2 在加载期显式失败（不回退、不静默降级）。
#pragma once

#include <vector>

namespace lhm::spec {

// DFlash2 selector 输出的候选格（lattice）。
//
// 每个草稿位置 p（0..n_positions-1）有 top_k 个候选 token：
//   token_ids[p*k + i]      候选 token id
//   token_scores[p*k + i]   一元打分（诊断/置信度用）
//   transitions[p*k*k + prev*k + cur]
//       从前一位置选中候选 prev 转到当前位置候选 cur 的转移打分；
//       p==0 时 prev 固定为 0（锚点）。求解器按 args 走格：从
//       predecessor=0 开始，每步在当前 p 的转移行里取 argmax 作为
//       选中的候选下标，再取对应 token id。
struct SelectorLattice {
    int top_k = 0;
    int n_positions = 0;                  // 草稿位置数（= block_size - 1）
    std::vector<int>   token_ids;         // n_positions * top_k
    std::vector<float> token_scores;      // n_positions * top_k
    std::vector<float> transitions;       // n_positions * top_k * top_k

    bool valid() const {
        if (top_k <= 0 || n_positions <= 0) return false;
        const size_t k = (size_t)top_k;
        const size_t n = (size_t)n_positions;
        return token_ids.size() == n * k &&
               token_scores.size() == n * k &&
               transitions.size() == n * k * k;
    }
};

// MTP（Multi-Token Prediction）单头计算原语。
//
// 语义对齐 DeepSeek-V3 MTP 模块：输入上一位置的 hidden 与“下一个 token”
// 的 embedding（token_id），输出再下一个位置的 vocab logits 与更新后的
// hidden（供下一级头或下一轮使用）。是否包含自身 KV / 位置由模型实现
// 内部管理；L2 只负责按链式顺序调用并 argmax 取候选。
class MtpHead {
public:
    virtual ~MtpHead() = default;
    virtual int vocab_size() const = 0;

    // pos：本次 MTP 步骤对应的绝对位置（供有位置编码的头使用）。
    // hidden：上一位置 hidden（长度 = 头自身 hidden 维）。
    // token_id：喂入 embedding 的 token。
    // logits：输出 vocab 维分布；next_hidden：输出更新后的 hidden。
    // 返回 false = 本步不可用（L2 立即截断后续草稿）。
    virtual bool step(int pos, const float* hidden, int token_id,
                      std::vector<float>& logits,
                      std::vector<float>& next_hidden) = 0;

    // 一轮请求开始/结束的状态清理（有 KV 的头必须清）；默认无操作。
    virtual void reset() {}
};

// DFlash block-diffusion 草稿模型后端（含模型权重与正向计算）。
//
// 两种操作对应 llama.cpp DFlash 的两类 batch：
//   inject()        —— 把目标模型选定层的输入特征（target features）
//                      投影并写入草稿模型 KV（上下文注入）。
//   forward_block() —— 噪声块 [last_token, MASK × (n-1)] 做一次非因果
//                      分块扩散前向，返回每个位置的 vocab logits。
//
// L2 DFlashDrafter 负责块构造、采样/置信度截断、生命周期与统计；
// 后端只做纯模型计算，不感知投机循环。
class DFlashBackend {
public:
    virtual ~DFlashBackend() = default;

    // 训练时的分块大小（例如 16）。一轮最多产出 block_size-1 个候选。
    virtual int block_size() const = 0;
    virtual int vocab_size() const = 0;
    // 噪声块的 MASK token id。
    virtual int mask_token_id() const = 0;
    // 单个目标层特征的 hidden 维（与目标模型 hidden_size 一致）。
    virtual int target_hidden_size() const = 0;
    // 需要从目标模型抽取的层（索引升序或训练时顺序，由后端定义）。
    virtual const std::vector<int>& target_layers() const = 0;

    // 新请求/新轮次：清空草稿 KV 与内部状态。
    virtual void reset() = 0;

    // 注入上下文特征：tokens 位于绝对位置 [pos, pos+n)。
    // features 布局为 token-major：n * L * hidden，L = target_layers().size()，
    // 第 t 个 token 的第 k 层特征位于 (t*L + k)*hidden。
    virtual bool inject(const float* features, int n_tokens, int pos) = 0;

    // 噪声块前向：block 长度 n（block[0] 为锚点 token，其余为 MASK），
    // 覆盖绝对位置 [pos, pos+n)。输出 (n, vocab_size) 行主序 logits。
    // L2 只读取第 1..n-1 行作为候选（第 0 行为锚点行）。
    virtual bool forward_block(const std::vector<int>& block, int pos,
                               std::vector<float>& logits) = 0;
};

// DFlash2 后端：在 DFlash 基础上增加 selector lattice 输出。
// 模型权重里的 conv / selector 属于后端计算；L2 只做 lattice 游走。
class DFlash2Backend : public DFlashBackend {
public:
    virtual int selector_top_k() const = 0;

    // 跑噪声块并输出 selector lattice（top-k 候选 + 位置间转移打分）。
    // 返回 false / lattice 非法时由 L2 回退到 forward_block 的贪心候选。
    virtual bool run_block(const std::vector<int>& block, int pos,
                           SelectorLattice& out) = 0;
};

// 模型向 L2 暴露的投机钩子集合（由模型实现并返回；默认全部不可用）。
class ModelHooks {
public:
    virtual ~ModelHooks() = default;

    // ---- MTP -------------------------------------------------------------
    // 链式 MTP 头数量（0 = 未提供 MTP）。>1 时第 step 级用 head(step)；
    // ==1 时同一个头在每一级复用。
    virtual int mtp_n_heads() const { return 0; }
    virtual MtpHead* mtp_head(int index) {
        (void)index;
        return nullptr;
    }

    // 最近一次目标 forward 最后位置的 hidden（MTP 输入）。
    virtual bool last_hidden(std::vector<float>& out) const {
        (void)out;
        return false;
    }

    // ---- DFlash / DFlash2 ------------------------------------------------
    virtual DFlashBackend* dflash_backend() { return nullptr; }
    virtual DFlash2Backend* dflash2_backend() { return nullptr; }

    // 最近一次目标 forward 处理的所有 token 在 layer_ids 各层的输入特征。
    // 输出布局 token-major：n_tokens * L * hidden，L = layer_ids.size()，
    // hidden 写入 hidden_size；第 t 个 token 第 k 层位于 (t*L + k)*hidden。
    // 返回 false = 未捕获特征（DFlash 无法注入上下文）。
    virtual bool last_layer_inputs(const std::vector<int>& layer_ids,
                                   std::vector<float>& out,
                                   int& hidden_size) const {
        (void)layer_ids;
        (void)out;
        (void)hidden_size;
        return false;
    }

    // 目标 KV cache 是否纯按位置索引（无 deltanet/循环递推状态），且
    // forward_all 后 layer_inputs 前几行严格对应输入 token。满足时 L2
    // 可用 pending-bonus 融合循环（把未写入 KV 的 bonus 留到下一轮批量
    // 验证首行重算，省掉每轮独立的 bonus 前向与 restore_state）。
    virtual bool kv_cache_positional_only() const { return false; }

    // 模型推荐的投机 draft_len（仅在用户未显式指定 -spec_draft_len 时采用；
    // 返回 <=0 表示无特殊推荐，用全局回退值）。
    virtual int spec_recommended_draft_len() const { return 0; }
};

} // namespace lhm::spec
