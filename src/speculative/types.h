// L2 通用投机解码（speculative decoding）公共类型与配置。
//
// 分层约定：本目录是 L2（与 runtime / kernels 同层），只实现投机算法与
// 草稿器调度，不包含任何具体模型（L3）实现；目标模型只通过 Target 接口
// 提供 forward / forward_all / 状态快照回退，通过 ModelHooks 提供可选的
// MTP 头 / DFlash draft 后端 / 目标特征提取。
#pragma once

#include <string>
#include <vector>

namespace lhm::spec {

// 草稿算法类型：
//   Ngram  —— n-gram prompt lookup（纯 token 级，不依赖模型额外权重）
//   Mtp    —— Multi-Token Prediction 头链式起草
//   DFlash —— block-diffusion 并行起草（目标特征注入草稿 KV）
//   DFlash2—— DFlash + selector lattice 定向游走
enum class Method {
    Ngram,
    Mtp,
    DFlash,
    DFlash2,
};

inline const char* method_name(Method m) {
    switch (m) {
    case Method::Ngram:   return "ngram";
    case Method::Mtp:     return "mtp";
    case Method::DFlash:  return "dflash";
    case Method::DFlash2: return "dflash2";
    }
    return "unknown";
}

// 解析算法名（"ngram" / "mtp" / "dflash" / "dflash2"）。
// "auto" 不在此处理：由调用方（Engine）按模型能力选择默认算法。
inline bool parse_method(const std::string& name, Method& out) {
    if (name == "ngram") {
        out = Method::Ngram;
    } else if (name == "mtp") {
        out = Method::Mtp;
    } else if (name == "dflash") {
        out = Method::DFlash;
    } else if (name == "dflash2") {
        out = Method::DFlash2;
    } else {
        return false;
    }
    return true;
}

// 投机解码配置。
//
// 所有算法共用 draft_len（每轮最多草拟的候选数）；其余字段按算法取用。
// 默认值与既有 Engine 内嵌 prompt-lookup 行为对齐：draft_len=5、
// n-gram 3..8 gram、上下文不足 8 不命中、连续 4 轮零接受进入 64 轮冷却。
struct Config {
    Method method = Method::Ngram;
    int    draft_len = 5;   // 每轮 draft 候选上限（<=0 = 关闭）

    // ---- n-gram prompt lookup --------------------------------------------
    int ngram_min = 3;      // 最短匹配 gram
    int ngram_max = 8;      // 最长匹配 gram
    int ngram_min_ctx = 8;  // 上下文长度低于该值不命中

    // ---- MTP -------------------------------------------------------------
    // 最多使用几级 MTP 头（0 = 由 draft_len 决定）。当模型只提供一个
    // 头时，该头在每一级复用（单头链式）；提供多个头时逐级链式。
    int mtp_max_steps = 0;

    // ---- DFlash / DFlash2 ------------------------------------------------
    // 草稿置信度阈值（最大 softmax 概率；<=0 不启用）。低于阈值的
    // 候选及其后续位置一并截断（DFlash / DFlash2 共用）。
    float dflash_min_prob = 0.0f;

    // ---- 自适应冷却 -------------------------------------------------------
    int fail_streak_limit = 4;   // 连续零接受轮数阈值
    int cooldown_turns    = 64;  // 触发后暂停投机的轮数
};

// 一轮 draft 的上下文视图。
struct Context {
    const std::vector<int>* tokens = nullptr; // 完整上下文（prompt + 已提交）
    int last_token = -1;                      // 最后一个已提交 token
    int pos = 0;                              // 下一个待写绝对位置（= 已提交 token 数）
};

} // namespace lhm::spec
