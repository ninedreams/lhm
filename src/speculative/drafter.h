// 草稿器（Drafter）统一接口：每种投机算法是一个可插拔实现。
//
// 调用生命周期（由 spec::SpeculativeDecoder 驱动）：
//   init(target, cfg, err)          加载期一次：能力校验（模型钩子是否齐备）
//   begin(prompt, target)           每轮生成开始：清草稿器自身状态
//   observe(tokens, pos, target)    目标模型提交了新 token：同步/注入特征
//   draft(ctx, max_draft, ...)      起草候选
//   accept(n, target)               验证后实际接受 n 个草稿 token
//   reset(target)                   可选清理
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "speculative/target.h"
#include "speculative/types.h"

namespace lhm::spec {

class Drafter {
public:
    virtual ~Drafter() = default;

    // 算法名（"ngram" / "mtp" / "dflash" / "dflash2"）。
    virtual const char* name() const = 0;

    // 能力校验：模型未提供本算法所需钩子时返回 false 并在 err 写原因。
    virtual bool init(Target& target, const Config& cfg, std::string& err) = 0;

    virtual void begin(const std::vector<int>& prompt, Target& target) = 0;

    // tokens 是目标模型已经处理并提交的 token（绝对位置从 pos 开始）。
    // 一次性 observe 的 token 数可能少于目标最近一次 forward 的行数
    //（例如 verify 后只接受前 n 个候选）：草稿器只取前 tokens.size() 行。
    virtual void observe(const std::vector<int>& tokens, int pos,
                         Target& target) = 0;

    // 起草至多 max_draft 个候选写入 out（先清空）；返回 out.size()。
    // 返回 0 表示本轮不投机（正常逐 token 解码）。
    virtual int draft(const Context& ctx, int max_draft, Target& target,
                      std::vector<int>& out) = 0;

    // 验证后实际提交的草稿数（供草稿器内部状态对齐）。
    virtual void accept(int accepted, Target& target) = 0;

    virtual void reset(Target& target) { (void)target; }
};

// 按算法类型创建草稿器实例（尚未 init）。失败返回 nullptr。
std::unique_ptr<Drafter> create_drafter(Method method);

} // namespace lhm::spec
