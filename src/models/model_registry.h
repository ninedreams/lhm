// Model registry: architecture string -> model factory.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "lmf/lmf.h"
#include "models/model.h"

namespace lhm {

class ModelRegistry {
public:
    using Factory = std::function<std::unique_ptr<Model>()>;

    static ModelRegistry& instance();

    void add(const std::string& arch, Factory f);
    bool has(const std::string& arch) const;
    std::vector<std::string> names() const;
    // Returns nullptr when no model is registered for `arch`.
    std::unique_ptr<Model> create(const std::string& arch) const;

private:
    ModelRegistry() = default;
    std::vector<std::pair<std::string, Factory>> factories_;
};

// 读 lmf KV 元数据里的架构名（"arch"，缺失时回落 "model.model_type"），
// 供引擎先按架构创建模型实例，再由 Model::parse_config 解析配置。
std::string parse_arch(const LmfReader& lmf);

} // namespace lhm
