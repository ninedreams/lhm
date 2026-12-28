// L0 设备持久状态管理器（通用命名视图）。
//
// 本层只负责「设备 slab 分配 + 命名视图 + 语义化传输/清零 + 整图录制
// 生命周期」，不含任何架构/模型语义（KV cache、DeltaNet、PLE、YOCO
// 等布局描述全部由 L3 构造 StateSpec 提供）。
//
// 单设备约定：管理器 ready 后，持久状态以显存副本为唯一真值，主机副本
// 不参与计算；任何一步失败都显式返回 false，由调用方整体退回 host 路径，
// 绝不出现「部分状态在 CPU」的静默兜底。
//
// 无 CUDA 的构建链接 duma/src/cuda_gemv_stub.cpp，本类所有操作返回失败，
// 语义与「设备状态未就绪」一致，因此上层不需要编译期开关。
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace duma {

// 区域在通用设备状态协议中的角色（L0 不含任何架构/模型名词）。
// StepParam / RopeCos / RopeSin / Position 属于逐 token 可变区，
// capture 试运行前由管理器统一清零；其余为静态或跨 token 持久数据。
enum class StateRole : uint8_t {
    Data,       // 静态权重 / 持久状态
    StepParam,  // 每 token 上传的额外参数（如异构 RoPE 表）
    RopeCos,    // 主 attention cos 表
    RopeSin,    // 主 attention sin 表
    Position,   // int32 位置变量
};

// 设备布局中的一个命名区域：L3 按自身架构声明名称、元素数与初始内容。
struct StateRegion {
    std::string name;                // 唯一视图名
    size_t      elems = 0;           // 元素数
    bool        int32 = false;       // true: i32 视图；否则 f32
    const void* host_init = nullptr; // 非空：init 时上传
    bool        zero_init = false;   // host_init 为空时清零
    StateRole   role = StateRole::Data;
    // 初始化契约：host_init 与 zero_init 必须至少给一个（init 校验）。
    // 两者都空 = 设备内容未定义，会静默污染后续计算，一律拒绝。
};

// 逐 token 可变区的设备指针（由 L2 在 capture 试运行期填入 ExecContext）。
struct StepRefs {
    const float* rope_cos = nullptr;
    const float* rope_sin = nullptr;
    const int*   position = nullptr;
};

// 通用状态规格：所有 region 按顺序在单个设备 slab 中连续布局。
// 注意：region 名与顺序由 L3 决定，L0 不做任何架构假设。
struct StateSpec {
    size_t                   max_ctx = 0;  // 上下文容量（设备注意力 shared memory 预检）
    std::vector<StateRegion> regions;
};

// 区域内清零切片（用于丢弃 capture 试运行副作用：如只清 KV 第 0 行）。
struct StateZeroSpan {
    std::string name;
    size_t      offset_elems = 0;
    size_t      elems = 0;           // 0 表示从 offset 到区域末尾
};

// 每 token 可变参数上传项（如 RoPE cos/sin 表）。
struct StateStepUpload {
    std::string   name;
    const float*  host_src = nullptr;
    size_t        elems = 0;
};

class StateManager {
public:
    StateManager();
    ~StateManager();
    StateManager(const StateManager&) = delete;
    StateManager& operator=(const StateManager&) = delete;

    // 分配 + 上传 + 清零；失败即整体不可用（内部释放已分配部分）。
    bool init(const StateSpec& spec);
    bool ready() const;
    void release();
    size_t bytes() const;   // 已分配设备字节数（诊断/日志）
    const char* error() const;   // 最近一次失败原因

    // ---- 命名视图 --------------------------------------------------------
    // 越界/未 ready/类型不符返回 nullptr；L2 在 load 期冻结到 DeviceView。
    float* f32(const std::string& name) const;
    int*   i32(const std::string& name) const;
    size_t elems(const std::string& name) const;

    // ---- 语义化设备传输 --------------------------------------------------
    bool upload(void* dst, const void* src, size_t bytes);     // host → device
    bool download(void* dst, const void* src, size_t bytes);   // device → host
    bool upload_region(const std::string& name, const void* src,
                       size_t bytes = 0);
    bool zero_span(const StateZeroSpan& span);
    bool zero(const std::string& name) { return zero_span({name, 0, 0}); }

    // 每 token：按 region 上传可变参数 + 上传位置变量（Position 角色）。
    // kernel 只持有固定设备指针，整图可复用录制。
    bool begin_step(const std::vector<StateStepUpload>& updates, int pos);

    // 逐 token 可变区设备指针；step_ready() 表示三者均已绑定。
    StepRefs step_refs() const;
    bool step_ready() const;

    // capture 试运行准备：清零 host 输入槽并上传零输入，再清零所有
    // 逐 token 可变区（host_pe/dev_pe 为可选第二输入槽）。
    bool prepare_trial(float* host_x, float* dev_x, size_t x_elems,
                       float* host_pe = nullptr, float* dev_pe = nullptr,
                       size_t pe_elems = 0);
    // 丢弃录制试运行副作用（按 L3 指定的 region 切片清零）。
    // 返回 false = 有 span 指向未知 region 或越界（名字写错等），调用方
    // 必须当作 capture 失败处理：此时设备状态已被试运行写过却没清掉。
    bool discard_trial(const std::vector<StateZeroSpan>& spans);
    // 清零指定持久状态 region（reset_state 用）；返回 false 语义同上。
    bool clear_state(const std::vector<std::string>& names);

    // ---- 整图录制生命周期 ------------------------------------------------
    bool  begin_capture();
    void* end_capture();
    void  launch();
    bool  recorded() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace duma
