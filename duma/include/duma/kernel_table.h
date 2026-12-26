// L0 kernel 注册表：OpType × 后端 → Kernel + Capability 的唯一派发源。
//
// 与上层 IR 解耦：op 用稳定的整数 id（由 src/kernels 将 OpType 映射过来），
// 执行现场用 void* 传递（调用方与 kernel 约定 kernels::Call），因此 duma
// 不需要反向 include models/graph 的任何头文件。
#pragma once

#include <cstddef>
#include <cstdint>

namespace duma {

enum class BackendKind : uint8_t { Cpu = 0, Metal = 1, Cuda = 2, Count = 3 };

// 运行期选中后端的能力（load 期探测 + 权重注册结果），替代模型层的
// metal_gemv_ / cuda_gemv_ 布尔开关。注意与 KernelCapability 的区别：
// 后者是注册时静态声明的「单个 (op, backend) 」能力，前者是「整条后端
// 路径」在本次进程里的实际可用状态。
struct BackendCapability {
    bool     available       = false;  // 设备/驱动可用（probe 结果）
    bool     weights_ready   = false;  // 权重 mmap 已注册/上传
    uint32_t gemv_dtypes     = 0;      // gemv 支持的量化 dtype 位掩码，0 = 不限
    // 以下是「路径形态」而非「可用性」：描述该后端的执行模型，与设备当前
    // 是否在位无关（probe 前即可读），用来判定某模型架构能否在该后端上
    // 正确执行——不支持必须显式失败，绝不允许静默落到 host 内核。
    //
    // 权重与持久状态驻设备内存（显存），主机侧不能直接读写 → 模型只能经
    // 设备执行器（L2 src/kernels/graph_exec_cuda.cpp）执行。
    bool     device_resident = false;
    // 支持整图 capture/launch（设备图录制回放）→ 设备执行器可提供
    // supports_graph()；为 false 时只能沿 host 执行器逐节点调度。
    bool     graph_capture   = false;
};

// 单个 kernel 的静态能力：由 kernel 注册时声明，运行期只查询不再出现设备名。
struct KernelCapability {
    // 状态快照语义：该 kernel 不持有跨调用私有可变态（KV cache / 递推状态
    // 全部由调用方以参数传入），因此投机 verify 被拒后回退状态是安全的。
    // 默认 false（fail-closed）：新注册的 kernel 必须显式声明，否则
    // Model::supports_speculative() 直接为假，投机解码自动关闭——而不是
    // 悄悄给出无法回滚的结果。
    bool     snapshot_safe = false;
};

// 返回 false 表示 kernel 失败；由执行层统一转成显式失败标记。
using KernelFn = bool (*)(void* call);

struct KernelEntry {
    KernelFn         fn   = nullptr;
    KernelCapability cap{};
};

class KernelTable {
public:
    static constexpr uint32_t kMaxOps = 64;

    static KernelTable& instance();

    // 静态自注册（OBJECT 库保证符号不被链接器丢弃）；重复/越界注册返回 false。
    bool reg(uint32_t op, BackendKind bk, KernelFn fn, KernelCapability cap);
    const KernelEntry* get(uint32_t op, BackendKind bk) const;

    // ---- 运行期后端能力（唯一状态源，load 期写、执行期只读）--------------
    // 按后端名探测一次能力并把它设为 selected；同时重置其余后端能力，
    // 保证「一个进程一条后端路径」不残留上次加载的开关状态。
    BackendKind probe(const char* backend_name);
    BackendKind selected() const { return selected_; }
    const BackendCapability& backend_cap(BackendKind bk) const;
    bool gemv_available(BackendKind bk, uint32_t dtype) const;
    // 权重 mmap 注册/上传；失败时把对应后端能力整体关闭，不静默兜底日志。
    bool register_weights(const void* base, size_t bytes);
    // 模型销毁时释放该 mmap 区间的设备副本，避免地址复用后命中陈旧区间。
    void unregister_weights(const void* base);
    // L0 设备预算入口：runtime 只经能力表下发，不直接抓设备 API。
    void set_vram_reserve(size_t bytes);

private:
    KernelEntry       entries_[kMaxOps][static_cast<size_t>(BackendKind::Count)]{};
    BackendCapability caps_[static_cast<size_t>(BackendKind::Count)]{};
    BackendKind       selected_ = BackendKind::Cpu;
};

} // namespace duma
