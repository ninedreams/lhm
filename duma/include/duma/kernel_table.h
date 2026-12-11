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
    bool     available      = false;  // 设备/驱动可用（probe 结果）
    bool     weights_ready  = false;  // 权重 mmap 已注册/上传
    bool     device_backed  = false;  // 状态驻显存
    bool     graph_capture  = false;  // 支持整图录制
    uint32_t gemv_dtypes    = 0;      // gemv 支持的量化 dtype 位掩码，0 = 不限
};

// 单个 kernel 的静态能力：由 kernel 注册时声明，运行期只查询不再出现设备名。
struct KernelCapability {
    bool     device_backed  = false;  // 读写设备指针镜像
    bool     graph_capture  = false;  // 可参与整图录制
    bool     batchable      = false;  // 可参与 prefill / verify 批量
    bool     needs_snapshot = true;   // 投机解码所需的状态快照能力
    uint32_t quant_dtypes   = 0;     // 支持的量化 dtype 位掩码，0 = 不限
};

// 返回 false 表示 kernel 失败；由执行层统一转成显式失败标记。
using KernelFn = bool (*)(void* call);

struct KernelEntry {
    KernelFn         fn   = nullptr;
    KernelCapability cap{};
    const char*      name = nullptr;
};

class KernelTable {
public:
    static constexpr uint32_t kMaxOps = 64;

    static KernelTable& instance();

    // 静态自注册（OBJECT 库保证符号不被链接器丢弃）；重复/越界注册返回 false。
    bool reg(uint32_t op, BackendKind bk, KernelFn fn,
             KernelCapability cap, const char* name);
    const KernelEntry* get(uint32_t op, BackendKind bk) const;
    size_t size() const { return count_; }

    // ---- 运行期后端能力（唯一状态源，load 期写、执行期只读）--------------
    // 按后端名探测一次能力并把它设为 selected；同时重置其余后端能力，
    // 保证「一个进程一条后端路径」不残留上次加载的开关状态。
    BackendKind probe(const char* backend_name);
    BackendKind selected() const { return selected_; }
    const BackendCapability& backend_cap(BackendKind bk) const;
    bool gemv_available(BackendKind bk, uint32_t dtype) const;
    // 权重 mmap 注册/上传；失败时把对应后端能力整体关闭，不静默兜底日志。
    bool register_weights(const void* base, size_t bytes);
    // L0 设备预算入口：runtime 只经能力表下发，不直接抓设备 API。
    void set_vram_reserve(size_t bytes);

private:
    KernelEntry       entries_[kMaxOps][static_cast<size_t>(BackendKind::Count)]{};
    size_t            count_ = 0;
    BackendCapability caps_[static_cast<size_t>(BackendKind::Count)]{};
    BackendKind       selected_ = BackendKind::Cpu;
};

} // namespace duma
