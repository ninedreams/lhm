// L0 设备持久状态管理器。
//
// 把「状态驻显存」这条路径上的所有设备细节收在一处：KV cache /
// DeltaNet 递推状态 / 设备端小权重 / rope 表 / pos 变量的分配与上传、
// 每 token 的可变参数上传、整图 capture 生命周期、录制试运行副作用的
// 清理。上层（L2 执行器 / L3 模型）只见命名视图与语义化操作，不再直接
// 调用 alloc_dev / h2d / d2h / graph_*_capture。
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

namespace duma {

// 逐层 host 侧源数据：L3 只填指针，不做任何设备操作。
// 指针须在管理器生命周期内保持有效（模型层 vector 加载后不再改大小）。
struct LayerStateSource {
    bool         full_attn = false;
    const float* input_ln  = nullptr;  // (hidden,)
    const float* post_ln   = nullptr;  // (hidden,)
    const float* q_norm    = nullptr;  // (head_dim,)  full-attn 层
    const float* k_norm    = nullptr;  // (head_dim,)  full-attn 层
    const float* conv_w    = nullptr;  // (C*kw,)     deltanet 层
    const float* a_log     = nullptr;  // (nv,)
    const float* dt_bias   = nullptr;  // (nv,)
    const float* gnorm     = nullptr;  // (dv,)
};

// 一次性状态规格：形状 + 逐层源数据。init() 按此构建设备布局，
// 布局与 build_compute_graph() 的设备视图偏移约定一一对应。
struct StateSpec {
    int n_layers = 0;
    int hidden = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int rot_half = 0;      // rope cos/sin 表长度
    int max_ctx = 0;
    int nk = 0, nv = 0, dk = 0, dv = 0, kw = 0;   // linear-attn 超参
    const float* final_norm = nullptr;   // (hidden,)
    const LayerStateSource* layers = nullptr;     // (n_layers,)
};

class StateManager {
public:
    StateManager();
    ~StateManager();
    StateManager(const StateManager&) = delete;
    StateManager& operator=(const StateManager&) = delete;

    // 分配 + 上传 + 清零；失败即整体不可用（内部会 release 已分配部分）。
    bool init(const StateSpec& spec);
    bool ready() const;
    void release();
    size_t bytes() const;   // 已分配设备字节数（诊断/日志）
    const char* error() const;   // 最近一次失败原因

    // ---- 命名视图：供 L2 在 load 期冻结 kernels::DeviceView --------------
    // 越界返回 nullptr；未 ready 时全部返回 nullptr。
    float* k_cache(int fa_idx) const;
    float* v_cache(int fa_idx) const;
    float* q_norm(int fa_idx) const;
    float* k_norm(int fa_idx) const;
    float* rope_cos() const;
    float* rope_sin() const;
    int*   position() const;
    float* dn_state(int dn_idx) const;
    float* dn_conv_hist(int dn_idx) const;
    float* weight_input_ln(int li) const;
    float* weight_post_ln(int li) const;
    float* weight_final_norm() const;
    float* weight_conv(int dn_idx) const;
    float* weight_a_log(int dn_idx) const;
    float* weight_dt_bias(int dn_idx) const;
    float* weight_gnorm(int dn_idx) const;

    // ---- 语义化设备操作 --------------------------------------------------
    bool upload(void* dst, const void* src, size_t bytes);     // host → device
    bool download(void* dst, const void* src, size_t bytes);   // device → host

    // 每 token：rope 表 + 位置变量（图外，kernel 只持有固定设备指针）。
    bool begin_step(int pos, const float* cos, const float* sin);
    // capture 试运行准备：清零 host 输入槽、上传零输入/零 rope/pos=0。
    bool prepare_trial(float* host_x, float* dev_x, size_t x_elems);
    // 丢弃录制试运行副作用（递推状态清零 + KV 第 0 行清零）。
    void discard_trial();
    // reset_state：设备状态下的递推状态清零。
    void clear_state();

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
