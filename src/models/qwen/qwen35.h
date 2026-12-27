// Qwen3.5 model family (Qwen3-Next lineage), 对齐 transformers
// modeling_qwen3_5.py 的数值实现。
//
// 混合注意力架构：每 full_attention_interval 层一个 gated full attention
// （GQA + per-head QK-norm + partial RoPE + 输出 sigmoid gate），其余层为
// Gated DeltaNet 线性注意力（深度可分离因果卷积 + 带 decaying state 的
// delta rule）。SwiGLU MLP。
//
// 权重访问/反量化/多线程 gemv/CPU 预算等通用能力由 ModelBase 提供
// （零拷贝 WMat、find_wmat/load_f32vec、dequant_row、wgemv、n_threads），
// 本类只实现 Qwen3.5 特有的数值逻辑（细节见 qwen35.cpp 头注释）。
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "duma/state_manager.h"
#include "graph/graph_ir.h"
#include "kernels/graph_exec.h"
#include "kernels/graph_exec_cuda.h"
#include "kernels/kernel_caps.h"
#include "kernels/kernel_host.h"
#include "kernels/kernel_view.h"
#include "models/model_base.h"

namespace lhm {

// kernels::Host：注册式 kernel 只通过这一组能力访问模型
// 的权重投影与线程池，不再在模型层写 OpType 分派。
// 非 final：Qwen3.5-VL（视觉塔）等变体继承本类复用全部文本栈
//（图构建 / forward / 投机 / think），只加多模态编码与注入。
class Qwen35 : public ModelBase, public kernels::Host {
public:
    Qwen35();
    // 析构在 .cpp 中定义：graph_exec_ 持有不完整类型 HostGraphExecutor
    ~Qwen35() override;
    // Qwen3.5 特有超参解析：hybrid linear-attention（Qwen3-Next
    // style 键名）、partial RoPE、显式 head_dim，通用键走基类默认。
    ModelConfig parse_config(const LmfReader& lmf) const override;
    bool init(const ModelConfig& cfg, const std::string& backend) override;
    bool load_weights(const LmfReader& lmf) override;
    std::vector<float> forward(const std::vector<int>& tokens,
                               int pos) override;
    // 投机解码 verify：前缀 token 走 prefill 图（无 LMHead 的层堆栈，
    // 只推进 KV/递推状态），尾部 n_last 个 token 的 fnorm 行攒成
    // (n_last, hidden) 后由 Gemm 批量尾图一次投影成 (n_last, vocab)
    // logits（行主序）。返回最后 n_last 个输入位置的 logits。
    std::vector<float> forward_all(const std::vector<int>& tokens,
                                   int pos, int n_last) override;
    int vocab_size() const override { return cfg_.vocab_size; }
    // ---- think 模式（Qwen3.5 特殊处理，模型内部实现）-------------------
    // think 开关由 chat template 预填充实现（官方 enable_thinking 语义）：
    // 关闭时 assistant 段预填空 think 段，模型视思考已结束直接输出正文；
    // 开启时预填开标签，模型先输出思考再输出正文。关闭时流式输出还需
    // 过滤 think 段（跨 token 增量匹配，见 ThinkTagFilter）。
    bool supports_think() const override { return true; }
    void set_think_enabled(bool on) override { think_on_ = on; }
    std::string build_chat_prompt(
        const std::string& user_text) const override;
    std::unique_ptr<StreamFilter> create_stream_filter() const override;
    // deltanet 递推状态快照/回退（投机验证接受 n 个候选后回退到第 n
    // 步；full-attn KV cache 按位置覆写无需回退）。
    // 投机支持由「图算子 × 后端」kernel 能力推导（KernelTable 是唯一
    // 派发源）：持久状态驻显存（L0 状态管理器就绪）或 verify 图任一
    // 算子缺 host kernel 时关闭。实现见 .cpp。
    bool supports_speculative() const override;
    // 设备图执行器（CUDA 显存驻留 + 整图 capture）由本模型提供。
    bool has_device_executor() const override { return true; }
    void save_state() override;
    void restore_state(int accepted) override;
    // 清零 deltanet 递推状态 + conv 历史（KV cache 按位置覆写无需清）
    void reset_state() override;
    // decode 计算图是否已构建且可执行（唯一执行路径）
    bool graph_exec() const { return graph_ready_; }
    // 只读观测接口（跨后端 golden 用）：不修改执行路径。
    const ComputeGraph& decode_graph() const { return decode_graph_; }
    std::string dump_compute_graph() const override {
        return graph_ready_ ? decode_graph_.dump() : std::string();
    }
    // 跨后端 golden 的只读观测：由 Capability 推导，不再是字段。
    bool metal_gemv_active() const {
        return kernels::gemv_active(duma::BackendKind::Metal);
    }
    // 跨后端 golden 的只读观测：CUDA 设备执行器已冻结执行计划（设备镜像
    // + 整图 capture/launch 路径就绪），而非落回 host 执行器。
    bool cuda_graph_active() const {
        return cuda_exec_ != nullptr && cuda_exec_->plan_ready();
    }
    // 运行时额外内存：KV cache / deltanet 递推状态 / f32 反量化小张量 /
    // RoPE 缓存 / 计算图激活槽位（不含 mmap 权重与 lmf 资产）
    int64_t runtime_memory() const override;
    // 每 token KV cache 字节数：full-attn 层数 × K/V × kv_dim × f32
    int64_t ctx_kv_bytes_per_token(const ModelConfig& c) const override;

    // ---- 多模态 prefill 注入（Engine::generate 下发，用完即清）-------
    // 待注入 span（token_start 相对本次 forward 的 tokens 下标）。
    // forward 的 prefill 循环对每个 token 查 pending_emb_：命中 span
    // 时用预计算 embedding 行替换查表结果；decode/投机路径（clear
    // 之后）与无多模态现状逐位一致。
    void set_input_embeddings(std::vector<PrecomputedEmb> embs) override;
    void clear_input_embeddings() override;

protected:
    std::vector<PrecomputedEmb> pending_emb_;
    int                         emb_cursor_ = 0;   // forward 内推进指针
    // 覆盖 tokens[ti] 的注入行（无则 nullptr）。越界/形状不符报错。
    const float* emb_row_for(int ti);

private:
    struct FullAttn {
        WMat q_proj;   // (n_heads*2*head_dim, hidden)：每 head [q | gate]
        WMat k_proj;   // (n_kv_heads*head_dim, hidden)
        WMat v_proj;   // (n_kv_heads*head_dim, hidden)
        WMat o_proj;   // (hidden, n_heads*head_dim)
        std::vector<float> q_norm, k_norm;      // (head_dim,)
        // KV cache（f32）：(ctx_len, n_kv_heads*head_dim)
        // FBuf：页对齐并注册共享内存，Metal 可零拷贝访问
        FBuf k_cache, v_cache;
    };

    struct DeltaNet {
        WMat in_qkv;   // (2*nk*dk + nv*dv, hidden)
        WMat in_z;     // (nv*dv, hidden)
        WMat in_a;     // (nv, hidden)
        WMat in_b;     // (nv, hidden)
        WMat out_proj; // (hidden, nv*dv)
        std::vector<float> conv_w;   // (conv_dim, kernel) 展平
        std::vector<float> gnorm;    // (dv,) gated rmsnorm 权重
        std::vector<float> a_log;    // (nv,)
        std::vector<float> dt_bias;  // (nv,)
        // 运行状态（f32）：FBuf 页对齐并注册共享内存，Metal 可零拷贝访问
        FBuf state;     // (nv, dk, dv) recurrent state
        FBuf conv_hist; // (kernel-1, conv_dim) 卷积历史
    };

    struct Layer {
        bool full_attn = false;
        FullAttn fa;
        DeltaNet dn;
        WMat gate_proj, up_proj, down_proj;   // SwiGLU mlp
        std::vector<float> input_ln, post_ln; // (hidden,)
    };

    // L0 设备持久状态初始化：把逐层 host 源数据填成 StateSpec 交给
    // duma::StateManager 一次性分配/上传（decode 计算图的设备视图只从
    // 管理器的命名视图取指针）。
    bool init_device_state();
    // 计算图构建（decode 单 token + prefill/verify 批量图；权重加载
    // 完成后构建）
    void build_compute_graph();
    // ---- prefill / verify 批量图 ----------------------------------------
    // verify_graph_（prefill 图）：与 decode_graph_ 共用层堆栈 emit
    //（emit_stack），但止于 final RMSNorm——无逐 token 的 vocab 级
    // LMHead。prefill 前缀 token 与投机 verify 的每个 token 走它推进
    // KV/递推状态；末 token 的 logits 由 decode 图（单 token），多
    // token 的 (B,H) fnorm 行由 Gemm 批量尾图一次投影成 (B,vocab)。
    // host 执行（CUDA 持久状态驻显存时不参与，走 decode 图逐 token）。
    void emit_stack(GraphBuilder& b, bool with_lmhead, bool record_dev,
                    int& x_slot, int& fnorm_slot, int& logits_slot);
    void build_verify_graph();
    bool verify_ready_       = false;  // prefill/verify 图已构建且可执行
    int  verify_x_slot_      = -1;     // 图输入槽（embedding 输出）
    int  verify_fnorm_slot_  = -1;     // final RMSNorm 输出槽
    duma::BackendKind host_kind_ = duma::BackendKind::Cpu;  // host 执行器后端
    std::unique_ptr<kernels::HostGraphExecutor> verify_exec_;  // verify 图 host 执行器
    // 按图执行一次单 token 前向（prefill/verify 图，无 LMHead）：
    // 只推进 KV cache 与递推状态，fnorm 留在槽位由调用方取走。
    bool graph_forward_nologits(int token, int pos,
                                const float* emb_override = nullptr);
    // ---- Gemm 批量尾图（OpType::Gemm 落地）-------------------------------
    // gemm_graph_：单 Gemm 节点，X (n,H) 行主序 → Y (n,vocab)。容量
    //（n 上限）按首次/增长需求懒重建；每次 verify 的候选数小于容量时
    // 改写节点 attrs 的 n。
    ComputeGraph                  gemm_graph_;
    std::unique_ptr<kernels::HostGraphExecutor> gemm_exec_;
    int  gemm_in_slot_ = -1, gemm_out_slot_ = -1, gemm_cap_ = 0;
    bool gemm_tail(const float* X, int n, float* Y);
    // ---- 计算图执行 --------------------------------------------------
    // 执行器按后端选择同一张图：
    //   HostGraphExecutor —— host 执行器（CPU 内核；Metal 统一内存下
    //                        gemv 由 ModelBase 路由 Metal，其余算子在
    //                        共享内存上执行，无拷贝）
    //   kernels::DeviceGraphExecutor —— CUDA 设备执行器（L2 实现：设备
    //                        镜像槽位 + device kernel + CUDA Graph 录制；
    //                        模型层只注入 StateManager / 设备视图）
    // 按图执行一次 decode（host 执行器）：embedding → 图节点 → logits。
    bool graph_forward(int token, int pos, float* logits,
                       const float* emb_override = nullptr);
    // 按图执行一次 decode（CUDA 设备执行器）：embedding H2D → 图 →
    // logits D2H；持久状态（KV cache / deltanet）驻显存。
    bool graph_forward_cuda(int token, int pos, float* logits,
                            const float* emb_override = nullptr);
    // kernels::Host：把 ModelBase 的通用能力转发给注册式 kernel。
    void host_gemv(const WMat& w, const float* x, float* y) const override;
    void host_gemv_perm(const WMat& w, const int32_t* perm, int64_t rows,
                        const float* x, float* y) const override;
    WMat host_wmat_rows(const WMat& w, int64_t off,
                        int64_t rows) const override;
    void host_gemv2(const WMat& w1, const WMat& w2, const float* x,
                    float* y1, float* y2) const override;
    void host_gemm(const WMat& w, const float* X, int n,
                   float* Y) const override;
    ThreadPool& host_pool() const override;
    // 持久状态所在设备。L0 状态管理器就绪后状态驻显存，主机副本不再
    // 参与计算（快照/重置由管理器的 clear_state 显式处理）；此时禁止
    // 任何 host 计算路径介入，避免"状态分裂"。
    enum class StateDev { Host, Device };
    // 加载期录制 decode 整图并清理试运行副作用（实现见 .cpp 执行器定义后）
    bool capture_decode_graph();
    // load 期冻结 host/cuda 两套 kernel 执行计划
    bool freeze_executor_plans();
    // RoPE cos/sin 按位置缓存
    void ensure_rope(int p, int half, int rot_dim);
    std::unique_ptr<kernels::HostGraphExecutor>     graph_exec_;
    std::unique_ptr<kernels::DeviceGraphExecutor> cuda_exec_;
    bool graph_ready_ = false;      // 图已构建且可执行（host）
    bool graph_cuda_ready_ = false; // 图已构建且设备镜像可用（CUDA）
    int  graph_x_slot_ = -1;        // 图输入槽（embedding 输出）
    int  graph_logits_slot_ = -1;   // 图输出槽（LMHead 输出）
    StateDev state_dev_ = StateDev::Host;  // 持久状态当前所在设备
    bool graph_dev_failed_ = false;        // 设备 kernel 失败标记

    std::vector<Layer> layers_;
    WMat embed_;      // (vocab, hidden)
    WMat lm_head_;    // (vocab, hidden)；tied 时与 embed_ 同
    std::vector<float> final_norm_;  // (hidden,)

    // deltanet 递推状态快照（投机解码 verify 用，懒分配）：
    // step_states_[层索引][step] = state+conv_hist 拼接快照，
    // step ∈ [0, n]（0 = verify 前基线）。full-attn 层为空（KV cache
    // 按位置覆写，无需回退）。
    std::vector<std::vector<std::vector<float>>> step_states_;
    int spec_steps_ = 0;   // 当前快照步容量（0 = 未初始化）

    // RoPE cos/sin 按位置缓存：同 token 的多个 full-attn 层共享一次
    // pow/cos/sin 计算（原来逐层重复，8 层 × half 次）
    int               rope_p_ = -1;
    std::vector<float> rope_cos_, rope_sin_;

    bool think_on_ = false;   // think 开关（Engine 经 set_think_enabled 下发）
    // 内嵌 chat_template.jinja 是否带 reasoning_effort 指令（Qwen3.8 官方
    // 模板：thinking 开启时 system 段追加 reasoning effort 说明，默认
    // xhigh）。旧 lmf（Qwen3.5-4B）无该 asset 或模板不含该变量时保持
    // 原有 Qwen3.5 提示词不变。
    bool reasoning_effort_prompt_ = false;

    // ---- L0 设备持久状态 ------------------------------------------------
    // KV cache / DeltaNet 递推状态 / 设备端小权重 / rope 表 / pos 变量 /
    // 整图录制句柄全部由状态管理器持有；模型层与执行器只取命名视图和
    // 语义化操作，不再持有任何裸设备指针或后端名布尔开关。
    duma::StateManager state_;

    // ---- 计算图（L1 IR 构建 / L2 执行）----------------------------------
    ComputeGraph decode_graph_;  // decode 单 token 计算图
    ComputeGraph verify_graph_;  // prefill/verify 图（层堆栈，无 LMHead）
    // 每个节点的 L0 设备指针视图：与 decode_graph_ 节点下标一一对应，
    // 在 load 期随 kernels::Plan 一并冻结，capture 内不重绑。
    std::vector<kernels::DeviceView> dev_views_;
};

} // namespace lhm
