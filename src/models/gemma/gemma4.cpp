// Gemma4 —— 数值对齐 HF transformers / vLLM / llama.cpp 的实现
//（参考 llama.cpp src/models/gemma4.cpp 与 vLLM gemma4.py 交叉验证，
// 按 lhm 项目结构重写：ModelBase 零拷贝权重 + 多线程 gemv + lhm::ops）。
//
// 单 token 数值流水（Gemma4-E2B-it 已验证张量布局）：
//   1. emb = embed_tokens[tok] * sqrt(hidden)（normalizer）
//   2. PLE 预计算（hidden_size_per_layer_input = ple_dim，n 层拼接）：
//      ple = per_layer_model_projection @ emb * hidden^-0.5
//      ple[层切片] = RMSNorm_w(ple, per_layer_projection_norm)
//      u[层切片]   = (ple + embed_tokens_per_layer[tok]*sqrt(ple_dim))
//                    * 2^-0.5
//   3. 每层（layer_types 决定 full / sliding）：
//      h   = RMSNorm_w(x, input_layernorm)
//      q   = RMSNorm_w(q_proj h, q_norm) → RoPE
//      非共享层（前 n_layers - num_kv_shared_layers 层）：
//        k = RMSNorm_w(k_proj h, k_norm) → RoPE
//        v = RMSNorm(k_proj... v_proj h)（无权重）→ 写 KV cache
//      共享层：读同类型最近非共享层（kv_src）的 KV cache
//      attn：打分不缩放（scale = 1.0，Q/K norm 隐式处理），
//        sliding 层只 attend 最近 sliding_window 个位置；
//        full 层全局因果。softmax → 加权和 → o_proj
//      x += RMSNorm_w(o_proj out, post_attention_layernorm)
//      x += RMSNorm_w(down(gelu_tanh(gate)*up), post_feedforward_layernorm)
//        （pre/post feedforward norm 包住 MLP）
//      PLE：g = gelu_tanh(per_layer_input_gate x)；c = per_layer_projection
//        (g * u[本层])；c = RMSNorm_w(c, post_per_layer_input_norm)；x += c
//      x *= layer_scalar
//   4. x = RMSNorm_w(x, norm)；logits = embed_tokens^T x（tied）；
//      final_logit_softcapping：l = cap*tanh(l/cap)
//
// RoPE（rotate_half / neox 风格，配对 (x[d], x[d+hd/2])）：
//   sliding 层：theta = rope_local_theta（1e4），全 hd 维旋转；
//   full 层：theta = rope_theta（1e6），partial_rotary_factor 部分
//   旋转（proportional：频率分母为 hd，非旋转对 cos=1/sin=0 恒等）。
//
// KV cache 按位置覆写、无递推状态：投机解码 verify 拒绝后的位置在
// 重解码时被覆写，快照/回退语义天然成立。
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <string>
#include <fcntl.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#if defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "common/log.h"
#include "duma/reference_ops.h"
#include "graph/graph_ir.h"
#include "kernels/kernel_caps.h"
#include "models/ops/ops.h"
#include "src/models/gemma/gemma4.h"

namespace lhm {

// 3D 专家权重（[E, R, C]）按行主序展平为 (E*R, C) 的零拷贝 WMat：
// 第 e 个专家占 [e*R, (e+1)*R) 行，每行宽 C（与 lhm 量化/反量化块对齐）。
// 2D 张量照常返回 (rows, cols)。
static ModelBase::WMat find_wmat_flat(const LmfReader& lmf,
                                      const std::string& name) {
    ModelBase::WMat w;
    for (const auto& t : lmf.tensors()) {
        if (t.name != name) continue;
        if (t.dims.size() != 2 && t.dims.size() != 3) return w;
        int64_t rows = t.dims[0];
        if (t.dims.size() == 3) rows *= t.dims[1];
        const int64_t cols = t.dims.back();
        if (rows <= 0 || cols <= 0) return w;
        uint64_t bytes = 0;
        const void* data = lmf.tensor_data(name, &bytes);
        if (!data) return w;
        w.data  = (const uint8_t*)data;
        w.dtype = t.dtype;
        w.rows  = rows;
        w.cols  = cols;
        return w;
    }
    return w;
}

// ---------------------------------------------------------------------------
// config 解析（Gemma4 特有键；通用键见 Model::parse_config）
// ---------------------------------------------------------------------------
ModelConfig Gemma4::parse_config(const LmfReader& lmf) const {
    ModelConfig c = Model::parse_config(lmf);   // 通用键
    int64_t     v = 0;
    double      d = 0;
    // 混合注意力窗
    if (lmf.get_int("model.sliding_window", v)) c.sliding_window = (int)v;
    // 双 RoPE 频率（sliding 层本地频率；full 层走通用键 rope_theta）
    if (lmf.get_float("model.rope_local_theta", d))
        c.rope_local_theta = d;
    else if (lmf.get_float("model.rope_local_base_freq", d))
        c.rope_local_theta = d;   // HF 历史键名
    // full 层 partial RoPE 比例
    if (lmf.get_float("model.partial_rotary_factor", d))
        c.partial_rotary_factor = d;
    // 混合层异构 head_dim（full 层 global_head_dim；0 = 与 head_dim 同）
    if (lmf.get_int("model.global_head_dim", v) && v > 0)
        c.global_head_dim = (int)v;
    // KV-shared 块 double-wide MLP（布尔键，INT 0/1 落盘）
    if (lmf.get_int("model.use_double_wide_mlp", v))
        c.use_double_wide_mlp = (int)v;
    // KV 跨层共享（YOCO）
    if (lmf.get_int("model.num_kv_shared_layers", v))
        c.num_kv_shared_layers = (int)v;
    // PLE
    if (lmf.get_int("model.hidden_size_per_layer_input", v))
        c.hidden_size_per_layer_input = (int)v;
    if (lmf.get_int("model.vocab_size_per_layer_input", v))
        c.vocab_size_per_layer_input = (int)v;
    // full_attention 层 kv heads / attention_k_eq_v
    if (lmf.get_int("model.num_global_key_value_heads", v) && v > 0)
        c.num_global_key_value_heads = (int)v;
    if (lmf.get_int("model.attention_k_eq_v", v))
        c.attention_k_eq_v = (int)v;
    // MoE 块（26B-A4B）：num_experts / top_k_experts / moe_intermediate_size
    if (lmf.get_int("model.num_experts", v))
        c.n_experts = (int)v;
    if (lmf.get_int("model.top_k_experts", v))
        c.n_experts_per_tok = (int)v;
    if (lmf.get_int("model.num_experts_per_tok", v) && c.n_experts_per_tok == 0)
        c.n_experts_per_tok = (int)v;
    if (lmf.get_int("model.enable_moe_block", v))
        c.enable_moe_block = (int)v;
    if (lmf.get_int("model.moe_intermediate_size", v))
        c.moe_intermediate_size = (int)v;
    // softcapping（<= 0 关闭）
    if (lmf.get_float("model.attn_logit_softcapping", d))
        c.attn_logit_softcapping = d;
    if (lmf.get_float("model.final_logit_softcapping", d))
        c.final_logit_softcapping = d;
    // layer_types（ARRAY_STRING；缺失时 init 按 4 sliding + 1 full 模式
    // 推导）。暂存成员：parse_config 与 init 在同一实例上先后调用。
    layer_types_.clear();
    for (const auto& kv : lmf.kv()) {
        if (kv.key != "model.layer_types") continue;
        layer_types_ = kv.as;
        break;
    }
    return c;
}

// ---------------------------------------------------------------------------
// init / load
// ---------------------------------------------------------------------------
bool Gemma4::init(const ModelConfig& cfg, const std::string& backend) {
    cfg_ = cfg;
    // 后端能力探测统一走 KernelTable（同 Qwen3.5：init 期 probe 一次，
    // load 期 register_weights 一次；gemv 路由由 wgemv 内部完成）。
    const duma::BackendKind kind = kernels::probe(backend.c_str());
    const auto& cap = kernels::cap(kind);
    LHM_INFO("gemma4::init: backend={} kind={} available={} resident={} "
             "dtypes={:#x}", backend, (int)kind,
             cap.available ? "true" : "false",
             cap.device_resident ? "true" : "false", cap.gemv_dtypes);
    // 后端契约：Gemma4 与 Qwen3.5 一样提供设备执行器（CUDA 设备驻留
    // 路径：图算子全部下沉到设备 kernel、持久状态驻显存、decode 图整图
    // 录制回放）；Metal 统一内存走 host 执行器 + GPU gemv。
    if (!cap.available) {
        LHM_ERROR("gemma4::init: 后端 '{}' 不可用", backend);
        return false;
    }

    // ---- 配置硬校验 ------------------------------------------------------
    {
        const auto bad = [&](const std::string& why) {
            LHM_ERROR("gemma4::init: 配置非法 -> {} "
                      "(hidden={} layers={} heads={} kv_heads={} head_dim={} "
                      "inter={} vocab={} window={} kv_shared={} ple_dim={})",
                      why, cfg_.hidden_size, cfg_.n_layers, cfg_.n_heads,
                      cfg_.n_kv_heads, cfg_.head_dim, cfg_.intermediate_size,
                      cfg_.vocab_size, cfg_.sliding_window,
                      cfg_.num_kv_shared_layers,
                      cfg_.hidden_size_per_layer_input);
            return false;
        };
        if (cfg_.hidden_size <= 0 || cfg_.n_layers <= 0 || cfg_.n_heads <= 0 ||
            cfg_.n_kv_heads <= 0 || cfg_.head_dim <= 0 ||
            cfg_.intermediate_size <= 0 || cfg_.vocab_size <= 0)
            return bad("hidden/layers/heads/kv_heads/head_dim/inter/vocab "
                       "必须为正");
        if (cfg_.n_heads % cfg_.n_kv_heads != 0)
            return bad("n_heads 必须是 n_kv_heads 的整数倍（GQA 分组）");
        if (cfg_.head_dim > ops::kMaxHeadDim)
            return bad("head_dim 超过 kernel 上限 " +
                       std::to_string(ops::kMaxHeadDim));
        if (cfg_.head_dim % 2 != 0)
            return bad("head_dim 必须为偶数（rotate_half RoPE）");
        if (cfg_.max_ctx <= 0) return bad("max_ctx 必须为正");
        if (cfg_.sliding_window <= 0)
            return bad("sliding_window 必须为正");
        if (cfg_.num_kv_shared_layers < 0 ||
            cfg_.num_kv_shared_layers >= cfg_.n_layers)
            return bad("num_kv_shared_layers 必须在 [0, n_layers) 内");
        if (cfg_.partial_rotary_factor <= 0.f ||
            cfg_.partial_rotary_factor > 1.f)
            return bad("partial_rotary_factor 必须在 (0, 1] 内");
    }

    const int H     = cfg_.hidden_size;
    const int nh    = cfg_.n_heads;
    const int nk    = cfg_.n_kv_heads;
    const int nL    = cfg_.n_layers;
    const int first_kv_shared = nL - cfg_.num_kv_shared_layers;
    const int64_t ctx_len = cfg_.max_ctx;

    // ---- 逐层异构维度（新版 Gemma4 混合层布局）--------------------------
    //   full_attention 层：head_dim = global_head_dim（缺省同 head_dim）
    //   sliding_attention 层：head_dim = head_dim
    //   KV-shared 块（li >= first_kv_shared）且 use_double_wide_mlp：
    //     intermediate_size 翻倍
    hd_f_ = cfg_.global_head_dim > 0 ? cfg_.global_head_dim : cfg_.head_dim;
    hd_s_ = cfg_.head_dim;
    I_max_ = cfg_.intermediate_size;
    if (cfg_.use_double_wide_mlp) I_max_ *= 2;
    if (hd_f_ % 2 != 0 || hd_s_ % 2 != 0) {
        LHM_ERROR("gemma4::init: head_dim 必须为偶数（rotate_half RoPE）");
        return false;
    }
    // CUDA 设备 attention kernel 每线程至多负责 4 个输出维（256 线程 ->
    // head_dim <= 1024）；超出时设备内核无法覆盖，加载期显式拒绝。
    if (cap.device_resident && (hd_f_ > 1024 || hd_s_ > 1024)) {
        LHM_ERROR("gemma4::init: head_dim 超过 CUDA kernel 上限 1024 "
                  "(full={}, sliding={})", hd_f_, hd_s_);
        return false;
    }
    // 注：gemma4 不走 ops 的 fused attention kernel
    //（float[kMaxHeadDim] 定长栈约束只作用于该 kernel），
    // wgemv / rmsnorm / rope 均为无定长缓冲实现，hd 可超 kMaxHeadDim。

    ple_dim_ = cfg_.hidden_size_per_layer_input;
    embed_scale_     = std::sqrt((float)H);
    ple_embed_scale_ = std::sqrt((float)ple_dim_);

    // 逐层就地默认构造（Layer 持有不可拷贝的 FBuf KV cache）。
    layers_.resize((size_t)nL);
    for (int li = 0; li < nL; ++li) {
        Layer& L = layers_[(size_t)li];
        // 层类型：layer_types 显式给出优先；缺失按 4 sliding + 1 full
        //（full 在 (li+1)%5==0）推导。
        std::string lt;
        if ((int)layer_types_.size() == nL) lt = layer_types_[(size_t)li];
        else lt = (((li + 1) % 5) == 0) ? "full_attention"
                                        : "sliding_attention";
        L.full_attn = lt.rfind("full", 0) == 0;
        L.has_kv    = li < first_kv_shared;
        // 逐层维度
        L.hd     = L.full_attn ? hd_f_ : hd_s_;
        L.nh     = nh;
        // full_attention 层可用更少 KV heads（num_global_key_value_heads）
        L.nk     = (L.full_attn && cfg_.num_global_key_value_heads > 0)
                       ? cfg_.num_global_key_value_heads : nk;
        if (L.nk <= 0 || nh % L.nk != 0) {
            LHM_ERROR("gemma4::init: 层 {} n_heads={} 不是 n_kv_heads={} 的"
                      "整数倍", li, nh, L.nk);
            return false;
        }
        L.kv_dim = L.nk * L.hd;
        L.inter  = cfg_.intermediate_size *
                   ((cfg_.use_double_wide_mlp && !L.has_kv) ? 2 : 1);
        L.has_moe  = cfg_.enable_moe_block != 0 && cfg_.n_experts > 0;
        L.moe_inter = cfg_.moe_intermediate_size;
        if (L.has_kv) {
            L.k_cache.assign((size_t)(ctx_len * L.kv_dim), 0.f);
            L.v_cache.assign((size_t)(ctx_len * L.kv_dim), 0.f);
        } else {
            // KV 共享：读同类型最近一个非共享层的 cache
            for (int src = 0; src < first_kv_shared; ++src)
                if (layers_[(size_t)src].full_attn == L.full_attn)
                    L.kv_src = src;
            if (L.kv_src < 0) {
                LHM_ERROR("gemma4::init: 共享层 {} 找不到同类型源层", li);
                return false;
            }
        }
    }

    if (cfg_.enable_moe_block != 0 && cfg_.n_experts > 0) {
        if (cfg_.n_experts_per_tok <= 0 ||
            cfg_.n_experts_per_tok > cfg_.n_experts ||
            cfg_.moe_intermediate_size <= 0) {
            LHM_ERROR("gemma4::init: MoE 配置非法 "
                      "(experts={} top_k={} moe_inter={})",
                      cfg_.n_experts, cfg_.n_experts_per_tok,
                      cfg_.moe_intermediate_size);
            return false;
        }
    }

    // 激活缓冲由计算图的 MemoryPlane 槽位承担（见 build_compute_graph），
    // 模型层不再持有手写激活缓冲。

    // RoPE 表（首个 token 时按位置填充；full/sliding 各自 head_dim）
    rope_cos_f_.assign((size_t)(hd_f_ / 2), 0.f);
    rope_sin_f_.assign((size_t)(hd_f_ / 2), 0.f);
    rope_cos_s_.assign((size_t)(hd_s_ / 2), 0.f);
    rope_sin_s_.assign((size_t)(hd_s_ / 2), 0.f);
    rope_pos_ = -1;
    return true;
}

// L0 设备持久状态初始化（Gemma4 异构分层布局）：KV cache（逐层异构
// head_dim，YOCO 共享层不占 KV 槽）、逐层 norm / QK norm / PLE norm、
// 双 RoPE 表与位置变量全部驻显存。失败即整体不可用（调用方回落 host
// 执行器），绝不留下「部分状态在设备」的残局。
bool Gemma4::init_device_state() {
    const ModelConfig& c = cfg_;
    const int nL = c.n_layers;
    std::vector<duma::LayeredLayerSource> src((size_t)nL);
    int n_kv = 0;
    for (int li = 0; li < nL; ++li) {
        const Layer& L = layers_[(size_t)li];
        auto& o = src[(size_t)li];
        o.full_attn = L.full_attn;
        o.has_kv    = L.has_kv;
        o.head_dim  = L.hd;
        o.kv_src    = L.kv_src;
        if (L.has_kv) o.kv_index = n_kv++;
        o.input_ln     = L.input_ln.data();
        o.post_attn_ln = L.post_attn_ln.data();
        o.pre_ff_ln    = L.pre_ff_ln.data();
        o.post_ff_ln   = L.post_ff_ln.data();
        o.q_norm       = L.q_norm.data();
        o.k_norm       = L.has_kv ? L.k_norm.data() : nullptr;
        o.post_ple_norm =
            ple_dim_ > 0 ? L.post_ple_norm.data() : nullptr;
    }
    duma::LayeredStateSpec spec;
    spec.n_layers    = nL;
    spec.hidden      = c.hidden_size;
    spec.max_ctx     = c.max_ctx;
    spec.n_kv_heads  = c.n_kv_heads;
    spec.n_kv_layers = n_kv;
    spec.ple_dim     = ple_dim_;
    spec.half_full   = hd_f_ / 2;
    spec.half_slide  = hd_s_ / 2;
    spec.final_norm  = final_norm_.data();
    spec.ple_proj_norm =
        ple_dim_ > 0 ? ple_proj_norm_.data() : nullptr;
    spec.layers = src.data();
    const bool ok = state_.init_layered(spec);
    LHM_INFO("gemma4 state_manager: ready={} bytes={}MB err={}",
             ok ? "yes" : "no", (long long)(state_.bytes() >> 20),
             ok ? "-" : state_.error());
    if (ok) rope_pos_ = -1;
    return ok;
}

// 顺序预读 lmf 文件填充页缓存：大模型 mmap 权重首次访问若逐页触发
// major fault（GPU/CPU fault 路径），实测 1.6GB 有效权重也要数秒；
// 顺序大块读可跑满磁盘带宽。仅在物理内存足以容纳整个文件（留 8GB
// 余量）时启用，避免小内存机器用页缓存挤占系统内存；失败无副作用。
static void prefetch_file_to_cache(const std::string& path, uint64_t size) {
    if (size == 0) return;
    uint64_t phys = 0;
#if defined(__APPLE__)
    size_t len = sizeof(phys);
    if (sysctlbyname("hw.memsize", &phys, &len, nullptr, 0) != 0) phys = 0;
#elif defined(_SC_PHYS_PAGES)
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long psz = sysconf(_SC_PAGESIZE);
    if (pages > 0 && psz > 0) phys = (uint64_t)pages * (uint64_t)psz;
#endif
    if (phys != 0 && size + (8ull << 30) > phys) return;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    constexpr size_t kChunk = 4u << 20;
    std::vector<char> buf(kChunk);
    uint64_t total = 0;
    while (true) {
        const ssize_t n = ::read(fd, buf.data(), kChunk);
        if (n <= 0) break;
        total += (uint64_t)n;
    }
    ::close(fd);
    LHM_DEBUG("gemma4: prefetch {} MB in {:.1f} ms", total >> 20,
              std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0).count());
}

bool Gemma4::load_weights(const LmfReader& lmf) {
    const ModelConfig& c = cfg_;
    const int H  = c.hidden_size;
    const int nL = c.n_layers;
    // 逐层维度（nh/hd/kv_dim/inter 见 Layer；init 已按
    // global_head_dim / use_double_wide_mlp 推导）

    // 权重 mmap 注册/上传统一交给 KernelTable（同 Qwen3.5）：
    // Metal 注册为 GPU 可访问共享内存（零拷贝）；CUDA 整体上传显存。
    LHM_DEBUG("gemma4: register weights {} MB", lmf.mmap_size() >> 20);
    if (kernels::selected() != duma::BackendKind::Cpu)
        kernels::register_weights(lmf.mmap_base(), lmf.mmap_size());

    embed_ = find_wmat(lmf, "model.embed_tokens.weight");
    if (embed_.rows == 0) return false;
    if (embed_.rows < c.vocab_size) return false;
    embed_.rows = c.vocab_size;

    // Gemma4 恒为 tied embedding（无独立 lm_head 张量）

    if (!load_f32vec(lmf, "model.norm.weight", final_norm_)) return false;
    if ((int)final_norm_.size() != H) return false;

    // ---- PLE 全局张量 ----------------------------------------------------
    if (ple_dim_ > 0) {
        const int ple_total = nL * ple_dim_;
        ple_embed_ = find_wmat(lmf, "model.embed_tokens_per_layer.weight");
        if (ple_embed_.rows < (int64_t)c.vocab_size_per_layer_input ||
            ple_embed_.cols != ple_total) {
            LHM_ERROR("gemma4: embed_tokens_per_layer 尺寸不符 "
                      "({}x{}, 期望 {}x{})",
                      ple_embed_.rows, ple_embed_.cols,
                      c.vocab_size_per_layer_input, ple_total);
            return false;
        }
        ple_embed_.rows = c.vocab_size_per_layer_input;
        ple_model_proj_ = find_wmat(
            lmf, "model.per_layer_model_projection.weight");
        if (ple_model_proj_.rows != ple_total || ple_model_proj_.cols != H)
            return false;
        if (!load_f32vec(lmf, "model.per_layer_projection_norm.weight",
                         ple_proj_norm_))
            return false;
        if ((int)ple_proj_norm_.size() != ple_dim_) return false;
    }

    for (int li = 0; li < nL; ++li) {
        Layer& L = layers_[(size_t)li];
        const std::string p = "model.layers." + std::to_string(li) + ".";

        // ---- 四个层内 norm（plain w RMSNorm）---------------------------
        if (!load_f32vec(lmf, p + "input_layernorm.weight", L.input_ln) ||
            !load_f32vec(lmf, p + "post_attention_layernorm.weight",
                         L.post_attn_ln) ||
            !load_f32vec(lmf, p + "pre_feedforward_layernorm.weight",
                         L.pre_ff_ln) ||
            !load_f32vec(lmf, p + "post_feedforward_layernorm.weight",
                         L.post_ff_ln))
            return false;
        if ((int)L.input_ln.size() != H || (int)L.post_attn_ln.size() != H ||
            (int)L.pre_ff_ln.size() != H || (int)L.post_ff_ln.size() != H)
            return false;

        // ---- attention 投影 --------------------------------------------
        const std::string q = p + "self_attn.";
        L.q_proj = find_wmat(lmf, q + "q_proj.weight");
        L.o_proj = find_wmat(lmf, q + "o_proj.weight");
        if (L.q_proj.rows != (int64_t)L.nh * L.hd || L.q_proj.cols != H ||
            L.o_proj.rows != H || L.o_proj.cols != (int64_t)L.nh * L.hd) {
            LHM_ERROR("gemma4: {} q/o_proj 尺寸不符 ({}x{}/{}x{}, 期望 "
                      "{}x{}/{}x{})",
                      p, L.q_proj.rows, L.q_proj.cols, L.o_proj.rows,
                      L.o_proj.cols, (int64_t)L.nh * L.hd, H, H,
                      (int64_t)L.nh * L.hd);
            return false;
        }
        if (!load_f32vec(lmf, q + "q_norm.weight", L.q_norm) ||
            (int)L.q_norm.size() != L.hd)
            return false;
        if (L.has_kv) {
            L.k_proj = find_wmat(lmf, q + "k_proj.weight");
            if (L.k_proj.rows != L.kv_dim || L.k_proj.cols != H) {
                LHM_ERROR("gemma4: {} k_proj 尺寸不符 ({}x{}, 期望 {}x{})",
                          p, L.k_proj.rows, L.k_proj.cols, L.kv_dim, H);
                return false;
            }
            L.v_proj = find_wmat(lmf, q + "v_proj.weight");
            if (L.v_proj.rows == 0 && cfg_.attention_k_eq_v != 0) {
                // attention_k_eq_v：该层省略 v_proj，V 复用 K 投影
                L.k_eq_v = true;
            } else if (L.v_proj.rows != L.kv_dim || L.v_proj.cols != H) {
                LHM_ERROR("gemma4: {} v_proj 尺寸不符 ({}x{}, 期望 {}x{})",
                          p, L.v_proj.rows, L.v_proj.cols, L.kv_dim, H);
                return false;
            }
            if (!load_f32vec(lmf, q + "k_norm.weight", L.k_norm) ||
                (int)L.k_norm.size() != L.hd)
                return false;
        }

        // ---- GeGLU MLP --------------------------------------------------
        L.gate_proj = find_wmat(lmf, p + "mlp.gate_proj.weight");
        L.up_proj   = find_wmat(lmf, p + "mlp.up_proj.weight");
        L.down_proj = find_wmat(lmf, p + "mlp.down_proj.weight");
        if (L.gate_proj.rows != L.inter || L.gate_proj.cols != H ||
            L.up_proj.rows != L.inter || L.up_proj.cols != H ||
            L.down_proj.rows != H || L.down_proj.cols != L.inter) {
            LHM_ERROR("gemma4: {} mlp 尺寸不符 (gate {}x{} up {}x{} down "
                      "{}x{}, 期望 inter={})",
                      p, L.gate_proj.rows, L.gate_proj.cols, L.up_proj.rows,
                      L.up_proj.cols, L.down_proj.rows, L.down_proj.cols,
                      L.inter);
            return false;
        }

        // ---- MoE 块（26B-A4B）-------------------------------------------
        // 每层 = shared dense MLP（上面那套）+ top-k 专家块：
        //   router：rmsnorm(attn_out) * H^-0.5 * router.scale → router.proj
        //           → softmax 全专家 → top-k → top-k 内重归一
        //   experts：pre_ff_ln_2 归一后的输入 → gate_up_proj（gelu_tanh 门控）
        //           → down_proj * per_expert_scale[e] 加权求和
        if (L.has_moe) {
            const int E  = c.n_experts;
            const int Ie = L.moe_inter;
            L.router_proj = find_wmat(lmf, p + "router.proj.weight");
            if (L.router_proj.rows != E || L.router_proj.cols != H) {
                LHM_ERROR("gemma4: {} router.proj 尺寸不符 ({}x{}, 期望 {}x{})",
                          p, L.router_proj.rows, L.router_proj.cols, E, H);
                return false;
            }
            if (!load_f32vec(lmf, p + "router.scale", L.router_scale) ||
                (int)L.router_scale.size() != H) {
                LHM_ERROR("gemma4: {} router.scale 缺失或尺寸不符", p);
                return false;
            }
            if (!load_f32vec(lmf, p + "router.per_expert_scale",
                             L.per_expert_scale) ||
                (int)L.per_expert_scale.size() != E) {
                LHM_ERROR("gemma4: {} router.per_expert_scale 缺失或尺寸不符",
                          p);
                return false;
            }
            L.ex_gate_up = find_wmat_flat(lmf, p + "experts.gate_up_proj");
            L.ex_down    = find_wmat_flat(lmf, p + "experts.down_proj");
            if (L.ex_gate_up.rows != (int64_t)E * 2 * Ie ||
                L.ex_gate_up.cols != H ||
                L.ex_down.rows != (int64_t)E * H ||
                L.ex_down.cols != Ie) {
                LHM_ERROR("gemma4: {} 专家权重尺寸不符 "
                          "(gate_up {}x{}, down {}x{}, 期望 {}x{} / {}x{})",
                          p, L.ex_gate_up.rows, L.ex_gate_up.cols,
                          L.ex_down.rows, L.ex_down.cols, (int64_t)E * 2 * Ie,
                          H, (int64_t)E * H, Ie);
                return false;
            }
            if (!load_f32vec(lmf, p + "pre_feedforward_layernorm_2.weight",
                             L.pre_ff_ln_2) ||
                !load_f32vec(lmf, p + "post_feedforward_layernorm_1.weight",
                             L.post_ff_ln_1) ||
                !load_f32vec(lmf, p + "post_feedforward_layernorm_2.weight",
                             L.post_ff_ln_2) ||
                (int)L.pre_ff_ln_2.size() != H ||
                (int)L.post_ff_ln_1.size() != H ||
                (int)L.post_ff_ln_2.size() != H) {
                LHM_ERROR("gemma4: {} MoE 额外 norm 缺失或尺寸不符", p);
                return false;
            }
        }

        // ---- PLE 每层张量 -------------------------------------------------
        if (ple_dim_ > 0) {
            L.ple_gate = find_wmat(lmf, p + "per_layer_input_gate.weight");
            L.ple_proj = find_wmat(lmf, p + "per_layer_projection.weight");
            if (L.ple_gate.rows != ple_dim_ || L.ple_gate.cols != H ||
                L.ple_proj.rows != H || L.ple_proj.cols != ple_dim_)
                return false;
            if (!load_f32vec(lmf, p + "post_per_layer_input_norm.weight",
                             L.post_ple_norm) ||
                (int)L.post_ple_norm.size() != H)
                return false;
        }

        // ---- layer scalar -------------------------------------------------
        {
            std::vector<float> sc;
            if (!load_f32vec(lmf, p + "layer_scalar", sc) || sc.empty())
                return false;
            L.layer_scalar = sc[0];
        }
    }

    int n_full = 0, n_swa = 0, n_shared = 0;
    for (const auto& L : layers_) {
        (L.full_attn ? ++n_full : ++n_swa);
        if (!L.has_kv) ++n_shared;
    }
    LHM_INFO("gemma4::load_weights: {} layers ({} full / {} sliding, "
             "{} KV-shared), ple_dim={}",
             layers_.size(), n_full, n_swa, n_shared, ple_dim_);

    // CUDA 设备驻留状态（KV cache / 逐层 norm / 双 RoPE 表）。失败则
    // 整体回落 host 执行器（gemv 仍走 GPU），不出现状态分裂。
    // CUDA 设备驻留路径当前仅覆盖 e2b 形态（无 MoE、统一 KV heads、
    // 独立 v_proj）。26B-A4B 含 MoE 专家块 / full 层更少 KV heads /
    // k_eq_v（无 v_proj），CUDA 设备 kernel 未覆盖 → 显式告警并回落
    // host 执行器（输出正确，不静默算错）。
    const bool device_eligible =
        !(cfg_.enable_moe_block != 0 && cfg_.n_experts > 0) &&
        cfg_.attention_k_eq_v == 0 && cfg_.num_global_key_value_heads == 0;
    if (kernels::gemv_active(duma::BackendKind::Cuda)) {
        if (device_eligible) {
            if (!init_device_state())
                LHM_WARN("gemma4: L0 设备状态初始化失败，CUDA 设备图不可用");
        } else {
            LHM_WARN("gemma4: 模型含 MoE / 异构 KV heads / k_eq_v，"
                     "CUDA 设备图暂不支持，回落 host 执行器");
        }
    }
    // 权重与持久状态就位后构建计算图（唯一执行路径）；finalize / 计划
    // 冻结失败即加载失败，绝不退化成手写 step。
    build_compute_graph();
    if (!graph_ready_) {
        LHM_ERROR("gemma4::load_weights: 计算图构建失败");
        return false;
    }
    // CUDA 设备执行器：decode / body 两张图共用 L0 持久状态；decode 在
    // 加载期录制整图（状态全零），录完清零试运行副作用。
    if (graph_cuda_ready_) {
        if (!kernels::device_graph_active(duma::BackendKind::Cuda)) {
            LHM_WARN("gemma4: 设备镜像就绪但能力位 "
                     "device_resident/graph_capture 不全，走 host 执行器");
            graph_cuda_ready_ = false;
        } else {
            decode_cuda_exec_ =
                std::make_unique<kernels::DeviceGraphExecutor>(
                    state_, &decode_dev_views_, &graph_dev_failed_,
                    decode_x_slot_, decode_logits_slot_, cfg_.max_ctx,
                    cfg_.vocab_size, decode_pe_slot_);
            body_cuda_exec_ =
                std::make_unique<kernels::DeviceGraphExecutor>(
                    state_, &body_dev_views_, &graph_dev_failed_,
                    body_x_slot_, body_fnorm_slot_, cfg_.max_ctx,
                    cfg_.hidden_size, body_pe_slot_);
            if (!freeze_executor_plans()) {
                LHM_ERROR("gemma4: CUDA 设备执行计划冻结失败");
                return false;
            }
        }
    }
    if (host_kind_ == duma::BackendKind::Metal && graph_ready_) {
        // 先顺序预读文件到页缓存（受内存余量保护），再 warmup forward
        // 编译全部 Metal pipeline 并触页；把冷启动成本从首 prompt 前移，
        // 之后每条 prompt 的 prefill 都保持满速。
        prefetch_file_to_cache(lmf.path(), lmf.mmap_size());
        const auto t0 = std::chrono::steady_clock::now();
        (void)forward(std::vector<int>{1}, 0);
        LHM_INFO("gemma4: metal warmup forward {:.1f} ms",
                 std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0).count());
    }
    return true;
}

// load 期一次性冻结设备执行计划并按需录制 decode 整图（capture 内只跑
// 已冻结的 plan，不查表）。body 图逐节点设备执行，不参与录制。
bool Gemma4::freeze_executor_plans() {
    if (!decode_cuda_exec_ || !body_cuda_exec_) return false;
    if (!decode_cuda_exec_->freeze_plan(decode_graph_)) return false;
    if (!body_cuda_exec_->freeze_plan(body_graph_)) return false;
    if (!capture_decode_graph())
        LHM_WARN("gemma4: decode 整图录制失败，改走逐节点设备执行");
    return true;
}

bool Gemma4::capture_decode_graph() {
    LHM_INFO("gemma4 capture_decode_graph: starting capture ({} nodes)",
             decode_graph_.num_nodes());
    const bool recorded = decode_cuda_exec_->capture(decode_graph_);
    // 录制会真实执行一次 kernel：清零 KV 第 0 行，丢弃试运行副作用。
    state_.discard_trial();
    LHM_INFO("gemma4 capture_decode_graph: recorded={}",
             recorded ? "yes" : "no");
    return recorded;
}

// ---------------------------------------------------------------------------
// runtime memory
// ---------------------------------------------------------------------------
int64_t Gemma4::runtime_memory() const {
    const auto f32bytes = [](const auto& v) -> int64_t {
        return (int64_t)v.size() * (int64_t)sizeof(float);
    };
    int64_t bytes = f32bytes(final_norm_) + f32bytes(ple_proj_norm_);
    for (const auto& L : layers_) {
        bytes += f32bytes(L.input_ln) + f32bytes(L.post_attn_ln);
        bytes += f32bytes(L.pre_ff_ln) + f32bytes(L.post_ff_ln);
        bytes += f32bytes(L.q_norm) + f32bytes(L.k_norm);
        bytes += f32bytes(L.post_ple_norm);
        bytes += f32bytes(L.pre_ff_ln_2) + f32bytes(L.post_ff_ln_1) +
                 f32bytes(L.post_ff_ln_2);
        bytes += f32bytes(L.router_scale) + f32bytes(L.per_expert_scale);
        bytes += f32bytes(L.k_cache) + f32bytes(L.v_cache);
    }
    // 激活缓冲由计算图 MemoryPlane 承担：按图槽位总量计入运行期内存。
    const auto graph_bytes = [](const ComputeGraph& g) -> int64_t {
        return (int64_t)g.pool().total_elems() * (int64_t)sizeof(float);
    };
    bytes += graph_bytes(decode_graph_) + graph_bytes(body_graph_) +
             graph_bytes(tail_graph_);
    bytes += f32bytes(rope_cos_f_) + f32bytes(rope_sin_f_);
    bytes += f32bytes(rope_cos_s_) + f32bytes(rope_sin_s_);
    return bytes;
}

int64_t Gemma4::ctx_kv_bytes_per_token(const ModelConfig& c) const {
    const int nL = c.n_layers;
    if (nL <= 0 || c.n_kv_heads <= 0 || c.head_dim <= 0) return 0;
    if (c.num_kv_shared_layers < 0 || c.num_kv_shared_layers >= nL) return 0;
    const int first_kv_shared = nL - c.num_kv_shared_layers;
    const int hd_f = c.global_head_dim > 0 ? c.global_head_dim : c.head_dim;
    const int hd_s = c.head_dim;
    int64_t bytes = 0;
    for (int li = 0; li < first_kv_shared; ++li) {
        // 层类型推导与 init 一致：layer_types 优先，缺失按 4 sliding + 1 full
        bool full;
        if ((int)layer_types_.size() == nL)
            full = layer_types_[(size_t)li].rfind("full", 0) == 0;
        else
            full = ((li + 1) % 5) == 0;
        const int hd = full ? hd_f : hd_s;
        const int nk = (full && c.num_global_key_value_heads > 0)
                           ? c.num_global_key_value_heads
                           : c.n_kv_heads;
        bytes += 2 * (int64_t)nk * (int64_t)hd * (int64_t)sizeof(float);
    }
    return bytes;
}

// ---------------------------------------------------------------------------
// forward
// ---------------------------------------------------------------------------
void Gemma4::ensure_rope(int pos) {
    if (rope_pos_ == pos) return;
    // 逐层异构 head_dim：sliding 用 hd_s_（head_dim），
    // full 用 hd_f_（global_head_dim，缺省同 head_dim）。
    // sliding 层：标准 rope，theta = rope_local_theta，全维旋转
    ops::rope_tables(pos, hd_s_ / 2, hd_s_, (float)cfg_.rope_local_theta,
                     rope_cos_s_.data(), rope_sin_s_.data());
    // full 层：proportional partial rope，theta = rope_theta，
    // 频率分母为 hd_f_；非旋转对恒等（cos=1 / sin=0）
    {
        const int half_f = hd_f_ / 2;
        const int rot_pairs =
            (int)((float)half_f * (float)cfg_.partial_rotary_factor);
        const float theta = (float)cfg_.rope_theta;
        for (int j = 0; j < half_f; ++j) {
            if (j < rot_pairs) {
                // 频率/角度数学唯一实现在 duma::ref（不许再手写 pow/cos/sin）
                duma::ref::rope_angles((float)pos, j, hd_f_, theta,
                                       rope_cos_f_[(size_t)j],
                                       rope_sin_f_[(size_t)j]);
            } else {
                rope_cos_f_[(size_t)j] = 1.f;
                rope_sin_f_[(size_t)j] = 0.f;
            }
        }
    }
    rope_pos_ = pos;
}

// ---------------------------------------------------------------------------
// 计算图构建（唯一执行路径）
//
// Gemma4 的层内数值流水全部由图节点表达：RMSNorm / Gemv / Gemv2 /
// AttentionDecode / GeGLU / Scale / ResidualAdd / PlePrepare / LMHead。
// 模型层只剩三件事：图外持久状态（逐层 KV cache）、每 token 的外部输入
// 准备（embedding 行 / PLE embedding 行）、以及 logits 回拷。
//
// 图有三张：
//   decode_graph_ —— 单 token：embedding 缩放 → PLE 预计算 → N 层 →
//                    final norm → LMHead（含 final softcapping）
//   body_graph_   —— 单 token：同上但止于 final norm（forward_all /
//                    prefill 前缀只推进 KV，不算 vocab 级 LMHead）
//   tail_graph_   —— 批量 LMHead：n 行 Gemm + softcap（verify 攒批）
// ---------------------------------------------------------------------------
void Gemma4::emit_stack(GraphBuilder& b, bool with_lmhead, int& x_slot,
                        int& u_slot, int& pe_slot, int& fnorm_slot,
                        int& logits_slot, bool record_dev,
                        std::vector<kernels::DeviceView>* views) {
    const ModelConfig& c = cfg_;
    const int H    = c.hidden_size;
    const int nL   = c.n_layers;
    const int half = 0;   // 逐层自算（head_dim 异构）
    const float eps = (float)c.rms_eps;
    const float attn_cap = (float)c.attn_logit_softcapping;   // <=0 关闭
    // 设备侧镜像（L0 状态管理器就绪时）：节点参数绑定设备上的 norm /
    // QK norm / KV cache / 节点专属 RoPE 表指针；视图随执行计划冻结。
    const bool dev = state_.ready();

    auto emit = [&](OpType op, std::vector<int> in, std::vector<int> out,
                    Attrs a, StateRef st = {},
                    kernels::DeviceView view = {}) {
        const size_t idx = b.add_node(op, std::move(in), std::move(out),
                                      std::move(a), st);
        if (record_dev && views) {
            if (views->size() < idx + 1) views->resize(idx + 1);
            (*views)[idx] = view;
        }
        b.set_dev_mask(idx, kernels::dev_mask(view));
    };
    auto mat = [](const WeightRef& w, const WeightRef* w2 = nullptr) {
        return MatAttrs{&w, w2, (uint32_t)w.rows, (uint32_t)w.cols, 0};
    };
    // plain（无 +1）RMSNorm：Gemma4 的权重布局与 Gemma1-3 不同
    auto norm_attrs = [&](const std::vector<float>& w, int n) {
        NormAttrs a;
        a.n = n; a.eps = eps; a.weight = w.data(); a.plus_one = false;
        return a;
    };

    // ---- 输入槽：embedding 行（外部输入）-------------------------------
    int x = b.alloc(H);
    b.mark_external_input(x);
    x_slot = x;
    // Gemma normalizer：输入向量整体乘 sqrt(hidden)（图内完成）
    emit(OpType::Scale, {x}, {x}, ScaleAttrs{H, embed_scale_});

    // ---- PLE 预计算 ----------------------------------------------------
    int u = -1, pe = -1;
    if (ple_dim_ > 0) {
        const int ple_total = nL * ple_dim_;
        pe = b.alloc((size_t)ple_total);
        b.mark_external_input(pe);
        u = b.alloc((size_t)ple_total);
        PlePrepAttrs pp;
        pp.hidden = H; pp.ple_dim = ple_dim_; pp.n_layers = nL;
        pp.eps = eps;
        pp.pe_scale    = ple_embed_scale_;
        pp.inv_sqrt_h  = 1.f / embed_scale_;
        pp.norm_w      = ple_proj_norm_.data();
        pp.proj        = &ple_model_proj_;
        kernels::DeviceView v;
        if (dev) v.norm_w = state_.l_ple_proj_norm();
        emit(OpType::PlePrepare, {x, pe}, {u}, pp, {}, v);
    }
    u_slot = u;
    pe_slot = pe;

    int kv_idx = 0;   // KV cache 状态下标（仅 has_kv 层占用，按层序递增）
    // 逐层 k/v 投影槽：共享层沿用源层的槽位（kernel 在 write_kv=false 时
    // 不读写这两个输入，但图仍要求输入已定义，语义也与 KV 来源一致）。
    std::vector<std::pair<int, int>> kv_slots((size_t)nL, {-1, -1});
    for (int li = 0; li < nL; ++li) {
        Layer& L = layers_[(size_t)li];
        const int hd     = L.hd;
        const int nh     = L.nh;
        const int nk     = L.nk;
        const int kv_dim = L.kv_dim;
        const int I      = L.inter;
        const int lhalf  = hd / 2;

        // ---- attention --------------------------------------------------
        int h = b.alloc(H);
        {
            kernels::DeviceView v;
            if (dev) v.norm_w = state_.l_input_ln(li);
            emit(OpType::RMSNorm, {x}, {h}, norm_attrs(L.input_ln, H), {}, v);
        }

        int q = b.alloc((size_t)nh * hd);
        emit(OpType::Gemv, {h}, {q}, mat(L.q_proj));
        int k = -1, v = -1;
        if (L.has_kv) {
            k = b.alloc((size_t)kv_dim);
            emit(OpType::Gemv, {h}, {k}, mat(L.k_proj));
            if (L.k_eq_v) {
                // attention_k_eq_v：无 v_proj，V 输入直接复用 K 投影槽
                //（kernel 内 K 走带权 k_norm+RoPE，V 走无权重 RMSNorm）
                v = k;
            } else {
                v = b.alloc((size_t)kv_dim);
                emit(OpType::Gemv, {h}, {v}, mat(L.v_proj));
            }
            kv_slots[(size_t)li] = {k, v};
        } else {
            k = kv_slots[(size_t)L.kv_src].first;
            v = kv_slots[(size_t)L.kv_src].second;
        }
        int attn_o = b.alloc((size_t)nh * hd);
        {
            Layer& src = L.has_kv ? L : layers_[(size_t)L.kv_src];
            AttnAttrs ap;
            ap.NH = nh; ap.NK = nk; ap.HD = hd; ap.half = lhalf;
            // Gemma4：打分不缩放（Q/K norm 隐式处理）
            ap.scale = 1.f;
            ap.eps   = eps;
            ap.q_norm_w = L.q_norm.data();
            ap.k_norm_w = L.has_kv ? L.k_norm.data() : nullptr;
            ap.k_cache  = src.k_cache.data();
            ap.v_cache  = src.v_cache.data();
            // 节点专属 RoPE 表：full 用全局频率（partial rotary），
            // sliding 用 rope_local_theta；表按位置刷新，指针稳定。
            ap.rope_cos = L.full_attn ? rope_cos_f_.data() : rope_cos_s_.data();
            ap.rope_sin = L.full_attn ? rope_sin_f_.data() : rope_sin_s_.data();
            ap.window  = L.full_attn ? 0 : c.sliding_window;
            ap.softcap = attn_cap;
            ap.q_gate  = false;    // Gemma4 无输出 gate
            ap.plain_norm = true;  // Q/K norm 为 plain w
            ap.v_norm  = true;     // V 过无权 RMSNorm
            ap.write_kv = L.has_kv;
            // YOCO：共享层读取源层的 KV cache（同 kind 状态复用，
            // 不新增 state id）
            const int kv_id = L.has_kv ? kv_idx : L.kv_src;
            StateRef st;
            if (L.has_kv) {
                st = StateRef{(uint32_t)kv_idx, StateKind::KVCache,
                              (int64_t)c.max_ctx * kv_dim};
                ++kv_idx;
            } else {
                st = StateRef{(uint32_t)L.kv_src, StateKind::KVCache,
                              (int64_t)c.max_ctx * kv_dim, L.kv_src};
            }
            kernels::DeviceView dv;
            if (dev) {
                dv.q_norm_w = state_.l_q_norm(li);
                dv.k_norm_w = L.has_kv ? state_.l_k_norm(li) : nullptr;
                dv.k_cache  = state_.l_kv_k(kv_id);
                dv.v_cache  = state_.l_kv_v(kv_id);
                dv.rope_cos = L.full_attn ? state_.l_rope_cos_full()
                                          : state_.l_rope_cos_slide();
                dv.rope_sin = L.full_attn ? state_.l_rope_sin_full()
                                          : state_.l_rope_sin_slide();
            }
            emit(OpType::AttentionDecode, {q, k, v}, {attn_o}, ap, st, dv);
        }
        int ob = b.alloc(H);
        emit(OpType::Gemv, {attn_o}, {ob}, mat(L.o_proj));
        {
            kernels::DeviceView v;
            if (dev) v.norm_w = state_.l_post_attn_ln(li);
            emit(OpType::RMSNorm, {ob}, {ob}, norm_attrs(L.post_attn_ln, H),
                 {}, v);
        }
        emit(OpType::ResidualAdd, {x, ob}, {x}, ElemAttrs{H});

        // ---- FFN：dense GeGLU / MoE 块（shared MLP + top-k 专家）--------
        if (L.has_moe) {
            // shared dense 分支：pre_ff_ln → GeGLU MLP → post_ff_ln_1
            int h2 = b.alloc(H);
            emit(OpType::RMSNorm, {x}, {h2}, norm_attrs(L.pre_ff_ln, H));
            int gu = b.alloc((size_t)2 * I);
            emit(OpType::Gemv2, {h2}, {gu}, mat(L.gate_proj, &L.up_proj));
            emit(OpType::GeGLU, {gu, gu}, {gu}, GluAttrs{I, I});
            int ob2 = b.alloc(H);
            emit(OpType::Gemv, {gu}, {ob2}, mat(L.down_proj));
            emit(OpType::RMSNorm, {ob2}, {ob2},
                 norm_attrs(L.post_ff_ln_1, H));

            // MoE 分支：router 作用在 attn_out(x) 上；专家输入在 kernel 内
            // 过 pre_ff_ln_2（plain w RMSNorm），专家激活 gelu_tanh
            int ob3 = b.alloc(H);
            MoeAttrs mp;
            mp.hidden    = H;
            mp.inter     = L.moe_inter;
            mp.n_experts = c.n_experts;
            mp.top_k     = std::min(c.n_experts_per_tok, c.n_experts);
            mp.router    = &L.router_proj;
            mp.gate_up   = &L.ex_gate_up;
            mp.down      = &L.ex_down;
            mp.router_scale     = L.router_scale.data();
            mp.router_inv_sqrt  = 1.f / std::sqrt((float)H);
            mp.pre_norm_w       = L.pre_ff_ln_2.data();
            mp.eps              = eps;
            mp.per_expert_scale = L.per_expert_scale.data();
            mp.gelu_gate        = true;
            emit(OpType::MoeFfn, {x}, {ob3}, mp);
            emit(OpType::RMSNorm, {ob3}, {ob3},
                 norm_attrs(L.post_ff_ln_2, H));

            // 两支求和 → post_ff_ln → 残差
            emit(OpType::ResidualAdd, {ob2, ob3}, {ob2}, ElemAttrs{H});
            emit(OpType::RMSNorm, {ob2}, {ob2},
                 norm_attrs(L.post_ff_ln, H));
            emit(OpType::ResidualAdd, {x, ob2}, {x}, ElemAttrs{H});
        } else {
            int h2 = b.alloc(H);
            {
                kernels::DeviceView v;
                if (dev) v.norm_w = state_.l_pre_ff_ln(li);
                emit(OpType::RMSNorm, {x}, {h2}, norm_attrs(L.pre_ff_ln, H),
                     {}, v);
            }
            int gu = b.alloc((size_t)2 * I);
            emit(OpType::Gemv2, {h2}, {gu}, mat(L.gate_proj, &L.up_proj));
            // 原地：gate 段 = gelu(gate) * up（up 在槽内偏移 I 处）
            emit(OpType::GeGLU, {gu, gu}, {gu}, GluAttrs{I, I});
            int ob2 = b.alloc(H);
            emit(OpType::Gemv, {gu}, {ob2}, mat(L.down_proj));
            {
                kernels::DeviceView v;
                if (dev) v.norm_w = state_.l_post_ff_ln(li);
                emit(OpType::RMSNorm, {ob2}, {ob2},
                     norm_attrs(L.post_ff_ln, H), {}, v);
            }
            emit(OpType::ResidualAdd, {x, ob2}, {x}, ElemAttrs{H});
        }

        // ---- PLE（per-layer embedding）----------------------------------
        if (ple_dim_ > 0) {
            int g = b.alloc((size_t)ple_dim_);
            emit(OpType::Gemv, {x}, {g}, mat(L.ple_gate));
            // 原地：gate = gelu(gate) * u[本层切片]
            emit(OpType::GeGLU, {g, u}, {g},
                 GluAttrs{ple_dim_, (int64_t)li * ple_dim_});
            int ob3 = b.alloc(H);
            emit(OpType::Gemv, {g}, {ob3}, mat(L.ple_proj));
            {
                kernels::DeviceView v;
                if (dev) v.norm_w = state_.l_post_ple_norm(li);
                emit(OpType::RMSNorm, {ob3}, {ob3},
                     norm_attrs(L.post_ple_norm, H), {}, v);
            }
            emit(OpType::ResidualAdd, {x, ob3}, {x}, ElemAttrs{H});
        }

        // ---- layer scalar -----------------------------------------------
        emit(OpType::Scale, {x}, {x}, ScaleAttrs{H, L.layer_scalar});
    }

    // ---- final norm（+ LMHead）------------------------------------------
    int fnorm = b.alloc(H);
    {
        kernels::DeviceView v;
        if (dev) v.norm_w = state_.l_final_norm();
        emit(OpType::RMSNorm, {x}, {fnorm}, norm_attrs(final_norm_, H), {},
             v);
    }
    fnorm_slot = fnorm;
    logits_slot = -1;
    if (with_lmhead) {
        MatAttrs m = mat(embed_);
        // final_logit_softcapping（<=0 时由 kernel 跳过）
        m.softcap = (float)c.final_logit_softcapping;
        const int logits = b.alloc((size_t)c.vocab_size);
        emit(OpType::LMHead, {fnorm}, {logits}, m);
        logits_slot = logits;
    }
    (void)half;
}

void Gemma4::build_compute_graph() {
    if (ple_dim_ <= 0)
        LHM_WARN("gemma4: 无 PLE（hidden_size_per_layer_input=0），"
                 "图退化为纯层堆栈");
    const bool dev = state_.ready();
    graph_cuda_ready_ = false;

    // decode 图
    {
        ComputeGraph& g = decode_graph_;
        g.clear();
        decode_dev_views_.clear();
        if (dev) g.pool().set_device_mirror(true);
        GraphBuilder b(g);
        int x = -1, u = -1, pe = -1, fn = -1, lg = -1;
        emit_stack(b, /*with_lmhead=*/true, x, u, pe, fn, lg, dev,
                   &decode_dev_views_);
        if (!b.finalize(false)) {
            LHM_ERROR("gemma4: decode 图 finalize 失败: {}", b.error());
            graph_ready_ = false;
            return;
        }
        decode_x_slot_      = x;
        decode_pe_slot_     = pe;
        decode_logits_slot_ = lg;
        LHM_INFO("gemma4: decode 图 {} 节点 / {} 槽", g.num_nodes(),
                 g.pool().num_slots());
    }
    // body 图（无 LMHead，止于 final norm）
    {
        ComputeGraph& g = body_graph_;
        g.clear();
        body_dev_views_.clear();
        if (dev) g.pool().set_device_mirror(true);
        GraphBuilder b(g);
        int x = -1, u = -1, pe = -1, fn = -1, lg = -1;
        emit_stack(b, /*with_lmhead=*/false, x, u, pe, fn, lg, dev,
                   &body_dev_views_);
        if (!b.finalize(false)) {
            LHM_ERROR("gemma4: body 图 finalize 失败: {}", b.error());
            graph_ready_ = false;
            return;
        }
        body_x_slot_     = x;
        body_pe_slot_    = pe;
        body_fnorm_slot_ = fn;
        LHM_INFO("gemma4: body 图 {} 节点 / {} 槽", g.num_nodes(),
                 g.pool().num_slots());
    }
    // 设备镜像可用 → decode/body 走 CUDA 设备执行器；否则 host 执行器。
    graph_cuda_ready_ = dev && decode_graph_.pool().device_mirror() &&
                        body_graph_.pool().device_mirror();
    if (dev && !graph_cuda_ready_)
        LHM_WARN("gemma4: 设备镜像分配失败，CUDA 设备图执行不可用");

    host_kind_ = kernels::gemv_active(duma::BackendKind::Metal)
                     ? duma::BackendKind::Metal
                     : duma::BackendKind::Cpu;
    decode_exec_ = std::make_unique<kernels::HostGraphExecutor>(
        *this, host_kind_, cfg_.max_ctx, &graph_dev_failed_);
    body_exec_ = std::make_unique<kernels::HostGraphExecutor>(
        *this, host_kind_, cfg_.max_ctx, &graph_dev_failed_);
    tail_exec_ = std::make_unique<kernels::HostGraphExecutor>(
        *this, host_kind_, cfg_.max_ctx, &graph_dev_failed_);
    // load 期冻结 kernel 计划：缺 kernel 直接加载失败，不在 decode 时才报。
    if (!decode_exec_->freeze_plan(decode_graph_) ||
        !body_exec_->freeze_plan(body_graph_)) {
        LHM_ERROR("gemma4: kernel 计划冻结失败（后端 {}）", (int)host_kind_);
        graph_ready_ = false;
        return;
    }
    graph_ready_ = decode_graph_.num_nodes() > 0;
    LHM_INFO("gemma4: 执行后端={}",
             graph_cuda_ready_ ? "cuda"
                               : (host_kind_ == duma::BackendKind::Metal
                                      ? "metal" : "cpu"));
}

// 批量 LMHead 尾图：n 行 fnorm → (n, vocab) logits（Gemm + softcap）。
void Gemma4::build_gemm_tail(int n) {
    ComputeGraph& g = tail_graph_;
    g.clear();
    GraphBuilder b(g);
    MatAttrs m;
    m.weight = &embed_;
    m.rows   = (uint32_t)embed_.rows;
    m.cols   = (uint32_t)embed_.cols;
    m.n      = n;
    m.softcap = (float)cfg_.final_logit_softcapping;
    const int X = b.alloc((size_t)n * cfg_.hidden_size);
    b.mark_external_input(X);
    const int Y = b.alloc((size_t)n * cfg_.vocab_size);
    b.add_node(OpType::Gemm, {X}, {Y}, m);
    if (!b.finalize(false)) {
        LHM_ERROR("gemma4: 批量 LMHead 尾图 finalize 失败: {}", b.error());
        tail_n_ = 0;
        return;
    }
    tail_x_slot_   = X;
    tail_out_slot_ = Y;
    tail_n_        = n;
    if (tail_exec_ && !tail_exec_->freeze_plan(tail_graph_)) {
        LHM_ERROR("gemma4: 批量 LMHead 尾图 kernel 计划冻结失败");
        tail_n_ = 0;
    }
}

// 单 token 前向：外部输入（embedding 行 / PLE embedding 行）→ 图 → logits。
// logits 非空时走 decode 图（含 LMHead）；否则走 body 图，final-norm 行
// 由调用方从 fnorm_out 取走（forward_all 攒批）。
bool Gemma4::graph_forward(int token, int pos, float* logits,
                           float* fnorm_out) {
    const ModelConfig& c = cfg_;
    if (!graph_ready_ || !decode_exec_ || !body_exec_) return false;
    if (token < 0 || token >= c.vocab_size || pos < 0 || pos >= c.max_ctx)
        return false;
    ComputeGraph& g = logits ? decode_graph_ : body_graph_;
    const int x_slot  = logits ? decode_x_slot_ : body_x_slot_;
    const int pe_slot = logits ? decode_pe_slot_ : body_pe_slot_;
    auto& exec = logits ? decode_exec_ : body_exec_;
    if (x_slot < 0) return false;

    // 输入槽：embedding 行（缩放由首节点 Scale 完成，图内唯一实现）
    dequant_row(embed_, token, g.pool().ptr(x_slot));
    if (ple_dim_ > 0 && pe_slot >= 0) {
        const int pe_tok = token < c.vocab_size_per_layer_input ? token : 0;
        dequant_row(ple_embed_, pe_tok, g.pool().ptr(pe_slot));
    }
    // RoPE 表按位置刷新（表内容变化，指针不变；节点已绑定固定指针）
    ensure_rope(pos);

    ExecContext ctx;
    ctx.token      = token;
    ctx.pos        = pos;
    ctx.rope_cos   = rope_cos_f_.data();
    ctx.rope_sin   = rope_sin_f_.data();
    ctx.logits     = logits;
    ctx.vocab_size = c.vocab_size;

    graph_dev_failed_ = false;
    if (!g.execute(*exec, ctx)) return false;
    if (graph_dev_failed_) {
        graph_dev_failed_ = false;
        LHM_ERROR("gemma4: 图 kernel 执行失败（后端 {}）", (int)host_kind_);
        return false;
    }
    if (!logits && fnorm_out) {
        std::memcpy(fnorm_out, g.pool().ptr(body_fnorm_slot_),
                    sizeof(float) * (size_t)c.hidden_size);
    }
    return true;
}

// 按图执行一次单 token 前向（CUDA 设备驻留）：
//   embedding/PLE H2D → 双 RoPE 表 + pos 上传 → 设备图（或录制整图
//   launch）→ logits / final-norm 回拷。KV cache 与 norm 权重驻显存，
//   主机副本不参与计算。
bool Gemma4::graph_forward_cuda(int token, int pos, float* logits,
                                float* fnorm_out) {
    const ModelConfig& c = cfg_;
    if (!cuda_decode_active() || !body_cuda_exec_) return false;
    if (token < 0 || token >= c.vocab_size || pos < 0 || pos >= c.max_ctx)
        return false;
    const bool with_lm = logits != nullptr;
    ComputeGraph& g = with_lm ? decode_graph_ : body_graph_;
    kernels::DeviceGraphExecutor& exec =
        with_lm ? *decode_cuda_exec_ : *body_cuda_exec_;
    const int x_slot  = with_lm ? decode_x_slot_ : body_x_slot_;
    const int pe_slot = with_lm ? decode_pe_slot_ : body_pe_slot_;
    if (x_slot < 0) return false;

    // 输入槽：embedding 行 / PLE embedding 行（host 槽位，prepare 内上传）
    dequant_row(embed_, token, g.pool().ptr(x_slot));
    if (ple_dim_ > 0 && pe_slot >= 0) {
        const int pe_tok = token < c.vocab_size_per_layer_input ? token : 0;
        dequant_row(ple_embed_, pe_tok, g.pool().ptr(pe_slot));
    }
    ensure_rope(pos);
    if (!state_.begin_step_layered(pos, rope_cos_f_.data(),
                                   rope_sin_f_.data(), hd_f_ / 2,
                                   rope_cos_s_.data(), rope_sin_s_.data(),
                                   hd_s_ / 2))
        return false;

    ExecContext ctx;
    ctx.token         = token;
    ctx.pos           = pos;
    ctx.rope_cos      = rope_cos_f_.data();
    ctx.rope_sin      = rope_sin_f_.data();
    ctx.rope_cos_dev  = state_.rope_cos();
    ctx.rope_sin_dev  = state_.rope_sin();
    ctx.pos_dev       = state_.position();
    if (with_lm) {
        ctx.logits     = logits;
        ctx.vocab_size = c.vocab_size;
    } else if (fnorm_out) {
        // body 图输出槽即 final-norm 行：按 hidden 长度回拷到 fnorm_out
        ctx.logits     = fnorm_out;
        ctx.vocab_size = c.hidden_size;
    } else {
        ctx.logits     = nullptr;
        ctx.vocab_size = 0;
    }

    graph_dev_failed_ = false;
    bool ok = true;
    if (with_lm && decode_cuda_exec_->recorded()) {
        ok = decode_cuda_exec_->prepare(g, ctx);
        if (ok) g.launch(*decode_cuda_exec_);
        if (ok) ok = decode_cuda_exec_->finish(ctx);
    } else {
        ok = g.execute(exec, ctx);
    }
    if (graph_dev_failed_) {
        graph_dev_failed_ = false;
        LHM_ERROR("gemma4: 设备 kernel 执行失败");
        return false;
    }
    if (!ok) {
        LHM_ERROR("gemma4: CUDA 设备图执行/回拷失败");
        return false;
    }
    return true;
}

bool Gemma4::graph_lm_head_batch(const float* X, int n, float* Y) {
    const ModelConfig& c = cfg_;
    if (n <= 0 || !Y) return false;
    if (tail_n_ != n || !tail_exec_) build_gemm_tail(n);
    if (tail_n_ != n || !tail_exec_ || tail_x_slot_ < 0) return false;
    std::memcpy(tail_graph_.pool().ptr(tail_x_slot_), X,
                sizeof(float) * (size_t)n * (size_t)c.hidden_size);
    ExecContext ctx;
    ctx.token      = 0;
    ctx.pos        = 0;
    ctx.rope_cos   = rope_cos_f_.data();
    ctx.rope_sin   = rope_sin_f_.data();
    ctx.logits     = nullptr;
    ctx.vocab_size = 0;
    graph_dev_failed_ = false;
    if (!tail_graph_.execute(*tail_exec_, ctx)) return false;
    if (graph_dev_failed_) {
        graph_dev_failed_ = false;
        LHM_ERROR("gemma4: 批量 LMHead 尾图执行失败");
        return false;
    }
    std::memcpy(Y, tail_graph_.pool().ptr(tail_out_slot_),
                sizeof(float) * (size_t)n * (size_t)c.vocab_size);
    return true;
}

std::vector<float> Gemma4::forward(const std::vector<int>& tokens, int pos) {
    const ModelConfig& c = cfg_;
    std::vector<float> logits;
    if (tokens.empty()) return logits;
    if (!graph_ready_) {
        LHM_ERROR("gemma4::forward: 计算图未构建，无法执行");
        return logits;
    }
    const bool use_cuda = cuda_decode_active();
    LHM_TRACE("gemma4::forward: {} tokens @ pos {} (path={})", tokens.size(),
              pos, use_cuda ? "cuda"
                            : (host_kind_ == duma::BackendKind::Metal
                                   ? "metal" : "cpu"));

    // 唯一执行路径：按计算图逐 token 递推（prefill 与 decode 同构）。
    // 前缀 token 走 body 图（只推进 KV cache），最后一个 token 走
    // decode 图算 logits——与 Qwen3.5 的图执行路径同构。
    logits.resize((size_t)c.vocab_size);
    for (size_t ti = 0; ti + 1 < tokens.size(); ++ti) {
        const int tok = tokens[ti];
        const int p   = pos + (int)ti;
        const bool ok = use_cuda
                            ? graph_forward_cuda(tok, p, nullptr, nullptr)
                            : graph_forward(tok, p, nullptr, nullptr);
        if (!ok) {
            LHM_ERROR("gemma4::forward: 前缀 token {} @pos {} 图执行失败",
                      tok, p);
            return {};
        }
    }
    const int last = tokens.back();
    const int lp   = pos + (int)tokens.size() - 1;
    const bool ok = use_cuda
                        ? graph_forward_cuda(last, lp, logits.data(), nullptr)
                        : graph_forward(last, lp, logits.data(), nullptr);
    if (!ok) {
        LHM_ERROR("gemma4::forward: token {} @pos {} 图执行失败", last, lp);
        return {};
    }
    return logits;
}

bool Gemma4::supports_speculative() const {
    // 前提 1：执行路径必须是主机侧（设备驻留后端下持久状态驻显存，
    // 主机侧 save/restore 无法回滚，投机自动关闭）。
    if (kernels::device_resident(kernels::selected())) return false;
    // 前提 2：body 图（forward_all 逐 token 走它）已构建且计划冻结。
    // 批量 LMHead 尾图按 n 懒建（build_gemm_tail），不在 load 期冻结，
    // 因此这里只要求执行器在场。
    if (!graph_ready_ || !body_exec_ || !tail_exec_ ||
        !body_exec_->plan_ready())
        return false;
    const duma::KernelTable& t = duma::KernelTable::instance();
    for (const auto& nd : body_graph_.nodes()) {
        const duma::KernelEntry* e = t.get(kernels::op_id(nd.op), host_kind_);
        if (!e || !e->cap.snapshot_safe) return false;
    }
    return true;
}

std::vector<float> Gemma4::forward_all(const std::vector<int>& tokens,
                                       int pos, int n_last) {
    const ModelConfig& c = cfg_;
    const int n = (int)tokens.size();
    std::vector<float> logits;
    if (n <= 0 || n_last <= 0 || n_last > n) return logits;
    if (!graph_ready_) {
        LHM_ERROR("gemma4::forward_all: 计算图未构建，无法执行");
        return logits;
    }
    LHM_DEBUG("gemma4::forward_all: verify {} tokens @ pos {} (n_last={})",
              n, pos, n_last);

    // 每个 token 走 body 图推进 KV cache；尾部 n_last 个 token 的
    // final-norm 行攒成 (n_last, H) 后由批量尾图一次投影（摊薄反量化）。
    const bool use_cuda = cuda_decode_active();
    const int first = n - n_last;
    std::vector<float> fnorms((size_t)n_last * c.hidden_size);
    for (int t = 0; t < n; ++t) {
        const int rel = t - first;
        float* row = rel >= 0
                         ? fnorms.data() + (size_t)rel * c.hidden_size
                         : nullptr;
        const bool ok = use_cuda
                            ? graph_forward_cuda(tokens[(size_t)t], pos + t,
                                                 nullptr, row)
                            : graph_forward(tokens[(size_t)t], pos + t,
                                            nullptr, row);
        if (!ok) {
            LHM_ERROR("gemma4::forward_all: token {} @pos {} 图执行失败",
                      tokens[(size_t)t], pos + t);
            return {};
        }
    }
    logits.resize((size_t)n_last * c.vocab_size);
    if (!graph_lm_head_batch(fnorms.data(), n_last, logits.data())) {
        LHM_ERROR("gemma4::forward_all: 批量 LMHead 尾图失败");
        return {};
    }
    return logits;
}

// ---------------------------------------------------------------------------
// kernels::Host：把 ModelBase 的通用能力转发给注册式 kernel
// ---------------------------------------------------------------------------
void Gemma4::host_gemv(const WMat& w, const float* x, float* y) const {
    wgemv(w, x, y);
}
void Gemma4::host_gemv_perm(const WMat& w, const int32_t* perm, int64_t rows,
                            const float* x, float* y) const {
    wgemv_rows_perm(w, perm, rows, x, y);
}
Gemma4::WMat Gemma4::host_wmat_rows(const WMat& w, int64_t off,
                                    int64_t rows) const {
    return rows_slice(w, off, rows);
}
void Gemma4::host_gemv2(const WMat& w1, const WMat& w2, const float* x,
                        float* y1, float* y2) const {
    wgemv2(w1, w2, x, y1, y2);
}
void Gemma4::host_gemm(const WMat& w, const float* X, int n, float* Y) const {
    wgemm(w, X, n, Y);
}

Gemma4::~Gemma4() = default;

// ---------------------------------------------------------------------------
// chat 模板
// ---------------------------------------------------------------------------
std::string Gemma4::build_chat_prompt(const std::string& user_text) const {
    // Gemma4 canonical chat template（简化：无 system/tools）：
    //   <bos><|turn>user\n{text}<turn|>\n<|turn>model\n
    //（<bos> 为特殊 token，由 tokenizer 特殊符号匹配转为 id 2）
    // 变体差异（见官方 README / chat_template.jinja）：
    //   - 26B 等非 E2B/E4B 变体：enable_thinking=false（默认）时官方模板
    //     会在 model 段预填空且闭合的 thought 通道，模型视思考已结束直接
    //     输出正文；缺少这段预填会让模型自己生成 <|channel>thought\n<channel|>
    //     标签。
    //   - E2B/E4B（带 PLE，ple_dim_ > 0）例外：thinking 由 system 段
    //     <|think|> 控制，关闭时官方模板不预填 thought，模型直接输出正文；
    //     预填闭合 thought 反而会让模型在通道外先输出一段思考。
    std::string p = "<bos><|turn>user\n" + user_text +
                    "<turn|>\n<|turn>model\n";
    if (ple_dim_ == 0) p += "<|channel>thought\n<channel|>";
    return p;
}

} // namespace lhm
