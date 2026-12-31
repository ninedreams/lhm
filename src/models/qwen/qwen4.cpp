// Qwen4 模型实现（Qwen3.8-Flash-Next，llama.cpp arch "qwen4exp"）。
//
// 数值语义对齐 llama.cpp src/models/qwen4exp.cpp（超连接 / Gated
// DeltaNet / QSA lightning indexer / PLE / MoE），按 lhm 约定适配：
//   - 权重零拷贝 WMat（find_wmat）+ ModelBase::wgemv 家族；
//   - RMSNorm 语义：层 norm / q_norm / k_norm / hyper-connection
//     grouped norm 为 Gemma 式 (1+w)（rmsnorm_eps 内置 +1）；
//     deltanet 的 gnorm 与 PLE/indexer norm 由本文件在加载/使用处
//     显式处理（见各函数注释）；
//   - 执行路径：计算图（唯一执行路径），与 Qwen3.5/Gemma4 共用同一套
//     Host 执行器与 kernel 表；层内流水全在图里，模型层只负责外部
//     输入与图外状态。权到位后按 docs/qwen4_verify_checklist.md 验证。
//
// 盲写风险标记（VERIFY-*）：语义按 llama.cpp 参考实现重建，但本机无
// Qwen4 权重可对拍；权重到位后必须逐条核对（详见 checklist 文档）。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>

#include "common/log.h"
#include "duma/reference_ops.h"
#include "kernels/kernel_caps.h"
#include "models/ops/ext_ops.h"
#include "models/ops/ops.h"
#include "src/models/qwen/qwen4.h"

namespace lhm {

// int64 向量（PLE 哈希常量在 HF checkpoint 里是 I64 张量，转换器原样
// 透传）。dtype 码 3 = I64（lmf 约定）。
bool Qwen4::load_i64vec(const LmfReader& lmf, const std::string& name,
                        std::vector<int64_t>& out) {
    for (const auto& t : lmf.tensors()) {
        if (t.name != name) continue;
        uint64_t bytes = 0;
        const void* p = lmf.tensor_data(name, &bytes);
        if (!p) return false;
        int64_t elems = 1;
        for (auto d : t.dims) elems *= d;
        if (elems <= 0 || t.dtype != 3) return false;   // I64
        if (bytes < (uint64_t)elems * 8) return false;
        out.assign((size_t)elems, 0);
        std::memcpy(out.data(), p, (size_t)elems * 8);
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// config 解析
// ---------------------------------------------------------------------------
ModelConfig Qwen4::parse_config(const LmfReader& lmf) const {
    ModelConfig c = Model::parse_config(lmf);   // 通用键
    int64_t     v = 0;
    double      d = 0;

    // ---- Qwen4 特有键（safetensors2lmf 把 config.json 平铺成 model.*）
    // 键名按 llama.cpp GGUF KV 对应的 HF config 键 + 常见别名；
    // 缺键在 init/load 期校验（宁可显式报错，不静默猜）。
    if (lmf.get_int("model.hyper_connection_count", v))
        c.hc_mult = (int)v;
    if (lmf.get_int("model.hc_count", v)) c.hc_mult = (int)v;
    if (lmf.get_int("model.dsv4_hc_mult", v)) c.hc_mult = (int)v;
    if (lmf.get_int("model.hyper_connection_low_rank", v))
        c.hc_low_rank = (int)v;
    if (lmf.get_int("model.hc_low_rank", v)) c.hc_low_rank = (int)v;

    // QSA lightning indexer（0 = 无 indexer，full-attn 层走稠密注意力）
    if (lmf.get_int("model.indexer_n_heads", v)) c.indexer_n_heads = (int)v;
    if (lmf.get_int("model.attention_indexer_n_heads", v))
        c.indexer_n_heads = (int)v;
    if (lmf.get_int("model.indexer_head_dim", v)) c.indexer_head_dim = (int)v;
    if (lmf.get_int("model.attention_indexer_head_dim", v))
        c.indexer_head_dim = (int)v;
    if (lmf.get_int("model.indexer_top_k", v)) c.indexer_top_k = (int)v;
    if (lmf.get_int("model.indexer_budget", v)) c.indexer_top_k = (int)v;
    if (lmf.get_int("model.attention_indexer_top_k", v))
        c.indexer_top_k = (int)v;

    // MoE（0 = dense）
    if (lmf.get_int("model.num_experts", v)) c.n_experts = (int)v;
    if (lmf.get_int("model.moe_num_experts", v)) c.n_experts = (int)v;
    if (lmf.get_int("model.num_experts_per_tok", v))
        c.n_experts_per_tok = (int)v;
    if (lmf.get_int("model.shared_expert_intermediate_size", v))
        c.shared_expert_intermediate_size = (int)v;

    // PLE（n-gram 尺寸等来自权重常量张量，这里只读 eos 供哈希复位）
    if (lmf.get_int("model.eos_token_id", v)) c.eos_token_id_hint = (int)v;

    // ---- hybrid linear-attention（Qwen3-Next 键，同 qwen35）-----------
    if (lmf.get_int("model.full_attention_interval", v))
        c.lin_attn_interval = (int)v;
    if (lmf.get_int("model.linear_attention_layer_interval", v))
        c.lin_attn_interval = (int)v;
    if (lmf.get_int("model.linear_conv_kernel_dim", v))
        c.lin_conv_kernel = (int)v;
    if (lmf.get_int("model.linear_num_value_heads", v))
        c.lin_num_v_heads = (int)v;
    if (lmf.get_int("model.linear_num_key_heads", v))
        c.lin_num_k_heads = (int)v;
    if (lmf.get_int("model.linear_key_head_dim", v)) c.lin_key_dim = (int)v;
    if (lmf.get_int("model.linear_value_head_dim", v))
        c.lin_value_dim = (int)v;
    if (lmf.get_float("model.partial_rotary_factor", d)) c.rot_factor = d;
    if (lmf.get_float("model.rope_partial_factor", d)) c.rot_factor = d;

    // 头数/维度缺省推导（同 qwen35，但这里显式 WARN——盲写阶段任何
    // 推导都必须在日志里可见，权重到位后逐条核对）。
    if (c.lin_num_v_heads <= 0) {
        LHM_WARN("qwen4: 缺 model.linear_num_value_heads，按 n_heads 推导");
        c.lin_num_v_heads = c.n_heads;
    }
    if (c.lin_num_k_heads <= 0) c.lin_num_k_heads = c.lin_num_v_heads;
    if (c.lin_key_dim <= 0) c.lin_key_dim = c.head_dim;
    if (c.lin_value_dim <= 0) c.lin_value_dim = c.head_dim;
    if (c.n_kv_heads <= 0) c.n_kv_heads = c.n_heads;
    if (c.hc_mult <= 0) {
        LHM_WARN("qwen4: 缺 hyper_connection_count，按 4 推导");
        c.hc_mult = 4;
    }
    if (c.hc_low_rank <= 0) {
        // 真实 HF config 用 hc_lowrank（text_config 内），优先读取
        if (lmf.get_int("model.hc_lowrank", v)) {
            c.hc_low_rank = (int)v;
        } else {
            LHM_WARN("qwen4: 缺 hyper_connection_low_rank/hc_lowrank，按 hidden/2 推导");
            c.hc_low_rank = std::max(1, c.hidden_size / 2);
        }
    }
    return c;
}

// ---------------------------------------------------------------------------
// init
// ---------------------------------------------------------------------------
// Qwen4 走 host 执行器（与 Qwen3.5/Gemma4 同一套 L2 host 内核 + kernel
// 表分派），没有设备执行器。init 必须 probe 一次而后校验后端契约：
// 设备驻留后端（CUDA）的权重与持久状态在显存，host 内核读不到 → 显式
// 失败，绝不允许「-device cuda 却静默跑 CPU」。
bool Qwen4::init(const ModelConfig& cfg, const std::string& backend) {
    cfg_ = cfg;
    const duma::BackendKind kind = probe_backend(backend, "qwen4");
    const auto& cap = kernels::cap(kind);
    if (!cap.available) {
        LHM_ERROR("qwen4::init: 后端 '{}' 不可用", backend);
        return false;
    }
    if (cap.device_resident) {
        LHM_ERROR("qwen4::init: 后端 '{}' 是设备驻留路径，Qwen4 尚未提供"
                  "设备执行器（host 内核无法读显存权重）；请改用 "
                  "-device cpu 或 -device metal", backend);
        return false;
    }
    const ModelConfig& c = cfg_;

    const auto bad = [&](const std::string& why) {
        LHM_ERROR("qwen4::init: 配置非法 -> {} "
                  "(hidden={} layers={} heads={} kv={} head_dim={} vocab={} "
                  "hc={} lr={} lin(v={} k={} dk={} dv={}) "
                  "experts={}/{})", why, c.hidden_size, c.n_layers, c.n_heads,
                  c.n_kv_heads, c.head_dim, c.vocab_size, c.hc_mult,
                  c.hc_low_rank, c.lin_num_v_heads, c.lin_num_k_heads,
                  c.lin_key_dim, c.lin_value_dim, c.n_experts,
                  c.n_experts_per_tok);
        return false;
    };
    if (c.hidden_size <= 0 || c.n_layers <= 0 || c.n_heads <= 0 ||
        c.n_kv_heads <= 0 || c.head_dim <= 0 || c.vocab_size <= 0 ||
        c.max_ctx <= 0 || c.lin_attn_interval <= 0)
        return bad("基本维度必须为正");
    if (c.hc_mult <= 1) return bad("hyper_connection_count 必须 > 1");
    if (c.head_dim > ops::kMaxHeadDim)
        return bad("head_dim 超过 kernel 上限");
    if (c.n_heads % c.n_kv_heads != 0) return bad("GQA 分组不整除");
    if (c.lin_num_v_heads <= 0 || c.lin_num_k_heads <= 0 ||
        c.lin_key_dim <= 0 || c.lin_value_dim <= 0)
        return bad("linear-attn 头数/维度必须为正");
    if (c.lin_num_v_heads % c.lin_num_k_heads != 0)
        return bad("linear v 头数必须整除 k 头数");
    if (c.lin_key_dim > ops::kMaxLinHeadDim ||
        c.lin_value_dim > ops::kMaxLinHeadDim)
        return bad("linear key/value head_dim 超过 kernel 上限");
    if (c.n_experts < 0 || c.n_experts_per_tok < 0)
        return bad("MoE 专家数非法");
    if (c.n_experts > 0 && c.n_experts_per_tok <= 0)
        return bad("MoE 模型必须给 num_experts_per_tok");

    // ---- 层结构 ---------------------------------------------------------
    // 层类型（full/linear）在 init 期按 full_attention_interval 推导
    //（load_weights 的 lmf KV model.layer_types.N 只做一致性校验，
    // 结构在 init 已固定：KV cache / deltanet state 按 interval 分配）。
    layers_.assign((size_t)c.n_layers, Layer{});

    const int nk  = c.lin_num_k_heads;
    const int nv  = c.lin_num_v_heads;
    const int dk  = c.lin_key_dim;
    const int dv  = c.lin_value_dim;
    const int C   = 2 * nk * dk + nv * dv;
    const int hd  = c.head_dim;
    const int kvd = c.n_kv_heads * hd;

    for (int li = 0; li < c.n_layers; ++li) {
        Layer& L = layers_[(size_t)li];
        // interval 规则先给默认；layer_types 存在时 load 期覆盖
        L.full_attn = ((li + 1) % c.lin_attn_interval) == 0;
        if (L.full_attn) {
            L.fa.k_cache.assign((size_t)c.max_ctx * kvd, 0.f);
            L.fa.v_cache.assign((size_t)c.max_ctx * kvd, 0.f);
        } else {
            L.dn.state.assign((size_t)nv * dk * dv, 0.f);
            L.dn.conv_hist.assign((size_t)(c.lin_conv_kernel - 1) * C, 0.f);
        }
    }
    snap_.assign((size_t)c.n_layers, Snapshot{});
    tok_hist_.assign((size_t)c.max_ctx, -1);

    // 激活缓冲由计算图 MemoryPlane 槽位承担（见 build_compute_graph）。

    LHM_INFO("qwen4::init: layers={} hidden={} hc={} low_rank={} "
             "linear(v={} k={} dk={} dv={}) indexer(heads={} dim={} topk={}) "
             "experts={}/{}", c.n_layers, c.hidden_size, c.hc_mult,
             c.hc_low_rank, nv, nk, dk,
             dv, c.indexer_n_heads, c.indexer_head_dim, c.indexer_top_k,
             c.n_experts, c.n_experts_per_tok);
    return true;
}

// ---------------------------------------------------------------------------
// load_weights
// ---------------------------------------------------------------------------
bool Qwen4::load_weights(const LmfReader& lmf) {
    const ModelConfig& c = cfg_;

    register_weight_mmap(lmf);

    embed_ = find_wmat(lmf, "model.embed_tokens.weight");
    if (embed_.rows == 0 || embed_.rows < c.vocab_size) {
        LHM_ERROR("qwen4: embed_tokens 缺失或 vocab 不足 "
                  "(rows={} vocab={})", embed_.rows, c.vocab_size);
        return false;
    }
    embed_.rows = c.vocab_size;
    lm_head_ = find_wmat(lmf, "lm_head.weight");
    if (lm_head_.rows == 0) {
        if (!c.tie_embeddings) {
            LHM_ERROR("qwen4: lm_head 缺失且未 tie embeddings");
            return false;
        }
        lm_head_ = embed_;
    }
    if (lm_head_.rows < c.vocab_size) {
        LHM_ERROR("qwen4: lm_head vocab 不足 (rows={})", lm_head_.rows);
        return false;
    }
    lm_head_.rows = c.vocab_size;

    // ---- head mixer（= 输出 norm）--------------------------------------
    if (!load_hc(lmf, "model.hyper_connection_mixer.", hc_head_))
        return false;

    // ---- PLE 全局表 + 哈希常量（可选）---------------------------------
    load_ple_global(lmf);

    // ---- 逐层 ----------------------------------------------------------
    for (int li = 0; li < c.n_layers; ++li) {
        Layer& L = layers_[(size_t)li];
        const std::string p = "model.layers." + std::to_string(li) + ".";
        if (!load_hc(lmf, p + "attn_hyper_connection.", L.hc_attn) ||
            !load_hc(lmf, p + "mlp_hyper_connection.", L.hc_ffn))
            return false;

        if (L.full_attn) {
            if (!load_full_attn(lmf, p, L)) return false;
        } else {
            if (!load_deltanet(lmf, p, L)) return false;
        }
        // PLE 层由权重存在性决定（该层带 ple.key_proj 即为 PLE 层）
        if (find_wmat(lmf, p + "ple.key_proj.weight").rows != 0) {
            L.is_ple = true;
            if (!load_ple(lmf, p, L)) return false;
        }
        if (c.n_experts > 0) {
            if (!load_moe(lmf, p, L)) return false;
        } else {
            if (!load_dense_ffn(lmf, p, L)) return false;
        }
    }

    // ---- 层类型覆盖（layer_types 数组优先于 interval 推导）-------------
    // 数组在 lmf KV 里（ARRAY_STRING），只读一次；值与 interval 推导
    // 不一致时以数组为准（HF config 的 layer_types 是唯一真源）。
    apply_layer_types(lmf);

    int n_fa = 0, n_dn = 0, n_ple = 0;
    for (const auto& L : layers_) {
        (L.full_attn ? ++n_fa : ++n_dn);
        if (L.is_ple) ++n_ple;
    }
    LHM_INFO("qwen4::load_weights: {} 层加载完成（{} full-attn, {} "
             "linear, {} PLE, {} experts）", layers_.size(), n_fa, n_dn,
             n_ple, c.n_experts);

    // 权重就位后构建计算图（唯一执行路径）；finalize / 计划冻结失败即
    // 加载失败，绝不退化成手写 eager 路径。
    build_compute_graph();
    if (!graph_ready_) {
        LHM_ERROR("qwen4::load_weights: 计算图构建失败");
        return false;
    }
    return true;
}

// hyper-connection 模块权重（norm gamma / down+inject / up）
bool Qwen4::load_hc(const LmfReader& lmf, const std::string& p,
                    HyperConn& h) {
    const ModelConfig& c = cfg_;
    const int H  = c.hidden_size;
    const int hc = c.hc_mult;
    // grouped gamma：(H, hc) 展平。rmsnorm_eps 语义为 (1+w)，加载保持
    // 原始 w（运行期统一走 rmsnorm_eps）。
    // 真实 HF 权重带 .weight 后缀，tiny fixture 无后缀：两者兼容。
    auto load_vec = [&](const char* sfx, std::vector<float>& out) {
        return load_f32vec(lmf, p + sfx + ".weight", out) ||
               load_f32vec(lmf, p + sfx, out);
    };
    auto find_mat = [&](const char* sfx) {
        WMat w = find_wmat(lmf, p + sfx + ".weight");
        if (w.rows == 0) w = find_wmat(lmf, p + sfx);
        return w;
    };
    if (!load_vec("hc_norm", h.norm) || (int)h.norm.size() != H * hc) {
        LHM_ERROR("qwen4: {}hc_norm 缺失或形状不符 (got {} want {})", p,
                  h.norm.size(), (size_t)H * hc);
        return false;
    }
    h.down = find_mat("input_mix_weight_down");
    h.up   = find_mat("input_mix_weight_up");
    h.inject = find_mat("block_inject_weight");
    if (h.down.rows != c.hc_low_rank || h.down.cols != (int64_t)H * hc ||
        h.up.rows != (int64_t)H * hc || h.up.cols != c.hc_low_rank) {
        LHM_ERROR("qwen4: {} hyper-connection down/up 形状不符 "
                  "(down={}x{} up={}x{} 期望 {}x{} / {}x{})", p, h.down.rows,
                  h.down.cols, h.up.rows, h.up.cols, c.hc_low_rank, H * hc,
                  H * hc, c.hc_low_rank);
        return false;
    }
    h.has_inject = h.inject.rows == hc;
    return true;
}

bool Qwen4::load_full_attn(const LmfReader& lmf, const std::string& p,
                           Layer& L) {
    const ModelConfig& c = cfg_;
    auto& A = L.fa;
    const std::string q = p + "self_attn.";
    A.q_proj = find_wmat(lmf, q + "q_proj.weight");
    A.k_proj = find_wmat(lmf, q + "k_proj.weight");
    A.v_proj = find_wmat(lmf, q + "v_proj.weight");
    A.o_proj = find_wmat(lmf, q + "o_proj.weight");
    if (A.q_proj.rows != (int64_t)c.n_heads * 2 * c.head_dim ||
        A.k_proj.rows != (int64_t)c.n_kv_heads * c.head_dim ||
        A.v_proj.rows != (int64_t)c.n_kv_heads * c.head_dim ||
        A.o_proj.rows != c.hidden_size) {
        LHM_ERROR("qwen4: {} full-attn 投影形状不符 (q={} k={} v={} o={})",
                  p, A.q_proj.rows, A.k_proj.rows, A.v_proj.rows,
                  A.o_proj.rows);
        return false;
    }
    // q/k norm：Gemma 式 (1+w)，加载原始 w（rmsnorm_eps 内置 +1）
    if (!load_f32vec(lmf, q + "q_norm.weight", A.q_norm) ||
        !load_f32vec(lmf, q + "k_norm.weight", A.k_norm) ||
        (int)A.q_norm.size() != c.head_dim ||
        (int)A.k_norm.size() != c.head_dim) {
        LHM_ERROR("qwen4: {} q_norm/k_norm 缺失或形状不符", p);
        return false;
    }
    // QSA lightning indexer（可选；压缩比数组缺失时该层走稠密注意力）
    if (c.indexer_n_heads > 0 && c.indexer_head_dim > 0) {
        A.index_qk_proj = find_wmat(
            lmf, q + "indexer.index_qk_proj.weight");
        const int64_t want =
            (int64_t)c.indexer_n_heads * c.indexer_head_dim +
            c.indexer_head_dim;
        if (A.index_qk_proj.rows != 0) {
            if (A.index_qk_proj.rows != want) {
                LHM_ERROR("qwen4: {} indexer.index_qk_proj 行数 {} != {}",
                          p, A.index_qk_proj.rows, want);
                return false;
            }
            if (!load_f32vec(lmf, q + "indexer.q_layernorm.weight",
                             A.index_q_norm) ||
                !load_f32vec(lmf, q + "indexer.k_layernorm.weight",
                             A.index_k_norm) ||
                (int)A.index_q_norm.size() != c.indexer_head_dim ||
                (int)A.index_k_norm.size() != c.indexer_head_dim) {
                LHM_ERROR("qwen4: {} indexer q/k layernorm 缺失", p);
                return false;
            }
            // indexer q/k layernorm 走 rmsnorm_eps（Gemma 式内置 +1），
            // 加载保持原始 w，避免双重 +1。
            A.idx_k_cache.assign(
                (size_t)c.max_ctx * c.indexer_head_dim, 0.f);
            // compress_ratio 由 load_weights 尾部 apply_compress_ratios
            // 统一赋值（KV 数组）。
        }
    }
    return true;
}

bool Qwen4::load_deltanet(const LmfReader& lmf, const std::string& p,
                          Layer& L) {
    const ModelConfig& c = cfg_;
    auto& D = L.dn;
    const std::string q = p + "linear_attn.";
    const int nk = c.lin_num_k_heads, nv = c.lin_num_v_heads;
    const int dk = c.lin_key_dim, dv = c.lin_value_dim;
    const int rep = nv / nk;
    const int C   = 2 * nk * dk + nv * dv;

    // ---- 权重布局（VERIFY-1：Qwen3-Next in_proj_qkvz 交织布局）--------
    // HF：每个 k 组按 [q(dk) | k(dk) | v(rep*dv) | z(rep*dv)] 排列，
    // 组间级联（llama.cpp conversion qwen.py _split_qkvz 注释）。
    // perm[c] = 逻辑通道 c（[q_all | k_all | v_all]）的 HF 权重行。
    D.qkvz = find_wmat(lmf, q + "in_proj_qkvz.weight");
    if (D.qkvz.rows != 0) {
        const int64_t stride = 2 * dk + 2 * rep * dv;
        if (D.qkvz.rows != nk * stride || D.qkvz.cols != c.hidden_size) {
            LHM_ERROR("qwen4: {} in_proj_qkvz 形状不符 ({}x{} 期望 {}x{})",
                      p, D.qkvz.rows, D.qkvz.cols, nk * stride,
                      c.hidden_size);
            return false;
        }
        D.interleaved = true;
        D.perm.assign((size_t)C + (size_t)nv * dv, -1);
        int oc = 0;
        for (int g = 0; g < nk; ++g) {
            const int64_t base = (int64_t)g * stride;
            for (int j = 0; j < dk; ++j) D.perm[oc++] = (int32_t)(base + j);
        }
        for (int g = 0; g < nk; ++g) {
            const int64_t base = (int64_t)g * stride + dk;
            for (int j = 0; j < dk; ++j) D.perm[oc++] = (int32_t)(base + j);
        }
        for (int g = 0; g < nk; ++g) {
            const int64_t base = (int64_t)g * stride + 2 * dk;
            for (int r = 0; r < rep * dv; ++r)
                D.perm[oc++] = (int32_t)(base + r);
        }
        for (int g = 0; g < nk; ++g) {
            const int64_t base = (int64_t)g * stride + 2 * dk + rep * dv;
            for (int r = 0; r < rep * dv; ++r)
                D.perm[oc++] = (int32_t)(base + r);
        }
    } else {
        // Qwen3.5 风格备选：qkv 与 z 分离（分组布局 [q|k|v]）
        D.qkv = find_wmat(lmf, q + "in_proj_qkv.weight");
        D.z   = find_wmat(lmf, q + "in_proj_z.weight");
        if (D.qkv.rows != C || D.z.rows != (int64_t)nv * dv) {
            LHM_ERROR("qwen4: {} linear_attn in_proj 缺失（既无 "
                      "in_proj_qkvz 也无 in_proj_qkv/z）", p);
            return false;
        }
    }
    D.ba = find_wmat(lmf, q + "in_proj_ba.weight");
    if (D.ba.rows == 0) {
        // 备选：beta / alpha 分离（Qwen3.5 风格 in_proj_b / in_proj_a）
        D.b_sep = find_wmat(lmf, q + "in_proj_b.weight");
        D.a_sep = find_wmat(lmf, q + "in_proj_a.weight");
        if (D.b_sep.rows != nv || D.a_sep.rows != nv) {
            LHM_ERROR("qwen4: {} in_proj_ba 缺失（备选 b/a 也不符）", p);
            return false;
        }
    } else if (D.ba.rows != 2 * nv) {
        LHM_ERROR("qwen4: {} in_proj_ba 行数 {} != {}", p, D.ba.rows,
                  2 * nv);
        return false;
    }
    D.out_proj = find_wmat(lmf, q + "out_proj.weight");
    if (D.out_proj.rows != c.hidden_size) {
        LHM_ERROR("qwen4: {} out_proj 形状不符 (rows={})", p,
                  D.out_proj.rows);
        return false;
    }
    if (!load_f32vec(lmf, q + "conv1d.weight", D.conv_w) ||
        !load_f32vec(lmf, q + "norm.weight", D.gnorm) ||
        !load_f32vec(lmf, q + "A_log", D.a_log) ||
        !load_f32vec(lmf, q + "dt_bias", D.dt_bias)) {
        LHM_ERROR("qwen4: {} linear_attn conv1d/norm/A_log/dt_bias 缺失",
                  p);
        return false;
    }
    // conv1d HF 形状 (C, 1, kw)：交织布局时通道序须按 perm 重排，
    // 使 conv 通道与逻辑 qkv 输出一致。
    if (D.interleaved) {
        const int kw = c.lin_conv_kernel;
        if ((int)D.conv_w.size() != C * kw) {
            LHM_ERROR("qwen4: {} conv1d 元素数 {} != {}", p,
                      D.conv_w.size(), C * kw);
            return false;
        }
        std::vector<float> reord((size_t)C * kw);
        for (int ch = 0; ch < C; ++ch) {
            const int src = D.perm[(size_t)ch];
            for (int j = 0; j < kw; ++j)
                reord[(size_t)ch * kw + j] =
                    D.conv_w[(size_t)src * kw + j];
        }
        D.conv_w.swap(reord);
    }
    if ((int)D.gnorm.size() != dv || (int)D.a_log.size() != nv ||
        (int)D.dt_bias.size() != nv) {
        LHM_ERROR("qwen4: {} norm/A_log/dt_bias 形状不符 ({}/{}/{})",
                  p, D.gnorm.size(), D.a_log.size(), D.dt_bias.size());
        return false;
    }
    return true;
}

bool Qwen4::load_ple(const LmfReader& lmf, const std::string& p, Layer& L) {
    const ModelConfig& c = cfg_;
    auto& P = L.ple;
    const int H  = c.hidden_size;
    const int hc = c.hc_mult;
    P.key   = find_wmat(lmf, p + "ple.key_proj.weight");
    P.value = find_wmat(lmf, p + "ple.value_proj.weight");
    if (P.key.rows != (int64_t)H * hc || P.value.rows != H) {
        LHM_ERROR("qwen4: {} ple key/value 形状不符 (key={} value={})", p,
                  P.key.rows, P.value.rows);
        return false;
    }
    // PLE norm 均为 Gemma 零中心 gamma（+1，见 qwen4exp.py），
    // grouped (H, hc) 展平，运行期按流乘。
    if (!load_f32vec(lmf, p + "ple.norm_key.weight", P.norm_key) ||
        !load_f32vec(lmf, p + "ple.norm_query.weight", P.norm_query) ||
        !load_f32vec(lmf, p + "ple.norm_conv.weight", P.norm_conv) ||
        (int)P.norm_key.size() != H * hc ||
        (int)P.norm_query.size() != H * hc ||
        (int)P.norm_conv.size() != H * hc) {
        LHM_ERROR("qwen4: {} ple norm_key/norm_query/norm_conv 缺失或 "
                  "形状不符", p);
        return false;
    }
    for (auto* w : {&P.norm_key, &P.norm_query, &P.norm_conv})
        for (auto& x : *w) x += 1.f;
    if (!load_f32vec(lmf, p + "ple.conv1d.weight", P.conv_w)) {
        LHM_ERROR("qwen4: {} ple.conv1d 缺失", p);
        return false;
    }
    // HF conv1d (hc*H, 1, kw) 展平为 (hc*H) 通道 × kw 抽头：
    // 膨胀深度可分离卷积（dilation = ngram）。
    const int kw = (int)P.conv_w.size() / (H * hc);
    if (kw <= 0 || (int)P.conv_w.size() != kw * H * hc) {
        LHM_ERROR("qwen4: {} ple.conv1d 形状不符 ({})", p, P.conv_w.size());
        return false;
    }
    P.conv_hist.assign((size_t)(kw - 1) * ple_ngram_ * H * hc, 0.f);
    return true;
}

bool Qwen4::load_moe(const LmfReader& lmf, const std::string& p, Layer& L) {
    const ModelConfig& c = cfg_;
    auto& M = L.moe_w;
    M.router = find_wmat(lmf, p + "mlp.gate.weight");
    if (M.router.rows != c.n_experts) {
        LHM_ERROR("qwen4: {} mlp.gate 行数 {} != {}", p, M.router.rows,
                  c.n_experts);
        return false;
    }
    // 专家权重（3D：(n_expert, 2ffn, H) / (n_expert, ffn, H)）
    // 真实 HF 权重无 .weight 后缀，兼容两种命名
    M.gate_up_exps = find_wmat(lmf, p + "mlp.experts.gate_up_proj", true);
    if (M.gate_up_exps.rows == 0)
        M.gate_up_exps = find_wmat(lmf, p + "mlp.experts.gate_up_proj.weight", true);
    if (M.gate_up_exps.rows != 0) {
        M.gate_exps = find_wmat(lmf, p + "mlp.experts.gate_proj", true);
        if (M.gate_exps.rows == 0)
            M.gate_exps = find_wmat(lmf, p + "mlp.experts.gate_proj.weight", true);
        M.up_exps   = find_wmat(lmf, p + "mlp.experts.up_proj", true);
        if (M.up_exps.rows == 0)
            M.up_exps   = find_wmat(lmf, p + "mlp.experts.up_proj.weight", true);
        if (M.gate_exps.rows != 0) {
            LHM_ERROR("qwen4: {} 同时存在 fused 与分离专家权重", p);
            return false;
        }
    } else {
        M.gate_exps = find_wmat(lmf, p + "mlp.experts.gate_proj", true);
        if (M.gate_exps.rows == 0)
            M.gate_exps = find_wmat(lmf, p + "mlp.experts.gate_proj.weight", true);
        M.up_exps   = find_wmat(lmf, p + "mlp.experts.up_proj", true);
        if (M.up_exps.rows == 0)
            M.up_exps   = find_wmat(lmf, p + "mlp.experts.up_proj.weight", true);
        if (M.gate_exps.rows == 0) {
            LHM_ERROR("qwen4: {} 专家权重缺失（无 gate_up_proj 也无 "
                      "gate/up_proj）", p);
            return false;
        }
    }
    M.down_exps = find_wmat(lmf, p + "mlp.experts.down_proj", true);
    if (M.down_exps.rows == 0)
        M.down_exps = find_wmat(lmf, p + "mlp.experts.down_proj.weight", true);
    // 形状检查：gate_up 是 [n_expert, 2*ffn, H]，down 可能是 [n_expert, ffn, H]
    // 或 [n_expert, H, ffn]（转置）。兼容两种布局。
    const int64_t rows_per =
        M.gate_up_exps.rows != 0
            ? M.gate_up_exps.rows / c.n_experts
            : M.gate_exps.rows / c.n_experts;
    const int64_t down_rows_per = M.down_exps.rows / c.n_experts;
    // 期望 down_rows_per == ffn（即 rows_per/2）或 down_rows_per == H（转置布局）
    const int64_t ffn = rows_per / 2;
    if (rows_per <= 0 || M.down_exps.rows % c.n_experts != 0) {
        LHM_ERROR("qwen4: {} 专家形状不一致 (gate_up={} gate={} down={})",
                  p, M.gate_up_exps.rows, M.gate_exps.rows, M.down_exps.rows);
        return false;
    }
    // 检查 down 是 [n_expert, ffn, H] 还是 [n_expert, H, ffn]
    // 如果是 [n_expert, ffn, H]，则 down_rows_per == ffn == rows_per/2
    // 如果是 [n_expert, H, ffn]，则 down_rows_per == H（与 cols 有关）
    if (down_rows_per != ffn && down_rows_per != c.hidden_size) {
        LHM_ERROR("qwen4: {} down_proj 形状异常 (rows_per={} ffn={} H={})",
                  p, down_rows_per, ffn, c.hidden_size);
        return false;
    }
    // shared expert（fused 或分离）
    M.sh_gate_up = find_wmat(lmf, p + "mlp.shared_expert.gate_up_proj", true);
    if (M.sh_gate_up.rows == 0)
        M.sh_gate_up = find_wmat(lmf, p + "mlp.shared_expert.gate_up_proj.weight", true);
    if (M.sh_gate_up.rows == 0) {
        M.sh_gate = find_wmat(lmf, p + "mlp.shared_expert.gate_proj", true);
        if (M.sh_gate.rows == 0)
            M.sh_gate = find_wmat(lmf, p + "mlp.shared_expert.gate_proj.weight", true);
        M.sh_up   = find_wmat(lmf, p + "mlp.shared_expert.up_proj", true);
        if (M.sh_up.rows == 0)
            M.sh_up   = find_wmat(lmf, p + "mlp.shared_expert.up_proj.weight", true);
    }
    M.sh_down = find_wmat(lmf, p + "mlp.shared_expert.down_proj", true);
    if (M.sh_down.rows == 0)
        M.sh_down = find_wmat(lmf, p + "mlp.shared_expert.down_proj.weight", true);
    // shared_expert_gate 是 1D (H,) 张量，find_wmat 只收 2D——加载期反量化。
    if (!load_f32vec(lmf, p + "mlp.shared_expert_gate.weight", M.sh_gate_v)) {
        LHM_ERROR("qwen4: {} shared_expert_gate 缺失", p);
        return false;
    }
    if (M.sh_down.rows == 0 || (int)M.sh_gate_v.size() != c.hidden_size) {
        LHM_ERROR("qwen4: {} shared expert 缺失（down={} gate={})", p,
                  M.sh_down.rows, M.sh_gate_v.size());
        return false;
    }
    return true;
}

bool Qwen4::load_dense_ffn(const LmfReader& lmf, const std::string& p,
                           Layer& L) {
    auto& F = L.ffn;
    F.gate = find_wmat(lmf, p + "mlp.gate_proj.weight");
    F.up   = find_wmat(lmf, p + "mlp.up_proj.weight");
    F.down = find_wmat(lmf, p + "mlp.down_proj.weight");
    if (F.gate.rows == 0 || F.up.rows == 0 || F.down.rows == 0) {
        LHM_ERROR("qwen4: {} dense mlp 缺失", p);
        return false;
    }
    return true;
}

// PLE 全局表（per-layer embedding）与哈希常量
void Qwen4::load_ple_global(const LmfReader& lmf) {
    // 真实 HF 权重在 model.layers.1.ple.ple_embedding.* 下，兼容顶层命名
    ple_embd_ = find_wmat(lmf, "ple_embedding.ngram_embedding.weight");
    if (ple_embd_.rows == 0)
        ple_embd_ = find_wmat(lmf, "ple_embedding.ngram_embedding");
    if (ple_embd_.rows == 0)
        ple_embd_ = find_wmat(lmf, "model.layers.1.ple.ple_embedding.ngram_embedding.weight");
    if (ple_embd_.rows == 0)
        ple_embd_ = find_wmat(lmf, "model.layers.1.ple.ple_embedding.ngram_embedding");
    const bool has_table = ple_embd_.rows != 0;
    bool has_const =
        load_i64vec(lmf, "ple_embedding.layer_multipliers",
                    ple_multipliers_) &&
        load_i64vec(lmf, "ple_embedding.ngram_heads_offsets",
                    ple_head_offsets_) &&
        load_i64vec(lmf, "ple_embedding.ngram_heads_vocab_sizes",
                    ple_head_vocab_sizes_);
    // 兼容真实 HF 权重路径
    if (!has_const) {
        has_const =
            load_i64vec(lmf, "model.layers.1.ple.ple_embedding.layer_multipliers",
                        ple_multipliers_) &&
            load_i64vec(lmf, "model.layers.1.ple.ple_embedding.ngram_heads_offsets",
                        ple_head_offsets_) &&
            load_i64vec(lmf, "model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
                        ple_head_vocab_sizes_);
    }
    if (!has_table || !has_const) {
        if (has_table != has_const)
            LHM_WARN("qwen4: PLE 表与哈希常量不齐（table={} const={}），"
                     "PLE 层禁用", has_table, has_const);
        return;   // 无 PLE
    }
    ple_ngram_   = (int)ple_multipliers_.size();
    ple_per_gram_ =
        (int)ple_head_offsets_.size() / std::max(1, ple_ngram_ - 1);
    LHM_INFO("qwen4: PLE 就绪（ngram={} heads={} table={}x{}）", ple_ngram_,
             ple_head_offsets_.size(), ple_embd_.rows, ple_embd_.cols);
}

// layer_types 数组（lmf KV ARRAY_STRING）覆盖层类型
void Qwen4::apply_layer_types(const LmfReader& lmf) {
    // lmf reader 的 kv() 不在本类接口（init 后 reader 丢弃）；层类型
    // 数组由 safetensors2lmf 平铺为逐层标量 KV：
    //   model.layer_types.N = "linear_attention" | "full_attention"
    // （ARRAY_STRING 无法经 ModelConfig 传递，转换器逐层展开，见
    //  tools/safetensors2lmf）。
    int n_over = 0;
    for (int li = 0; li < cfg_.n_layers; ++li) {
        std::string s;
        if (!lmf.get_string("model.layer_types." + std::to_string(li), s))
            continue;
        const bool fa = s.rfind("full", 0) == 0;
        Layer& L = layers_[(size_t)li];
        if (fa != L.full_attn) {
            LHM_ERROR("qwen4: layer_types 与 interval 推导冲突（层 {} "
                      "{}），层结构在 init 已固定——请检查 "
                      "full_attention_interval 配置", li, s);
        }
        ++n_over;
    }
    if (n_over == 0)
        LHM_WARN("qwen4: 无 model.layer_types.* 逐层键，层类型按 "
                 "full_attention_interval={} 推导（VERIFY：HF config 的 "
                 "layer_types 数组为准）", cfg_.lin_attn_interval);
    // compress ratios（QSA）：model.attention_compress_ratios.N
    for (int li = 0; li < cfg_.n_layers; ++li) {
        int64_t r = 0;
        if (lmf.get_int("model.attention_compress_ratios." +
                            std::to_string(li), r)) {
            layers_[(size_t)li].fa.compress_ratio = (int)r;
        } else if (lmf.get_int("model.attention_compress_ratio", r)) {
            layers_[(size_t)li].fa.compress_ratio = (int)r;
        } else if (lmf.get_int("model.indexer_compress_ratio", r)) {
            // HF config：QSA 只作用于 full-attention 层，其余层为 Linear Attention
            if (layers_[(size_t)li].full_attn)
                layers_[(size_t)li].fa.compress_ratio = (int)r;
        }
    }
}

// ---------------------------------------------------------------------------
// 前向：hyper-connection
// ---------------------------------------------------------------------------
// hc_mix：grouped RMSNorm（逐流，(1+w) gamma）+ 低秩 down/up 门控混合。
//   res (H*hc)：流 s 的 hidden 段为 res[s*H + i]（gamma 同布局，llama.cpp [n_embd, hc]）。
//   mixed (H)：所有流 sigmoid 门控后的均值（llama.cpp hc_mixed）。
//   inject_w (hc)：scatter 权重 2*sigmoid(inject)。
// ---------------------------------------------------------------------------
// 计算图构建（唯一执行路径）
//
// Qwen4 的层内数值流水全部由图节点表达：PleStep / HcMix / HcCombine /
// Gemv(+row_perm) / Gemv2 / AttentionDecode|QsaAttn|DeltaNetStep /
// MoeFfn / SwiGLU / LMHead。模型层只剩：
//   - 图外持久状态（KV cache / deltanet state+conv / PLE conv 历史）
//   - 每 token 外部输入（embedding 广播到 hc 流、PLE n-gram 哈希行）
//   - logits 回拷
// ---------------------------------------------------------------------------
void Qwen4::emit_stack(GraphBuilder& b, bool with_lmhead, int& res_slot,
                       int& ple_emb_slot, int& out_slot, int& logits_slot,
                       int bn, const float* rope_batch,
                       const float* idx_rope_batch, bool fast_batch) {
    const ModelConfig& c = cfg_;
    const int H  = c.hidden_size;
    const int hc = c.hc_mult;
    const int CH = H * hc;
    const int NH = c.n_heads, NK = c.n_kv_heads, HD = c.head_dim;
    const int nv = c.lin_num_v_heads, nk = c.lin_num_k_heads;
    const int dk = c.lin_key_dim, dv = c.lin_value_dim;
    const int C     = 2 * nk * dk + nv * dv;      // qkv 通道数
    const float eps = (float)c.rms_eps;
    // 一次推进的 token 数：bn==1 走单 token 语义（Gemv/Gemv2），bn>1 走
    // 批量（槽位按 token 行连续、投影走 Gemm）。
    const int nt = bn > 0 ? bn : 1;

    auto emit = [&](OpType op, std::vector<int> in, std::vector<int> out,
                    Attrs a, StateRef st = {}) {
        b.add_node(op, std::move(in), std::move(out), std::move(a), st);
    };
    auto emit_ext = [&](const ExtensionOp& op, std::vector<int> in,
                        std::vector<int> out, const void* params,
                        StateRef st = {}) {
        b.add_extension(op, std::move(in), std::move(out), params, st);
    };
    auto mat = [](const WeightRef& w, const WeightRef* w2 = nullptr) {
        return MatAttrs{&w, w2, (uint32_t)w.rows, (uint32_t)w.cols, 0};
    };
    auto mat_batch = [&](const WeightRef& w) {
        MatAttrs m{&w, nullptr, (uint32_t)w.rows, (uint32_t)w.cols, nt};
        m.fast_batch = fast_batch;
        return m;
    };
    // 权重投影：单 token 走 Gemv（与 decode/body 图逐位一致），批量走 Gemm。
    auto emit_proj = [&](const WeightRef& w, int in_slot, int out_slot) {
        if (nt == 1)
            emit(OpType::Gemv, {in_slot}, {out_slot}, mat(w));
        else
            emit(OpType::Gemm, {in_slot}, {out_slot}, mat_batch(w));
    };
    // 带 row_perm 的分段投影（Qwen4 交织 qkvz）：批量同样走 Gemm，host
    // 端按 token 行委托 perm gemv（逐位一致）。
    auto emit_proj_perm = [&](const WeightRef& w, const int32_t* perm,
                              uint32_t rows, int in_slot, int out_slot) {
        if (nt == 1) {
            MatAttrs m = mat(w);
            m.rows = rows;
            m.row_perm = perm;
            emit(OpType::Gemv, {in_slot}, {out_slot}, m);
        } else {
            MatAttrs m{&w, nullptr, rows, (uint32_t)w.cols, nt};
            m.row_perm = perm;
            m.fast_batch = fast_batch;
            emit(OpType::Gemm, {in_slot}, {out_slot}, m);
        }
    };
    auto hc_attrs = [&](const HyperConn& x) {
        ext::HcParams a;
        a.hidden = H; a.hc = hc; a.low_rank = c.hc_low_rank; a.eps = eps;
        a.rows   = nt;
        a.norm_w = x.norm.data();
        a.down   = &x.down;
        a.up     = &x.up;
        a.inject = x.has_inject ? &x.inject : nullptr;
        return a;
    };
    auto emit_hc = [&](const ExtensionOp& op, std::vector<int> in,
                       std::vector<int> out, const HyperConn& x) {
        ext::HcParams p = hc_attrs(x);
        emit_ext(op, std::move(in), std::move(out), &p);
    };

    // ---- 残差流主槽（hc 个并行流，外部输入；批量时按 token 行连续）------
    int res = b.alloc((size_t)CH * nt);
    b.mark_external_input(res);
    res_slot = res;

    // ---- PLE embedding 行槽（n-gram 哈希 gather 的结果，外部输入）------
    int ple_emb = -1;
    if (ple_ngram_ > 0) {
        const int n_heads = (ple_ngram_ - 1) * ple_per_gram_;
        const int head_dim = (int)ple_embd_.cols;
        if (n_heads > 0 && head_dim > 0) {
            ple_emb = b.alloc((size_t)n_heads * head_dim * nt);
            b.mark_external_input(ple_emb);
        }
    }
    ple_emb_slot = ple_emb;

    for (int li = 0; li < c.n_layers; ++li) {
        Layer& L = layers_[(size_t)li];

        // ---- PLE：替换该层残差流（原地）--------------------------------
        if (L.is_ple && ple_emb >= 0) {
            ext::PleStepParams pp;
            pp.hidden = H; pp.hc = hc;
            pp.kw   = (int)L.ple.conv_w.size() / (H * hc);
            pp.dil  = ple_ngram_;
            pp.head_dim = (int)ple_embd_.cols;
            pp.n_heads  = (ple_ngram_ - 1) * ple_per_gram_;
            pp.hist_len = (pp.kw - 1) * pp.dil;
            pp.eps      = eps;
            pp.rows     = nt;
            pp.key      = &L.ple.key;
            pp.value    = &L.ple.value;
            pp.norm_key   = L.ple.norm_key.data();
            pp.norm_query = L.ple.norm_query.data();
            pp.norm_conv  = L.ple.norm_conv.data();
            pp.conv_w     = L.ple.conv_w.data();
            pp.conv_hist  = L.ple.conv_hist.data();
            emit_ext(ext::kExtPleStep, {res, ple_emb}, {res}, &pp,
                 StateRef{(uint32_t)li, StateKind::PleState,
                          (int64_t)pp.hist_len * CH});
        }

        // ---- token mixer -----------------------------------------------
        int mixed = b.alloc((size_t)H * nt);
        int inj   = b.alloc((size_t)hc * nt);
        emit_hc(ext::kExtHcMix, {res}, {mixed, inj}, L.hc_attn);

        int block = b.alloc((size_t)H * nt);
        if (L.full_attn) {
            FullAttn& A = L.fa;
            const int rot_dim = std::max(8, (int)(HD * c.rot_factor)) & ~7;
            const int half    = std::min(rot_dim / 2, HD / 2);
            int q = b.alloc((size_t)NH * 2 * HD * nt);
            int k = b.alloc((size_t)NK * HD * nt);
            int v = b.alloc((size_t)NK * HD * nt);
            emit_proj(A.q_proj, mixed, q);
            emit_proj(A.k_proj, mixed, k);
            emit_proj(A.v_proj, mixed, v);
            int attn_o = b.alloc((size_t)NH * HD * nt);
            const bool qsa = A.compress_ratio > 1 && A.index_qk_proj.rows != 0 &&
                             c.indexer_top_k > 0;
            const StateRef st{(uint32_t)li, StateKind::KVCache,
                              (int64_t)c.max_ctx * NK * HD};
            if (qsa) {
                ext::QsaParams qp;
                qp.NH = NH; qp.NK = NK; qp.HD = HD; qp.half = half;
                qp.rows = nt;
                qp.scale = 1.f / std::sqrt((float)HD);
                qp.eps   = eps;
                qp.q_norm_w = A.q_norm.data();
                qp.k_norm_w = A.k_norm.data();
                qp.k_cache  = A.k_cache.data();
                qp.v_cache  = A.v_cache.data();
                if (nt == 1) {
                    qp.rope_cos = rope_.cos();
                    qp.rope_sin = rope_.sin();
                } else {
                    // 批量：每 token 连续表（stride 2*half：cos|sin）
                    qp.rope_cos = rope_batch;
                    qp.rope_sin = rope_batch + half;
                }
                qp.index_qk_proj = &A.index_qk_proj;
                qp.index_q_norm  = A.index_q_norm.data();
                qp.index_k_norm  = A.index_k_norm.data();
                qp.idx_k_cache   = A.idx_k_cache.data();
                if (nt == 1) {
                    // indexer rope 表逐 token 刷新，经运行期 RopePair 提供
                    qp.dynamic_idx_rope = &idx_rope_pair_;
                } else {
                    const int ihalf = c.indexer_head_dim / 2;
                    qp.idx_rope_cos = idx_rope_batch;
                    qp.idx_rope_sin = idx_rope_batch + ihalf;
                }
                qp.nih = c.indexer_n_heads;
                qp.idm = c.indexer_head_dim;
                qp.top_k = c.indexer_top_k;
                qp.ratio = A.compress_ratio;
                // 第 4 个输入 = indexer 的输入（= mixer 输出）
                emit_ext(ext::kExtQsaAttn, {q, k, v, mixed}, {attn_o}, &qp, st);
            } else {
                AttnAttrs ap;
                ap.NH = NH; ap.NK = NK; ap.HD = HD; ap.half = half;
                ap.n = nt;
                ap.scale = 1.f / std::sqrt((float)HD);
                ap.eps   = eps;
                ap.q_norm_w = A.q_norm.data();
                ap.k_norm_w = A.k_norm.data();
                ap.k_cache  = A.k_cache.data();
                ap.v_cache  = A.v_cache.data();
                if (nt == 1) {
                    ap.rope_cos = rope_.cos();
                    ap.rope_sin = rope_.sin();
                } else {
                    // 批量：每 token 连续表（stride 2*half：cos|sin）
                    ap.rope_cos = rope_batch;
                    ap.rope_sin = rope_batch + half;
                }
                ap.q_gate = true;      // 每 head [q|gate]
                ap.plain_norm = false; // Q/K norm 为 (1+w)
                ap.v_norm = false;
                ap.write_kv = true;
                emit(OpType::AttentionDecode, {q, k, v}, {attn_o}, ap, st);
            }
            emit_proj(A.o_proj, attn_o, block);
        } else {
            DeltaNet& D = L.dn;
            int qkv = b.alloc((size_t)C * nt);
            int z   = b.alloc((size_t)nv * dv * nt);
            if (D.interleaved) {
                // 交织 qkvz：perm 逐通道行号间接寻址（qkv 段 / z 段分开投影）
                emit_proj_perm(D.qkvz, D.perm.data(), (uint32_t)C, mixed, qkv);
                emit_proj_perm(D.qkvz, D.perm.data() + C,
                               (uint32_t)(nv * dv), mixed, z);
            } else {
                emit_proj(D.qkv, mixed, qkv);
                emit_proj(D.z, mixed, z);
            }
            // beta / alpha：[beta|alpha] 可同槽（a_off=nv）或分离两槽
            int bslot = -1, aslot = -1;
            DeltaAttrs dp;
            dp.nk = nk; dp.nv = nv; dp.dk = dk; dp.dv = dv;
            dp.kw = c.lin_conv_kernel;
            dp.dn_layer_idx = li;
            dp.eps = eps;
            dp.n = nt;
            dp.conv_w  = D.conv_w.data();
            dp.a_log   = D.a_log.data();
            dp.dt_bias = D.dt_bias.data();
            dp.gnorm   = D.gnorm.data();
            dp.dn_state     = D.state.data();
            dp.dn_conv_hist = D.conv_hist.data();
            dp.z_sigmoid    = true;    // Qwen4：z 门是 sigmoid
            if (D.ba.rows != 0) {
                bslot = b.alloc((size_t)2 * nv * nt);
                emit_proj(D.ba, mixed, bslot);
                aslot = bslot;
                dp.b_off = 0;
                dp.a_off = nv;
            } else {
                bslot = b.alloc((size_t)nv * nt);
                aslot = b.alloc((size_t)nv * nt);
                emit_proj(D.b_sep, mixed, bslot);
                emit_proj(D.a_sep, mixed, aslot);
            }
            int dn_o = b.alloc((size_t)nv * dv * nt);
            emit(OpType::DeltaNetStep, {qkv, z, bslot, aslot}, {dn_o}, dp,
                 StateRef{(uint32_t)li, StateKind::DeltaState,
                          (int64_t)nv * dk * dv});
            emit_proj(D.out_proj, dn_o, block);
        }
        emit_hc(ext::kExtHcCombine, {res, block, inj}, {res}, L.hc_attn);

        // ---- FFN（MoE / dense）-----------------------------------------
        int mixed2 = b.alloc((size_t)H * nt);
        int inj2   = b.alloc((size_t)hc * nt);
        emit_hc(ext::kExtHcMix, {res}, {mixed2, inj2}, L.hc_ffn);

        int block2 = b.alloc((size_t)H * nt);
        if (c.n_experts > 0) {
            Moe& M = L.moe_w;
            ext::MoeParams mp;
            const int64_t ffn =
                M.gate_up_exps.rows != 0 ? M.gate_up_exps.rows / c.n_experts / 2
                                         : M.gate_exps.rows / c.n_experts;
            mp.hidden = H;
            mp.inter  = (int)ffn;
            mp.rows   = nt;
            mp.n_experts = c.n_experts;
            mp.top_k     = std::min(c.n_experts_per_tok, c.n_experts);
            mp.router    = &M.router;
            mp.gate_up   = M.gate_up_exps.rows != 0 ? &M.gate_up_exps : nullptr;
            mp.gate      = M.gate_exps.rows != 0 ? &M.gate_exps : nullptr;
            mp.up        = M.up_exps.rows != 0 ? &M.up_exps : nullptr;
            mp.down      = &M.down_exps;
            mp.sh_gate_up = M.sh_gate_up.rows != 0 ? &M.sh_gate_up : nullptr;
            mp.sh_gate    = M.sh_gate.rows != 0 ? &M.sh_gate : nullptr;
            mp.sh_up      = M.sh_up.rows != 0 ? &M.sh_up : nullptr;
            mp.sh_down    = &M.sh_down;
            mp.sh_gate_v  = M.sh_gate_v.data();
            emit_ext(ext::kExtMoeFfn, {mixed2}, {block2}, &mp);
        } else {
            const int64_t I = L.ffn.gate.rows;
            if (nt == 1) {
                int gu = b.alloc((size_t)2 * I);
                emit(OpType::Gemv2, {mixed2}, {gu},
                     mat(L.ffn.gate, &L.ffn.up));
                emit(OpType::SwiGLU, {gu}, {gu}, ElemAttrs{(int)I});
                emit(OpType::Gemv, {gu}, {block2}, mat(L.ffn.down));
            } else {
                // 批量：两个 Gemm（gate/up 分槽）+ 两输入 SwiGLU
                int g  = b.alloc((size_t)I * nt);
                int up = b.alloc((size_t)I * nt);
                emit_proj(L.ffn.gate, mixed2, g);
                emit_proj(L.ffn.up, mixed2, up);
                emit(OpType::SwiGLU, {g, up}, {g}, ElemAttrs{(int)(I * nt)});
                emit_proj(L.ffn.down, g, block2);
            }
        }
        emit_hc(ext::kExtHcCombine, {res, block2, inj2}, {res}, L.hc_ffn);
    }

    // ---- head mixer（= 输出 norm）--------------------------------------
    int head = b.alloc((size_t)H * nt);
    int inj_h = b.alloc((size_t)hc * nt);   // head mixer 无 inject（残差置 1）
    emit_hc(ext::kExtHcMix, {res}, {head, inj_h}, hc_head_);
    out_slot = head;
    logits_slot = -1;
    if (with_lmhead) {
        MatAttrs m = mat(lm_head_);
        m.softcap = (float)c.final_logit_softcapping;
        const int lg = b.alloc((size_t)c.vocab_size);
        emit(OpType::LMHead, {head}, {lg}, m);
        logits_slot = lg;
    }
}

void Qwen4::build_compute_graph() {
    // body 图：止于 head mixer 输出
    {
        ComputeGraph& g = body_graph_;
        g.clear();
        GraphBuilder b(g);
        int res = -1, emb = -1, out = -1, lg = -1;
        emit_stack(b, /*with_lmhead=*/false, res, emb, out, lg);
        if (!b.finalize(false)) {
            LHM_ERROR("qwen4: body 图 finalize 失败: {}", b.error());
            graph_ready_ = false;
            return;
        }
        body_res_slot_ = res;
        body_emb_slot_ = emb;
        body_out_slot_ = out;
        LHM_INFO("qwen4: body 图 {} 节点 / {} 槽", g.num_nodes(),
                 g.pool().num_slots());
    }
    // decode 图：body + LMHead
    {
        ComputeGraph& g = decode_graph_;
        g.clear();
        GraphBuilder b(g);
        int res = -1, emb = -1, out = -1, lg = -1;
        emit_stack(b, /*with_lmhead=*/true, res, emb, out, lg);
        if (!b.finalize(false)) {
            LHM_ERROR("qwen4: decode 图 finalize 失败: {}", b.error());
            graph_ready_ = false;
            return;
        }
        decode_res_slot_    = res;
        decode_emb_slot_    = emb;
        decode_logits_slot_ = lg;
        LHM_INFO("qwen4: decode 图 {} 节点 / {} 槽", g.num_nodes(),
                 g.pool().num_slots());
    }

    host_kind_ = select_host_kind();
    body_exec_ = std::make_unique<kernels::HostGraphExecutor>(
        *this, host_kind_, cfg_.max_ctx, &graph_dev_failed_);
    decode_exec_ = std::make_unique<kernels::HostGraphExecutor>(
        *this, host_kind_, cfg_.max_ctx, &graph_dev_failed_);
    // 批量 prefill 图共用 host 执行器（按组大小懒建，见 build_batch_graph）
    batch_exec_ = std::make_unique<kernels::HostGraphExecutor>(
        *this, host_kind_, cfg_.max_ctx, &graph_dev_failed_);
    if (!body_exec_->freeze_plan(body_graph_) ||
        !decode_exec_->freeze_plan(decode_graph_)) {
        LHM_ERROR("qwen4: kernel 计划冻结失败（后端 {}）", (int)host_kind_);
        graph_ready_ = false;
        return;
    }
    graph_ready_ = decode_graph_.num_nodes() > 0;
}

// ---------------------------------------------------------------------------
// 批量 prefill 图（图 IR 驱动的多 token 层栈）
//
// 与 body 图共用 emit_stack（bn=m）：槽位按 token 行连续（残差流块
// [t][hc][H]）、投影走 Gemm（Metal 可走 half-MMA 快速路径）、
// AttentionDecode/QsaAttn/DeltaNetStep attrs.n=m 依序推进并写 KV cache、
// Hc/PLE/MoE 扩展算子 rows=m 逐 token 执行。host 执行器执行。
// ---------------------------------------------------------------------------
bool Qwen4::build_batch_graph(int m) {
    if (m <= 0 || m > kBatchMax || !batch_exec_) return false;
    if (batch_ready_ && batch_m_ == m) return true;
    batch_ready_ = false;
    batch_res_slot_ = -1;
    batch_ple_slot_ = -1;
    batch_out_slot_ = -1;
    batch_m_ = -1;
    const ModelConfig& c = cfg_;
    const int hd = c.head_dim;
    const int rot_dim = std::max(8, (int)(hd * c.rot_factor)) & ~7;
    const int half = std::min(rot_dim / 2, hd / 2);
    if (half <= 0) return false;
    const int idm = c.indexer_head_dim;
    // 批量 RoPE 表：执行前按 pos..pos+m-1 刷新内容（指针稳定）。
    batch_rope_.assign((size_t)m * 2 * (size_t)half, 0.f);
    batch_idx_rope_.assign(idm > 0 ? (size_t)m * 2 * (size_t)(idm / 2) : 0,
                           0.f);
    ComputeGraph& g = batch_graph_;
    g.clear();
    GraphBuilder b(g);
    int res = -1, emb = -1, out = -1, lg = -1;
    emit_stack(b, /*with_lmhead=*/false, res, emb, out, lg, m,
               batch_rope_.data(),
               batch_idx_rope_.empty() ? nullptr : batch_idx_rope_.data(),
               /*fast_batch=*/true);
    if (!b.finalize(false)) {
        LHM_ERROR("qwen4: batch_graph finalize 失败 (m={}): {}", m,
                  b.error());
        return false;
    }
    if (!batch_exec_->freeze_plan(g, nullptr)) {
        LHM_WARN("qwen4: batch_graph kernel 计划冻结失败 (m={})，"
                 "批量 prefill 走逐 token 路径", m);
        return false;
    }
    batch_res_slot_ = res;
    batch_ple_slot_ = emb;
    batch_out_slot_ = out;
    batch_m_ = m;
    batch_ready_ = g.num_nodes() > 0;
    LHM_INFO("qwen4: batch_graph 批量 prefill 图就绪 (m={}, {} 节点 / {} 槽)",
             m, g.num_nodes(), g.pool().num_slots());
    return batch_ready_;
}

bool Qwen4::graph_forward_batch(const std::vector<int>& tokens, int t0,
                                int m, int pos) {
    if (!batch_exec_) return false;
    if (!build_batch_graph(m)) return false;
    const ModelConfig& c = cfg_;
    const int H  = c.hidden_size;
    const int hc = c.hc_mult;
    const size_t CH = (size_t)H * (size_t)hc;
    const int hd = c.head_dim;
    const int rot_dim = std::max(8, (int)(hd * c.rot_factor)) & ~7;
    const int half = std::min(rot_dim / 2, hd / 2);
    const int idm = c.indexer_head_dim;
    const int ihalf = idm / 2;
    float* res = batch_graph_.pool().ptr(batch_res_slot_);
    if (!res) return false;
    float* ple = batch_ple_slot_ >= 0
                     ? batch_graph_.pool().ptr(batch_ple_slot_) : nullptr;
    const int n_heads = (ple_ngram_ - 1) * ple_per_gram_;
    const int head_dim = (int)ple_embd_.cols;
    const size_t embrow = (size_t)n_heads * (size_t)head_dim;
    std::vector<float> row((size_t)H);
    for (int t = 0; t < m; ++t) {
        const int tok = tokens[(size_t)t0 + t];
        // token 历史按位置记录（PLE n-gram 哈希与后续 decode 共用）
        if (pos + t < (int)tok_hist_.size())
            tok_hist_[(size_t)(pos + t)] = tok;
        // 输入槽：embedding 行广播到 hc 个残差流（块 [t][hc][H]）
        dequant_row(embed_, tok, row.data());
        float* rp = res + (size_t)t * CH;
        for (int s2 = 0; s2 < hc; ++s2)
            std::memcpy(rp + (size_t)s2 * (size_t)H, row.data(),
                        sizeof(float) * (size_t)H);
        if (ple)
            fill_ple_emb(tok, pos + t, ple + (size_t)t * embrow);
        // 每 token 的主 RoPE / indexer RoPE 表（[t][cos|sin]）
        float* rb = batch_rope_.data() + (size_t)t * 2 * (size_t)half;
        for (int j = 0; j < half; ++j)
            duma::ref::rope_angles((float)(pos + t), j, rot_dim,
                                   (float)c.rope_theta, rb[(size_t)j],
                                   rb[(size_t)half + (size_t)j]);
        if (ihalf > 0) {
            float* ib = batch_idx_rope_.data() +
                        (size_t)t * 2 * (size_t)ihalf;
            for (int j = 0; j < ihalf; ++j)
                duma::ref::rope_angles((float)(pos + t), j, idm,
                                       (float)c.rope_theta, ib[(size_t)j],
                                       ib[(size_t)ihalf + (size_t)j]);
        }
    }
    ExecContext ctx;
    ctx.pos      = pos;
    ctx.rope_cos = rope_.cos();
    ctx.rope_sin = rope_.sin();
    graph_dev_failed_ = false;
    if (!batch_graph_.execute(*batch_exec_, ctx)) return false;
    if (graph_dev_failed_) {
        graph_dev_failed_ = false;
        LHM_ERROR("qwen4: 批量图 kernel 执行失败（后端 {}）", (int)host_kind_);
        return false;
    }
    return true;
}

// PLE n-gram 哈希行 gather（llama.cpp llm_graph_input_qwen4exp_ple 语义）：
//   n ∈ [2, ngram]，hash_n = ctx[0]*m[0] ^ ... ^ ctx[n-1]*m[n-1]（u64 回绕）；
//   每个 n 组 per_gram 个头，行 = head_offsets[h] + hash % vocab_sizes[h]；
//   ctx[0] = 当前 token，ctx[j>0] 为前 j 个 token（EOS 截断）。
void Qwen4::fill_ple_emb(int token, int pos, float* emb) const {
    const ModelConfig& c = cfg_;
    const int ngram = ple_ngram_;
    const int per_gram = ple_per_gram_;
    const int n_heads = (ngram - 1) * per_gram;
    const int head_dim = (int)ple_embd_.cols;
    const int eos = c.eos_token_id_hint;

    int64_t ctx[8];   // LLAMA_MAX_PLE_NGRAM = 8
    ctx[0] = token;
    bool cut = false;
    for (int s = 1; s < ngram; ++s) {
        const int tpos = pos - s;
        const int64_t t = (!cut && tpos >= 0 && tpos < (int)tok_hist_.size())
                              ? tok_hist_[(size_t)tpos]
                              : (int64_t)eos;
        cut = cut || t < 0 || t == eos;
        ctx[s] = cut ? (int64_t)eos : t;
    }
    for (int n = 2; n <= ngram; ++n) {
        uint64_t hash = (uint64_t)ctx[0] * (uint64_t)ple_multipliers_[0];
        for (int j = 1; j < n; ++j)
            hash ^= (uint64_t)ctx[j] * (uint64_t)ple_multipliers_[(size_t)j];
        for (int h = 0; h < per_gram; ++h) {
            const int hi = (n - 2) * per_gram + h;
            const uint64_t vocab =
                (uint64_t)ple_head_vocab_sizes_[(size_t)hi];
            const int64_t rowidx =
                ple_head_offsets_[(size_t)hi] +
                (int64_t)(hash % (vocab ? vocab : 1));
            dequant_row(ple_embd_, rowidx,
                        emb + (size_t)hi * (size_t)head_dim);
        }
    }
    if (ple_embd_scale_ != 1.f) {
        const int64_t total = (int64_t)n_heads * head_dim;
        for (int64_t i = 0; i < total; ++i) emb[i] *= ple_embd_scale_;
    }
}

bool Qwen4::graph_forward(int token, int pos, float* logits, float* out) {
    const ModelConfig& c = cfg_;
    if (!graph_ready_ || !body_exec_) return false;
    if (token < 0 || token >= c.vocab_size || pos < 0 || pos >= c.max_ctx)
        return false;
    const int H  = c.hidden_size;
    const int hc = c.hc_mult;

    if (pos < (int)tok_hist_.size()) tok_hist_[(size_t)pos] = token;

    ComputeGraph& g  = logits ? decode_graph_ : body_graph_;
    const int res_slot = logits ? decode_res_slot_ : body_res_slot_;
    const int emb_slot = logits ? decode_emb_slot_ : body_emb_slot_;
    auto& exec = logits ? decode_exec_ : body_exec_;
    if (res_slot < 0) return false;

    // 输入槽：embedding 行广播到 hc 个残差流
    {
        std::vector<float> row((size_t)H);
        dequant_row(embed_, token, row.data());
        float* res = g.pool().ptr(res_slot);
        // 流块布局：流 s 占 [s*H, (s+1)*H)
        for (int s2 = 0; s2 < hc; ++s2)
            std::memcpy(res + (size_t)s2 * H, row.data(),
                        sizeof(float) * (size_t)H);
    }
    if (emb_slot >= 0) fill_ple_emb(token, pos, g.pool().ptr(emb_slot));

    ensure_rope(pos);
    if (c.indexer_head_dim > 0) ensure_idx_rope(pos);

    ExecContext ctx;
    ctx.token        = token;
    ctx.pos          = pos;
    ctx.rope_cos     = rope_.cos();
    ctx.rope_sin     = rope_.sin();
    idx_rope_pair_ = {idx_rope_.cos(), idx_rope_.sin()};
    ctx.logits     = logits;
    ctx.vocab_size = c.vocab_size;

    graph_dev_failed_ = false;
    if (!g.execute(*exec, ctx)) return false;
    if (graph_dev_failed_) {
        graph_dev_failed_ = false;
        LHM_ERROR("qwen4: 图 kernel 执行失败（后端 {}）", (int)host_kind_);
        return false;
    }
    if (!logits && out) {
        std::memcpy(out, g.pool().ptr(body_out_slot_),
                    sizeof(float) * (size_t)H);
    }
    return true;
}

std::vector<float> Qwen4::forward(const std::vector<int>& tokens, int pos) {
    // 唯一执行路径：前缀 token 走 body 图（只推进状态），最后一个
    // token 走 decode 图算 logits。
    const ModelConfig& c = cfg_;
    // 批量 prefill：前缀 token 按组走批量层栈图（投影走 Gemm，Metal 可走
    // half-MMA 快速路径摊薄权重读取），末 token 仍走 decode 图算 logits。
    // 前缀 < 8 token / 位置越界时走原逐 token 路径；批量图建图失败整段
    // 回退逐 token，不推进任何状态。
    constexpr size_t kBatchMinPrefix = 8;
    if (batch_exec_ && pos >= 0 && tokens.size() > kBatchMinPrefix) {
        const int n = (int)tokens.size();
        bool in_range = true;
        for (int i = 0; i < n; ++i) {
            const int tok = tokens[(size_t)i];
            if (tok < 0 || tok >= c.vocab_size || pos + i >= c.max_ctx) {
                in_range = false;
                break;
            }
        }
        if (in_range) {
            const int prefix = n - 1;
            if (build_batch_graph(std::min(kBatchMax, prefix))) {
                for (int t0 = 0; t0 < prefix; t0 += kBatchMax) {
                    const int m = std::min(kBatchMax, prefix - t0);
                    if (!graph_forward_batch(tokens, t0, m, pos + t0)) {
                        LHM_ERROR("qwen4::forward: 批量 prefill 失败 @pos {}",
                                  pos + t0);
                        return {};
                    }
                }
                std::vector<float> out((size_t)c.vocab_size);
                if (!graph_forward(tokens.back(), pos + n - 1, out.data(),
                                   nullptr)) {
                    LHM_ERROR("qwen4::forward: token {} @pos {} 图执行失败",
                              tokens.back(), pos + n - 1);
                    return {};
                }
                return out;
            }
        }
    }
    return forward_tokens(tokens, pos, "qwen4",
                          [&](int tok, int p, float* out) {
                              return graph_forward(tok, p, out, nullptr);
                          });
}

Qwen4::~Qwen4() = default;

// ---------------------------------------------------------------------------
// 状态管理（快照 / 回退 / 清零）
// ---------------------------------------------------------------------------
void Qwen4::save_state() {
    for (size_t li = 0; li < layers_.size(); ++li) {
        Snapshot& s = snap_[li];
        if (!layers_[li].full_attn) {
            s.dn_state = layers_[li].dn.state;
            s.dn_conv  = layers_[li].dn.conv_hist;
        }
        if (layers_[li].is_ple) s.ple_conv = layers_[li].ple.conv_hist;
    }
}

void Qwen4::restore_state(int accepted) {
    (void)accepted;   // 无投机路径：恢复最近一次快照
    for (size_t li = 0; li < layers_.size(); ++li) {
        Snapshot& s = snap_[li];
        if (!layers_[li].full_attn) {
            layers_[li].dn.state    = std::move(s.dn_state);
            layers_[li].dn.conv_hist = std::move(s.dn_conv);
        }
        if (layers_[li].is_ple)
            layers_[li].ple.conv_hist = std::move(s.ple_conv);
    }
}

void Qwen4::reset_state() {
    for (auto& L : layers_) {
        if (!L.full_attn) {
            std::fill(L.dn.state.begin(), L.dn.state.end(), 0.f);
            std::fill(L.dn.conv_hist.begin(), L.dn.conv_hist.end(), 0.f);
        }
        if (L.is_ple)
            std::fill(L.ple.conv_hist.begin(), L.ple.conv_hist.end(), 0.f);
    }
    std::fill(tok_hist_.begin(), tok_hist_.end(), -1);
}

int64_t Qwen4::runtime_memory() const {
    const auto bytes = [](const auto& v) {
        return (int64_t)v.size() * (int64_t)sizeof(float);
    };
    int64_t total = 0;
    for (const auto& L : layers_) {
        if (L.full_attn) {
            total += bytes(L.fa.k_cache) + bytes(L.fa.v_cache) +
                     bytes(L.fa.idx_k_cache) + bytes(L.fa.q_norm) +
                     bytes(L.fa.k_norm) + bytes(L.fa.index_q_norm) +
                     bytes(L.fa.index_k_norm);
        } else {
            total += bytes(L.dn.state) + bytes(L.dn.conv_hist) +
                     bytes(L.dn.conv_w) + bytes(L.dn.gnorm) +
                     bytes(L.dn.a_log) + bytes(L.dn.dt_bias) +
                     bytes(L.dn.perm) / 4;
        }
        if (L.is_ple) total += bytes(L.ple.conv_hist) + bytes(L.ple.conv_w);
        total += bytes(L.hc_attn.norm) + bytes(L.hc_ffn.norm);
    }
    total += bytes(hc_head_.norm);
    // 激活缓冲由计算图 MemoryPlane 承担：按各图的槽位总量计入。
    const auto graph_bytes = [](const ComputeGraph& g) -> int64_t {
        return (int64_t)g.pool().total_elems() * (int64_t)sizeof(float);
    };
    total += graph_bytes(body_graph_) + graph_bytes(decode_graph_) +
             graph_bytes(batch_graph_) + bytes(batch_rope_) +
             bytes(batch_idx_rope_);
    return total;
}

int64_t Qwen4::ctx_kv_bytes_per_token(const ModelConfig& c) const {
    if (c.n_layers <= 0 || c.lin_attn_interval <= 0 ||
        c.n_kv_heads <= 0 || c.head_dim <= 0)
        return 0;
    const int64_t n_full = c.n_layers / c.lin_attn_interval;
    if (n_full <= 0) return 0;
    int64_t per = n_full * 2 * (int64_t)c.n_kv_heads * (int64_t)c.head_dim *
                  (int64_t)sizeof(float);
    // indexer key cache 按 full-attn 层数上界估计（加载期才知道哪些层有）
    if (c.indexer_n_heads > 0 && c.indexer_head_dim > 0)
        per += n_full * (int64_t)c.indexer_head_dim * (int64_t)sizeof(float);
    return per;
}

// ---------------------------------------------------------------------------
// RoPE 缓存
// ---------------------------------------------------------------------------
void Qwen4::ensure_rope(int p) {
    const ModelConfig& c = cfg_;
    const int rot_dim = std::max(8, (int)(c.head_dim * c.rot_factor)) & ~7;
    const int half    = std::min(rot_dim / 2, c.head_dim / 2);
    rope_.configure(half, rot_dim, (float)c.rope_theta);
    rope_.ensure(p);
}

void Qwen4::ensure_idx_rope(int p) {
    const ModelConfig& c = cfg_;
    const int idm = c.indexer_head_dim;
    idx_rope_.configure(idm / 2, idm, (float)c.rope_theta);
    idx_rope_.ensure(p);
}

// ---------------------------------------------------------------------------
// chat 模板（官方 models/templates/Qwen4-35B-A3B.jinja 简化版）
//   system: "Reasoning effort is set to high."，assistant 预填 ""。
//   官方模板未指定 enable_thinking 时默认 effort=high（开思考）；而
//   effort=off + "" 预填下该模型会退化成长串自言自语且难以收敛
//   （max_tokens 内不发 EOS），因此这里始终按官方默认 high 发送；
//   -think 仅决定是否原样输出思考段（见 create_stream_filter）。
// ---------------------------------------------------------------------------
std::string Qwen4::build_chat_prompt(const std::string& user_text) const {
    std::string p = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n";
    p += "<|im_start|>user\n";
    p += user_text;
    p += "<|im_end|>\n<|im_start|>assistant\n" + std::string("<") + "think" + ">";
    return p;
}

std::unique_ptr<Model::StreamFilter>
Qwen4::create_stream_filter() const {
    if (think_on_) return Model::create_stream_filter();
    // prompt 已预填 think 开标签，输出从 think 段内开始
    return Model::make_think_tag_filter(true);
}

} // namespace lhm
