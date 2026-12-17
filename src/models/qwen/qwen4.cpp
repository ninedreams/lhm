// Qwen4 模型实现（Qwen3.8-Flash-Next，llama.cpp arch "qwen4exp"）。
//
// 数值语义对齐 llama.cpp src/models/qwen4exp.cpp（超连接 / Gated
// DeltaNet / QSA lightning indexer / PLE / MoE），按 lhm 约定适配：
//   - 权重零拷贝 WMat（find_wmat）+ ModelBase::wgemv 家族；
//   - RMSNorm 语义：层 norm / q_norm / k_norm / hyper-connection
//     grouped norm 为 Gemma 式 (1+w)（rmsnorm_eps 内置 +1）；
//     deltanet 的 gnorm 与 PLE/indexer norm 由本文件在加载/使用处
//     显式处理（见各函数注释）；
//   - 本阶段为 CPU host 直算（eager）路径：不走计算图/CUDA/Metal/
//     投机解码。权到位后按 docs/qwen4_verify_checklist.md 验证，
//     验证通过后再移植图执行链。
//
// 盲写风险标记（VERIFY-*）：语义按 llama.cpp 参考实现重建，但本机无
// Qwen4 权重可对拍；权重到位后必须逐条核对（详见 checklist 文档）。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>

#include "common/log.h"
#include "models/ops/ops.h"
#include "src/models/qwen/qwen4.h"

namespace lhm {

// ---------------------------------------------------------------------------
// 权重查找辅助：多候选名（HF 命名随版本漂移）
// ---------------------------------------------------------------------------
ModelBase::WMat Qwen4::find_any(const LmfReader& lmf,
                                std::initializer_list<const char*> names) const {
    WMat w;
    for (const char* n : names) {
        w = find_wmat(lmf, n);
        if (w.rows != 0) return w;
    }
    return w;
}

bool Qwen4::load_f32vec_any(const LmfReader& lmf,
                            std::initializer_list<const char*> names,
                            std::vector<float>& out) const {
    for (const char* n : names)
        if (load_f32vec(lmf, n, out)) return true;
    return false;
}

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

// 3D 专家张量（n_expert, 2ffn, H）压平为 (n_expert*2ffn, H) 的 WMat：
// 行主序连续，专家 e 的行段 [e*rows_per, (e+1)*rows_per)。
static ModelBase::WMat find_wmat_flat(const LmfReader& lmf,
                                      const std::string& name) {
    ModelBase::WMat w;
    for (const auto& t : lmf.tensors()) {
        if (t.name != name) continue;
        if (t.dims.size() != 2 && t.dims.size() != 3) return w;
        const int64_t rows =
            t.dims.size() == 3 ? t.dims[0] * t.dims[1] : t.dims[0];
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

// WMat 行切片（同 cols）：按 dtype 计算字节偏移（块量化按元素数）。
static ModelBase::WMat slice_rows(const ModelBase::WMat& w, int64_t row0,
                                  int64_t nrows) {
    ModelBase::WMat s = w;
    const int64_t start = row0 * w.cols;
    const int64_t nb    = (int64_t)lmf_tensor_nbytes(w.dtype, (uint64_t)start);
    s.data = w.data + nb;
    s.rows = nrows;
    return s;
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
    if (lmf.get_int("model.attention_indexer_top_k", v))
        c.indexer_top_k = (int)v;

    // MoE（0 = dense）
    if (lmf.get_int("model.num_experts", v)) c.n_experts = (int)v;
    if (lmf.get_int("model.moe_num_experts", v)) c.n_experts = (int)v;
    if (lmf.get_int("model.num_experts_per_tok", v))
        c.n_experts_per_tok = (int)v;
    if (lmf.get_int("model.moe_intermediate_size", v))
        c.moe_intermediate_size = (int)v;
    if (lmf.get_int("model.shared_expert_intermediate_size", v))
        c.shared_expert_intermediate_size = (int)v;
    if (lmf.get_float("model.moe_expert_weights_scale", d)) {
        // 预留：专家输出整体缩放（llama.cpp expert_weights_scale，
        // Qwen 家族默认 1.0 不落盘）。当前不使用。
    }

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
        LHM_WARN("qwen4: 缺 hyper_connection_low_rank，按 hidden/2 推导");
        c.hc_low_rank = std::max(1, c.hidden_size / 2);
    }
    return c;
}

// ---------------------------------------------------------------------------
// init
// ---------------------------------------------------------------------------
bool Qwen4::init(const ModelConfig& cfg, duma::Context& ctx) {
    (void)ctx;   // CPU eager 路径不创建设备张量
    cfg_ = cfg;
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

    // scratch（按最大宽度一次分配，跨 token 复用）
    const int hc  = c.hc_mult;
    const int H   = c.hidden_size;
    buf_x_.assign((size_t)H, 0.f);
    buf_res_.assign((size_t)H * hc, 0.f);
    buf_mixed_.assign((size_t)H, 0.f);
    buf_block_.assign((size_t)H, 0.f);
    buf_xn_.assign((size_t)H * hc, 0.f);
    buf_gate_.assign((size_t)H * hc, 0.f);
    buf_emb_.assign((size_t)H * hc, 0.f);   // PLE gather 最大宽度

    LHM_INFO("qwen4::init: layers={} hidden={} hc={} low_rank={} "
             "linear(v={} k={} dk={} dv={}) indexer(heads={} dim={} topk={}) "
             "experts={}/{}", c.n_layers, H, hc, c.hc_low_rank, nv, nk, dk,
             dv, c.indexer_n_heads, c.indexer_head_dim, c.indexer_top_k,
             c.n_experts, c.n_experts_per_tok);
    return true;
}

// ---------------------------------------------------------------------------
// load_weights
// ---------------------------------------------------------------------------
bool Qwen4::load_weights(const LmfReader& lmf) {
    const ModelConfig& c = cfg_;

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
    if (!load_f32vec(lmf, p + "hc_norm", h.norm) ||
        (int)h.norm.size() != H * hc) {
        LHM_ERROR("qwen4: {}hc_norm 缺失或形状不符 (got {} want {})", p,
                  h.norm.size(), (size_t)H * hc);
        return false;
    }
    h.down = find_wmat(lmf, p + "input_mix_weight_down");
    h.up   = find_wmat(lmf, p + "input_mix_weight_up");
    h.inject = find_wmat(lmf, p + "block_inject_weight");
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
    M.gate_up_exps = find_wmat_flat(lmf, p + "mlp.experts.gate_up_proj.weight");
    if (M.gate_up_exps.rows != 0) {
        M.gate_exps = find_wmat_flat(lmf, p + "mlp.experts.gate_proj.weight");
        M.up_exps   = find_wmat_flat(lmf, p + "mlp.experts.up_proj.weight");
        if (M.gate_exps.rows != 0) {
            LHM_ERROR("qwen4: {} 同时存在 fused 与分离专家权重", p);
            return false;
        }
    } else {
        M.gate_exps = find_wmat_flat(lmf, p + "mlp.experts.gate_proj.weight");
        M.up_exps   = find_wmat_flat(lmf, p + "mlp.experts.up_proj.weight");
        if (M.gate_exps.rows == 0) {
            LHM_ERROR("qwen4: {} 专家权重缺失（无 gate_up_proj 也无 "
                      "gate/up_proj）", p);
            return false;
        }
    }
    M.down_exps = find_wmat_flat(lmf, p + "mlp.experts.down_proj.weight");
    const int64_t rows_per =
        M.gate_up_exps.rows != 0
            ? M.gate_up_exps.rows / c.n_experts
            : M.gate_exps.rows / c.n_experts;
    if (rows_per <= 0 || M.down_exps.rows % c.n_experts != 0 ||
        M.down_exps.rows / c.n_experts * 2 != rows_per) {
        LHM_ERROR("qwen4: {} 专家形状不一致 (gate_up={} gate={} down={})",
                  p, M.gate_up_exps.rows, M.gate_exps.rows, M.down_exps.rows);
        return false;
    }
    // shared expert（fused 或分离）
    M.sh_gate_up = find_wmat_flat(lmf, p + "mlp.shared_expert.gate_up_proj.weight");
    if (M.sh_gate_up.rows == 0) {
        M.sh_gate = find_wmat_flat(lmf, p + "mlp.shared_expert.gate_proj.weight");
        M.sh_up   = find_wmat_flat(lmf, p + "mlp.shared_expert.up_proj.weight");
    }
    M.sh_down = find_wmat_flat(lmf, p + "mlp.shared_expert.down_proj.weight");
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
    ple_embd_ = find_wmat(lmf, "ple_embedding.ngram_embedding.weight");
    if (ple_embd_.rows == 0)
        ple_embd_ = find_wmat(lmf, "ple_embedding.ngram_embedding");
    const bool has_table = ple_embd_.rows != 0;
    const bool has_const =
        load_i64vec(lmf, "ple_embedding.layer_multipliers",
                    ple_multipliers_) &&
        load_i64vec(lmf, "ple_embedding.ngram_heads_offsets",
                    ple_head_offsets_) &&
        load_i64vec(lmf, "ple_embedding.ngram_heads_vocab_sizes",
                    ple_head_vocab_sizes_);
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
        }
    }
}

// ---------------------------------------------------------------------------
// 前向：hyper-connection
// ---------------------------------------------------------------------------
// hc_mix：grouped RMSNorm（逐流，(1+w) gamma）+ 低秩 down/up 门控混合。
//   res (H*hc)：流 s 的 hidden 段为 res[i*hc + s]（gamma 同布局）。
//   mixed (H)：所有流 sigmoid 门控后的均值（llama.cpp hc_mixed）。
//   inject_w (hc)：scatter 权重 2*sigmoid(inject)。
void Qwen4::hc_mix(const HyperConn& h, const float* res, float* mixed,
                   float* inject_w) const {
    const ModelConfig& c = cfg_;
    const int H  = c.hidden_size;
    const int hc = c.hc_mult;
    const float inv_hc = 1.f / (float)hc;
    const float eps = (float)c.rms_eps;

    // xn = rmsnorm(res) * (1 + w)，布局 (H, hc)
    float* xn = buf_xn_.data();
    duma::ref::rmsnorm_eps(res, h.norm.data(), (int64_t)H * hc, eps, xn);

    // lo = silu(down @ xn * 1/hc)；gate = up @ lo
    std::vector<float>& lo = buf_lo_;
    lo.assign((size_t)c.hc_low_rank, 0.f);
    wgemv(h.down, xn, lo.data());
    for (auto& v : lo) v = v * inv_hc;
    for (auto& v : lo) v = duma::ref::silu(v);
    float* gate = buf_gate_.data();
    wgemv(h.up, lo.data(), gate);

    // mixed = mean_s( xn * sigmoid(gate) )
    for (int i = 0; i < H; ++i) {
        float acc = 0.f;
        const float* xns = xn + (size_t)i * hc;
        const float* gs  = gate + (size_t)i * hc;
        for (int s = 0; s < hc; ++s)
            acc += xns[s] / (1.f + std::exp(-gs[s]));
        mixed[i] = acc * inv_hc;
    }
    // scatter 权重（有 inject 的模块；head mixer 传 nullptr）
    if (inject_w != nullptr && h.has_inject) {
        std::vector<float>& inj = buf_inject_;
        inj.assign((size_t)hc, 0.f);
        wgemv(h.inject, xn, inj.data());
        for (int s = 0; s < hc; ++s)
            inject_w[s] = 2.f / (1.f + std::exp(-inj[s] * inv_hc));
    } else if (inject_w != nullptr) {
        for (int s = 0; s < hc; ++s) inject_w[s] = 2.f * 0.5f;   // 无 inject：残差
    }
}

// res[i*hc+s] += block[i] * inject_w[s]（in-place）
void Qwen4::hc_combine(float* res, const float* block,
                       const float* inject_w) const {
    const int H  = cfg_.hidden_size;
    const int hc = cfg_.hc_mult;
    for (int i = 0; i < H; ++i) {
        float* rs = res + (size_t)i * hc;
        const float b = block[i];
        for (int s = 0; s < hc; ++s) rs[s] += b * inject_w[s];
    }
}

// ---------------------------------------------------------------------------
// 前向：full attention（含 QSA / 稠密两条路径）
// ---------------------------------------------------------------------------
// VERIFY-2：[q|gate] 每 head 交织（同 Qwen3.5）；partial RoPE；
// 输出门 sigmoid；QSA 选 cell 语义按 llama.cpp
// (llm_graph_input_kpool + build_qsa_sel) 重建。
void Qwen4::full_attn_step(int li, const float* x, int pos, float* out) {
    const ModelConfig& c = cfg_;
    auto& A = layers_[(size_t)li].fa;
    const int NH = c.n_heads, NK = c.n_kv_heads, HD = c.head_dim;
    const int rot_dim = std::max(8, (int)(HD * c.rot_factor)) & ~7;
    const int half    = std::min(rot_dim / 2, HD / 2);
    const float scale = 1.f / std::sqrt((float)HD);
    const float eps   = (float)c.rms_eps;

    // 投影（q 含每 head [q|gate]）
    std::vector<float>& q2 = buf_attn_q2_;
    std::vector<float>& kb = buf_attn_k_;
    std::vector<float>& vb = buf_attn_v_;
    q2.assign((size_t)NH * 2 * HD, 0.f);
    kb.assign((size_t)NK * HD, 0.f);
    vb.assign((size_t)NK * HD, 0.f);
    wgemv(A.q_proj, x, q2.data());
    wgemv(A.k_proj, x, kb.data());
    wgemv(A.v_proj, x, vb.data());

    ensure_rope(pos);
    // per-head norm + rope；KV cache 写入
    for (int h = 0; h < NH; ++h) {
        float* qh = q2.data() + (size_t)h * 2 * HD;
        duma::ref::rmsnorm_eps(qh, A.q_norm.data(), HD, eps, qh);
        ops::rope_apply(qh, HD, half, rope_cos_.data(), rope_sin_.data());
    }
    for (int h = 0; h < NK; ++h) {
        float* kh = kb.data() + (size_t)h * HD;
        duma::ref::rmsnorm_eps(kh, A.k_norm.data(), HD, eps, kh);
        ops::rope_apply(kh, HD, half, rope_cos_.data(), rope_sin_.data());
    }
    if (pos >= c.max_ctx) {
        LHM_ERROR("qwen4: pos {} 超出 max_ctx {}", pos, c.max_ctx);
        std::fill(out, out + c.hidden_size, 0.f);
        return;
    }
    std::memcpy(A.k_cache.data() + (size_t)pos * NK * HD, kb.data(),
                (size_t)NK * HD * sizeof(float));
    std::memcpy(A.v_cache.data() + (size_t)pos * NK * HD, vb.data(),
                (size_t)NK * HD * sizeof(float));

    // ---- QSA：lightning indexer 选 cell --------------------------------
    const int ratio = A.compress_ratio;
    int n_cells = pos + 1;   // 可见 cell 数（含当前）
    std::vector<int> sel;
    if (ratio > 1 && A.index_qk_proj.rows != 0 && c.indexer_top_k > 0) {
        qsa_select(A, x, pos, ratio, n_cells, sel);
    }

    // ---- 注意力打分（逐 query head）-----------------------------------
    std::vector<float>& attn_o = buf_attn_o_;
    attn_o.assign((size_t)NH * HD, 0.f);
    std::vector<float>& scores = buf_scores_;
    const int gqa = NH / NK;
    for (int h = 0; h < NH; ++h) {
        const float* qh = q2.data() + (size_t)h * 2 * HD;
        const int kvh = h / gqa;
        const float* kc = A.k_cache.data();
        const float* vc = A.v_cache.data();
        float* oh = attn_o.data() + (size_t)h * HD;
        if (!sel.empty()) {
            // QSA：只对选中 cell 打分
            scores.assign(sel.size(), 0.f);
            float mx = -1e30f;
            for (size_t j = 0; j < sel.size(); ++j) {
                const float* k =
                    kc + (size_t)sel[j] * NK * HD + (size_t)kvh * HD;
                const float s = dot_f32(qh, k, HD) * scale;
                scores[j] = s;
                mx = std::max(mx, s);
            }
            float sum = 0.f;
            for (auto& s : scores) {
                s = std::exp(s - mx);
                sum += s;
            }
            const float inv = 1.f / sum;
            for (size_t j = 0; j < sel.size(); ++j) {
                const float* v =
                    vc + (size_t)sel[j] * NK * HD + (size_t)kvh * HD;
                const float w = scores[j] * inv;
                for (int d = 0; d < HD; ++d) oh[d] += w * v[d];
            }
        } else {
            // 稠密因果注意力
            scores.assign((size_t)n_cells, 0.f);
            float mx = -1e30f;
            for (int t = 0; t < n_cells; ++t) {
                const float* k =
                    kc + (size_t)t * NK * HD + (size_t)kvh * HD;
                const float s = dot_f32(qh, k, HD) * scale;
                scores[(size_t)t] = s;
                mx = std::max(mx, s);
            }
            float sum = 0.f;
            for (int t = 0; t < n_cells; ++t) {
                scores[(size_t)t] = std::exp(scores[(size_t)t] - mx);
                sum += scores[(size_t)t];
            }
            const float inv = 1.f / sum;
            for (int t = 0; t < n_cells; ++t) {
                const float* v =
                    vc + (size_t)t * NK * HD + (size_t)kvh * HD;
                const float w = scores[(size_t)t] * inv;
                for (int d = 0; d < HD; ++d) oh[d] += w * v[d];
            }
        }
        // 输出门：attn_out *= sigmoid(gate)
        const float* gh = q2.data() + (size_t)h * 2 * HD + HD;
        float gm = 1.f;
        for (int d = 0; d < HD; ++d) gm = 1.f / (1.f + std::exp(-gh[d]));
        (void)gm;
        for (int d = 0; d < HD; ++d)
            oh[d] /= 1.f + std::exp(-gh[d]);
    }
    wgemv(A.o_proj, attn_o.data(), out);
}

// QSA cell 选择：indexer 打分 → 块池化 top-k → 选中 cell 列表。
// VERIFY-3：pooled key = 块内成员 key 均值；score = (1/sqrt(idx_dim)) *
// Σ_h relu(q_h · pooled)；top-k 按 indexer_top_k/ratio 个完整块，另保
// 留不完整尾部块的所有 cell。
void Qwen4::qsa_select(FullAttn& A, const float* x, int pos, int ratio,
                       int n_cells, std::vector<int>& sel) {
    const ModelConfig& c = cfg_;
    const int nih = c.indexer_n_heads;
    const int idm = c.indexer_head_dim;
    const int half = idm / 2;

    // indexer q/k 投影（q 头数 × dim + k dim 一体）
    std::vector<float>& ikbuf = buf_idx_;
    ikbuf.assign((size_t)nih * idm + idm, 0.f);
    wgemv(A.index_qk_proj, x, ikbuf.data());

    ensure_idx_rope(pos);
    // q heads：norm(+1 已并入权重) + rope
    for (int h = 0; h < nih; ++h) {
        float* qh = ikbuf.data() + (size_t)h * idm;
        duma::ref::rmsnorm_eps(qh, A.index_q_norm.data(), idm,
                               (float)c.rms_eps, qh);
        ops::rope_apply(qh, idm, half, idx_cos_.data(), idx_sin_.data());
    }
    float* ik = ikbuf.data() + (size_t)nih * idm;
    duma::ref::rmsnorm_eps(ik, A.index_k_norm.data(), idm,
                           (float)c.rms_eps, ik);
    ops::rope_apply(ik, idm, half, idx_cos_.data(), idx_sin_.data());
    std::memcpy(A.idx_k_cache.data() + (size_t)pos * idm, ik,
                (size_t)idm * sizeof(float));

    const int n_pool = n_cells / ratio;   // 完整块数
    if (n_pool <= 0) {
        for (int t = 0; t < n_cells; ++t) sel.push_back(t);
        return;
    }
    // 块打分（pooled key = 成员均值）
    std::vector<float>& pool = buf_pool_;
    pool.assign((size_t)nih * idm, 0.f);
    std::vector<float>& pscore = buf_pscore_;
    pscore.assign((size_t)n_pool, 0.f);
    const float qscale = 1.f / std::sqrt((float)idm);
    for (int b = 0; b < n_pool; ++b) {
        std::fill(pool.begin(), pool.end(), 0.f);
        for (int m = 0; m < ratio; ++m) {
            const float* k = A.idx_k_cache.data() +
                             (size_t)(b * ratio + m) * idm;
            for (int i = 0; i < nih * idm; ++i) pool[(size_t)i] += k[i % idm];
        }
        const float inv = 1.f / (float)ratio;
        float s = 0.f;
        for (int h = 0; h < nih; ++h) {
            const float* qh = ikbuf.data() + (size_t)h * idm;
            // 块内第 m 个成员贡献自己的 key（均值池化后逐头点积）
            float dot = 0.f;
            for (int m = 0; m < ratio; ++m) {
                const float* k = A.idx_k_cache.data() +
                                 (size_t)(b * ratio + m) * idm;
                const float d = dot_f32(qh, k, idm);
                dot += d > 0.f ? d : 0.f;   // lightning: relu
            }
            s += qscale * dot * inv;
        }
        pscore[(size_t)b] = s;
    }
    // top-k 块选择（k = top_k / ratio，上限 n_pool）
    const int k_blocks =
        std::min(n_pool, std::max(1, c.indexer_top_k / ratio));
    std::vector<int> order((size_t)n_pool);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + k_blocks, order.end(),
                      [&](int a, int b) {
                          return pscore[(size_t)a] > pscore[(size_t)b];
                      });
    sel.clear();
    for (int j = 0; j < k_blocks; ++j) {
        const int b = order[(size_t)j];
        for (int m = 0; m < ratio; ++m) sel.push_back(b * ratio + m);
    }
    // 不完整尾部块：所有剩余 cell 全保留（cache 序保尾）
    for (int t = n_pool * ratio; t < n_cells; ++t) sel.push_back(t);
    std::sort(sel.begin(), sel.end());
}

// ---------------------------------------------------------------------------
// 前向：Gated DeltaNet（Qwen4：sigmoid z 门）
// ---------------------------------------------------------------------------
void Qwen4::deltanet_step(int li, const float* x, float* out) {
    const ModelConfig& c = cfg_;
    auto& D = layers_[(size_t)li].dn;
    const int nk = c.lin_num_k_heads, nv = c.lin_num_v_heads;
    const int dk = c.lin_key_dim, dv = c.lin_value_dim;
    const int rep = nv / nk;
    const int C   = 2 * nk * dk + nv * dv;
    const int kw  = c.lin_conv_kernel;

    // ---- qkv / z 投影（交织布局走 perm 逐行 dot；分组布局直接 wgemv）--
    std::vector<float>& qkv = buf_dn_qkv_;
    std::vector<float>& z   = buf_dn_z_;
    qkv.assign((size_t)C, 0.f);
    z.assign((size_t)nv * dv, 0.f);
    if (D.interleaved) {
        // perm 逐通道 dot（与 wgemv 同 FLOPs；行号间接寻址）
        const int total = C + nv * dv;
        parallel_for(total, 512, [&](int64_t i0, int64_t i1) {
            std::vector<float> row((size_t)c.hidden_size);
            for (int64_t i = i0; i < i1; ++i) {
                const int32_t r = D.perm[(size_t)i];
                dequant_row(D.qkvz, r, row.data());
                const float v = dot_f32(row.data(), x, c.hidden_size);
                if (i < C) qkv[(size_t)i] = v;
                else       z[(size_t)(i - C)] = v;
            }
        });
    } else {
        wgemv(D.qkv, x, qkv.data());
        wgemv(D.z, x, z.data());
    }

    // ---- beta / alpha -------------------------------------------------
    std::vector<float>& ba = buf_dn_ba_;
    ba.assign((size_t)2 * nv, 0.f);
    if (D.ba.rows != 0) {
        wgemv(D.ba, x, ba.data());
    } else {
        wgemv(D.b_sep, x, ba.data());
        wgemv(D.a_sep, x, ba.data() + nv);
    }

    // ---- 深度可分离因果卷积 + silu（更新 conv_hist）--------------------
    {
        std::vector<float> cur(qkv);
        const int hist_rows = kw - 1;
        float* hist = D.conv_hist.data();
        for (int ch = 0; ch < C; ++ch) {
            float acc = 0.f;
            for (int j = 0; j < hist_rows; ++j)
                acc += D.conv_w[(size_t)ch * kw + j] *
                       hist[(size_t)j * C + ch];
            acc += D.conv_w[(size_t)ch * kw + kw - 1] * cur[(size_t)ch];
            qkv[(size_t)ch] = duma::ref::silu(acc);
        }
        for (int j = 0; j + 1 < hist_rows; ++j)
            std::memcpy(hist + (size_t)j * C, hist + (size_t)(j + 1) * C,
                        (size_t)C * sizeof(float));
        if (hist_rows > 0)
            std::memcpy(hist + (size_t)(hist_rows - 1) * C, cur.data(),
                        (size_t)C * sizeof(float));
    }

    // ---- 每 v-head 一步递推（同 qwen35，z 门改 sigmoid）----------------
    // VERIFY-4：Qwen4 z 门 = sigmoid（llama.cpp qwen4exp build_norm_gated
    // 注释：与 Qwen3.5 GDN 的唯一数值差异）；beta/alpha 行序 [beta|alpha]。
    const float* q = qkv.data();
    const float* k = qkv.data() + (size_t)nk * dk;
    const float* v = qkv.data() + (size_t)2 * nk * dk;
    float* S = D.state.data();
    std::vector<float>& obuf = buf_dn_out_;
    obuf.assign((size_t)nv * dv, 0.f);
    const float qscale = 1.f / std::sqrt((float)dk);

    parallel_for(nv, 1, [&](int64_t i0, int64_t i1) {
        std::vector<float> qh((size_t)dk), kh((size_t)dk), u((size_t)dv),
            oh((size_t)dv);
        for (int64_t ii = i0; ii < i1; ++ii) {
            const int i = (int)ii;
            const int khid = i / rep;
            duma::ref::l2norm_row(q + (size_t)khid * dk, dk, qh.data());
            duma::ref::l2norm_row(k + (size_t)khid * dk, dk, kh.data());
            for (int d = 0; d < dk; ++d) qh[(size_t)d] *= qscale;

            const float beta =
                1.f / (1.f + std::exp(-ba[(size_t)i]));
            const float g =
                -std::exp(D.a_log[(size_t)i]) *
                duma::ref::softplus(ba[(size_t)nv + i] +
                                    D.dt_bias[(size_t)i]);
            float* Si = S + (size_t)i * dk * dv;
            const float* vi = v + (size_t)i * dv;
            const float decay = std::exp(g);
            for (int e = 0; e < dk; ++e) {
                float* row = Si + (size_t)e * dv;
                for (int d = 0; d < dv; ++d) row[(size_t)d] *= decay;
            }
            for (int d = 0; d < dv; ++d) {
                float acc = 0.f;
                for (int e = 0; e < dk; ++e)
                    acc += Si[(size_t)e * dv + d] * kh[(size_t)e];
                u[(size_t)d] = (vi[(size_t)d] - acc) * beta;
            }
            for (int e = 0; e < dk; ++e) {
                float* row = Si + (size_t)e * dv;
                const float ke = kh[(size_t)e];
                for (int d = 0; d < dv; ++d)
                    row[(size_t)d] += ke * u[(size_t)d];
            }
            for (int d = 0; d < dv; ++d) {
                float acc = 0.f;
                for (int e = 0; e < dk; ++e)
                    acc += Si[(size_t)e * dv + d] * qh[(size_t)e];
                oh[(size_t)d] = acc;
            }
            // gated rmsnorm：rmsnorm(o)*gnorm，再乘 sigmoid(z)
            duma::ref::rmsnorm_gated(oh.data(), D.gnorm.data(), dv,
                                     (float)c.rms_eps, oh.data());
            const float zm =
                1.f / (1.f + std::exp(-z[(size_t)i * dv + 0]));
            (void)zm;
            for (int d = 0; d < dv; ++d)
                obuf[(size_t)i * dv + d] =
                    oh[(size_t)d] /
                    (1.f + std::exp(-z[(size_t)i * dv + d]));
        }
    });
    wgemv(D.out_proj, obuf.data(), out);
}

// ---------------------------------------------------------------------------
// 前向：PLE（单层 n-gram 哈希嵌入替换残差流）
// ---------------------------------------------------------------------------
// VERIFY-5：哈希语义按 llama.cpp llm_graph_input_qwen4exp_ple 重建：
//   n ∈ [2, ngram]，hash_n = Σ_{j<n} ctx[j]*multipliers[j] (u64 wrap)；
//   每个 n 组 per_gram 个头，行 = head_offsets[h] + hash % vocab_sizes[h]；
//   ctx[0]=当前 token；ctx[j>0] 为前 j 个 token（EOS 截断）。
void Qwen4::ple_step(int li, int token, int pos, const float* res_hc,
                     float* out) {
    const ModelConfig& c = cfg_;
    auto& L = layers_[(size_t)li];
    auto& P = L.ple;
    const int H  = c.hidden_size;
    const int hc = c.hc_mult;
    const int eos = c.eos_token_id_hint;

    // ---- n-gram 哈希取行 -----------------------------------------------
    const int ngram = ple_ngram_;
    const int per_gram = ple_per_gram_;
    const int n_heads = (ngram - 1) * per_gram;
    // 表布局 (n_rows, head_dim)：行为哈希行号，列为嵌入维度
    const int head_dim = (int)ple_embd_.cols;
    std::vector<float>& emb = buf_emb_;
    emb.assign((size_t)n_heads * head_dim, 0.f);
    {
        int64_t ctx[8];   // LLAMA_MAX_PLE_NGRAM = 8
        ctx[0] = token;
        bool cut = false;
        for (int s = 1; s < ngram; ++s) {
            const int tpos = pos - s;
            const int64_t t = (!cut && tpos >= 0)
                                  ? tok_hist_[(size_t)tpos]
                                  : (int64_t)eos;
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? (int64_t)eos : t;
        }
        std::vector<float> row((size_t)head_dim);
        for (int n = 2; n <= ngram; ++n) {
            uint64_t hash = 0;
            for (int j = 0; j < n; ++j)
                hash += (uint64_t)ctx[j] *
                        (uint64_t)ple_multipliers_[(size_t)j];
            for (int h = 0; h < per_gram; ++h) {
                const int hi = (n - 2) * per_gram + h;
                const uint64_t vocab =
                    (uint64_t)ple_head_vocab_sizes_[(size_t)hi];
                const int64_t rowidx =
                    ple_head_offsets_[(size_t)hi] +
                    (int64_t)(hash % (vocab ? vocab : 1));
                dequant_row(ple_embd_, rowidx, row.data());
                std::memcpy(emb.data() + (size_t)hi * head_dim, row.data(),
                            (size_t)head_dim * sizeof(float));
            }
        }
        if (ple_embd_scale_ != 1.f)
            for (auto& v : emb) v *= ple_embd_scale_;
    }

    // ---- key / value 投影 ----------------------------------------------
    std::vector<float>& key = buf_ple_key_;
    std::vector<float>& val = buf_ple_val_;
    key.assign((size_t)H * hc, 0.f);
    val.assign((size_t)H, 0.f);
    wgemv(P.key, emb.data(), key.data());
    wgemv(P.value, emb.data(), val.data());

    // ---- 逐流门（key·query 相似度 → signed sqrt → sigmoid）------------
    const float qscale = 1.f / std::sqrt((float)H);
    const float eps = (float)c.rms_eps;
    std::vector<float>& gated = buf_ple_gated_;
    gated.assign((size_t)H * hc, 0.f);
    for (int s = 0; s < hc; ++s) {
        // key 流 s：grouped rmsnorm（norm 已 +1，直接乘）
        float kn[1];   // key norm 逐元素已含 (1+w)
        (void)kn;
        std::vector<float>& knbuf = buf_ple_kn_;
        knbuf.assign((size_t)H, 0.f);
        {
            float ss = 0.f;
            for (int i = 0; i < H; ++i) {
                const float v = key[(size_t)i * hc + s];
                ss += v * v;
            }
            const float inv = 1.f / std::sqrt(ss / (float)H + eps);
            for (int i = 0; i < H; ++i)
                knbuf[(size_t)i] =
                    key[(size_t)i * hc + s] * inv *
                    P.norm_key[(size_t)i * hc + s];
        }
        // query 流 s：res 的 grouped rmsnorm
        std::vector<float>& qnbuf = buf_ple_qn_;
        qnbuf.assign((size_t)H, 0.f);
        {
            float ss = 0.f;
            for (int i = 0; i < H; ++i) {
                const float v = res_hc[(size_t)i * hc + s];
                ss += v * v;
            }
            const float inv = 1.f / std::sqrt(ss / (float)H + eps);
            for (int i = 0; i < H; ++i)
                qnbuf[(size_t)i] =
                    res_hc[(size_t)i * hc + s] * inv *
                    P.norm_query[(size_t)i * hc + s];
        }
        float dot = 0.f;
        for (int i = 0; i < H; ++i) dot += knbuf[(size_t)i] * qnbuf[(size_t)i];
        dot *= qscale;
        const float mag = std::sqrt(std::max(std::fabs(dot), 1e-6f));
        const float gate =
            1.f / (1.f + std::exp(-(dot > 0.f ? mag : -mag)));
        for (int i = 0; i < H; ++i)
            gated[(size_t)i * hc + s] = val[(size_t)i] * gate;
    }

    // ---- norm_conv + 膨胀深度可分离因果卷积 + silu ----------------------
    const int kw = (int)P.conv_w.size() / (H * hc);
    const int dil = ngram;
    const int hist_len = (kw - 1) * dil;
    float* hist = P.conv_hist.data();
    const int CH = H * hc;
    // 归一化（grouped，逐流）后做卷积：norm_conv 已 +1
    {
        std::vector<float>& nbuf = buf_ple_norm_;
        nbuf.assign((size_t)CH, 0.f);
        for (int s = 0; s < hc; ++s) {
            float ss = 0.f;
            for (int i = 0; i < H; ++i) {
                const float v = gated[(size_t)i * hc + s];
                ss += v * v;
            }
            const float inv = 1.f / std::sqrt(ss / (float)H + eps);
            for (int i = 0; i < H; ++i)
                nbuf[(size_t)i * hc + s] =
                    gated[(size_t)i * hc + s] * inv *
                    P.norm_conv[(size_t)i * hc + s];
        }
        // 膨胀因果卷积：out[c] = Σ_k w[k,c] * x[c, -(K-1-k)*dil]
        for (int chd = 0; chd < CH; ++chd) {
            float acc = 0.f;
            for (int kk = 0; kk < kw; ++kk) {
                const int off = (kw - 1 - kk) * dil;
                const int row = hist_len - off;
                const float xv =
                    row == hist_len ? nbuf[(size_t)chd]
                                    : hist[(size_t)row * CH + chd];
                acc += P.conv_w[(size_t)chd * kw + kk] * xv;
            }
            out[(size_t)chd] = duma::ref::silu(acc);
        }
        // 历史右移 1（drop 最老 1 行，append 当前输入）
        if (hist_len > 0) {
            std::memmove(hist, hist + (size_t)CH,
                         (size_t)(hist_len - 1) * CH * sizeof(float));
            std::memcpy(hist + (size_t)(hist_len - 1) * CH, nbuf.data(),
                        (size_t)CH * sizeof(float));
        }
    }
}

// ---------------------------------------------------------------------------
// 前向：FFN（MoE / dense SwiGLU）
// ---------------------------------------------------------------------------
void Qwen4::ffn_step(int li, const float* x, float* out) {
    Layer& L = layers_[(size_t)li];
    if (cfg_.n_experts > 0) moe_step(L.moe_w, x, out);
    else dense_ffn_step(L.ffn, x, out);
}

void Qwen4::dense_ffn_step(const DenseFfn& F, const float* x, float* out) {
    const int64_t I = F.gate.rows;
    std::vector<float>& gu = buf_gu_;
    gu.assign((size_t)2 * I, 0.f);
    wgemv2(F.gate, F.up, x, gu.data(), gu.data() + I);
    duma::ref::swiglu_chunk(gu.data(), I, 0, I);
    wgemv(F.down, gu.data(), out);
}

// MoE：softmax router → top-k → 权重重归一（llama.cpp norm_w=true）→
// 专家加权求和 + shared expert（sigmoid 门）。
void Qwen4::moe_step(const Moe& M, const float* x, float* out) {
    const ModelConfig& c = cfg_;
    const int E  = c.n_experts;
    const int K  = std::min(c.n_experts_per_tok, E);
    const int64_t ffn =
        M.gate_up_exps.rows != 0 ? M.gate_up_exps.rows / E / 2
                                 : M.gate_exps.rows / E;
    const int64_t I = ffn;

    std::vector<float>& probs = buf_probs_;
    probs.assign((size_t)E, 0.f);
    wgemv(M.router, x, probs.data());
    // softmax
    {
        float mx = probs[0];
        for (int e = 1; e < E; ++e) mx = std::max(mx, probs[(size_t)e]);
        float sum = 0.f;
        for (int e = 0; e < E; ++e) {
            probs[(size_t)e] = std::exp(probs[(size_t)e] - mx);
            sum += probs[(size_t)e];
        }
        for (auto& p : probs) p /= sum;
    }
    // top-k（按概率选，不重排概率本身）
    std::vector<int> order((size_t)E);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + K, order.end(),
                      [&](int a, int b) {
                          return probs[(size_t)a] > probs[(size_t)b];
                      });
    float wsum = 0.f;
    for (int j = 0; j < K; ++j) wsum += probs[(size_t)order[(size_t)j]];
    if (wsum <= 0.f) wsum = 1.f;

    std::fill(out, out + c.hidden_size, 0.f);
    std::vector<float>& gu = buf_gu_;
    gu.assign((size_t)2 * I, 0.f);
    std::vector<float>& eout = buf_eout_;
    eout.assign((size_t)c.hidden_size, 0.f);
    for (int j = 0; j < K; ++j) {
        const int e = order[(size_t)j];
        const float w = probs[(size_t)e] / wsum;   // 重归一
        std::fill(gu.begin(), gu.end(), 0.f);
        if (M.gate_up_exps.rows != 0) {
            const auto sub = slice_rows(M.gate_up_exps, (int64_t)e * 2 * I,
                                        2 * I);
            wgemv(sub, x, gu.data());
        } else {
            const auto gsub = slice_rows(M.gate_exps, (int64_t)e * I, I);
            const auto usub = slice_rows(M.up_exps, (int64_t)e * I, I);
            wgemv2(gsub, usub, x, gu.data(), gu.data() + I);
        }
        duma::ref::swiglu_chunk(gu.data(), I, 0, I);
        const auto dsub = slice_rows(M.down_exps, (int64_t)e * I, I);
        wgemv(dsub, gu.data(), eout.data());
        for (int i = 0; i < c.hidden_size; ++i) out[i] += w * eout[(size_t)i];
    }

    // shared expert：fused 或分离，输出乘 sigmoid(shared_expert_gate)
    {
        const int64_t SH = M.sh_gate_up.rows != 0 ? M.sh_gate_up.rows / 2
                                                  : M.sh_gate.rows;
        std::vector<float>& sgu = buf_sgu_;
        sgu.assign((size_t)2 * SH, 0.f);
        if (M.sh_gate_up.rows != 0)
            wgemv(M.sh_gate_up, x, sgu.data());
        else {
            wgemv2(M.sh_gate, M.sh_up, x, sgu.data(), sgu.data() + SH);
        }
        duma::ref::swiglu_chunk(sgu.data(), SH, 0, SH);
        std::vector<float>& sout = buf_sout_;
        sout.assign((size_t)c.hidden_size, 0.f);
        wgemv(M.sh_down, sgu.data(), sout.data());
        float gsc = dot_f32(M.sh_gate_v.data(), x, c.hidden_size);
        gsc = 1.f / (1.f + std::exp(-gsc));
        for (int i = 0; i < c.hidden_size; ++i)
            out[i] += sout[(size_t)i] * gsc;
    }
}

// ---------------------------------------------------------------------------
// 前向：层堆栈 / forward
// ---------------------------------------------------------------------------
void Qwen4::stack_step(int token, int pos, float* out) {
    const ModelConfig& c = cfg_;
    const int H  = c.hidden_size;
    const int hc = c.hc_mult;
    float* res = buf_res_.data();
    float* mixed = buf_mixed_.data();
    float* block = buf_block_.data();
    std::vector<float> inject_w((size_t)hc, 1.f);

    // token 历史（PLE n-gram 用）
    if (pos >= 0 && pos < c.max_ctx) tok_hist_[(size_t)pos] = token;

    // embedding：hc 个流全部初始化为同一嵌入
    dequant_row(embed_, token, buf_x_.data());
    for (int i = 0; i < H; ++i)
        for (int s = 0; s < hc; ++s) res[(size_t)i * hc + s] = buf_x_[(size_t)i];

    for (int li = 0; li < c.n_layers; ++li) {
        Layer& L = layers_[(size_t)li];
        if (L.is_ple) {
            ple_step(li, token, pos, res, res);
        }
        // ---- token mixer（full-attn / deltanet）------------------------
        hc_mix(L.hc_attn, res, mixed, inject_w.data());
        if (L.full_attn)
            full_attn_step(li, mixed, pos, block);
        else
            deltanet_step(li, mixed, block);
        hc_combine(res, block, inject_w.data());
        // ---- FFN（MoE / dense）-----------------------------------------
        hc_mix(L.hc_ffn, res, mixed, inject_w.data());
        ffn_step(li, mixed, block);
        hc_combine(res, block, inject_w.data());
    }
    // head mixer（= 输出 norm）
    hc_mix(hc_head_, res, out, nullptr);
}

std::vector<float> Qwen4::forward(const std::vector<int>& tokens, int pos) {
    std::vector<float> logits;
    if (tokens.empty()) return logits;
    const ModelConfig& c = cfg_;
    logits.resize((size_t)c.vocab_size);
    int p = pos;
    for (int t : tokens) {
        stack_step(t, p, buf_mixed_.data());
        // 注意：stack_step 用的 mixed/block scratch 会被覆盖，先取 logits
        wgemv(lm_head_, buf_mixed_.data(), logits.data());
        ++p;
    }
    return logits;
}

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
    total += bytes(buf_x_) + bytes(buf_res_) + bytes(buf_mixed_) +
             bytes(buf_block_) + bytes(buf_xn_) + bytes(buf_gate_) +
             bytes(buf_emb_);
    return total;
}

// ---------------------------------------------------------------------------
// RoPE 缓存
// ---------------------------------------------------------------------------
void Qwen4::ensure_rope(int p) {
    const ModelConfig& c = cfg_;
    const int rot_dim = std::max(8, (int)(c.head_dim * c.rot_factor)) & ~7;
    const int half    = std::min(rot_dim / 2, c.head_dim / 2);
    if (rope_p_ == p && (int)rope_cos_.size() == half) return;
    rope_p_ = p;
    rope_cos_.assign((size_t)half, 0.f);
    rope_sin_.assign((size_t)half, 0.f);
    ops::rope_tables(p, half, rot_dim, (float)c.rope_theta,
                     rope_cos_.data(), rope_sin_.data());
}

void Qwen4::ensure_idx_rope(int p) {
    const ModelConfig& c = cfg_;
    const int idm  = c.indexer_head_dim;
    const int half = idm / 2;
    if (idx_p_ == p && (int)idx_cos_.size() == half) return;
    idx_p_ = p;
    idx_cos_.assign((size_t)half, 0.f);
    idx_sin_.assign((size_t)half, 0.f);
    ops::rope_tables(p, half, idm, (float)c.rope_theta, idx_cos_.data(),
                     idx_sin_.data());
}

} // namespace lhm
