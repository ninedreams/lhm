// Model abstraction: lmf weights -> forward pass over duma tensors.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "lmf/lmf.h"

#include "media/media.h"

namespace lhm {

namespace spec {
class ModelHooks;
}

// prefill 期媒体 embedding 注入：`token_start` 是**本次 forward 调用**
// tokens 数组的下标（不是绝对位置），span [token_start,
// token_start + n) 内的输入向量用 `embeddings` 的对应行（行主序
// n × hidden）替换 embedding 查表结果。Engine 在 prefill 前调用
// Model::set_input_embeddings 下发，prefill 返回后立即 clear——
// decode/投机路径与现状逐位一致。
struct PrecomputedEmb {
    int                token_start = 0;
    std::vector<float> embeddings;   // n*hidden 行主序
    int n_tokens(int hidden) const {
        return (int)(embeddings.size()) / (hidden > 0 ? hidden : 1);
    }
};

// 一段媒体在 prompt 中展开后的子 span：token_count 个 placeholder 连续
// 出现在 text 中，其 embedding 行取自 encode_media 输出的
// [row_offset, row_offset + token_count)。一般媒体只有一个子 span（整段
// 连续占位符）；视频可拆成多段（每帧组一段，中间夹时间戳文本）。
struct MediaEmbSpan {
    std::string placeholder;
    int         token_count = 0;
    int         row_offset  = 0;
};
struct MediaPrompt {
    std::string              text;    // 媒体段展开后的 prompt 文本
    std::vector<MediaEmbSpan> spans;  // 需要注入 embedding 的占位子 span
};

// Per-layer KV cache slot (lives in the runtime, model fills it).
struct ModelConfig {
    // architecture (must match a registered builder)
    std::string arch;
    int hidden_size       = 0;
    int n_layers          = 0;
    int n_heads           = 0;   // query heads
    int n_kv_heads        = 0;   // GQA group size
    int head_dim          = 0;   // explicit config head_dim (Qwen3.5: 256)
    int intermediate_size = 0;
    double rot_factor     = 1.0; // partial RoPE: rotate head_dim*factor dims
    int vocab_size        = 0;
    int max_ctx           = 4096;
    int eos_token_id_hint = -1;   // config.json eos_token_id（PLE 哈希截断用）
    double rope_theta     = 10000.0;
    double rms_eps        = 1e-6;
    bool tie_embeddings   = false;

    // ---- hybrid linear-attention config (Qwen3.5 / Qwen3-Next style) ----
    // Every `lin_attn_interval` layers, one full-attention layer; the
    // rest are linear (Gated DeltaNet) layers.
    int lin_attn_interval = 4;
    int lin_num_v_heads   = 0;  // value heads of the delta-net layers
    int lin_num_k_heads   = 0;  // key heads (defaults to v heads)
    int lin_key_dim       = 0;  // key head dim
    int lin_value_dim     = 0;  // value head dim
    int lin_conv_kernel   = 4;  // short causal conv kernel
    // Gated DeltaNet 输出门（gated RMSNorm / 官方 Qwen3_5RMSNormGated 的
    // gate）激活类型，来自 HF 配置 output_gate_type（展平为
    // model.output_gate_type）：
    //   false = swish/silu（Qwen3.5、Qwen3.8-27B，缺省）
    //   true  = sigmoid（Qwen4-35B-A3B）
    bool lin_gate_sigmoid = false;

    // ---- Gemma4 配置（键名同 HF Gemma4 text_config）---------------------
    // 混合注意力层：sliding_window 层只 attend 最近 sliding_window 个
    // 位置并用本地 RoPE 频率；full_attention 层全局因果 + partial RoPE。
    // 每层类型由 lmf 的 model.layer_types（ARRAY_STRING）给出。
    int    sliding_window          = 512;
    double rope_local_theta        = 10000.0;  // sliding 层 rope_theta
    double partial_rotary_factor   = 1.0;      // full 层部分旋转比例
    // full_attention 层的 head_dim（0 = 与 head_dim 相同）：
    // 新版 Gemma4 checkpoint 混合层异构——sliding 层 head_dim、
    // full 层 global_head_dim（如 256 / 512）。
    int    global_head_dim         = 0;
    // KV-shared 块（YOCO 后段）MLP 加宽一倍（use_double_wide_mlp）：
    // intermediate_size 对 has_kv=false 的层翻倍。
    int    use_double_wide_mlp     = 0;
    // KV 跨层共享（YOCO）：最后 num_kv_shared_layers 层不自建 KV，
    // 读同类型最近一个非共享层的 cache。
    int    num_kv_shared_layers    = 0;
    // PLE（per-layer embedding）：
    //   hidden_size_per_layer_input  每层输入向量维度（0 = 无 PLE）
    //   vocab_size_per_layer_input   PLE 词表（embed_tokens_per_layer 行数）
    int    hidden_size_per_layer_input = 0;
    int    vocab_size_per_layer_input  = 0;
    // full_attention 层 kv head 数（num_global_key_value_heads；0 = 与
    // n_kv_heads 相同）。Gemma4 26B-A4B：sliding=8 / full=2。
    int    num_global_key_value_heads  = 0;
    // full 层省略 v_proj，V 直接复用 K 投影（attention_k_eq_v）
    int    attention_k_eq_v            = 0;
    // MoE 块（Gemma4 26B-A4B）：每层 = shared dense MLP + top-k 专家块
    int    enable_moe_block            = 0;
    int    moe_intermediate_size       = 0;   // 专家 FFN 宽度
    // ---- Qwen3.5-VL 视觉塔（vision_config 展平为 lmf KV "vision.*"，
    // 键名对齐 Qwen3.5-4B 实测 config.json）--------------------------
    int    vision_hidden      = 0;   // vision.hidden_size（0 = 无视觉塔）
    int    vision_depth       = 0;   // vision.depth
    int    vision_heads       = 0;   // vision.num_heads
    int    vision_inter       = 0;   // vision.intermediate_size
    int    vision_out_hidden  = 0;   // vision.out_hidden_size（merger 输出）
    int    vision_patch       = 0;   // vision.patch_size
    int    vision_temporal    = 0;   // vision.temporal_patch_size
    int    vision_merge       = 0;   // vision.spatial_merge_size
    int    vision_max_pos     = 0;   // vision.num_position_embeddings
    int    vision_min_pixels  = 0;   // preprocessor size.shortest_edge
    int    vision_max_pixels  = 0;   // size.longest_edge（代码内按
                                     // max_pos*patch^2 再 clamp）
    // 视频本地计算预算（可配置，KV "vision.video_max_tokens" /
    // "vision.video_max_frames"；<=0 用默认 1024 / 32）：
    //   本地视觉塔是 f32 CPU 批量 gemm，按官方总预算跑 1080p/10 帧要
    //   数十分钟，这里把全片 token 与抽帧数夹到本地可控上限。
    int    vision_video_max_tokens = 1024;
    int    vision_video_max_frames = 32;
    // 是否加载视觉塔（多模态）权重：Engine::Params.multimodal 透传
    //（cli/server 的 -multimodal，默认 false 省 内存）。
    // 默认 true：不经 Engine 的路径（单测直接构造 ModelConfig）行为
    // 不变。
    bool   multimodal        = true;
    // softcapping（tanh 截断；<= 0 关闭）：
    //   attn_logit_softcapping  作用在注意力打分上
    //   final_logit_softcapping 作用在输出 logits 上
    double attn_logit_softcapping  = 0.0;
    double final_logit_softcapping = 0.0;

    // ---- Muse Glimmer（HF MuseGlimmerForConditionalGeneration）----------
    // qk_scale_factor（>0）：QK 无权重 RMSNorm 后乘的缩放（转换器合成为
    // q_norm 权重；lmf 缺 q/k norm 张量时模型侧按此生成）。
    double qk_scale_factor   = 0.0;
    // post-attention / post-FFN norm 的 eps（与 rms_norm_eps 不同，1e-8）
    double post_norm_eps     = 1e-8;
    // 输出 logits 先乘 output_multiplier 再做 final_logit_softcapping
    double output_multiplier = 1.0;

    // ---- Qwen4（Qwen3.8-Flash-Next / llama.cpp "qwen4exp"）-------------
    // 超连接（hyper-connections）：hc_mult 个并行残差流取代层 norm 与
    // final norm；每模块低秩 down/up 投影 + 块输出 scatter 权重。
    int hc_mult     = 0;   // 并行残差流数（dsv4_hc_mult，须 > 1）
    int hc_low_rank = 0;   // 低秩维度（hc_low_rank）
    // QSA 稀疏注意力（full-attn 层的 lightning indexer top-k 选块）：
    int indexer_n_heads  = 0;  // indexer 头数（0 = 无 QSA，走稠密注意力）
    int indexer_head_dim = 0;  // indexer head dim
    int indexer_top_k    = 0;  // 每层保留的 KV cell 预算
    // MoE（0 = dense SwiGLU）：
    int n_experts            = 0;
    int n_experts_per_tok    = 0;  // 每 token 激活专家数
    int shared_expert_intermediate_size = 0;

    // ---- Muse Glimmer DFlash2 drafter（lmf KV "assistant.*"）------------
    // MuseGlimmerAssistantModel（DFlash2 草稿模型，转换器 -assistant 并入）：
    // 块扩散草稿器，输入为目标模型选定层的输入特征（feature_proj 投影），
    // 对 [锚点 token, MASK × (n-1)] 噪声块做非因果前向，输出每位置 vocab
    // logits 与 selector lattice（top-k 候选 + 转移打分）。
    // present=false 时模型不提供 DFlash2 钩子（显式 -spec_type dflash2
    // 在加载期失败，不静默降级）。
    struct AssistantCfg {
        bool present = false;
        int  hidden  = 0;        // assistant.hidden_size（drafter hidden）
        int  layers  = 0;        // assistant.num_hidden_layers
        int  heads   = 0;        // assistant.num_attention_heads
        int  kv_heads = 0;       // assistant.num_key_value_heads（GQA）
        int  head_dim = 0;       // assistant.head_dim
        int  inter   = 0;        // assistant.intermediate_size
        int  vocab   = 0;        // assistant.vocab_size（0 = 跟随目标词表）
        int  block_size = 0;     // assistant.block_size（训练分块大小）
        int  mask_token_id = 0;  // assistant.mask_token_id
        int  selector_top_k = 0; // assistant.selector_top_k
        int  selector_rank  = 0; // assistant.selector_rank（双码本秩）
        int  conv_kernel = 0;    // assistant.conv_kernel_size（动态卷积核）
        int  conv_group  = 0;    // assistant.conv_group_size（分组卷积组宽）
        int  sliding_window = 0; // drafter sliding_window（0 = 不限）
        double emb_scale = 1.0;  // 块输入 embedding 缩放（input_embedding_scale）
        double rms_eps   = 1e-5;
        double rope_theta = 10000.0;
        // 目标层索引（升序）：特征 = 目标层 target_layers[i] 的输出（即层
        // target_layers[i]+1 的输入，参考 dflash extract_context_feature
        // offset=1）；size 必须 == layers（转换器已校验）。
        std::vector<int> target_layers;
    } assistant;

    // ---- CPU 预算 --------------------------------------------------------
    // 预留给系统/本地进程的 CPU 数（cpu/metal 后端均适用）。模型计算只能
    // 使用剩余核：compute_threads = max(1, hw_concurrency - reserve_cpus)。
    int reserve_cpus = 4;
};

class Model {
public:
    virtual ~Model() = default;

    // ---- lifecycle ------------------------------------------------------
    // 从 lmf KV 元数据解析本架构的 ModelConfig（键名同 safetensors2lmf
    // 写入的 "model.<config.json key>"）。默认实现只解析各架构通用的
    // 键（hidden/layers/heads/vocab/rope/rms_eps/arch 等）；架构特有
    // 的键与推导（如 Qwen3.5 的 hybrid linear-attention 超参）由各
    // 模型覆盖 parse_config 自行读取。
    virtual ModelConfig parse_config(const LmfReader& lmf) const;

    // 按已解析的后端名（"cpu"/"metal"/"cuda"）初始化：模型据此 probe
    // 一次 KernelTable 能力，之后只查 BackendCapability，不持有开关。
    // 传名字而不是 Context：模型不需要后端对象（没有任何模型创建
    // 设备张量），避免为此构造整个后端实例。
    virtual bool init(const ModelConfig& cfg, const std::string& backend) = 0;

    // Copy weights from the (mmap'd) lmf reader into device tensors.
    // `tensors` holds the tensor table to look up by name.
    virtual bool load_weights(const LmfReader& lmf) = 0;

    // ---- inference -------------------------------------------------------
    // One forward step: `tokens` are the input token ids for positions
    // [pos, pos+tokens.size()). Returns the logits for the LAST position
    // (vocab_size floats).
    virtual std::vector<float> forward(const std::vector<int>& tokens,
                                       int pos) = 0;

    virtual int vocab_size() const = 0;

    // 加载后模型占用的运行时额外内存（字节）：KV cache / recurrent
    // state / f32 反量化缓冲 / scratch 等不计权重 mmap 的部分。
    // 供引擎加载后的额外内存预算检查（Engine::Params::max_extra_mem）。
    // 默认 0（未跟踪的模型按 0 上报）。
    virtual int64_t runtime_memory() const { return 0; }

    // 每 token 的 KV cache 字节数估计（按配置推导，init 之前即可调用；
    // 必须按 cfg.max_ctx 的缩放部分精确统计——KV/注意力 cache）。
    // Engine::load 的 fit_ctx 自适应用它反推可容纳的 ctx 长度。
    // 返回 0 表示该模型未提供估计，fit_ctx 跳过自适应（用模型原生 ctx）。
    virtual int64_t ctx_kv_bytes_per_token(const ModelConfig&) const {
        return 0;
    }

    // ---- 投机解码（speculative decoding）支持 -----------------------------
    // 多 token 批量 forward（层外/批内复用反量化），返回最后 n_last 个
    // 输入位置各自的 logits，(n_last, vocab_size) 行主序展平。
    // 未实现的模型退化为 forward（仅最后一个位置的 logits）。
    virtual std::vector<float> forward_all(const std::vector<int>& tokens,
                                           int pos, int n_last) {
        (void)n_last;
        return forward(tokens, pos);
    }

    // 递推状态快照/回退（有状态模型如 Gated DeltaNet 必须实现，
    // 否则投机解码验证失败后状态无法回退会导致生成错误）：
    //   save_state()     在投机 forward_all 之前调用
    //   restore_state(n) 回退到推进 n 个 token 后的状态快照
    virtual void save_state() {}
    virtual void restore_state(int accepted) { (void)accepted; }

    // 清零递推状态（Engine::reset 每次会话轮/请求前调用）：有状态
    // 模型（Gated DeltaNet 等不按位置寻址的递推层）必须实现，否则上
    // 一轮生成的残留状态会污染下一轮（输出逐轮劣化）。按位置覆写的
    // KV cache 无需处理。
    virtual void reset_state() {}

    // 是否支持投机解码：要求 forward_all 批量验证与状态快照回退
    // 语义完整（位置错位/状态污染会静默毁掉生成），未实现者返回
    // false，引擎将完全不进入投机路径。
    virtual bool supports_speculative() const { return false; }

    // ---- L2 投机草稿器扩展钩子（MTP / DFlash / DFlash2）----------------
    // 投机算法与调度全部在 L2 `src/speculative/`；模型只按需提供计算
    // 原语：MTP 头（MtpHead）、DFlash 草稿后端（DFlashBackend /
    // DFlash2Backend）以及目标特征出口（last_hidden / last_layer_inputs）。
    // 默认 nullptr：模型无扩展钩子，仅 n-gram 投机可用；显式请求其它
    // 算法时由 Engine 在加载期显式失败，不静默降级。
    virtual spec::ModelHooks* spec_hooks() { return nullptr; }

    // 是否提供设备图执行器（权重与持久状态驻显存的路径，当前即 CUDA）。
    // 只有实现了设备执行器的架构才允许把用户引导到该后端；其余架构的
    // host 内核读不到显存权重，Engine 在 -device auto 时会跳过它、
    // 显式 -device cuda 时直接失败——不允许静默降级。
    virtual bool has_device_executor() const { return false; }

    // 计算图稳定快照（与后端无关的文本 dump）：供 tools/graph_dump 与
    // ci/check_graph.py 对同一 .lmf 做逐行 golden 比对。未构建图（加载
    // 失败或模型未图化）返回空串——CI 据此判定该模型没有图可冻结。
    virtual std::string dump_compute_graph() const { return {}; }

    // ---- 多模态（能力检测 + 媒体 embedding 注入）-----------------------
    // 多模态是通用能力（L1/L2 抽象），但具体编码器在模型层（L3）：
    // 不支持的模型保持默认实现——Engine 据显式接口报错，不静默。
    //
    // supports_multimodal()：模型声明是否有任何媒体编码路径
    //（图片/语音/视频的通用能力入口，/health 透传）。
    virtual bool supports_multimodal() const { return false; }

    // supports_media()：某类媒体输入是否可用（能力预检）。调用方
    // （CLI 入队、server 解析）据此在加载/编码前显式拒绝不支持的
    // 媒体种类（如 VL 模型不支持 audio），而不是等到 chat 阶段才失败。
    virtual bool supports_media(media::ContentPart::Kind) const {
        return false;
    }

    // max_media_parts()：单请求媒体段数量上限（多模态模型基础配置变量）。
    // 模型自身编码/位置编码能容纳的最大媒体段数（图片+音频+视频合计）。
    // <=0 表示模型侧未声明，由调用方（server flag / CLI）按自己的上限控制；
    // server 取 min(flag, 模型侧上限)：模型侧更小以模型侧为准，否则以
    // flag 为准。
    virtual int max_media_parts() const { return 0; }

    // 媒体段在 prompt 里占多少个 token（模型自己给出：图片按
    // patch 网格、视频乘帧数等）。返回 <0 表示该模型不支持这种媒体
    //（Engine 据此显式报错「arch 'xxx' does not support xx input」）。
    virtual int media_token_count(const media::ContentPart&) const {
        return -1;
    }

    // 媒体段的占位符模板：Engine 把它重复 media_token_count 次拼进
    // user 文本（tokenizer 的 special-token 机制天然处理）。返回空串
    // = 不支持。占位符必须是 tokenizer.json 里存在的 special token。
    virtual std::string media_placeholder(media::ContentPart::Kind) const {
        (void)0;
        return {};
    }

    // 媒体 span 的包夹 token（如 Qwen3.5-VL 的 <|vision_start|> /
    // <|vision_end|>，模板：<start> + pad×media_token_count +
    // <end>）。空串 = 无包夹。包夹 token 走正常 embedding 查表
    //（不注入），只有 pad 段注入 encode_media 输出。
    virtual std::string media_span_prefix(
        media::ContentPart::Kind) const {
        return {};
    }
    virtual std::string media_span_suffix(
        media::ContentPart::Kind) const {
        return {};
    }

    // 媒体段在 prompt 中的完整展开：默认 = prefix + placeholder ×
    // media_token_count + suffix（单个连续 span）。模型可覆盖以实现带
    // 时间戳/分隔符等结构化展开（如 Muse Glimmer 1.5 视频）。
    virtual bool build_media_prompt(const media::ContentPart& part,
                                    MediaPrompt& out) const;

    // 媒体 -> hidden 维 embedding：模型内跑自己的多模态编码器
    //（L3 特有），输出 PrecomputedEmb（token_start 留给 Engine 填，
    // 模型只产向量序列）。返回 false = 编码失败（显式报错）。
    virtual bool encode_media(const std::vector<media::ContentPart>& parts,
                              std::vector<std::vector<float>>& out) {
        (void)parts;
        (void)out;
        return false;
    }

    // 是否实现了媒体 embedding 注入（set_input_embeddings 有实际生效）。
    // 默认 false：只实现 encode_media 却漏掉注入实现的模型会被 Engine
    // 显式拒绝，避免「编码成功但注入被静默忽略」——不静默约定。
    virtual bool supports_embedding_injection() const { return false; }

    // prefill 输入注入：span 内的 embedding 查表被替换。约定：
    //   - set 之后只允许一次 forward(prompt, pos)（prefill）
    //   - Engine 在 prefill 后立即 clear（decode/投机不变）
    //   - span 未命中 / 越界 / 尺寸不符由模型显式报错
    //   - 覆盖者必须同时覆盖 supports_embedding_injection() 返回 true
    virtual void set_input_embeddings(std::vector<PrecomputedEmb> embs) {
        (void)embs;
    }
    virtual void clear_input_embeddings() {}

    // ---- think 模式（能力检测 + 模型内特殊处理）-----------------------
    // think 是公共参数，但只有部分模型支持。Engine 统一下发开关：
    // 不支持 think 的模型保持默认实现即可（supports_think 返回
    // false 时 Engine 忽略 -think 并告警）。
    virtual bool supports_think() const { return false; }
    // think 开关下发（Engine 在 load 后 / set_think_enabled 时调用），
    // 支持的模型覆盖保存；默认忽略。
    virtual void set_think_enabled(bool on) { (void)on; }

    // ---- chat 对话模板（模型各自的 prompt 格式）-----------------------
    // Engine::chat 用它构建完整 prompt（含 think 预填充等模型特有
    // 语义）。默认原样返回（无对话模板的模型）。
    virtual std::string build_chat_prompt(
        const std::string& user_text) const {
        return user_text;
    }

    // ---- 流式输出过滤器（think 段等模型特有过滤）-----------------------
    // 每轮 chat 创建一次（持有跨 piece 匹配状态，避免污染模型本体）：
    //   feed(piece) -> 本批应展示的文本（可为空）
    //   flush()     -> 收尾残余
    // 默认直通过滤器。
    struct StreamFilter {
        virtual ~StreamFilter() = default;
        virtual std::string feed(const std::string& piece) = 0;
        virtual std::string flush() { return {}; }
    };
    virtual std::unique_ptr<StreamFilter> create_stream_filter() const {
        struct Passthrough final : StreamFilter {
            std::string feed(const std::string& piece) override {
                return piece;
            }
        };
        return std::make_unique<Passthrough>();
    }
    // 跨 token 增量匹配 <think> / </think> 的流式过滤器（Qwen 家族共用）。
    // start_in_think=true：prompt 已预填开标签，输出从 think 段内开始；
    // think 段内容整体缓冲，闭合则丢弃，未闭合（截断）在 flush 时回吐。
    static std::unique_ptr<StreamFilter> make_think_tag_filter(
        bool start_in_think = false);
};

} // namespace lhm
