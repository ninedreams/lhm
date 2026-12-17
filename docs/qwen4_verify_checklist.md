# Qwen4（qwen4exp / Qwen3.8-Flash-Next）盲写验证清单

本实现（`src/models/qwen/qwen4.{h,cpp}` + `tools/safetensors2lmf` Qwen4 支持）
是在**本机无 Qwen4 权重、网络不可用**的条件下，按 llama.cpp
（`src/models/qwen4exp.cpp`、`conversion/qwen4exp.py`、`gguf-py` tensor_mapping）
盲写的。语义重建自 llama.cpp 源码，但没有任何数值对拍。**权重到位后必须
逐条验证**；任何一条不成立都会导致输出乱码 / 退化，按下面顺序排查。

## 0. 转换链路（先于模型验证）

- [ ] arch 检测：config.json `architectures[0]` 含 "Qwen4"（Qwen4ExpFor*、
      Qwen4For*、Qwen4MoeFor*）→ lmf arch=qwen4，`ModelRegistry` 命中
      "qwen4"/"qwen4exp" 两个注册名。
- [ ] tokenizer：FP8 checkpoint 的 tokenizer 在 `tokenizer-compat/` 子目录，
      转换器已按 `tokenizer.json` → `tokenizer-compat/tokenizer.json` 顺序
      回退内嵌。确认实际路径命名一致。
- [ ] config 平铺键：`hyper_connection_count` / `hyper_connection_low_rank` /
      `indexer_n_heads` / `indexer_head_dim` / `indexer_top_k` /
      `num_experts` / `num_experts_per_tok` / `linear_*`（Qwen3-Next 键）
      是否与 HF config.json 实际键名一致（parse_config 里有别名表）。
      加载日志 `qwen4::init: layers=... hc=... indexer(...)` 的每个数字
      与 config.json 逐一核对。
- [ ] eos_token_id：config 里可能是列表，转换器取首个。核对 tokenizer 的
      实际 eos。
- [ ] FP8 scale：sibling 命名候选 `<w>_scale_inv` / `<w>_scale` /
      `<w>.weight_scale_inv` / `<w>.weight_scale`。HF 实际命名若不同，
      转换会 WARN "无 scale sibling" —— 看到 WARN 必须停下核对。
      blockwise scale 的块大小假设 128×128、行主序、按 (row/128, col/128)
      索引，需与 HF 逐元素对拍一个小张量。
- [ ] PLE 分片：`ple_embedding.ngram_embedding.shard_XXXXX_of_YYYYY`
      沿 dim 0（行）拼接 + `weight_scale` 标量乘入。合并后的表形状、
      以及哈希常量张量（`layer_multipliers` / `ngram_heads_offsets` /
      `ngram_heads_vocab_sizes`，I64 原样透传）的实际名字需核对。

## 1. 数值语义（VERIFY-1..5，见 qwen4.cpp 注释）

- [ ] **VERIFY-1 in_proj_qkvz 交织布局**：perm 的通道序
      [q_all | k_all | v_all]，每 k 组 stride = 2dk + 2·rep·dv，
      组内 [q(dk)|k(dk)|v(rep·dv)|z(rep·dv)]。对拍：手工算一层 GDN
      的 q/k/v/z 与 HF/llama.cpp 输出比对。conv1d 通道已按 perm 重排。
- [ ] **VERIFY-2 full-attn**：q_proj 每 head [q|gate] 交织；q/k per-head
      RMSNorm（Gemma 1+w）；partial RoPE（head_dim×partial_rotary_factor，
      rotate_dim 对齐 8）；输出门 sigmoid。与 llama.cpp build_layer_attn
      对拍。
- [ ] **VERIFY-3 QSA**：indexer score = (1/√idx_dim)·Σ_h relu(q_h·k)；
      块 = compress_ratio 个 cell，块 key = 成员均值池化；
      top_k/ratio 个完整块 + 不完整尾部块全保留；只对选中 cell 注意力。
      与 build_qsa_sel / llm_graph_input_kpool 对拍。
- [ ] **VERIFY-4 GDN**：z 门 = **sigmoid**（与 Qwen3.5 的 silu 是唯一数值
      差异）；beta = sigmoid(b)；g = -exp(A_log)·softplus(a+dt_bias)；
      q/k l2norm、q×1/√dk；输出 per-head gated RMSNorm（raw w）×sigmoid(z)。
- [ ] **VERIFY-5 PLE 哈希**：hash_n = Σ_{j<n} ctx[j]·multipliers[j]
      (u64 wrap)；n∈[2,ngram]；每 n 组 per_gram 个头，行 =
      head_offsets[h] + hash % vocab_sizes[h]；ctx[0]=当前 token，
      历史遇 EOS 截断；逐流 relevance 门
      sigmoid(sgn(s)·√|s|)，s = (1/√H)·Σ key·query；
      膨胀深度可分离因果卷积（dilation=ngram）+ silu。与
      llm_graph_input_qwen4exp_ple / build_ple 对拍。
- [ ] **hyper-connection**：grouped RMSNorm 逐流 ((H,hc) 展平布局，
      res[i·hc+s] 为流 s 的 i 维)；lo = silu((down@xn)/hc)；
      gate = up@lo；mixed = mean_s(xn·sigmoid(gate))；scatter
      inject = 2·sigmoid(inject@xn/hc)。**布局假设（(H,hc) vs (hc,H)）
      是最可能出错的一处**，权重加载形状检查通过不代表布局对，
      必须数值对拍。
- [ ] **MoE**：softmax router → top-k → **选中权重重归一为和 1**
      （llama.cpp norm_w=true）；shared expert 输出乘
      sigmoid(shared_expert_gate·x)。专家 3D 张量按行切平
      （专家 e 的行段 [e·r, (e+1)·r)），依赖 HF 行主序布局。
- [ ] PLE 层判定：权重存在 `ple.key_proj` 的层即 PLE 层；`is_ple`
      层残差流被 PLE 输出整体替换（无 attention/FFN hc 注入路径——
      stack_step 中 PLE 层仍会执行后续 attn/FFN，核对 llama.cpp
      是否跳过）。

## 2. 结构性风险（盲写期间未验证）

- [ ] HC norm 的 rmsnorm 调用是**整段 H·hc 一次**（qwen4.cpp hc_mix），
      llama.cpp 是逐流分组 norm——数学上等价当且仅当 llama.cpp 也对
      整段做一次 mean。**两者不等价时输出必错**，对拍 hc_mix。
- [ ] `hc_mult` 流初始化：所有流 = 同一 token embedding
      （stack_step），核对 llama.cpp。
- [ ] head mixer 无 inject：hc_mix 的 head-mixer 路径（inject_w=nullptr）
      mixed 直接作为 logits 输入，未乘额外 (1+w) 之外的缩放。
- [ ] `forward` 语义：Engine 期望 forward 返回**最后位置**的 logits；
      qwen4.cpp 循环所有 token 只留最后一个 wgemv 结果（中间被覆盖
      ——当前实现逐 token 覆写 logits，最后一个是正确值）。
- [ ] 混合精度：lmf 只落 f32/f16（-dtype），FP8 转换时已解出 f32。
      q8_0/q4_0/K-quant 量化走既有 quantize 工具，对 HC 低秩矩阵 /
      PLE 表 / indexer 投影的量化敏感度未评估（建议首验用 f16）。

## 3. 验证步骤建议

1. 转换：`safetensors2lmf <dir> qwen4.f16.lmf -dtype f16`，检查日志无
   WARN（scale sibling / PLE 不齐 / 键缺失推导）。
2. `lmf_inspect` 核对张量数、KV。
3. greedy（temp=0）短 prompt，输出应为连贯文本；乱码优先查 §1 HC
   布局与 §0 scale。
4. 对拍 llama.cpp qwen4exp 同 prompt 的 logits（前 50 token 逐位比对，
   相对误差 < 1e-2 量级为通过基线）。
5. ctest / run_tests.sh 回归（既有模型不受影响）。
