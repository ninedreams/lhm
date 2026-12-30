# 构建说明

平台：macOS（arm64）；编译器：AppleClang ≥ 14；CMake ≥ 3.16；C++17。

## 依赖

第三方库以 git 子模块形式位于 `thirdparty/`（spdlog、fmt、nlohmann/json、googletest、gflags、openh264）。

其中 `thirdparty/openh264` 只编译解码器（common + decoder，纯 C++ 无汇编），
用于 MP4/MOV 视频输入的 H.264 解码（`media/video_mp4.cpp`）；缺少该子模块时
MP4 解码会显式报错，其余媒体格式不受影响。

```sh
git clone --recurse-submodules <repo>   # 新克隆时一并拉取子模块
# 已克隆的仓库补拉子模块：
git submodule update --init --recursive
```

子模块 URL 写在 `.gitmodules`（均为 GitHub 上游仓库），不可达时可按需替换镜像。

## 构建步骤

```sh
cmake -B build -DLHM_BUILD_BENCH=ON   # 可选开关见下
cmake --build build -j
```

构建产物全部位于项目目录 `build/` 下。

## 常用开关

| 选项 | 默认 | 说明 |
|------|------|------|
| LHM_BUILD_METAL | ON | Apple Metal 后端（需要 OBJCXX） |
| LHM_BUILD_TESTS | ON | googletest 单测（`ctest --test-dir build`） |
| LHM_BUILD_BENCH | OFF | benchmark（`build/benchmark/lhm-bench-matmul`） |
| LHM_BUILD_TOOLS | ON | lhm-safetensors2lmf / lhm-safetensors-quantize / lhm-quantize / lhm-lmf-inspect |
| LHM_BUILD_SERVER | ON | lhm-server |

## 测试

```sh
ctest --test-dir build --output-on-failure   # 单元测试
bash tests/run_tests.sh                      # 端到端（CLI + server API/SSE）
```

端到端前先生成微型 fixture：`python3 tests/make_tiny_e2e.py tests/tiny_e2e`。

## 模型转换与使用

命令行参数统一由 gflags 解析：单横线 `-m` 与双横线 `--m` 等价，`--help` 查看全部参数。

```sh
# 1) 转换 HuggingFace safetensors -> lmf
./build/bin/lhm-safetensors2lmf <model_dir> out.lmf -dtype f16
./build/bin/lhm-lmf-inspect out.lmf          # 检查超参与张量表（-kv / -tensors 选段）

# 1b) 或直接从 safetensors 一步量化（免中间 lmf，见 docs/quantize.md 5.1）
./build/bin/lhm-safetensors-quantize <model_dir> out-q4km.lmf -q q4_k_m

# 2) 命令行对话
./build/bin/lhm-cli -m out.lmf -temp 0.7 -max_new_tokens 512

# 3) OpenAI 兼容服务（含 SSE 流式）
./build/bin/lhm-server -m out.lmf -port 8080
curl http://127.0.0.1:8080/v1/chat/completions -d \
  '{"messages":[{"role":"user","content":"你好"}],"stream":true}'
```

`-device auto|cpu|metal|cuda` 选择后端（默认 `auto`：cuda > metal > cpu，按本地环境自动适配）；
`-temp/-top_k/-top_p/-seed` 控制采样（`--help` 看默认值）。
