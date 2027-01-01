# unit tests (googletest)

# duma CPU backend
add_executable(test_duma_cpu test_duma_cpu.cpp)
target_link_libraries(test_duma_cpu PRIVATE duma ${LHM_CUDA_LINK} gtest_main)
add_test(NAME duma_cpu COMMAND test_duma_cpu)

# lmf container format roundtrip
add_executable(test_lmf test_lmf.cpp
    $<TARGET_OBJECTS:lhm_lmf>)
target_include_directories(test_lmf PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(test_lmf PRIVATE
    LHM_TEST_TMP_DIR="${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(test_lmf PRIVATE lhm_common gtest_main)
add_test(NAME lmf COMMAND test_lmf)

# tokenizer
add_executable(test_tokenizer test_tokenizer.cpp
    $<TARGET_OBJECTS:lhm_tokenizer>)
target_include_directories(test_tokenizer PRIVATE
    ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(test_tokenizer PRIVATE
    LHM_TEST_TMP_DIR="${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(test_tokenizer PRIVATE lhm_common gtest_main)
add_test(NAME tokenizer COMMAND test_tokenizer)

# sampler
add_executable(test_sampler test_sampler.cpp
    $<TARGET_OBJECTS:lhm_sampler>)
target_include_directories(test_sampler PRIVATE
    ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(test_sampler PRIVATE lhm_common gtest_main)
add_test(NAME sampler COMMAND test_sampler)

# qwen3.5 end-to-end (tiny random hybrid model)
add_executable(test_qwen35 test_qwen35.cpp
    $<TARGET_OBJECTS:lhm_models>
    $<TARGET_OBJECTS:lhm_media>
    $<TARGET_OBJECTS:lhm_graph>
    $<TARGET_OBJECTS:lhm_lmf>
    $<TARGET_OBJECTS:lhm_quant>)
target_include_directories(test_qwen35 PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/duma/include)
target_compile_definitions(test_qwen35 PRIVATE
    LHM_TEST_TMP_DIR="${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(test_qwen35 PRIVATE duma ${LHM_CUDA_LINK} lhm_common gtest_main)
add_test(NAME qwen35 COMMAND test_qwen35)

# 多模态媒体解码（自研 png/jpeg/gif/wav/mp3 + 预处理）
add_executable(test_media test_media.cpp
    $<TARGET_OBJECTS:lhm_media>)
target_include_directories(test_media PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR})
target_compile_definitions(test_media PRIVATE
    LHM_TEST_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/tests/data/media")
target_link_libraries(test_media PRIVATE lhm_common gtest_main)
add_test(NAME media COMMAND test_media)

# K-quant fusion dequant+dot kernels (kquant_dot.h)
add_executable(test_kquant_dot test_kquant_dot.cpp
    $<TARGET_OBJECTS:lhm_quant>)
target_include_directories(test_kquant_dot PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/duma/include)
target_link_libraries(test_kquant_dot PRIVATE duma ${LHM_CUDA_LINK} gtest_main)
add_test(NAME kquant_dot COMMAND test_kquant_dot)

# quant 集中量化标准
add_executable(test_quant test_quant.cpp
    $<TARGET_OBJECTS:lhm_lmf>
    $<TARGET_OBJECTS:lhm_quant>)
target_include_directories(test_quant PRIVATE
    ${PROJECT_SOURCE_DIR}/src)
target_compile_definitions(test_quant PRIVATE
    LHM_TEST_TMP_DIR="${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(test_quant PRIVATE lhm_common gtest_main)
add_test(NAME quant COMMAND test_quant)

# L1 图 IR 的负向校验 / 拓扑 / liveness 复用 / 稳定 dump
add_executable(test_graph_ir test_graph_ir.cpp
    $<TARGET_OBJECTS:lhm_graph>)
target_include_directories(test_graph_ir PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/duma/include)
target_link_libraries(test_graph_ir PRIVATE duma ${LHM_CUDA_LINK} gtest_main)
add_test(NAME graph_ir COMMAND test_graph_ir)

# 两级词汇表 lower() + CPU 参考算子唯一化后的跨实现数值一致性
add_executable(test_lowering test_lowering.cpp
    ${PROJECT_SOURCE_DIR}/src/models/ops/ops.cpp
    $<TARGET_OBJECTS:lhm_graph>)
target_include_directories(test_lowering PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/duma/include
    ${PROJECT_SOURCE_DIR}/duma/src)
target_link_libraries(test_lowering PRIVATE duma ${LHM_CUDA_LINK} gtest_main)
add_test(NAME lowering COMMAND test_lowering)

# Qwen3.5-VL 视觉塔端到端
add_executable(test_qwen35_vl test_qwen35_vl.cpp
    $<TARGET_OBJECTS:lhm_models>
    $<TARGET_OBJECTS:lhm_media>
    $<TARGET_OBJECTS:lhm_graph>
    $<TARGET_OBJECTS:lhm_lmf>
    $<TARGET_OBJECTS:lhm_quant>)
target_include_directories(test_qwen35_vl PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/duma/include)
target_compile_definitions(test_qwen35_vl PRIVATE
    LHM_TEST_TMP_DIR="${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(test_qwen35_vl PRIVATE duma ${LHM_CUDA_LINK} lhm_common gtest_main)
add_test(NAME qwen35_vl COMMAND test_qwen35_vl)

# 量化 tiny fixture / 图 dump golden / CPU→Metal 数值一致性
add_executable(test_backend_golden test_backend_golden.cpp
    $<TARGET_OBJECTS:lhm_models>
    $<TARGET_OBJECTS:lhm_media>
    $<TARGET_OBJECTS:lhm_graph>
    $<TARGET_OBJECTS:lhm_lmf>
    $<TARGET_OBJECTS:lhm_quant>)
target_include_directories(test_backend_golden PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/duma/include)
target_compile_definitions(test_backend_golden PRIVATE
    LHM_TEST_TMP_DIR="${CMAKE_CURRENT_BINARY_DIR}"
    LHM_TEST_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/tests/tiny_e2e"
    LHM_TEST_GOLDEN_DIR="${PROJECT_SOURCE_DIR}/ci/golden")
target_link_libraries(test_backend_golden PRIVATE duma ${LHM_CUDA_LINK} lhm_common gtest_main)
add_test(NAME backend_golden COMMAND test_backend_golden)

# Metal backend numeric consistency (skipped when GPU absent)
add_executable(test_duma_metal test_duma_metal.cpp)
target_include_directories(test_duma_metal PRIVATE
    ${PROJECT_SOURCE_DIR}/duma/include)
target_link_libraries(test_duma_metal PRIVATE duma ${LHM_CUDA_LINK} gtest_main)
add_test(NAME duma_metal COMMAND test_duma_metal)

# Gemma4 端到端（此前零自动化覆盖）：tiny_gemma4.lmf 由
# tests/make_tiny_gemma4.py 生成，fixture 随仓库提交
add_executable(test_gemma4 test_gemma4.cpp
    $<TARGET_OBJECTS:lhm_models>
    $<TARGET_OBJECTS:lhm_media>
    $<TARGET_OBJECTS:lhm_graph>
    $<TARGET_OBJECTS:lhm_lmf>
    $<TARGET_OBJECTS:lhm_quant>)
target_include_directories(test_gemma4 PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/duma/include)
target_compile_definitions(test_gemma4 PRIVATE
    LHM_TEST_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/tests/tiny_e2e")
target_link_libraries(test_gemma4 PRIVATE duma ${LHM_CUDA_LINK} lhm_common gtest_main)
add_test(NAME gemma4 COMMAND test_gemma4)

# Qwen4 端到端（此前零自动化覆盖）：tiny_qwen4.lmf 由
# tests/make_tiny_qwen4.py 生成，覆盖超连接 / interleaved qkvz / DeltaNet
add_executable(test_qwen4 test_qwen4.cpp
    $<TARGET_OBJECTS:lhm_models>
    $<TARGET_OBJECTS:lhm_media>
    $<TARGET_OBJECTS:lhm_graph>
    $<TARGET_OBJECTS:lhm_lmf>
    $<TARGET_OBJECTS:lhm_quant>)
target_include_directories(test_qwen4 PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/duma/include)
target_compile_definitions(test_qwen4 PRIVATE
    LHM_TEST_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/tests/tiny_e2e")
target_link_libraries(test_qwen4 PRIVATE duma ${LHM_CUDA_LINK} lhm_common gtest_main)
add_test(NAME qwen4 COMMAND test_qwen4)

# Qwen3.8（Qwen3.5 HF 架构家族 + output_gate_type / reasoning_effort
# 模板）：tiny_qwen38*.lmf 由 tests/make_tiny_qwen38.py 生成
add_executable(test_qwen38 test_qwen38.cpp
    $<TARGET_OBJECTS:lhm_models>
    $<TARGET_OBJECTS:lhm_media>
    $<TARGET_OBJECTS:lhm_graph>
    $<TARGET_OBJECTS:lhm_lmf>
    $<TARGET_OBJECTS:lhm_quant>)
target_include_directories(test_qwen38 PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/duma/include)
target_compile_definitions(test_qwen38 PRIVATE
    LHM_TEST_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/tests/tiny_e2e")
target_link_libraries(test_qwen38 PRIVATE duma ${LHM_CUDA_LINK} lhm_common gtest_main)
add_test(NAME qwen38 COMMAND test_qwen38)

# Muse Glimmer 1.5 文本栈：tiny_muse_glimmer.lmf 由
# tests/make_tiny_muse_glimmer.py 生成（sliding/full 混合 + NoPE full 层
# + gated attention + QK plain norm）
add_executable(test_muse_glimmer test_muse_glimmer.cpp
    $<TARGET_OBJECTS:lhm_models>
    $<TARGET_OBJECTS:lhm_media>
    $<TARGET_OBJECTS:lhm_graph>
    $<TARGET_OBJECTS:lhm_lmf>
    $<TARGET_OBJECTS:lhm_quant>
    $<TARGET_OBJECTS:lhm_speculative>)
target_include_directories(test_muse_glimmer PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/duma/include)
target_compile_definitions(test_muse_glimmer PRIVATE
    LHM_TEST_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/tests/tiny_e2e")
target_link_libraries(test_muse_glimmer PRIVATE duma ${LHM_CUDA_LINK} lhm_common gtest_main)
add_test(NAME muse_glimmer COMMAND test_muse_glimmer)

# L0 能力位语义 / L2 设备执行器契约（fail-closed 默认值 + 路径形态位）
add_executable(test_backend_caps test_backend_caps.cpp
    $<TARGET_OBJECTS:lhm_models>
    $<TARGET_OBJECTS:lhm_media>
    $<TARGET_OBJECTS:lhm_graph>
    $<TARGET_OBJECTS:lhm_lmf>
    $<TARGET_OBJECTS:lhm_quant>)
target_include_directories(test_backend_caps PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/duma/include)
target_link_libraries(test_backend_caps PRIVATE duma ${LHM_CUDA_LINK} lhm_common gtest_main)
add_test(NAME backend_caps COMMAND test_backend_caps)

# 流式 think 标签过滤器（跨 piece 匹配 / 截断回吐 / 模型 -think 开关）
add_executable(test_think_filter test_think_filter.cpp
    $<TARGET_OBJECTS:lhm_models>
    $<TARGET_OBJECTS:lhm_media>
    $<TARGET_OBJECTS:lhm_graph>
    $<TARGET_OBJECTS:lhm_lmf>
    $<TARGET_OBJECTS:lhm_quant>)
target_include_directories(test_think_filter PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/duma/include)
target_compile_definitions(test_think_filter PRIVATE
    LHM_TEST_FIXTURE_DIR="${PROJECT_SOURCE_DIR}/tests/tiny_e2e")
target_link_libraries(test_think_filter PRIVATE duma ${LHM_CUDA_LINK} lhm_common gtest_main)
add_test(NAME think_filter COMMAND test_think_filter)

# L2 投机解码：n-gram / MTP / DFlash / DFlash2（mock Target，无真实模型）
add_executable(test_speculative test_speculative.cpp
    $<TARGET_OBJECTS:lhm_speculative>)
target_include_directories(test_speculative PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR})
target_link_libraries(test_speculative PRIVATE lhm_common gtest_main)
add_test(NAME speculative COMMAND test_speculative)
