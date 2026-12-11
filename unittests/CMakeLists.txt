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

# duma smoke as a ctest entry too
add_test(NAME duma_smoke COMMAND duma_smoke)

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
    ${PROJECT_SOURCE_DIR}/duma/include)
target_link_libraries(test_graph_ir PRIVATE duma ${LHM_CUDA_LINK} gtest_main)
add_test(NAME graph_ir COMMAND test_graph_ir)

# 两级词汇表 lower() + CPU 参考算子唯一化后的跨实现数值一致性
add_executable(test_lowering test_lowering.cpp
    ${PROJECT_SOURCE_DIR}/src/models/ops/ops.cpp
    $<TARGET_OBJECTS:lhm_graph>)
target_include_directories(test_lowering PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/duma/include
    ${PROJECT_SOURCE_DIR}/duma/src)
target_link_libraries(test_lowering PRIVATE duma ${LHM_CUDA_LINK} gtest_main)
add_test(NAME lowering COMMAND test_lowering)

# 量化 tiny fixture / 图 dump golden / CPU→Metal 数值一致性
add_executable(test_backend_golden test_backend_golden.cpp
    $<TARGET_OBJECTS:lhm_models>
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
