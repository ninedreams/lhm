cmake_minimum_required(VERSION 3.16)
project(lhm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# x86-64：编译期启用 AVX2 + FMA（x86-64-v3 基线），SIMD 热路径
# （dot_f32 / wgemv 融合反量化点积 / duma CPU 内核）依赖该指令集。
# 编译器不支持时回退默认基线（SIMD 路径由 __AVX2__ 宏自动关闭）。
if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64|AMD64)" AND NOT MSVC)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-march=x86-64-v3" LHM_HAS_X86_V3)
    if(LHM_HAS_X86_V3)
        add_compile_options(-march=x86-64-v3)
        message(STATUS "lhm: x86-64-v3 (AVX2+FMA) codegen enabled")
    endif()
endif()

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# 统一输出目录：所有可执行文件进 build/bin，库进 build/lib
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# Component switches -------------------------------------------------------
if(APPLE)
    option(LHM_BUILD_METAL "Build Apple Metal backend" ON)
else()
    option(LHM_BUILD_METAL "Build Apple Metal backend" OFF)
endif()
option(LHM_BUILD_TESTS   "Build unit tests (googletest)"    ON)
option(LHM_BUILD_BENCH   "Build benchmarks"                 OFF)
option(LHM_BUILD_SERVER  "Build lhm-server (HTTP)"          ON)
option(LHM_BUILD_TOOLS   "Build model tools (safetensors2lmf, lmf_inspect)" ON)

# thirdparty ---------------------------------------------------------------
# Dependencies live in thirdparty/. Missing deps are reported but do not
# break the configure step; affected components are skipped.
set(LHM_THIRDPARTY_DIR ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty)

function(lhm_require_thirdparty dir name)
    if(EXISTS ${LHM_THIRDPARTY_DIR}/${dir})
        set(LHM_HAS_${name} ON PARENT_SCOPE)
    else()
        message(STATUS "lhm: thirdparty/${dir} missing - ${name} support disabled")
    endif()
endfunction()

lhm_require_thirdparty(googletest GTEST)
lhm_require_thirdparty(json       NJSON)
lhm_require_thirdparty(spdlog     SPDLOG)
lhm_require_thirdparty(fmt        FMT)
lhm_require_thirdparty(gflags     GFLAGS)

if(LHM_BUILD_TESTS AND LHM_HAS_GTEST)
    enable_testing()
    add_subdirectory(${LHM_THIRDPARTY_DIR}/googletest thirdparty_build/googletest EXCLUDE_FROM_ALL)
endif()

if(LHM_HAS_NJSON)
    add_subdirectory(${LHM_THIRDPARTY_DIR}/json thirdparty_build/json EXCLUDE_FROM_ALL)
endif()

if(LHM_HAS_GFLAGS)
    # 静态链接，避免运行时依赖 dylib
    set(BUILD_SHARED_LIBS OFF CACHE INTERNAL "")
    set(GFLAGS_BUILD_TESTING OFF CACHE INTERNAL "")
    add_subdirectory(${LHM_THIRDPARTY_DIR}/gflags thirdparty_build/gflags EXCLUDE_FROM_ALL)
endif()
# duma ---------------------------------------------------------------------
add_subdirectory(duma)

# CUDA 链接依赖（OBJECT library 不传递链接，需显式给最终目标）
if(TARGET duma_cuda_deps)
    set(LHM_CUDA_LINK duma_cuda_deps)
else()
    set(LHM_CUDA_LINK "")
endif()

# lmf ---------------------------------------------------------------------
# lmf ---------------------------------------------------------------------
add_library(lhm_lmf OBJECT src/lmf/lmf.cpp)
target_include_directories(lhm_lmf PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(lhm_lmf PUBLIC lhm_common)
target_compile_options(lhm_lmf PRIVATE -Wall -Wextra)

# common（日志等公共模块，仅头文件）------------------------------------------
add_library(lhm_common INTERFACE)
target_include_directories(lhm_common INTERFACE ${PROJECT_SOURCE_DIR})
if(LHM_HAS_SPDLOG)
    target_link_libraries(lhm_common INTERFACE spdlog::spdlog)
endif()

# tokenizer ----------------------------------------------------------------
add_library(lhm_tokenizer OBJECT src/tokenizer/tokenizer.cpp)
target_include_directories(lhm_tokenizer PUBLIC
    ${PROJECT_SOURCE_DIR}/src
    ${LHM_THIRDPARTY_DIR}/json/include)
target_link_libraries(lhm_tokenizer PUBLIC lhm_common)
target_compile_options(lhm_tokenizer PRIVATE -Wall -Wextra)

# sampler ------------------------------------------------------------------
add_library(lhm_sampler OBJECT src/sampling/sampler.cpp)
target_include_directories(lhm_sampler PUBLIC
    ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(lhm_sampler PUBLIC lhm_common)
target_compile_options(lhm_sampler PRIVATE -Wall -Wextra)

# quant（集中量化标准：Q8_0/Q4_0 块量化 + F16）------------------------------
add_library(lhm_quant OBJECT src/quant/quant.cpp)
target_include_directories(lhm_quant PUBLIC
    ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(lhm_quant PUBLIC lhm_common)
target_compile_options(lhm_quant PRIVATE -Wall -Wextra)
if(LHM_HAS_SPDLOG)
    # 注意：使用 spdlog 内置 fmt（v11.x）。外部 fmt 12 起移除了
    # fmt::basic_format_string 的旧兼容路径，spdlog 1.14.1 编译不过。
    set(SPDLOG_FMT_EXTERNAL OFF CACHE INTERNAL "")
    set(SPDLOG_FMT_EXTERNAL_HO OFF CACHE INTERNAL "")
    add_subdirectory(${LHM_THIRDPARTY_DIR}/spdlog thirdparty_build/spdlog EXCLUDE_FROM_ALL)
endif()

# graph IR（L1，通用可校验图；不得 include 具体设备 API）----------------------
add_library(lhm_graph OBJECT src/graph/graph_ir.cpp src/graph/lowering.cpp)
target_include_directories(lhm_graph PUBLIC
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/duma/include)
target_link_libraries(lhm_graph PUBLIC duma lhm_common)
target_compile_options(lhm_graph PRIVATE -Wall -Wextra)

# models -------------------------------------------------------------------
add_library(lhm_models OBJECT
    src/models/model.cpp
    src/models/model_base.cpp
    src/models/model_registry.cpp
    src/models/ops/ops.cpp
    src/models/gemma/gemma4.cpp
    src/models/qwen/qwen35.cpp
    src/models/qwen/qwen4.cpp

    # 注册式 kernel 实现。放在 lhm_models OBJECT 库中，
    # 保证所有链接 lhm_models 的最终目标都带上静态注册器符号。
    src/kernels/kernels_host.cpp
    src/kernels/kernels_cuda.cpp)
target_include_directories(lhm_models PUBLIC
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/duma/include)
target_link_libraries(lhm_models PUBLIC lhm_common)
target_compile_options(lhm_models PRIVATE -Wall -Wextra)

# runtime ------------------------------------------------------------------
add_library(lhm_runtime OBJECT src/runtime/engine.cpp)
target_include_directories(lhm_runtime PUBLIC
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/duma/include)
target_link_libraries(lhm_runtime PUBLIC lhm_common)
target_compile_options(lhm_runtime PRIVATE -Wall -Wextra)

# http server ---------------------------------------------------------------
add_library(lhm_http OBJECT src/server/http_server.cpp)
target_include_directories(lhm_http PUBLIC
    ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(lhm_http PUBLIC lhm_common)
target_compile_options(lhm_http PRIVATE -Wall -Wextra)

# lhm-server ----------------------------------------------------------------
add_executable(lhm-server src/server/main.cpp
    $<TARGET_OBJECTS:lhm_http>
    $<TARGET_OBJECTS:lhm_runtime>
    $<TARGET_OBJECTS:lhm_models>
    $<TARGET_OBJECTS:lhm_graph>
    $<TARGET_OBJECTS:lhm_quant>
    $<TARGET_OBJECTS:lhm_lmf>
    $<TARGET_OBJECTS:lhm_tokenizer>
    $<TARGET_OBJECTS:lhm_sampler>)
target_include_directories(lhm-server PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${LHM_THIRDPARTY_DIR}/json/include)
target_link_libraries(lhm-server PRIVATE duma ${LHM_CUDA_LINK} lhm_common)
if(LHM_HAS_GFLAGS)
    target_link_libraries(lhm-server PRIVATE gflags::gflags)
    target_compile_definitions(lhm-server PRIVATE LHM_HAVE_GFLAGS=1)
endif()

# lhm-cli ------------------------------------------------------------------
add_executable(lhm-cli src/client/main.cpp
    src/client/line_editor.cpp
    $<TARGET_OBJECTS:lhm_runtime>
    $<TARGET_OBJECTS:lhm_models>
    $<TARGET_OBJECTS:lhm_graph>
    $<TARGET_OBJECTS:lhm_quant>
    $<TARGET_OBJECTS:lhm_lmf>
    $<TARGET_OBJECTS:lhm_tokenizer>
    $<TARGET_OBJECTS:lhm_sampler>)
target_include_directories(lhm-cli PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(lhm-cli PRIVATE duma ${LHM_CUDA_LINK} lhm_common)
if(LHM_HAS_GFLAGS)
    target_link_libraries(lhm-cli PRIVATE gflags::gflags)
    target_compile_definitions(lhm-cli PRIVATE LHM_HAVE_GFLAGS=1)
endif()

# tools --------------------------------------------------------------------
if(LHM_BUILD_TOOLS)
    add_executable(lmf_inspect tools/lmf_inspect/main.cpp
        $<TARGET_OBJECTS:lhm_lmf>)
    target_include_directories(lmf_inspect PRIVATE
        ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(lmf_inspect PRIVATE lhm_common)
    if(LHM_HAS_GFLAGS)
        target_link_libraries(lmf_inspect PRIVATE gflags::gflags)
        target_compile_definitions(lmf_inspect PRIVATE LHM_HAVE_GFLAGS=1)
    endif()

    # 计算图 dump：加载任意 .lmf 并打印与后端无关的图快照
    add_executable(graph_dump tools/graph_dump/main.cpp
        $<TARGET_OBJECTS:lhm_models>
    $<TARGET_OBJECTS:lhm_graph>
        $<TARGET_OBJECTS:lhm_quant>
        $<TARGET_OBJECTS:lhm_lmf>)
    target_include_directories(graph_dump PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/duma/include)
    target_link_libraries(graph_dump PRIVATE duma ${LHM_CUDA_LINK} lhm_common)

    if(LHM_HAS_NJSON)
        add_executable(safetensors2lmf tools/safetensors2lmf/main.cpp
            $<TARGET_OBJECTS:lhm_lmf>)
        target_include_directories(safetensors2lmf PRIVATE
            ${PROJECT_SOURCE_DIR}/src
            ${LHM_THIRDPARTY_DIR}/json/include)
        target_link_libraries(safetensors2lmf PRIVATE lhm_common)
        if(LHM_HAS_GFLAGS)
            target_link_libraries(safetensors2lmf PRIVATE gflags::gflags)
            target_compile_definitions(safetensors2lmf PRIVATE LHM_HAVE_GFLAGS=1)
        endif()
    else()
        message(STATUS "lhm: thirdparty/json missing - safetensors2lmf disabled")
    endif()

    # quantize（lmf 模型量化：Q8_0 / Q4_0）------------------------------------
    add_executable(quantize tools/quantize/main.cpp
        $<TARGET_OBJECTS:lhm_lmf>
        $<TARGET_OBJECTS:lhm_quant>)

    # dbg_greedy：真实模型逐 token greedy 调试（伪 EOS / NaN 定位）
    add_executable(dbg_greedy tools/dbg_greedy.cpp
        $<TARGET_OBJECTS:lhm_runtime>
        $<TARGET_OBJECTS:lhm_models>
    $<TARGET_OBJECTS:lhm_graph>
        $<TARGET_OBJECTS:lhm_quant>
        $<TARGET_OBJECTS:lhm_lmf>
        $<TARGET_OBJECTS:lhm_tokenizer>
        $<TARGET_OBJECTS:lhm_sampler>)
    target_include_directories(dbg_greedy PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/duma/include)
    target_link_libraries(dbg_greedy PRIVATE duma ${LHM_CUDA_LINK} lhm_common)

    # dbg_qcheck：量化模型数值校验（f16 源 vs 量化产物的张量级误差）
    add_executable(dbg_qcheck tools/dbg_qcheck.cpp
        $<TARGET_OBJECTS:lhm_lmf>
        $<TARGET_OBJECTS:lhm_quant>)
    target_include_directories(dbg_qcheck PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR})
    target_link_libraries(dbg_qcheck PRIVATE lhm_common)

    # dbg_kcheck：融合 K-quant 内核 vs 标量参考（真实权重块上对比）
    # 仅 x86_64（依赖 AVX2+FMA），Apple Silicon 等平台跳过
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64|AMD64)")
        add_executable(dbg_kcheck tools/dbg_kcheck.cpp
            $<TARGET_OBJECTS:lhm_lmf>
            $<TARGET_OBJECTS:lhm_quant>)
        target_include_directories(dbg_kcheck PRIVATE
            ${PROJECT_SOURCE_DIR}/src
            ${PROJECT_SOURCE_DIR})
        target_link_libraries(dbg_kcheck PRIVATE lhm_common)
    endif()
    target_include_directories(quantize PRIVATE
        ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(quantize PRIVATE lhm_common)
    if(LHM_HAS_GFLAGS)
        target_link_libraries(quantize PRIVATE gflags::gflags)
    endif()
endif()

# benchmark -----------------------------------------------------------------
if(LHM_BUILD_BENCH)
    add_subdirectory(benchmark)
endif()

# metal gemv 独立冒烟（隔离 GPU 挂起问题；不依赖 gtest）
add_executable(metal_gemv_smoke tests/metal_gemv_smoke.cpp
    $<TARGET_OBJECTS:lhm_runtime>
    $<TARGET_OBJECTS:lhm_models>
    $<TARGET_OBJECTS:lhm_graph>
    $<TARGET_OBJECTS:lhm_quant>
    $<TARGET_OBJECTS:lhm_lmf>
    $<TARGET_OBJECTS:lhm_tokenizer>
    $<TARGET_OBJECTS:lhm_sampler>)
target_include_directories(metal_gemv_smoke PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/duma/include)
target_link_libraries(metal_gemv_smoke PRIVATE duma ${LHM_CUDA_LINK} lhm_common)

# unit tests ----------------------------------------------------------------
if(LHM_BUILD_TESTS AND LHM_HAS_GTEST)
    add_subdirectory(unittests)
endif()
