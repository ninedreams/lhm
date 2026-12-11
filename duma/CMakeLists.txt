cmake_minimum_required(VERSION 3.16)
project(duma LANGUAGES CXX)
# CUDA 后端为可选语言：由下方 LHM_BUILD_CUDA 检测后按需 enable。

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# duma is a standalone library; nothing else from lhm is required here.
# OBJECT library: prevents the linker from dropping archive members that
# only self-register backends at static-init time.
add_library(duma OBJECT
    src/tensor.cpp
    src/backend.cpp
    src/graph.cpp
    src/kernel_table.cpp
    src/memory_plane.cpp
    src/state_manager.cpp
    src/cpu/cpu_backend.cpp
    src/cpu/ops_cpu.cpp
    src/metal_gemv_stub.cpp
    src/cuda_gemv_stub.cpp
)

target_include_directories(duma
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src   # internal headers (ops_cpu.h)
)

# Silence warnings for internal headers included by src files.
target_compile_options(duma PRIVATE
    $<$<CXX_COMPILER_ID:Clang,AppleClang,GNU>:-Wall;-Wextra>
)

# CUDA backend (NVIDIA GPU, opt-in): ON / OFF / AUTO（默认 AUTO：
# 检测到 nvcc 则编译 cuda 后端并注册 "cuda" 设备，否则静默跳过，
# 不影响 CPU/Metal 构建。显式 ON 而无 CUDA 环境时报错）。
set(LHM_BUILD_CUDA "AUTO" CACHE STRING
    "Build the NVIDIA CUDA backend: ON / OFF / AUTO (detect)")
if(NOT LHM_BUILD_CUDA STREQUAL "OFF")
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
            # 默认按本机 GPU 编译；旧版 CMake 回退到常见架构列表
            if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
                set(CMAKE_CUDA_ARCHITECTURES "native")
            else()
                set(CMAKE_CUDA_ARCHITECTURES "75;80;86")
            endif()
        endif()
        file(GLOB DUMA_CUDA_SRC src/cuda/*.cu)
        if(DUMA_CUDA_SRC)
            target_sources(duma PRIVATE ${DUMA_CUDA_SRC})
            set_target_properties(duma PROPERTIES
                CUDA_STANDARD 17
                CUDA_STANDARD_REQUIRED ON)
            target_compile_definitions(duma PRIVATE DUMA_HAVE_CUDA=1)
            # 关闭 .cu 文件的 -Wextra 继承告警噪音
            target_compile_options(duma PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe;--diag_suppress=code_is_unreachable>)

            # OBJECT library 不传递链接依赖，用 INTERFACE 库让最终目标链接 cudart
            get_filename_component(CUDA_LIB_DIR "${CMAKE_CUDA_COMPILER}" DIRECTORY)
            get_filename_component(CUDA_ROOT_DIR "${CUDA_LIB_DIR}" DIRECTORY)
            add_library(duma_cuda_deps INTERFACE)
            target_link_libraries(duma_cuda_deps INTERFACE
                ${CUDA_ROOT_DIR}/lib64/libcudart.so)
            message(STATUS "duma: CUDA backend enabled (nvcc: ${CMAKE_CUDA_COMPILER}, arch: ${CMAKE_CUDA_ARCHITECTURES})")
        else()
            message(STATUS "duma: no CUDA sources found, skip cuda backend")
        endif()
    elseif(LHM_BUILD_CUDA STREQUAL "ON")
        message(FATAL_ERROR "duma: LHM_BUILD_CUDA=ON but no CUDA compiler found (install CUDA toolkit / set CUDACXX)")
    else()
        message(STATUS "duma: CUDA toolkit not found, building without cuda backend")
    endif()
endif()

# Metal backend (macOS only, opt-in via LHM_BUILD_METAL from parent project).
if(APPLE)
    option(LHM_BUILD_METAL "Build the Apple Metal backend" ON)
else()
    option(LHM_BUILD_METAL "Build the Apple Metal backend" OFF)
endif()

if(LHM_BUILD_METAL)
    enable_language(OBJCXX)
    file(GLOB DUMA_METAL_SRC src/metal/*.mm)
    if(DUMA_METAL_SRC)
        target_sources(duma PRIVATE ${DUMA_METAL_SRC})
        target_link_libraries(duma PRIVATE "-framework Foundation" "-framework Metal")
        target_compile_definitions(duma PRIVATE DUMA_HAVE_METAL=1)
    else()
        message(STATUS "duma: LHM_BUILD_METAL=ON but no Metal sources yet")
    endif()
endif()

# Standalone smoke test so duma can be built & validated on its own.
# 可执行命名沿用仓库约定：lhm-duma-smoke、lhm-duma-example-<name>；
# 每个可执行同时注册为 ctest 用例（与 unittests 一样随 ctest / CI 执行）。
option(DUMA_BUILD_EXAMPLES "Build duma examples" ON)
if(DUMA_BUILD_EXAMPLES)
    # 独立构建 duma 时也能直接 ctest；被 lhm 顶层引入时顶层已 enable_testing
    enable_testing()

    add_executable(lhm-duma-smoke examples/smoke.cpp)
    target_link_libraries(lhm-duma-smoke PRIVATE duma)
    add_test(NAME duma_smoke COMMAND lhm-duma-smoke)

    function(duma_add_example name src)
        set(target lhm-duma-example-${name})
        add_executable(${target} examples/${src}.cpp)
        target_link_libraries(${target} PRIVATE duma)
        add_test(NAME duma_example_${name} COMMAND ${target})
    endfunction()
    duma_add_example(ops-basic ops_basic)
    duma_add_example(graph-replay graph_replay)
    duma_add_example(attention attention)
    duma_add_example(mlp-block mlp_block)
    duma_add_example(views views)
    duma_add_example(reference-math reference_math)
endif()
