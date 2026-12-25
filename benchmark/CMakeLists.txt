# benchmarks
add_executable(lhm-bench-matmul bench_matmul.cpp)

# duma 核心算子基准（gemv/matmul/rmsnorm/softmax/silu/copy/transpose/内存池）
add_executable(lhm-bench-duma-ops bench_duma_ops.cpp)
target_include_directories(lhm-bench-duma-ops PRIVATE
    ${PROJECT_SOURCE_DIR}/duma/include
    ${PROJECT_SOURCE_DIR}/duma/src)
target_link_libraries(lhm-bench-duma-ops PRIVATE duma ${LHM_CUDA_LINK})
target_include_directories(lhm-bench-matmul PRIVATE
    ${PROJECT_SOURCE_DIR}/duma/include)
target_link_libraries(lhm-bench-matmul PRIVATE duma ${LHM_CUDA_LINK})

# CUDA 后端基准（matmul + 量化 gemv/gemm）
add_executable(lhm-bench-cuda bench_cuda.cpp)
target_include_directories(lhm-bench-cuda PRIVATE
    ${PROJECT_SOURCE_DIR}/duma/include)
target_link_libraries(lhm-bench-cuda PRIVATE duma ${LHM_CUDA_LINK})

# Metal 量化 gemv 微基准（内核迭代回路）：仅 Metal 后端构建时编译
if(LHM_BUILD_METAL)
    add_executable(lhm-bench-metal-gemv bench_metal_gemv.cpp)
    target_include_directories(lhm-bench-metal-gemv PRIVATE
        ${PROJECT_SOURCE_DIR}/duma/include)
    target_link_libraries(lhm-bench-metal-gemv PRIVATE duma ${LHM_CUDA_LINK})
endif()
