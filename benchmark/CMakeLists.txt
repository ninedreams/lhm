# benchmarks
add_executable(bench_matmul bench_matmul.cpp)

# duma 核心算子基准（gemv/matmul/rmsnorm/softmax/silu/copy/transpose/内存池）
add_executable(bench_duma_ops bench_duma_ops.cpp)
target_include_directories(bench_duma_ops PRIVATE
    ${PROJECT_SOURCE_DIR}/duma/include
    ${PROJECT_SOURCE_DIR}/duma/src)
target_link_libraries(bench_duma_ops PRIVATE duma ${LHM_CUDA_LINK})
target_include_directories(bench_matmul PRIVATE
    ${PROJECT_SOURCE_DIR}/duma/include)
target_link_libraries(bench_matmul PRIVATE duma ${LHM_CUDA_LINK})

# CUDA 后端基准（matmul + 量化 gemv/gemm）
add_executable(bench_cuda bench_cuda.cpp)
target_include_directories(bench_cuda PRIVATE
    ${PROJECT_SOURCE_DIR}/duma/include)
target_link_libraries(bench_cuda PRIVATE duma ${LHM_CUDA_LINK})
