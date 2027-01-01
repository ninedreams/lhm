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
option(LHM_BUILD_TOOLS   "Build model tools (lhm-safetensors2lmf, lhm-lmf-inspect)" ON)
# 盲写期诊断程序（lhm-dbg-greedy / lhm-dbg-qcheck / lhm-dbg-kcheck）：默认不构建，
# 它们不是产品路径，只在人工排障时按需打开。
option(LHM_BUILD_DEBUG_TOOLS "Build model debug harnesses (lhm-dbg-*)" OFF)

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
lhm_require_thirdparty(openh264  OPENH264)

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

if(LHM_HAS_OPENH264)
    find_package(Threads REQUIRED)
    set(OH264_ROOT ${LHM_THIRDPARTY_DIR}/openh264)
    # 版本头由上游构建脚本生成（子模块 .gitignore 已忽略），配置期补齐
    set(OH264_VERSION_GEN ${OH264_ROOT}/codec/common/inc/version_gen.h)
    if(NOT EXISTS ${OH264_VERSION_GEN})
        file(WRITE ${OH264_VERSION_GEN}
"#ifndef VERSION_GEN_H\n#define VERSION_GEN_H\n\n#define VERSION_NUMBER \"2.7.0\"\n\n#endif // VERSION_GEN_H\n")
    endif()
    # 只构建解码器（common + decoder），不启用汇编（纯 C++ 回退路径），
    # 保证各平台同一份源码即可编译（mp4/h264 视频输入用）。
    add_library(lhm_openh264 STATIC
        ${OH264_ROOT}/codec/common/src/common_tables.cpp
        ${OH264_ROOT}/codec/common/src/copy_mb.cpp
        ${OH264_ROOT}/codec/common/src/cpu.cpp
        ${OH264_ROOT}/codec/common/src/crt_util_safe_x.cpp
        ${OH264_ROOT}/codec/common/src/deblocking_common.cpp
        ${OH264_ROOT}/codec/common/src/expand_pic.cpp
        ${OH264_ROOT}/codec/common/src/intra_pred_common.cpp
        ${OH264_ROOT}/codec/common/src/mc.cpp
        ${OH264_ROOT}/codec/common/src/memory_align.cpp
        ${OH264_ROOT}/codec/common/src/sad_common.cpp
        ${OH264_ROOT}/codec/common/src/utils.cpp
        ${OH264_ROOT}/codec/common/src/welsCodecTrace.cpp
        ${OH264_ROOT}/codec/common/src/WelsTaskThread.cpp
        ${OH264_ROOT}/codec/common/src/WelsThread.cpp
        ${OH264_ROOT}/codec/common/src/WelsThreadLib.cpp
        ${OH264_ROOT}/codec/common/src/WelsThreadPool.cpp
        ${OH264_ROOT}/codec/decoder/core/src/au_parser.cpp
        ${OH264_ROOT}/codec/decoder/core/src/bit_stream.cpp
        ${OH264_ROOT}/codec/decoder/core/src/cabac_decoder.cpp
        ${OH264_ROOT}/codec/decoder/core/src/deblocking.cpp
        ${OH264_ROOT}/codec/decoder/core/src/decode_mb_aux.cpp
        ${OH264_ROOT}/codec/decoder/core/src/decode_slice.cpp
        ${OH264_ROOT}/codec/decoder/core/src/decoder.cpp
        ${OH264_ROOT}/codec/decoder/core/src/decoder_core.cpp
        ${OH264_ROOT}/codec/decoder/core/src/decoder_data_tables.cpp
        ${OH264_ROOT}/codec/decoder/core/src/error_concealment.cpp
        ${OH264_ROOT}/codec/decoder/core/src/fmo.cpp
        ${OH264_ROOT}/codec/decoder/core/src/get_intra_predictor.cpp
        ${OH264_ROOT}/codec/decoder/core/src/manage_dec_ref.cpp
        ${OH264_ROOT}/codec/decoder/core/src/memmgr_nal_unit.cpp
        ${OH264_ROOT}/codec/decoder/core/src/mv_pred.cpp
        ${OH264_ROOT}/codec/decoder/core/src/parse_mb_syn_cabac.cpp
        ${OH264_ROOT}/codec/decoder/core/src/parse_mb_syn_cavlc.cpp
        ${OH264_ROOT}/codec/decoder/core/src/pic_queue.cpp
        ${OH264_ROOT}/codec/decoder/core/src/rec_mb.cpp
        ${OH264_ROOT}/codec/decoder/core/src/wels_decoder_thread.cpp
        ${OH264_ROOT}/codec/decoder/plus/src/welsDecoderExt.cpp)
    target_include_directories(lhm_openh264 PUBLIC
        ${OH264_ROOT}/codec/api/wels
        ${OH264_ROOT}/codec/common/inc)
    target_include_directories(lhm_openh264 PRIVATE
        ${OH264_ROOT}/codec/decoder/core/inc
        ${OH264_ROOT}/codec/decoder/plus/inc)
    target_link_libraries(lhm_openh264 PUBLIC Threads::Threads)
    if(MSVC)
        target_compile_options(lhm_openh264 PRIVATE /w)
    else()
        target_compile_options(lhm_openh264 PRIVATE -w)
    endif()
    message(STATUS "lhm: OpenH264 decoder enabled (thirdparty/openh264)")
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
if(LHM_HAS_OPENH264)
    # mp4/h264 视频解码（media/video_mp4.cpp 引用其 API）
    target_link_libraries(lhm_common INTERFACE lhm_openh264)
endif()

# tokenizer ----------------------------------------------------------------
add_library(lhm_tokenizer OBJECT src/tokenizer/tokenizer.cpp)
target_include_directories(lhm_tokenizer PUBLIC
    ${PROJECT_SOURCE_DIR}/src
    ${LHM_THIRDPARTY_DIR}/json/include)
target_link_libraries(lhm_tokenizer PUBLIC lhm_common)
target_compile_options(lhm_tokenizer PRIVATE -Wall -Wextra)

# media ---------------------------------------------------------------------
# 多模态媒体解码库（图片/音频/视频，L1/L2 通用，模型无关）：
# 全自研解码（PNG/JPEG/BMP/PPM/WAV/GIF/MJPEG），无第三方依赖。
add_library(lhm_media OBJECT
    media/media.cpp
    media/inflate.cpp
    media/image_png.cpp
    media/image_jpeg.cpp
    media/image_misc.cpp
    media/audio.cpp
    media/audio_mp3.cpp
    media/video.cpp
    media/video_mp4.cpp)
target_include_directories(lhm_media PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(lhm_media PUBLIC lhm_common)
target_compile_options(lhm_media PRIVATE -Wall -Wextra)
if(LHM_HAS_OPENH264)
    target_include_directories(lhm_media PRIVATE
        ${LHM_THIRDPARTY_DIR}/openh264/codec/api/wels)
    target_compile_definitions(lhm_media PRIVATE LHM_HAVE_OPENH264=1)
endif()

# sampler ------------------------------------------------------------------
add_library(lhm_sampler OBJECT src/sampling/sampler.cpp)
target_include_directories(lhm_sampler PUBLIC
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/duma/include)   # duma::ref（L0 数学唯一实现，header-only）
target_link_libraries(lhm_sampler PUBLIC lhm_common)
target_compile_options(lhm_sampler PRIVATE -Wall -Wextra)

# quant（集中量化标准：Q8_0/Q4_0 块量化 + F16）------------------------------
add_library(lhm_quant OBJECT quant/quant.cpp)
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
add_library(lhm_graph OBJECT graph/graph_ir.cpp graph/lowering.cpp)
target_include_directories(lhm_graph PUBLIC
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/duma/include)
target_link_libraries(lhm_graph PUBLIC duma lhm_common)
target_compile_options(lhm_graph PRIVATE -Wall -Wextra)

# models -------------------------------------------------------------------
add_library(lhm_models OBJECT
    src/models/model.cpp
    src/models/model_base.cpp
    src/models/model_registry.cpp
    src/models/ops/ops.cpp
    src/models/ops/ext_ops.cpp
    src/models/gemma/gemma4.cpp
    src/models/gemma/gemma4_mm.cpp
    src/models/muse-glimmer/muse_glimmer15.cpp
    src/models/muse-glimmer/muse_glimmer_mm.cpp
    src/models/muse-glimmer/muse_glimmer_spec.cpp
    src/models/qwen/qwen35.cpp
    src/models/qwen/qwen35_vl.cpp
    src/models/qwen/qwen4.cpp

    # 注册式 kernel 实现。放在 lhm_models OBJECT 库中，
    # 保证所有链接 lhm_models 的最终目标都带上静态注册器符号。
    src/kernels/fused_backend.cpp
    src/kernels/graph_exec.cpp
    src/kernels/graph_exec_cuda.cpp
    src/kernels/kernels_host.cpp
    src/kernels/kernels_cuda.cpp)
target_include_directories(lhm_models PUBLIC
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/duma/include
    ${LHM_THIRDPARTY_DIR}/json/include)
target_link_libraries(lhm_models PUBLIC lhm_common lhm_media)
target_compile_options(lhm_models PRIVATE -Wall -Wextra)

# speculative（L2 通用投机解码：n-gram / MTP / DFlash / DFlash2）------------
# 与 runtime 同属 L2；只依赖 common + 抽象 Target/ModelHooks，不 include
# models/runtime（由 ci/check_layers.py 的 spec_no_upward_includes 守护）。
add_library(lhm_speculative OBJECT
    src/speculative/decoder.cpp
    src/speculative/ngram_drafter.cpp
    src/speculative/mtp_drafter.cpp
    src/speculative/dflash_drafter.cpp
    src/speculative/dflash2_drafter.cpp
    src/speculative/registry.cpp)
target_include_directories(lhm_speculative PUBLIC
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR})
target_link_libraries(lhm_speculative PUBLIC lhm_common)
target_compile_options(lhm_speculative PRIVATE -Wall -Wextra)

# runtime ------------------------------------------------------------------
add_library(lhm_runtime OBJECT src/runtime/engine.cpp)
target_include_directories(lhm_runtime PUBLIC
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/duma/include)
target_link_libraries(lhm_runtime PUBLIC lhm_common lhm_speculative)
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
    $<TARGET_OBJECTS:lhm_media>
    $<TARGET_OBJECTS:lhm_runtime>
    $<TARGET_OBJECTS:lhm_speculative>
    $<TARGET_OBJECTS:lhm_models>
    $<TARGET_OBJECTS:lhm_graph>
    $<TARGET_OBJECTS:lhm_quant>
    $<TARGET_OBJECTS:lhm_lmf>
    $<TARGET_OBJECTS:lhm_tokenizer>
    $<TARGET_OBJECTS:lhm_sampler>)
target_include_directories(lhm-server PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}
    ${LHM_THIRDPARTY_DIR}/json/include)
target_link_libraries(lhm-server PRIVATE duma ${LHM_CUDA_LINK} lhm_common)
if(LHM_HAS_GFLAGS)
    target_link_libraries(lhm-server PRIVATE gflags::gflags)
    target_compile_definitions(lhm-server PRIVATE LHM_HAVE_GFLAGS=1)
endif()

# lhm-cli ------------------------------------------------------------------
add_executable(lhm-cli src/client/main.cpp
    src/client/line_editor.cpp
    $<TARGET_OBJECTS:lhm_media>
    $<TARGET_OBJECTS:lhm_runtime>
    $<TARGET_OBJECTS:lhm_speculative>
    $<TARGET_OBJECTS:lhm_models>
    $<TARGET_OBJECTS:lhm_graph>
    $<TARGET_OBJECTS:lhm_quant>
    $<TARGET_OBJECTS:lhm_lmf>
    $<TARGET_OBJECTS:lhm_tokenizer>
    $<TARGET_OBJECTS:lhm_sampler>)
target_include_directories(lhm-cli PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR})
target_link_libraries(lhm-cli PRIVATE duma ${LHM_CUDA_LINK} lhm_common)
if(LHM_HAS_GFLAGS)
    target_link_libraries(lhm-cli PRIVATE gflags::gflags)
    target_compile_definitions(lhm-cli PRIVATE LHM_HAVE_GFLAGS=1)
endif()

# tools --------------------------------------------------------------------
if(LHM_BUILD_TOOLS)
    add_executable(lhm-lmf-inspect tools/lmf_inspect/main.cpp
        $<TARGET_OBJECTS:lhm_lmf>)
    target_include_directories(lhm-lmf-inspect PRIVATE
        ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(lhm-lmf-inspect PRIVATE lhm_common)
    if(LHM_HAS_GFLAGS)
        target_link_libraries(lhm-lmf-inspect PRIVATE gflags::gflags)
        target_compile_definitions(lhm-lmf-inspect PRIVATE LHM_HAVE_GFLAGS=1)
    endif()

    # 计算图 dump：加载任意 .lmf 并打印与后端无关的图快照
    add_executable(lhm-graph-dump tools/graph_dump/main.cpp
        $<TARGET_OBJECTS:lhm_models>
        $<TARGET_OBJECTS:lhm_media>
        $<TARGET_OBJECTS:lhm_graph>
        $<TARGET_OBJECTS:lhm_quant>
        $<TARGET_OBJECTS:lhm_lmf>)
    target_include_directories(lhm-graph-dump PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/duma/include)
    target_link_libraries(lhm-graph-dump PRIVATE duma ${LHM_CUDA_LINK} lhm_common)

    if(LHM_HAS_NJSON)
        add_executable(lhm-safetensors2lmf
            tools/safetensors2lmf/main.cpp
            tools/safetensors2lmf/convert.cpp
            $<TARGET_OBJECTS:lhm_lmf>
            $<TARGET_OBJECTS:lhm_quant>)
        target_include_directories(lhm-safetensors2lmf PRIVATE
            ${PROJECT_SOURCE_DIR}/src
            ${LHM_THIRDPARTY_DIR}/json/include)
        target_link_libraries(lhm-safetensors2lmf PRIVATE lhm_common)
        if(LHM_HAS_GFLAGS)
            target_link_libraries(lhm-safetensors2lmf PRIVATE gflags::gflags)
            target_compile_definitions(lhm-safetensors2lmf PRIVATE LHM_HAVE_GFLAGS=1)
        endif()

        # lhm-safetensors-quantize（safetensors -> 直接量化 lmf，一步到位）
        add_executable(lhm-safetensors-quantize
            tools/safetensors_quantize/main.cpp
            tools/safetensors2lmf/convert.cpp
            $<TARGET_OBJECTS:lhm_lmf>
            $<TARGET_OBJECTS:lhm_quant>)
        target_include_directories(lhm-safetensors-quantize PRIVATE
            ${PROJECT_SOURCE_DIR}/src
            ${LHM_THIRDPARTY_DIR}/json/include)
        target_link_libraries(lhm-safetensors-quantize PRIVATE lhm_common)
        if(LHM_HAS_GFLAGS)
            target_link_libraries(lhm-safetensors-quantize PRIVATE gflags::gflags)
            target_compile_definitions(lhm-safetensors-quantize PRIVATE LHM_HAVE_GFLAGS=1)
        endif()
    else()
        message(STATUS "lhm: thirdparty/json missing - lhm-safetensors2lmf/lhm-safetensors-quantize disabled")
    endif()

    # lhm-quantize（lmf 模型量化：Q8_0 / Q4_0）--------------------------------
    add_executable(lhm-quantize tools/quantize/main.cpp
        $<TARGET_OBJECTS:lhm_lmf>
        $<TARGET_OBJECTS:lhm_quant>)

    target_include_directories(lhm-quantize PRIVATE
        ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(lhm-quantize PRIVATE lhm_common)
    if(LHM_HAS_GFLAGS)
        target_link_libraries(lhm-quantize PRIVATE gflags::gflags)
    endif()
endif()

# 调试诊断程序（默认关闭）----------------------------------------------------
if(LHM_BUILD_DEBUG_TOOLS)
    # lhm-dbg-greedy：真实模型逐 token greedy 调试（伪 EOS / NaN 定位）
    add_executable(lhm-dbg-greedy tools/dbg_greedy.cpp
        $<TARGET_OBJECTS:lhm_runtime>
    $<TARGET_OBJECTS:lhm_speculative>
        $<TARGET_OBJECTS:lhm_models>
        $<TARGET_OBJECTS:lhm_media>
        $<TARGET_OBJECTS:lhm_graph>
        $<TARGET_OBJECTS:lhm_quant>
        $<TARGET_OBJECTS:lhm_lmf>
        $<TARGET_OBJECTS:lhm_tokenizer>
        $<TARGET_OBJECTS:lhm_sampler>)
    target_include_directories(lhm-dbg-greedy PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/duma/include)
    target_link_libraries(lhm-dbg-greedy PRIVATE duma ${LHM_CUDA_LINK} lhm_common)

    # lhm-dbg-logits：logits 指纹（迁移前后逐位对拍；只走 Model::forward 公开
    # 接口，不依赖模型内部实现）
    add_executable(lhm-dbg-logits tools/dbg_logits.cpp
        $<TARGET_OBJECTS:lhm_runtime>
    $<TARGET_OBJECTS:lhm_speculative>
        $<TARGET_OBJECTS:lhm_models>
        $<TARGET_OBJECTS:lhm_media>
        $<TARGET_OBJECTS:lhm_graph>
        $<TARGET_OBJECTS:lhm_quant>
        $<TARGET_OBJECTS:lhm_lmf>
        $<TARGET_OBJECTS:lhm_tokenizer>
        $<TARGET_OBJECTS:lhm_sampler>)
    target_include_directories(lhm-dbg-logits PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/duma/include)
    target_link_libraries(lhm-dbg-logits PRIVATE duma ${LHM_CUDA_LINK} lhm_common)

    # lhm-dbg-qcheck：量化模型数值校验（f16 源 vs 量化产物的张量级误差）
    add_executable(lhm-dbg-qcheck tools/dbg_qcheck.cpp
        $<TARGET_OBJECTS:lhm_lmf>
        $<TARGET_OBJECTS:lhm_quant>)
    target_include_directories(lhm-dbg-qcheck PRIVATE
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR})
    target_link_libraries(lhm-dbg-qcheck PRIVATE lhm_common)

    # lhm-dbg-kcheck：融合 K-quant 内核 vs 标量参考（真实权重块上对比）
    # 仅 x86_64（依赖 AVX2+FMA），Apple Silicon 等平台跳过
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64|AMD64)")
        add_executable(lhm-dbg-kcheck tools/dbg_kcheck.cpp
            $<TARGET_OBJECTS:lhm_lmf>
            $<TARGET_OBJECTS:lhm_quant>)
        target_include_directories(lhm-dbg-kcheck PRIVATE
            ${PROJECT_SOURCE_DIR}/src
            ${PROJECT_SOURCE_DIR})
        target_link_libraries(lhm-dbg-kcheck PRIVATE lhm_common)
    endif()
endif()

# benchmark -----------------------------------------------------------------
if(LHM_BUILD_BENCH)
    add_subdirectory(benchmark)
endif()

# unit tests ----------------------------------------------------------------
if(LHM_BUILD_TESTS AND LHM_HAS_GTEST)
    add_subdirectory(unittests)
endif()
