# Copyright (c) 2026 nanbeige43-flm contributors.
cmake_minimum_required(VERSION 3.22)
project(nanbeige43_npu VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(WIN32)
    set(CMAKE_GENERATOR_PLATFORM x64)
    set(CMAKE_VS_PLATFORM_NAME "x64")
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../../build/nanbeige43_npu/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../../build/nanbeige43_npu/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../../build/nanbeige43_npu/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_LIBRARY_OUTPUT_DIRECTORY})
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_RELEASE ${CMAKE_ARCHIVE_OUTPUT_DIRECTORY})

option(FLM_USE_HRX "Build FLM engine libs against the HRX amdxdna runtime instead of XRT" OFF)
if(FLM_USE_HRX)
    include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/flm_hrx.cmake)
    set(XRT_INCLUDE_DIR "" CACHE PATH "Where XRT headers live" FORCE)
    set(XRT_LIB_DIR "" CACHE PATH "Where XRT libs live" FORCE)
    set(FLM_NPU_CORE_LIB ${HRX_LIBRARIES})
    set(FLM_NPU_AIEBU_LIB "")
else()
    include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/flm_xrt_win.cmake)
    set(HRX_INCLUDE_DIRS "")
    set(FLM_NPU_CORE_LIB xrt_coreutil)
    set(FLM_NPU_AIEBU_LIB aiebu_static)
endif()

file(GLOB SOURCES CONFIGURE_DEPENDS "*.cpp")
set(HEADERS
    "nb43_model_def.hpp"
    "nb43_npu_q4k.hpp"
    "nb43_thread_pool.hpp"
)

add_library(nanbeige43_npu SHARED ${SOURCES} ${HEADERS})
set_target_properties(nanbeige43_npu PROPERTIES
    PREFIX ""
    SUFFIX ".dll"
    IMPORT_PREFIX ""
    IMPORT_SUFFIX ".lib"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/../../build/nanbeige43_npu/lib"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/../../build/nanbeige43_npu/lib"
    ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${CMAKE_SOURCE_DIR}/../../build/nanbeige43_npu/lib"
    WINDOWS_EXPORT_ALL_SYMBOLS ON
)

target_include_directories(nanbeige43_npu PUBLIC
    ${CMAKE_SOURCE_DIR}/../../include
    ${CMAKE_SOURCE_DIR}/../q4nx
    ${XRT_INCLUDE_DIR} ${HRX_INCLUDE_DIRS} ${FLM_BOOST_INCLUDE_DIR}
)

target_compile_definitions(nanbeige43_npu PUBLIC
    DISABLE_ABI_CHECK=1
    USEAVX2=1
    _ENABLE_EXTENDED_ALIGNED_STORAGE
    __WINDOWS__
)

# AVX-512, /fp:precise, NO OpenMP (passive nb43_thread_pool.hpp only)
target_compile_options(nanbeige43_npu PUBLIC
    $<$<BOOL:${MSVC}>:/arch:AVX512 /O2 /fp:precise>
    $<$<NOT:$<BOOL:${MSVC}>>:-mavx512f -mavx512vl -mavx512bw -mavx512dq -mfma -O2 -pthread>
)
target_link_options(nanbeige43_npu PUBLIC
    $<$<NOT:$<BOOL:${MSVC}>>:-pthread>
)

if(MSVC)
    if(FLM_USE_HRX)
        set_property(TARGET nanbeige43_npu PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
        target_compile_options(nanbeige43_npu PRIVATE $<$<CONFIG:Debug>:/MDd>$<$<NOT:$<CONFIG:Debug>>:/MD>)
    else()
        set_property(TARGET nanbeige43_npu PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
        target_compile_options(nanbeige43_npu PRIVATE /MT$<$<CONFIG:Debug>:d>)
    endif()
    set_target_properties(nanbeige43_npu PROPERTIES LINK_FLAGS "/MACHINE:X64")
    target_link_libraries(nanbeige43_npu PUBLIC $<$<BOOL:${MSVC}>:msvcrt.lib>)
endif()

target_link_directories(nanbeige43_npu PUBLIC
    ${XRT_LIB_DIR}
    ${FLM_AIEBU_LIB_DIR}
)

set(Q4NPU_EXPRESS_LIB_PATH ${CMAKE_SOURCE_DIR}/../../build/lib/q4_npu_eXpress.lib)
set(DEQUANT_LIB_PATH ${CMAKE_SOURCE_DIR}/../../build/lib/dequant.lib)
set(GEMM_LIB_PATH ${CMAKE_SOURCE_DIR}/../../build/lib/gemm.lib)
set(MHA_LIB_PATH ${CMAKE_SOURCE_DIR}/../../build/lib/mha.lib)

target_link_libraries(nanbeige43_npu PUBLIC
    ${FLM_NPU_CORE_LIB}
    ${FLM_NPU_AIEBU_LIB}
    ${Q4NPU_EXPRESS_LIB_PATH}
    ${DEQUANT_LIB_PATH}
    ${GEMM_LIB_PATH}
    ${MHA_LIB_PATH}
)

add_custom_command(TARGET nanbeige43_npu POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_SOURCE_DIR}/../../build/lib
    COMMAND ${CMAKE_COMMAND} -E copy
        $<TARGET_FILE:nanbeige43_npu>
        ${CMAKE_SOURCE_DIR}/../../build/lib/nanbeige43_npu.dll
    COMMAND ${CMAKE_COMMAND} -E copy
        $<TARGET_IMPORT_FILE:nanbeige43_npu>
        ${CMAKE_SOURCE_DIR}/../../build/lib/nanbeige43_npu.lib
)
