cmake_minimum_required(VERSION 3.20)
project(ynix_ai_engine VERSION 0.2.0 LANGUAGES C CXX)

set(YNIX_TOKEN_TILE_WIDTH 8 CACHE STRING "Largura do tile de tokens GEMV Vulkan (4, 8 ou 16)")
if(NOT YNIX_TOKEN_TILE_WIDTH MATCHES "^(4|8|16)$")
    message(FATAL_ERROR "YNIX_TOKEN_TILE_WIDTH deve ser 4, 8 ou 16")
endif()
set(YNIX_PREFILL_TOKEN_TILE_WIDTH 8 CACHE STRING "Largura do tile de tokens GEMV Vulkan no prefill (4, 8 ou 16)")
if(NOT YNIX_PREFILL_TOKEN_TILE_WIDTH MATCHES "^(4|8|16)$")
    message(FATAL_ERROR "YNIX_PREFILL_TOKEN_TILE_WIDTH deve ser 4, 8 ou 16")
endif()
set(YNIX_PREFILL_WORKGROUP_SIZE 64 CACHE STRING "Invocations por workgroup do GEMV Vulkan de prefill (64, 128 ou 256)")
if(NOT YNIX_PREFILL_WORKGROUP_SIZE MATCHES "^(64|128|256)$")
    message(FATAL_ERROR "YNIX_PREFILL_WORKGROUP_SIZE deve ser 64, 128 ou 256")
endif()
set(YNIX_OUTPUT_ROW_TILE 1 CACHE STRING "Largura do tile de linhas de saída GEMV Vulkan (1, 2 ou 4)")
if(NOT YNIX_OUTPUT_ROW_TILE MATCHES "^(1|2|4)$")
    message(FATAL_ERROR "YNIX_OUTPUT_ROW_TILE deve ser 1, 2 ou 4")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Threads REQUIRED)

add_library(ynix_ai_engine_core STATIC
    src/gguf.cpp
    src/model.cpp
    src/quant.cpp
    src/cpu.cpp
    src/ops.cpp
    src/tokenizer.cpp
    src/sampler.cpp
    src/runtime.cpp
    src/vulkan_backend.cpp
    src/json.cpp
    third_party/volk/volk.c
)
target_include_directories(ynix_ai_engine_core PUBLIC include PRIVATE
    third_party/volk
    third_party/Vulkan-Headers/include
)
target_link_libraries(ynix_ai_engine_core PUBLIC Threads::Threads)
target_compile_definitions(ynix_ai_engine_core PRIVATE
    YNIX_TOKEN_TILE_WIDTH=${YNIX_TOKEN_TILE_WIDTH}
    YNIX_PREFILL_TOKEN_TILE_WIDTH=${YNIX_PREFILL_TOKEN_TILE_WIDTH}
    YNIX_PREFILL_WORKGROUP_SIZE=${YNIX_PREFILL_WORKGROUP_SIZE}
    YNIX_OUTPUT_ROW_TILE=${YNIX_OUTPUT_ROW_TILE}
)

add_executable(ynix_ai_engine src/main.cpp)
target_link_libraries(ynix_ai_engine PRIVATE ynix_ai_engine_core Psapi)
set_target_properties(ynix_ai_engine PROPERTIES OUTPUT_NAME "Ynix AI Engine")

add_executable(ynix_ai_engine_server src/server_main.cpp)
target_link_libraries(ynix_ai_engine_server PRIVATE ynix_ai_engine_core ws2_32)
set_target_properties(ynix_ai_engine_server PROPERTIES OUTPUT_NAME "Ynix AI Engine Server")
foreach(target ynix_ai_engine_core ynix_ai_engine ynix_ai_engine_server)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endforeach()
if(NOT MSVC)
    set_source_files_properties(third_party/volk/volk.c PROPERTIES COMPILE_OPTIONS "-w")
    set_source_files_properties(src/vulkan_backend.cpp PROPERTIES COMPILE_OPTIONS "-Wno-missing-field-initializers")
endif()
if(MINGW)
    target_link_options(ynix_ai_engine PRIVATE -municode)
    target_link_options(ynix_ai_engine_server PRIVATE -municode)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(ynix_ai_engine_core_tests tests/test_core.cpp)
    target_link_libraries(ynix_ai_engine_core_tests PRIVATE ynix_ai_engine_core)
    add_test(NAME core COMMAND ynix_ai_engine_core_tests)
endif()

