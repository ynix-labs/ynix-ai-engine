cmake_minimum_required(VERSION 3.20)
project(ynix_ai_engine VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(ynix_ai_engine
    src/main.cpp
    src/gguf.cpp
    src/model.cpp
    src/quant.cpp
    src/cpu.cpp
    src/ops.cpp
    src/tokenizer.cpp
    src/runtime.cpp
)
set_target_properties(ynix_ai_engine PROPERTIES OUTPUT_NAME "Ynix AI Engine")
target_include_directories(ynix_ai_engine PRIVATE include)
if(MSVC)
    target_compile_options(ynix_ai_engine PRIVATE /W4 /permissive- /EHsc)
else()
    target_compile_options(ynix_ai_engine PRIVATE -Wall -Wextra -Wpedantic)
endif()

