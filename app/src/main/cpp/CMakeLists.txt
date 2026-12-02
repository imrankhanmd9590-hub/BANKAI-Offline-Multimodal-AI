cmake_minimum_required(VERSION 3.22.1)

project(smolvlm_jni LANGUAGES CXX)

set(LLAMA_CPP_ROOT "$ENV{HOME}/llama.cpp")

if(NOT EXISTS "${LLAMA_CPP_ROOT}/include/llama.h")
    message(FATAL_ERROR "llama.cpp headers not found")
endif()

add_library(llama SHARED IMPORTED)
set_target_properties(llama PROPERTIES
    IMPORTED_LOCATION
    "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}/libllama.so"
)

add_library(mtmd SHARED IMPORTED)
set_target_properties(mtmd PROPERTIES
    IMPORTED_LOCATION
    "${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}/libmtmd.so"
)

add_library(
    smolvlm_jni
    SHARED
    smolvlm_jni.cpp
)

target_compile_features(smolvlm_jni PRIVATE cxx_std_17)

target_include_directories(smolvlm_jni PRIVATE
    "${LLAMA_CPP_ROOT}/include"
    "${LLAMA_CPP_ROOT}/ggml/include"
    "${LLAMA_CPP_ROOT}/tools/mtmd"
)

find_library(log-lib log)

target_link_libraries(smolvlm_jni PRIVATE
    llama
    mtmd
    ${log-lib}
)
