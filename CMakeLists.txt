# [tachyscribe] Сборка: Windows (MSVC 2019+ и CUDA 12.x) и Linux (gcc 9+ и CUDA 12.x).
#   cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build
# Выход: build/tachyscribe (движок и сервер), build/tachyscribe-cli (клиент сервера, без CUDA).
# Карты: ядра на int4-MMA (mma.m8n8k32.s4) — Turing, Ampere, Ada (RTX 20xx–40xx, GTX 16xx, T4, A10, L4 …).
cmake_minimum_required(VERSION 3.20)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # 75 — Turing, 80 — A100, 86 — RTX 30xx, 89 — RTX 40xx; быстрая сборка под свою карту: -DCMAKE_CUDA_ARCHITECTURES=native
    set(CMAKE_CUDA_ARCHITECTURES 75-real 80-real 86-real 89-real)
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

project(tachyscribe LANGUAGES C CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)

option(TA_AVX2 "Build the CPU code with AVX2" ON)

if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")  # /MT: без зависимости от VC++ Redistributable
    set(TA_HOST_FLAGS /utf-8 /O2 /EHsc /wd4819)
    if(TA_AVX2)
        list(APPEND TA_HOST_FLAGS /arch:AVX2)
    endif()
else()
    set(TA_HOST_FLAGS -O2 -Wall -Wno-unused-function -Wno-sign-compare)
    if(TA_AVX2)
        list(APPEND TA_HOST_FLAGS -mavx2 -mfma)
    endif()
endif()

# HTTP отдельно: httplib без CUDA собирается быстрее и без предупреждений nvcc
add_library(ta_http STATIC src/http.cpp)
target_compile_options(ta_http PRIVATE ${TA_HOST_FLAGS})
target_link_libraries(ta_http PUBLIC Threads::Threads)
if(WIN32)
    target_link_libraries(ta_http PUBLIC ws2_32)
endif()

add_executable(tachyscribe src/main.cu)
string(REPLACE ";" "," TA_XHOST "${TA_HOST_FLAGS}")
target_compile_options(tachyscribe PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -use_fast_math --threads 0 -diag-suppress=128 -Xcompiler=${TA_XHOST}>)
set_target_properties(tachyscribe PROPERTIES CUDA_RUNTIME_LIBRARY Static)
target_link_libraries(tachyscribe PRIVATE ta_http Threads::Threads)
if(NOT WIN32)
    target_link_libraries(tachyscribe PRIVATE dl rt)
endif()

add_executable(tachyscribe-cli src/client.cpp)
target_compile_options(tachyscribe-cli PRIVATE ${TA_HOST_FLAGS})
