cmake_minimum_required(VERSION 3.18)
project(CKL LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(CUDAToolkit REQUIRED)

include_directories(${CMAKE_SOURCE_DIR}/include)

set(CUDA_SOURCES 
    src/add.cu
    src/reduce.cu)

add_library(ckl ${CUDA_SOURCES})

set(CPU_SOURCES 
    reference/add.cpp
    reference/reduce.cpp)

add_library(reference_ops ${CPU_SOURCES})

target_link_libraries(ckl
    PUBLIC
        CUDA::cudart
)

include(FetchContent)

FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(googletest)

enable_testing()
add_subdirectory(tests)


