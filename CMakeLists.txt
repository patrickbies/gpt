cmake_minimum_required(VERSION 3.20)
project(gpt CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) # lets VS Code / clangd find your headers

# With no build type CMake passes no -O flag, and training runs ~10x slower.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Picks up every .cpp under src/ (subfolders too), including new ones, on each build.
file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS src/*.cpp)

add_executable(gpt ${SOURCES})
target_include_directories(gpt PRIVATE src) # every #include is written from src/, e.g. "nn/layers/MHA.h"
target_compile_options(gpt PRIVATE -Wall -Wextra)

# Apple's Accelerate framework (ships with macOS) provides the BLAS matmul in Tensor.cpp.
# ACCELERATE_NEW_LAPACK selects its current BLAS interface instead of the deprecated one.
target_link_libraries(gpt PRIVATE "-framework Accelerate")
target_compile_definitions(gpt PRIVATE ACCELERATE_NEW_LAPACK)
