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
target_compile_options(gpt PRIVATE -Wall -Wextra)

add_executable(tensor_test tests/tensor_test.cpp src/math/Tensor.cpp)
target_compile_options(tensor_test PRIVATE -Wall -Wextra)

add_executable(data_test tests/data_test.cpp src/bpe/bpe.cpp src/data/Dataset.cpp)
target_compile_options(data_test PRIVATE -Wall -Wextra)
