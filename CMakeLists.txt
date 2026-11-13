cmake_minimum_required(VERSION 3.20)
project(bpe CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) # lets VS Code / clangd find your headers

# Picks up every .cpp in this folder, including new ones, on each build.
# shortcut: top-level folder only; if you move code into src/, change to src/*.cpp
file(GLOB SOURCES CONFIGURE_DEPENDS *.cpp)

add_executable(bpe ${SOURCES})
target_compile_options(bpe PRIVATE -Wall -Wextra)
