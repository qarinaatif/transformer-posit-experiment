cmake_minimum_required(VERSION 3.16)

project(trans_posit LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(trans_posit
    src/main.cpp
    src/data_loader.cpp
)

target_include_directories(trans_posit PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/config
)

# Universal library headers
if(EXISTS "${PROJECT_SOURCE_DIR}/third_party/universal/include")
    target_include_directories(trans_posit PRIVATE
        ${PROJECT_SOURCE_DIR}/third_party/universal/include
        ${PROJECT_SOURCE_DIR}/third_party/universal/include/sw
    )
endif()

if(MSVC)
    target_compile_options(trans_posit PRIVATE /W4)
else()
    target_compile_options(trans_posit PRIVATE
        -Wall
        -Wextra
        -Wpedantic
    )
endif()
