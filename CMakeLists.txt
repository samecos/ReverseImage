cmake_minimum_required(VERSION 3.16)
project(reverse_image CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(OpenCV 4 QUIET COMPONENTS core imgproc)
if(NOT OpenCV_FOUND)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(OPENCV4 REQUIRED IMPORTED_TARGET opencv4)
    set(OPENCV_LINK_TARGET PkgConfig::OPENCV4)
    message(STATUS "Using OpenCV via pkg-config: ${OPENCV4_VERSION}")
else()
    set(OPENCV_LINK_TARGET opencv_core opencv_imgproc)
    message(STATUS "Using OpenCV via find_package: ${OpenCV_VERSION}")
endif()

add_library(reverse_image INTERFACE)
target_include_directories(reverse_image INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(reverse_image INTERFACE ${OPENCV_LINK_TARGET})
target_compile_features(reverse_image INTERFACE cxx_std_17)

add_executable(bench_invert bench/bench_invert.cpp)
target_link_libraries(bench_invert PRIVATE reverse_image)
target_compile_options(bench_invert PRIVATE
    $<$<CONFIG:Release>:-O3 -DNDEBUG -march=native -fno-trapping-math>)

include(CheckIPOSupported)
check_ipo_supported(RESULT _ipo_ok)
if(_ipo_ok)
    set_target_properties(bench_invert PROPERTIES INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
    message(STATUS "LTO enabled for bench_invert")
endif()

message(STATUS "Compiler: ${CMAKE_CXX_COMPILER} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
