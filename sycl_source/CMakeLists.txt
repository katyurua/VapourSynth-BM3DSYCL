if(WIN32)
    cmake_minimum_required(VERSION 3.23)
else()
    cmake_minimum_required(VERSION 3.20.5)
endif()

project(BM3DSYCL LANGUAGES CXX)

set(SYCL_TARGETS "spir64,spir64_gen" CACHE STRING "SYCL target triples")
set(SYCL_AOT_DEVICE "bmg-g21" CACHE STRING "ocloc AOT target device for spir64_gen")
set(SYCL_SUBGROUP_SIZE "16" CACHE STRING "SYCL required sub-group size (16 for Xe2 / Arc B580)")

find_package(IntelSYCL REQUIRED CONFIG)

add_library(bm3dsycl SHARED source.cpp kernel.cpp)

target_include_directories(bm3dsycl PRIVATE ${VAPOURSYNTH_INCLUDE_DIRECTORY})

target_compile_definitions(bm3dsycl PRIVATE SUBGROUP_SIZE=${SYCL_SUBGROUP_SIZE})

set_target_properties(bm3dsycl PROPERTIES
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON)

add_sycl_to_target(
    TARGET bm3dsycl
    SOURCES source.cpp kernel.cpp)

# AOT compilation for Intel Arc B580 (BMG-G21) + SPIR-V fallback
target_compile_options(bm3dsycl PRIVATE -fsycl -fsycl-targets=${SYCL_TARGETS})
target_link_options(bm3dsycl PRIVATE -fsycl -fsycl-targets=${SYCL_TARGETS})

if(SYCL_TARGETS MATCHES "spir64_gen" AND NOT SYCL_AOT_DEVICE STREQUAL "")
    target_link_options(bm3dsycl PRIVATE
        "-Xsycl-target-backend=spir64_gen"
        "-device ${SYCL_AOT_DEVICE}")
endif()

install(TARGETS bm3dsycl
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
