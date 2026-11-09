cmake_minimum_required(VERSION 3.25)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)
set(CMAKE_CXX_COMPILER "clang++")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fopenmp=libomp")
if (NOT DEFINED ROCM_PATH)
    set(ROCM_PATH "/opt/rocm")
endif ()
set(CMAKE_HIP_COMPILER "/opt/rocm/bin/amdclang++")
set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -fopenmp=libomp")

if (NOT EXISTS "${ROCM_PATH}")
    message(FATAL_ERROR "ROCm not found at ${ROCM_PATH}. Please install ROCm.")
endif ()

set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS ON)

project(llm)

set(MY_OPENFHE_ROOT "../../deps/openfhe-install")
set(MY_OPENFHE_INC "${MY_OPENFHE_ROOT}/include/openfhe")
set(MY_OPENFHE_LIB "${MY_OPENFHE_ROOT}/lib")

link_directories(${MY_OPENFHE_LIB})

find_package(fideslib REQUIRED CONFIG)

if (fideslib_FOUND)
    message(STATUS "FOUND PACKAGE FIDESlib")
    message(STATUS "FIDESlib Version: ${fideslib_VERSION}")
    message(STATUS "FIDESlib header files location: ${FIDESLIB_INCLUDE_PATH}")
    message(STATUS "FIDESlib lib files location: ${FIDESLIB_LIBRARIES_PATH}")
    message(STATUS "FIDESlib binary files location: ${FIDESLIB_BINARY_PATH}")
    message(STATUS "FIDESlib C++ compiler: ${FIDESLIB_CXX_COMPILER}")
else ()
    message(FATAL_ERROR "PACKAGE FIDESlib NOT FOUND")
endif ()

enable_language(CXX)
set(CMAKE_HIP_ARCHITECTURES "${FIDESLIB_HIP_ARCHITECTURES}")
enable_language(HIP)

find_package(hip REQUIRED HINTS "${ROCM_PATH}/lib/cmake/hip")

include_directories(${OPENMP_INCLUDES})
include_directories(${MY_OPENFHE_INC})
include_directories(${MY_OPENFHE_INC}/pke)
include_directories(${MY_OPENFHE_INC}/core)
include_directories(${MY_OPENFHE_INC}/binfhe)
include_directories(${MY_OPENFHE_INC}/..)

if (CMAKE_BUILD_TYPE STREQUAL "Release")
    include(CheckIPOSupported)
    check_ipo_supported(RESULT supported OUTPUT error)

    if (supported)
        message(STATUS "IPO / LTO enabled")
    else ()
        message(STATUS "IPO / LTO not supported: <${error}>")
    endif ()
endif ()

set(SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src)
message(STATUS "Source dir:  ${SOURCE_DIR}")

file(GLOB_RECURSE CXX_SOURCE_FILES ${SOURCE_DIR}/*.cpp ${SOURCE_DIR}/*.hpp)
file(GLOB_RECURSE CUDA_SOURCE_FILES ${SOURCE_DIR}/*.cu ${SOURCE_DIR}/*.cuh)

set_source_files_properties(${CXX_SOURCE_FILES} PROPERTIES LANGUAGE CXX)
set_source_files_properties(${CUDA_SOURCE_FILES} PROPERTIES LANGUAGE HIP)

set(OPENFHE_STATIC_LIBS
)

add_library(llm STATIC ${CXX_SOURCE_FILES} ${CUDA_SOURCE_FILES})

target_link_libraries(llm PUBLIC fideslib::fideslib)

target_compile_options(llm PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall>
        $<$<COMPILE_LANGUAGE:HIP>:-fgpu-rdc>
        $<$<AND:$<COMPILE_LANGUAGE:HIP>,$<CONFIG:DEBUG>>:-g>
)

set_target_properties(llm PROPERTIES
        HIP_RESOLVE_DEVICE_SYMBOLS ON
        HIP_SEPARABLE_COMPILATION OFF
        POSITION_INDEPENDENT_CODE ON
)

file(GLOB_RECURSE ALL_SOURCE_FILES main/berttiny-all.cu)
set_source_files_properties(${ALL_SOURCE_FILES} PROPERTIES LANGUAGE HIP)
add_executable(berttiny-all ${ALL_SOURCE_FILES})
target_include_directories(berttiny-all PRIVATE ${SOURCE_DIR})
target_link_libraries(berttiny-all PRIVATE llm)
target_link_libraries(berttiny-all PRIVATE ${OPENFHE_STATIC_LIBS})

set_target_properties(berttiny-all PROPERTIES
        HIP_RESOLVE_DEVICE_SYMBOLS ON
        HIP_SEPARABLE_COMPILATION ON
        POSITION_INDEPENDENT_CODE ON
)

foreach (bench client server)
    set_source_files_properties(main/${bench}.cu PROPERTIES LANGUAGE HIP)
    add_executable(${bench} main/${bench}.cu)
    target_include_directories(${bench} PRIVATE ${SOURCE_DIR})
    target_link_libraries(${bench} PRIVATE llm)
    set_target_properties(${bench} PROPERTIES
            HIP_RESOLVE_DEVICE_SYMBOLS ON
            HIP_SEPARABLE_COMPILATION ON
            POSITION_INDEPENDENT_CODE ON
    )
endforeach ()

set(INSTALL_GTEST OFF)
include(FetchContent)
FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG main
)
FetchContent_MakeAvailable(googletest)
enable_testing()

set(TEST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/test)
file(GLOB_RECURSE TEST_SOURCE_FILES ${TEST_DIR}/*.cu ${TEST_DIR}/*.cuh)
set_source_files_properties(${TEST_SOURCE_FILES} PROPERTIES LANGUAGE HIP)

add_executable(berttiny-test ${TEST_SOURCE_FILES})
target_include_directories(berttiny-test PRIVATE ${SOURCE_DIR} ${TEST_DIR})
target_link_libraries(berttiny-test PRIVATE llm)
target_link_libraries(berttiny-test PRIVATE ${OPENFHE_STATIC_LIBS} GTest::gtest GTest::gtest_main)

set_target_properties(berttiny-test PROPERTIES
        HIP_RESOLVE_DEVICE_SYMBOLS ON
        HIP_SEPARABLE_COMPILATION ON
        POSITION_INDEPENDENT_CODE ON
)

add_test(NAME berttiny-test COMMAND berttiny-test)
