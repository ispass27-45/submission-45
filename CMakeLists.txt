cmake_minimum_required(VERSION 3.25.2)
cmake_policy(VERSION 3.21.3...3.30)

if (NOT DEFINED FIDESLIB_ARCH)
    set(FIDESLIB_ARCH "gfx942" CACHE STRING "Set the backend architecture target.")
endif ()
set(FIDESLIB_NUM_XCD "auto" CACHE STRING "XCDs of the target GPU, for the NTT block remap: auto, or a number (1 disables it).")
if (FIDESLIB_NUM_XCD STREQUAL "auto")
    set(_fideslib_xcd "")
    file(GLOB _fideslib_kfd_nodes "/sys/class/kfd/kfd/topology/nodes/*/properties")
    foreach (_node IN LISTS _fideslib_kfd_nodes)
        file(STRINGS "${_node}" _xcc REGEX "^num_xcc [0-9]+$")
        if (_xcc AND NOT _fideslib_xcd)
            string(REGEX REPLACE "^num_xcc " "" _fideslib_xcd "${_xcc}")
        endif ()
    endforeach ()
    if (NOT _fideslib_xcd OR _fideslib_xcd EQUAL 0)
        set(_fideslib_xcd 1)
        message(WARNING "FIDESlib: no GPU XCD count found; the NTT block remap is off. Set FIDESLIB_NUM_XCD to enable it.")
    endif ()
    set(FIDESLIB_NUM_XCD_USED ${_fideslib_xcd})
else ()
    set(FIDESLIB_NUM_XCD_USED ${FIDESLIB_NUM_XCD})
endif ()
message(STATUS "FIDESlib: XCDs for the NTT block remap: ${FIDESLIB_NUM_XCD_USED}")
set(FIDESLIB_L2_LINE "auto" CACHE STRING "L2 cache line bytes of the target GPU, for the NTT block remap: auto, or a number.")
if (FIDESLIB_L2_LINE STREQUAL "auto")
    set(FIDESLIB_L2_LINE_USED "")
    file(GLOB _fideslib_kfd_nodes "/sys/class/kfd/kfd/topology/nodes/*/properties")
    foreach (_node IN LISTS _fideslib_kfd_nodes)
        file(STRINGS "${_node}" _simd REGEX "^simd_count [1-9][0-9]*$")
        if (NOT _simd OR FIDESLIB_L2_LINE_USED)
            continue()
        endif ()
        get_filename_component(_dir "${_node}" DIRECTORY)
        file(GLOB _caches "${_dir}/caches/*/properties")
        foreach (_cache IN LISTS _caches)
            file(STRINGS "${_cache}" _level REGEX "^level 2$")
            file(STRINGS "${_cache}" _line REGEX "^cache_line_size [0-9]+$")
            if (_level AND _line)
                string(REGEX REPLACE "^cache_line_size " "" FIDESLIB_L2_LINE_USED "${_line}")
                break()
            endif ()
        endforeach ()
    endforeach ()
    if (NOT FIDESLIB_L2_LINE_USED)
        set(FIDESLIB_L2_LINE_USED 128)
    endif ()
else ()
    set(FIDESLIB_L2_LINE_USED ${FIDESLIB_L2_LINE})
endif ()
message(STATUS "FIDESlib: L2 line bytes for the NTT block remap: ${FIDESLIB_L2_LINE_USED}")

set(DEFAULT_BUILD_TYPE "Release")
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    message(STATUS "Setting build type to '${DEFAULT_BUILD_TYPE}' as none was specified.")
    set(CMAKE_BUILD_TYPE "${DEFAULT_BUILD_TYPE}" CACHE STRING "Choose the type of build." FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif ()

if (NOT DEFINED FIDESLIB_INSTALL_PREFIX)
    set(FIDESLIB_INSTALL_PREFIX "/usr/local" CACHE STRING "FIDESlib installation path.")
else ()
    get_filename_component(TMP_PATH_FIDES "${FIDESLIB_INSTALL_PREFIX}" REALPATH BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    message(STATUS "FIDESlib install path at: ${TMP_PATH_FIDES}")
    set(FIDESLIB_INSTALL_PREFIX "${TMP_PATH_FIDES}" CACHE STRING "FIDESlib installation path." FORCE)
endif ()
if (NOT DEFINED OPENFHE_INSTALL_PREFIX)
    set(OPENFHE_INSTALL_PREFIX "/usr/local" CACHE STRING "OpenFHE installation path.")
else ()
    get_filename_component(TMP_PATH_OPENFHE "${OPENFHE_INSTALL_PREFIX}" REALPATH BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    message(STATUS "OpenFHE install path at: ${TMP_PATH_OPENFHE}")
    set(OPENFHE_INSTALL_PREFIX ${TMP_PATH_OPENFHE} CACHE STRING "OpenFHE installation path." FORCE)
endif ()

option(FIDESLIB_INSTALL_OPENFHE "Set ON to install a patched version of OpenFHE." OFF)

option(FIDESLIB_COMPILE_BENCHMARKS "Set ON to compile the FIDESlib benchmark suite." ON)

option(FIDESLIB_COMPILE_TESTS "Set ON to compile the FIDESlib test suite." ON)

option(FIDESLIB_ENABLE_COVERAGE "Build with gcov coverage instrumentation (Debug, --coverage)." OFF)
if (FIDESLIB_ENABLE_COVERAGE)
    set(CMAKE_BUILD_TYPE "Debug" CACHE STRING "" FORCE)
    string(APPEND CMAKE_CXX_FLAGS " --coverage")
    string(APPEND CMAKE_C_FLAGS " --coverage")
    string(APPEND CMAKE_HIP_FLAGS " --coverage")
    string(APPEND CMAKE_EXE_LINKER_FLAGS " --coverage")
    string(APPEND CMAKE_SHARED_LINKER_FLAGS " --coverage")
endif ()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE INTERNAL "")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)
set(CMAKE_C_COMPILER "clang")
set(CMAKE_CXX_COMPILER "clang++")

if (NOT DEFINED ROCM_PATH)
    set(ROCM_PATH "/opt/rocm" CACHE STRING "Path to ROCm installation.")
    message(STATUS "ROCm path at: ${ROCM_PATH}")
else ()
    get_filename_component(TMP_PATH_ROCM "${ROCM_PATH}" REALPATH BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    message(STATUS "ROCm path at: ${TMP_PATH_ROCM}")
    set(ROCM_PATH "${TMP_PATH_ROCM}" CACHE STRING "Path to ROCm installation." FORCE)
endif ()
list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")
set(CMAKE_HIP_PLATFORM "amd")
set(CMAKE_HIP_COMPILER "${ROCM_PATH}/bin/amdclang++")
add_compile_definitions(PUBLIC OCML_BASIC_ROUNDED_OPERATIONS)
add_compile_definitions(FIDESLIB_NUM_XCD=${FIDESLIB_NUM_XCD_USED} FIDESLIB_L2_LINE=${FIDESLIB_L2_LINE_USED})

set(CMAKE_HIP_ARCHITECTURES "${FIDESLIB_ARCH}")
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS ON)
set(CMAKE_HIP_HOST_COMPILER "${CMAKE_CXX_COMPILER}")

project(fideslib VERSION 2.2.0 DESCRIPTION "Homomorphic Encryption Library")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall")
set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -Wall -fgpu-rdc")

enable_language(HIP)
enable_language(CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(FetchContent)
include(CMakePrintHelpers)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(ClangFormat)

set(FIDESLIB_MALLOC "auto" CACHE STRING "Allocator of programs linked against FIDESlib: auto, tbbmalloc, mimalloc or system")
set_property(CACHE FIDESLIB_MALLOC PROPERTY STRINGS auto tbbmalloc mimalloc system)
set(FIDESLIB_MALLOC_USED "system")
if (FIDESLIB_MALLOC STREQUAL "auto" OR FIDESLIB_MALLOC STREQUAL "tbbmalloc")
    find_package(TBB CONFIG QUIET COMPONENTS tbbmalloc tbbmalloc_proxy)
    if (TARGET TBB::tbbmalloc_proxy)
        set(FIDESLIB_MALLOC_USED "tbbmalloc")
    elseif (FIDESLIB_MALLOC STREQUAL "tbbmalloc")
        message(FATAL_ERROR "FIDESLIB_MALLOC=tbbmalloc, but TBB's tbbmalloc_proxy was not found")
    endif ()
endif ()
if (FIDESLIB_MALLOC_USED STREQUAL "system" AND (FIDESLIB_MALLOC STREQUAL "auto" OR FIDESLIB_MALLOC STREQUAL "mimalloc"))
    set(MI_OVERRIDE ON)
    set(MI_BUILD_OBJECT ON)
    set(MI_BUILD_SHARED OFF)
    set(MI_BUILD_STATIC OFF)
    set(MI_BUILD_TESTS OFF)
    set(MI_INSTALL_TOPLEVEL OFF)
    FetchContent_Declare(mimalloc GIT_REPOSITORY https://github.com/microsoft/mimalloc.git GIT_TAG v2.1.7)
    FetchContent_MakeAvailable(mimalloc)
    set(FIDESLIB_MALLOC_USED "mimalloc")
endif ()
message(STATUS "FIDESlib allocator: ${FIDESLIB_MALLOC_USED}")

find_package(hip REQUIRED)
if (NOT hip_FOUND)
    message(FATAL_ERROR "HIP not found!")
else ()
    message(STATUS "HIP found: ${HIP_VERSION}")
    message(STATUS "HIP include path: ${HIP_INCLUDE_DIRS}")
endif ()

find_package(rccl CONFIG HINTS "${ROCM_PATH}/lib/cmake/rccl")
if (rccl_FOUND)
  message(STATUS "Found RCCL: ${rccl_VERSION}")
  add_compile_definitions(MULTI_GPU NCCL RCCL)
	if(EXISTS "${ROCM_PATH}/include/rccl")
		message(STATUS "Adding RCCL include dir: ${ROCM_PATH}/include/rccl")
		include_directories("${ROCM_PATH}/include/rccl")
	else()
		message(FATAL_ERROR "RCCL include dir not found at ${ROCM_PATH}/include/rccl")
	endif()
else()
  message(STATUS "RCCL not found: building without RCCL support")
endif()

set(FIDESLIB_OPENFHE_SOURCE "patch" CACHE STRING
        "How the auto-installer obtains OpenFHE: 'patch' (official v1.6.1 release + deps/fideslib-1.6.1-compile.patch), 'patch-minimal' (v1.6.1 + compile-only deps/fideslib-1.6.1-compile-minimal.patch, without the bit-exact reference changes) or 'port' (fully modified 1.6.1-fideslib fork branch)")
if (FIDESLIB_INSTALL_OPENFHE)
    execute_process(COMMAND ${CMAKE_COMMAND} -E env FIDESLIB_OPENFHE_SOURCE=${FIDESLIB_OPENFHE_SOURCE}
            ./build.sh ${OPENFHE_INSTALL_PREFIX}
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/deps"
            COMMAND_ERROR_IS_FATAL ANY)
endif ()

find_package(OpenFHE 1.6.1 CONFIG EXACT REQUIRED PATHS "${OPENFHE_INSTALL_PREFIX}" NO_DEFAULT_PATH)

option(BUILD_STATIC "Set to ON to include static versions of the library" ON)

if (OpenFHE_FOUND)
    message(STATUS "FOUND PACKAGE OpenFHE")
    message(STATUS "OpenFHE Version: ${BASE_OPENFHE_VERSION}")
    message(STATUS "OpenFHE installed as shared libraries: ${OpenFHE_SHARED}")
    message(STATUS "OpenFHE include files location: ${OpenFHE_INCLUDE}")
    message(STATUS "OpenFHE lib files location: ${OpenFHE_LIBDIR}")
    message(STATUS "OpenFHE Native Backend size: ${OpenFHE_NATIVE_SIZE}")
else ()
    message(FATAL_ERROR "PACKAGE OpenFHE NOT FOUND")
endif ()

set(FIDESLIB_OPENFHE_FMA_FLAGS "")
string(TOLOWER "${OpenFHE_CXX_FLAGS} ${OpenFHE_C_FLAGS}" _fideslib_openfhe_flags_lc)
foreach (_fma_flag -march=native -mcpu=native -mfma -mavx2 -mavx512f -mavx512)
    if (_fideslib_openfhe_flags_lc MATCHES "${_fma_flag}")
        string(APPEND FIDESLIB_OPENFHE_FMA_FLAGS "${_fma_flag} ")
    endif ()
endforeach ()
string(STRIP "${FIDESLIB_OPENFHE_FMA_FLAGS}" FIDESLIB_OPENFHE_FMA_FLAGS)
if (FIDESLIB_OPENFHE_FMA_FLAGS)
    message(WARNING
            "The installed OpenFHE was built with FMA-enabling flags: ${FIDESLIB_OPENFHE_FMA_FLAGS}"
            "FIDESlib's bit-exact CPU/GPU tests will fail. Rebuild OpenFHE with -DWITH_NATIVEOPT=OFF "
            "(the default) and without -mfma/-mavx2/-mavx512f.")
    add_compile_definitions(FIDESLIB_OPENFHE_FMA_FLAGS="${FIDESLIB_OPENFHE_FMA_FLAGS}")
endif ()

include_directories(${OpenFHE_INCLUDE})
include_directories(${OpenFHE_INCLUDE}/third-party/include)
include_directories(${OpenFHE_INCLUDE}/core)
include_directories(${OpenFHE_INCLUDE}/pke)
include_directories(${OpenFHE_INCLUDE}/binfhe)

if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(FIX_OMP_FLAGS "-fopenmp=libomp")
elseif (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(FIX_OMP_FLAGS "-fopenmp")
endif ()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${FIX_OMP_FLAGS}")
set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} ${FIX_OMP_FLAGS}")

if (CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O0")
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -O0 -g")
elseif (CMAKE_BUILD_TYPE STREQUAL "Release")
    include(CheckIPOSupported)
    check_ipo_supported(RESULT supported OUTPUT error)

    if (supported)
        message(STATUS "IPO / LTO enabled")
    else ()
        message(STATUS "IPO / LTO not supported: <${error}>")
    endif ()
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -O3")
elseif (CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -O2 -g")
elseif (CMAKE_BUILD_TYPE STREQUAL "MinSizeRel")
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -Os")
endif ()

set(CMAKE_INSTALL_PREFIX "${FIDESLIB_INSTALL_PREFIX}")

set(INSTALL_INCLUDE_DIR "${CMAKE_INSTALL_INCLUDEDIR}/${PROJECT_NAME}")
set(INSTALL_LIBRARY_DIR "${CMAKE_INSTALL_LIBDIR}")
set(INSTALL_BINARY_DIR "${CMAKE_INSTALL_BINDIR}")
set(INSTALL_DATA_DIR "${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}/cmake")

set(SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(API_DIR "${CMAKE_CURRENT_SOURCE_DIR}/api")

file(GLOB_RECURSE SOURCE_FILES_HIP ${SOURCE_DIR}/*.cu)
file(GLOB_RECURSE SOURCE_FILES_CXX ${SOURCE_DIR}/*.cpp)
file(GLOB_RECURSE HEADER_FILES_HIP ${SOURCE_DIR}/*.cuh)
file(GLOB_RECURSE HEADER_FILES_CXX ${SOURCE_DIR}/*.hpp ${SOURCE_DIR}/*.h ${SOURCE_DIR}/*.inc)
set_source_files_properties(${SOURCE_FILES_HIP} ${HEADER_FILES_HIP} PROPERTIES LANGUAGE HIP)
set_source_files_properties(${SOURCE_FILES_CXX} ${HEADER_FILES_CXX} PROPERTIES LANGUAGE CXX)

file(GLOB_RECURSE SOURCE_FILES_API ${API_DIR}/*.cpp)
file(GLOB_RECURSE HEADER_FILES_PUBLIC ${API_DIR}/*.hpp)
set_source_files_properties(${HEADER_FILES_PUBLIC} ${SOURCE_FILES_API} PROPERTIES LANGUAGE CXX)

add_library(fideslib STATIC)

target_sources(fideslib PRIVATE ${SOURCE_FILES_CXX} ${SOURCE_FILES_HIP} ${SOURCE_FILES_API})
target_sources(fideslib PRIVATE
        FILE_SET private_headers
        TYPE HEADERS
        BASE_DIRS "${SOURCE_DIR}"
        DESTINATION "${INSTALL_INCLUDE_DIR}"
        FILES ${HEADER_FILES_CXX} ${HEADER_FILES_HIP}
)
target_sources(fideslib PUBLIC
        FILE_SET public_headers
        TYPE HEADERS
        BASE_DIRS "${API_DIR}"
        DESTINATION "${INSTALL_INCLUDE_DIR}"
        FILES ${HEADER_FILES_PUBLIC}
)

target_link_libraries(fideslib
        PRIVATE "${OpenFHE_LIBDIR}/libOPENFHEpke_static.a"
        PRIVATE "${OpenFHE_LIBDIR}/libOPENFHEbinfhe_static.a"
        PRIVATE "${OpenFHE_LIBDIR}/libOPENFHEcore_static.a"
)

target_link_libraries(fideslib
    PUBLIC hip::host
    PUBLIC hip::device
)

target_link_options(fideslib PRIVATE -static-libstdc++ -static-libgcc)

if (rccl_FOUND)
    message(STATUS "FIDESlib linked against RCCL")
    target_link_libraries(fideslib PRIVATE rccl)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DRCCL")
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -DRCCL")
endif ()

target_link_libraries(fideslib PRIVATE "${ROCM_PATH}/lib/libroctx64.so")

if (FIDESLIB_MALLOC_USED STREQUAL "tbbmalloc")
    target_link_libraries(fideslib INTERFACE "-Wl,--push-state,--no-as-needed" TBB::tbbmalloc_proxy "-Wl,--pop-state")
elseif (FIDESLIB_MALLOC_USED STREQUAL "mimalloc")
    target_sources(fideslib INTERFACE "$<BUILD_INTERFACE:$<TARGET_OBJECTS:mimalloc-obj>>")
    install(FILES "$<TARGET_OBJECTS:mimalloc-obj>" DESTINATION "${INSTALL_LIBRARY_DIR}" RENAME fideslib-mimalloc.o)
endif ()

set_target_properties(fideslib PROPERTIES
        HIP_SEPARABLE_COMPILATION ON
        POSITION_INDEPENDENT_CODE ON
        HIP_RESOLVE_DEVICE_SYMBOLS ON
        PREFIX ""
)

add_executable(gpu-test)

file(GLOB_RECURSE GPUTEST_SOURCES other/GPUTest.cpp)
set_source_files_properties(${GPUTEST_SOURCES} PROPERTIES LANGUAGE HIP)

target_sources(gpu-test PRIVATE ${GPUTEST_SOURCES})
set_target_properties(gpu-test PROPERTIES
        POSITION_INDEPENDENT_CODE ON
)

target_link_libraries(gpu-test
        PRIVATE hip::host
)

set_target_properties(gpu-test PROPERTIES
        HIP_RESOLVE_DEVICE_SYMBOLS ON
        HIP_SEPARABLE_COMPILATION ON
        POSITION_INDEPENDENT_CODE ON
)

add_executable(dummy)

file(GLOB_RECURSE DUMMY_SOURCES other/Dummy.cpp)
set_source_files_properties(${DUMMY_SOURCES} PROPERTIES LANGUAGE CXX)

target_sources(dummy PRIVATE ${DUMMY_SOURCES})
target_sources(dummy PUBLIC
        FILE_SET dependency_headers
        TYPE HEADERS
        BASE_DIRS ${SOURCE_DIR}
        FILES ${HEADER_FILES_HIP} ${HEADER_FILES_CXX}
)

target_link_libraries(dummy
        PRIVATE fideslib
)

set_target_properties(dummy PROPERTIES
        HIP_RESOLVE_DEVICE_SYMBOLS ON
        HIP_SEPARABLE_COMPILATION ON
        POSITION_INDEPENDENT_CODE ON
)

install(
        TARGETS fideslib
        EXPORT ${PROJECT_NAME}Targets
        LIBRARY DESTINATION "${INSTALL_LIBRARY_DIR}"
        ARCHIVE DESTINATION "${INSTALL_LIBRARY_DIR}"
        RUNTIME DESTINATION "${INSTALL_BINARY_DIR}"
        INCLUDES DESTINATION "${INSTALL_INCLUDE_DIR}"
        FILE_SET public_headers DESTINATION "${INSTALL_INCLUDE_DIR}"
        FILE_SET private_headers DESTINATION "${INSTALL_INCLUDE_DIR}"
)

install(
        EXPORT ${PROJECT_NAME}Targets
        FILE ${PROJECT_NAME}Targets.cmake
        NAMESPACE ${PROJECT_NAME}::
        DESTINATION "${INSTALL_DATA_DIR}"
)

configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/${PROJECT_NAME}Config.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake"
        INSTALL_DESTINATION "${INSTALL_DATA_DIR}"
)

configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/${PROJECT_NAME}ConfigVersion.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}ConfigVersion.cmake"
        @ONLY
)

install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}ConfigVersion.cmake"
        DESTINATION "${INSTALL_DATA_DIR}"
)

install(
        DIRECTORY "${SOURCE_DIR}/"
        DESTINATION "${INSTALL_INCLUDE_DIR}"
        FILES_MATCHING
        PATTERN "*.hpp"
        PATTERN "*.h"
        PATTERN "*.cuh"
        PATTERN "*.inc"
)

if (FIDESLIB_COMPILE_TESTS)

    set(INSTALL_GTEST OFF)

    FetchContent_Declare(googletest GIT_REPOSITORY https://github.com/google/googletest.git GIT_TAG main)
    FetchContent_MakeAvailable(googletest)
    include(GoogleTest)

    set(TEST_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/test)

    file(GLOB_RECURSE TEST_SOURCE ${TEST_SOURCE_DIR}/*.cpp ${TEST_SOURCE_DIR}/*.cu)
    set_source_files_properties(${TEST_SOURCE} PROPERTIES LANGUAGE HIP)

    add_executable(fideslib-test)

    target_sources(fideslib-test PRIVATE ${TEST_SOURCE})

    target_sources(fideslib-test PRIVATE
            FILE_SET dependency_headers
            TYPE HEADERS
            BASE_DIRS ${SOURCE_DIR}
            FILES ${HEADER_FILES_HIP} ${HEADER_FILES_CXX}
    )

    target_link_libraries(fideslib-test
            PRIVATE gtest
            PRIVATE gtest_main
            PRIVATE fideslib
    )

    set_target_properties(fideslib-test PROPERTIES
            HIP_RESOLVE_DEVICE_SYMBOLS ON
            HIP_SEPARABLE_COMPILATION ON
            POSITION_INDEPENDENT_CODE ON
    )

endif ()

if (FIDESLIB_COMPILE_BENCHMARKS)

    set(BENCHMARK_ENABLE_INSTALL OFF)
    set(BENCHMARK_INSTALL_DOCS OFF)
    set(BENCHMARK_DOWNLOAD_DEPENDENCIES ON)

    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_EXCEPTIONS ON CACHE BOOL "" FORCE)
    set(HAVE_STD_REGEX ON CACHE BOOL "" FORCE)

    FetchContent_Declare(benchmark GIT_REPOSITORY https://github.com/google/benchmark.git GIT_TAG main)
    FetchContent_MakeAvailable(benchmark)

    set(BENCH_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/bench)

    file(GLOB_RECURSE BENCH_SOURCE_FILES ${BENCH_SOURCE_DIR}/*.cu ${BENCH_SOURCE_DIR}/*.cpp)
    set_source_files_properties(${BENCH_SOURCE_FILES} PROPERTIES LANGUAGE HIP)

    add_executable(fideslib-bench)

    target_sources(fideslib-bench PRIVATE ${BENCH_SOURCE_FILES})
    target_sources(fideslib-bench PUBLIC
            FILE_SET dependency_headers
            TYPE HEADERS
            BASE_DIRS ${SOURCE_DIR}
            FILES ${HEADER_FILES_HIP} ${HEADER_FILES_CXX}
    )

    target_link_libraries(fideslib-bench
            PRIVATE benchmark::benchmark
            PRIVATE fideslib
    )

    set_target_properties(fideslib-bench PROPERTIES
            HIP_RESOLVE_DEVICE_SYMBOLS ON
            HIP_SEPARABLE_COMPILATION ON
            POSITION_INDEPENDENT_CODE ON
    )

endif ()
