cmake_minimum_required(VERSION 3.25.2)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)
set(CMAKE_CXX_COMPILER "clang++")

project(logreg LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(fideslib REQUIRED CONFIG)

set(CMAKE_CXX_COMPILER ${FIDESLIB_CXX_COMPILER})
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${FIDESLIB_CXX_FLAGS}")

set(OPENFHE_INCLUDE_DIRS
    ${OpenFHE_INCLUDE}
    ${OpenFHE_INCLUDE}/core
    ${OpenFHE_INCLUDE}/pke
    ${OpenFHE_INCLUDE}/binfhe
    ${OpenFHE_INCLUDE}/third-party/include)

add_library(logreg_common STATIC
    src/common/config.cpp
    src/common/dataset.cpp
    src/common/model.cpp
    src/common/packing.cpp
    src/common/storage.cpp)
target_include_directories(logreg_common PUBLIC src ${OPENFHE_INCLUDE_DIRS})
target_link_libraries(logreg_common PUBLIC fideslib::fideslib)

add_executable(client
    src/client/main.cpp
    src/client/prepare.cpp
    src/client/verify.cpp)
target_link_libraries(client PRIVATE logreg_common)

add_executable(server
    src/server/main.cpp
    src/server/benchmark.cpp
    src/server/encrypted_model.cpp
    src/server/session.cpp
    src/server/workloads.cpp)
target_link_libraries(server PRIVATE logreg_common)
