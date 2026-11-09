cmake_minimum_required(VERSION 3.25.2)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)
set(CMAKE_CXX_COMPILER "clang++")

project(resnet20 LANGUAGES CXX)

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

add_library(resnet20_common STATIC
    src/common/cifar.cpp
    src/common/config.cpp
    src/common/model.cpp
    src/common/storage.cpp
    src/common/tensors.cpp)
target_include_directories(resnet20_common PUBLIC src ${OPENFHE_INCLUDE_DIRS})
target_link_libraries(resnet20_common PUBLIC fideslib::fideslib)

add_executable(client
    src/client/main.cpp
    src/client/prepare.cpp
    src/client/verify.cpp)
target_link_libraries(client PRIVATE resnet20_common)

add_executable(server
    src/server/main.cpp
    src/server/benchmark.cpp
    src/server/encrypted_resnet.cpp
    src/server/packing.cpp
    src/server/session.cpp
    src/server/workloads.cpp)
target_link_libraries(server PRIVATE resnet20_common)
