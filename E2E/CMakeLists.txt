cmake_minimum_required(VERSION 3.24)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(E2E LANGUAGES C CXX CUDA ASM)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
find_package(CUDAToolkit REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(OpenMP REQUIRED)
get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(UTIL ${ROOT}/PLONK/utils)
set(BLST ${ROOT}/PLONK/blst)
add_library(field STATIC ${BLST}/src/assembly.S ${BLST}/src/server.c)
target_include_directories(field PRIVATE ${BLST}/include)
target_compile_options(field PRIVATE -O3 -fno-builtin)
file(GLOB_RECURSE SHIM ${ROOT}/caffe/*.cpp ${UTIL}/*.cpp)
add_library(operators STATIC ${SHIM} ${UTIL}/function.cu ${UTIL}/zk_function.cu
    ${UTIL}/mont/cuda/mont_arithmetic.cu ${UTIL}/zkp/cuda/zksnark_ntt.cu
    ${UTIL}/zkp/cuda/zksnark_msm.cu ${UTIL}/zkp/cuda/zksnark_compute_query_table.cu
    ${UTIL}/zkp/cuda/zksnark_padding.cu ${UTIL}/zkp/cuda/zksnark_lookup.cu)
target_include_directories(operators PUBLIC
    ${ROOT} ${BLST}/include ${UTIL}/mont ${UTIL}/zkp
    ${UTIL}/zkp/cuda/zksnark_ntt/parameters)
target_link_libraries(operators PUBLIC field CUDA::cudart ${CMAKE_DL_LIBS})
target_compile_options(operators PUBLIC
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo;-Xcompiler=-fno-strict-aliasing;-Xcompiler=-fopenmp>
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-Wno-subobject-linkage>)

add_executable(E2E ${ROOT}/e2e.cu fast_msm.cu)
target_link_libraries(E2E PRIVATE operators OpenSSL::Crypto OpenMP::OpenMP_CXX)
target_compile_definitions(E2E PRIVATE INPUT_ROOT="${ROOT}")
