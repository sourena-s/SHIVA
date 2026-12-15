cmake_minimum_required(VERSION 3.18)
project(plink2_gpu LANGUAGES CXX VERSION 0.1.0)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(PG_CUDA "Build the NVIDIA GPU backend (cuBLAS/cuSOLVER)" OFF)
option(PG_NATIVE "Compile with -march=native" ON)

find_package(ZLIB REQUIRED)
find_package(BLAS REQUIRED)
find_package(LAPACK REQUIRED)
find_package(OpenMP REQUIRED)
find_library(ZSTD_LIB NAMES zstd REQUIRED)
find_path(ZSTD_INCLUDE NAMES zstd.h REQUIRED)

set(PG_SOURCES
  src/main.cpp
  src/options.cpp
  src/util.cpp
  src/linalg.cpp
  src/stats.cpp
  src/backend.cpp
  src/sample.cpp
  src/bgen.cpp
  src/gen.cpp
  src/bed.cpp
  src/genosource.cpp
  src/pheno.cpp
  src/glm.cpp
  src/mixglm.cpp
  src/assoc.cpp
  src/mpheno.cpp
  src/regenie1.cpp
  src/regenie2.cpp
  src/genetests.cpp
  src/vctests.cpp
  src/permtree.cpp
  src/perm.cpp
  src/permtail.cpp
  src/permassoc.cpp
)

if(PG_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # 80 = A100, 90 = H100. Override with -DCMAKE_CUDA_ARCHITECTURES=...
    set(CMAKE_CUDA_ARCHITECTURES 80 90)
  endif()
  list(APPEND PG_SOURCES src/backend_cuda.cu)
endif()

add_executable(plink2_gpu ${PG_SOURCES})
target_include_directories(plink2_gpu PRIVATE src ${ZSTD_INCLUDE})
target_link_libraries(plink2_gpu PRIVATE ZLIB::ZLIB ${ZSTD_LIB} ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES} OpenMP::OpenMP_CXX)
target_compile_options(plink2_gpu PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>)
if(PG_NATIVE)
  target_compile_options(plink2_gpu PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
endif()
if(PG_CUDA)
  target_compile_definitions(plink2_gpu PRIVATE PG_HAVE_CUDA=1)
  target_link_libraries(plink2_gpu PRIVATE CUDA::cudart CUDA::cublas CUDA::cusolver)
endif()

install(TARGETS plink2_gpu RUNTIME DESTINATION bin)
