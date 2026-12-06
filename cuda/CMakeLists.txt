cmake_minimum_required(VERSION 3.22)
project(ferrite_dit_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)

# Dual-arch default: sm_86 (RTX 3060 8GB/12GB) + sm_120 (RTX 5060 Ti 16GB)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "86;120")
endif()

add_library(ferrite_dit SHARED src/fdit_convrot_fwht256.cu)
target_include_directories(ferrite_dit PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(ferrite_dit PRIVATE FERRITE_DIT_BUILD_DLL)
if(MSVC)
  target_compile_options(ferrite_dit PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>)
else()
  target_compile_options(ferrite_dit PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
endif()

add_executable(test_fwht256 tests/test_fwht256.cu)
target_link_libraries(test_fwht256 PRIVATE ferrite_dit)
