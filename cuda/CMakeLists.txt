cmake_minimum_required(VERSION 3.22)
project(ferrite_dit_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)

# Put DLLs and EXEs in the same directory so Windows test_fwht256.exe / ferrite_dit_cli.exe
# find ferrite_dit.dll automatically without PATH hacks (#263 P2-3)!
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

# Dual-arch default: sm_86 (RTX 3060 8GB/12GB) + sm_120 (RTX 5060 Ti 16GB)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "86;120")
endif()

find_package(CUDAToolkit REQUIRED)

add_library(ferrite_dit SHARED
  src/fdit_convrot_fwht256.cu
  src/fdit_flux3_ops.cu
  src/fdit_int8_gemm.cu
  src/fdit_nvfp4.cu
  src/fdit_sage_attn.cu
  src/fdit_flux2_vae.cu
  src/fdit_qwen3_te.cu
  src/fdit_flux3_engine.cpp
)
target_include_directories(ferrite_dit PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(ferrite_dit PRIVATE FERRITE_DIT_BUILD_DLL)
target_link_libraries(ferrite_dit PRIVATE CUDA::cudart CUDA::cublasLt)

if(MSVC)
  target_compile_definitions(ferrite_dit PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(ferrite_dit PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>)
else()
  target_compile_options(ferrite_dit PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
endif()

add_executable(test_fwht256 tests/test_fwht256.cu)
target_link_libraries(test_fwht256 PRIVATE ferrite_dit CUDA::cudart)

add_executable(ferrite_dit_cli tests/test_flux3_engine.cpp)
target_link_libraries(ferrite_dit_cli PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(ferrite_dit_cli PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(ferrite_dit_cli PRIVATE /W4 /EHsc)
else()
  target_compile_options(ferrite_dit_cli PRIVATE -Wall -Wextra)
endif()
if(UNIX)
  set_target_properties(test_fwht256 ferrite_dit_cli PROPERTIES BUILD_RPATH "$ORIGIN")
endif()
