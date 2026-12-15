cmake_minimum_required(VERSION 3.22)
project(ferrite_dit_cuda VERSION 0.2.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)

# Put DLLs and EXEs in the same directory so Windows test_fwht256.exe / ferrite_dit_cli.exe
# find ferrite_dit.dll automatically without PATH hacks (#263 P2-3)!
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

# Default triple-arch: sm_86 (Ampere) + sm_89 (Ada) + sm_120 (Blackwell); override for quad-arch 80;86;89;120.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "86;89;120")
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
  src/fdit_darkroom_fx.cu
  src/fdit_lora_fold.cpp
  src/fdit_seedvr2_vae.cu
  src/fdit_seedvr2.cu
  src/fdit_edit_ops.cu
  src/fdit_alpha_decoder.cu
  src/fdit_minimax_vae.cu
  src/fdit_minimax_h3.cu
  src/fdit_samplers.cu
  src/fdit_optical_latents.cu
  src/fdit_face_roi.cu
  src/fdit_zimage.cu
  src/fdit_flux3_engine.cpp
  src/fdit_depth_moge2.cu
  src/fdit_depth_bokeh.cu
  src/fdit_ben3.cu
  src/fdit_helmlab.cu
  src/fdit_pore_graft.cu
  src/fdit_halo_3d.cu
  src/fdit_vision3_grain.cu
  src/fdit_crystal_grade.cu
  src/fdit_vision_metrics.cu
  src/fdit_mask_bank.cu
  src/fdit_spatial_lut.cu
  src/fdit_optical_fingerprint.cu
  src/fdit_mask_feather.cu
  src/fdit_editorial_grade.cu
  # --- Wave-19..24 Photo/Color/Sculpt engines (FD-W19..W24) ---
  src/fdit_auto_balance.cu
  src/fdit_color_match.cu
  src/fdit_color_wheels.cu
  src/fdit_dehaze_clarity.cu
  src/fdit_dodge_burn.cu
  src/fdit_dodge_burn_v2.cu
  src/fdit_freq_sep.cu
  src/fdit_guided_diff_mask.cu
  src/fdit_highlight_recovery.cu
  src/fdit_hsl_selective.cu
  src/fdit_layer_stack.cu
  src/fdit_lens_optics.cu
  src/fdit_local_tonemap.cu
  src/fdit_normal_masks.cu
  src/fdit_optical_sculpt.cu
  src/fdit_lens_match.cu
  src/fdit_u8_f32_bridge.cu
  src/fdit_roi_chain_lock.cu
  src/fdit_skin_blotch_v8.cu
  src/fdit_output_sharpen.cu
  src/fdit_skin_harmonize.cu
  src/fdit_skin_retouch.cu
  src/fdit_tone_curve.cu
  src/fdit_white_balance.cu
  # --- FD-Q21 Zero-Python Pure-CUDA Qwen-Image-2.1 stack (W1..W5d) ---
  # (src/fdit_lora_fold.cpp is already registered above)
  src/fdit_qwen21_vae.cu
  src/fdit_qwen21_dit.cu
  src/fdit_qwen21_fun_ctrl.cu
  src/fdit_qwen3vl_te.cu
  src/fdit_ideogram46.cu
  src/fdit_qwen21_pipeline.cu
  src/fdit_qwen21_tokenizer.cpp
  src/fdit_ntss_relight.cu
)
target_include_directories(ferrite_dit PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(ferrite_dit PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(ferrite_dit PRIVATE FERRITE_DIT_BUILD_DLL)
target_link_libraries(ferrite_dit PRIVATE CUDA::cudart CUDA::cublasLt)

# Mirror the shared library at the top level of the build tree as well (the
# Wave FD-W10 runtime gate inspects <build>/libferrite_dit.so directly while
# consumers keep resolving it from bin/ via BUILD_RPATH).
add_custom_command(TARGET ferrite_dit POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          $<TARGET_FILE:ferrite_dit>
          ${CMAKE_BINARY_DIR}/$<TARGET_FILE_NAME:ferrite_dit>)

if(MSVC)
  target_compile_definitions(ferrite_dit PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(ferrite_dit PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc /utf-8>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4,/utf-8>)
else()
  target_compile_options(ferrite_dit PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
endif()

add_executable(test_fwht256 tests/test_fwht256.cu)
target_link_libraries(test_fwht256 PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_fwht256 PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_fwht256 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc /utf-8>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4,/utf-8>)
endif()

add_executable(ferrite_dit_cli tests/test_flux3_engine.cpp)
target_link_libraries(ferrite_dit_cli PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(ferrite_dit_cli PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(ferrite_dit_cli PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(ferrite_dit_cli PRIVATE -Wall -Wextra)
endif()
add_executable(test_samplers tests/test_samplers.cpp)
target_link_libraries(test_samplers PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_samplers PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_samplers PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_samplers PRIVATE -Wall -Wextra)
endif()
add_executable(test_flux3_comfy_loader tests/test_flux3_comfy_loader.cpp)
target_link_libraries(test_flux3_comfy_loader PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_flux3_comfy_loader PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_flux3_comfy_loader PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_flux3_comfy_loader PRIVATE -Wall -Wextra)
endif()
add_executable(test_optical_v4 tests/test_optical_v4.cpp)
target_link_libraries(test_optical_v4 PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_optical_v4 PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_optical_v4 PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_optical_v4 PRIVATE -Wall -Wextra)
endif()
add_executable(test_face_roi tests/test_face_roi.cpp)
target_link_libraries(test_face_roi PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_face_roi PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_face_roi PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_face_roi PRIVATE -Wall -Wextra)
endif()
add_executable(test_zimage tests/test_zimage.cu)
target_link_libraries(test_zimage PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_zimage PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_zimage PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc /utf-8>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4,/utf-8>)
else()
  target_compile_options(test_zimage PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
endif()
add_executable(test_depth_bokeh tests/test_depth_bokeh.cpp)
target_link_libraries(test_depth_bokeh PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_depth_bokeh PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_depth_bokeh PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_depth_bokeh PRIVATE -Wall -Wextra)
endif()
add_executable(test_ben3 tests/test_ben3.cpp)
target_link_libraries(test_ben3 PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_ben3 PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_ben3 PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_ben3 PRIVATE -Wall -Wextra)
endif()
add_executable(test_fcedit tests/test_fcedit.cpp)
target_link_libraries(test_fcedit PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_fcedit PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_fcedit PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_fcedit PRIVATE -Wall -Wextra)
endif()
add_executable(test_decflow tests/test_decflow.cpp)
target_link_libraries(test_decflow PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_decflow PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_decflow PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_decflow PRIVATE -Wall -Wextra)
endif()
add_executable(test_ot_tone tests/test_ot_tone.cpp)
target_link_libraries(test_ot_tone PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_ot_tone PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_ot_tone PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_ot_tone PRIVATE -Wall -Wextra)
endif()
add_executable(test_helmlab tests/test_helmlab.cpp)
target_link_libraries(test_helmlab PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_helmlab PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_helmlab PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_helmlab PRIVATE -Wall -Wextra)
endif()
add_executable(test_pore_graft tests/test_pore_graft.cpp)
target_link_libraries(test_pore_graft PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_pore_graft PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_pore_graft PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_pore_graft PRIVATE -Wall -Wextra)
endif()
add_executable(test_halo_3d tests/test_halo_3d.cpp)
target_link_libraries(test_halo_3d PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_halo_3d PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_halo_3d PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_halo_3d PRIVATE -Wall -Wextra)
endif()
add_executable(test_vision3_grain tests/test_vision3_grain.cpp)
target_link_libraries(test_vision3_grain PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_vision3_grain PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_vision3_grain PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_vision3_grain PRIVATE -Wall -Wextra)
endif()
add_executable(test_crystal_grade tests/test_crystal_grade.cpp)
target_link_libraries(test_crystal_grade PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_crystal_grade PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_crystal_grade PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_crystal_grade PRIVATE -Wall -Wextra)
endif()
add_executable(test_vision_metrics tests/test_vision_metrics.cpp)
target_link_libraries(test_vision_metrics PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_vision_metrics PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_vision_metrics PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_vision_metrics PRIVATE -Wall -Wextra)
endif()
add_executable(test_mask_bank tests/test_mask_bank.cpp)
target_link_libraries(test_mask_bank PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_mask_bank PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_mask_bank PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_mask_bank PRIVATE -Wall -Wextra)
endif()
add_executable(test_spatial_lut tests/test_spatial_lut.cpp)
target_link_libraries(test_spatial_lut PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_spatial_lut PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_spatial_lut PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_spatial_lut PRIVATE -Wall -Wextra)
endif()
add_executable(test_optical_fingerprint tests/test_optical_fingerprint.cpp)
target_link_libraries(test_optical_fingerprint PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_optical_fingerprint PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_optical_fingerprint PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_optical_fingerprint PRIVATE -Wall -Wextra)
endif()
add_executable(test_mask_feather tests/test_mask_feather.cpp)
target_link_libraries(test_mask_feather PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_mask_feather PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_mask_feather PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_mask_feather PRIVATE -Wall -Wextra)
endif()
add_executable(test_editorial_grade tests/test_editorial_grade.cpp)
target_link_libraries(test_editorial_grade PRIVATE ferrite_dit CUDA::cudart)
if(MSVC)
  target_compile_definitions(test_editorial_grade PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(test_editorial_grade PRIVATE /W4 /EHsc /utf-8)
else()
  target_compile_options(test_editorial_grade PRIVATE -Wall -Wextra)
endif()
# ---------------------------------------------------------------------------
# Helper: register a standalone unit-test executable against ferrite_dit.
# Usage: fdit_add_cuda_test(<target_name> <test_source_file>)
# ---------------------------------------------------------------------------
function(fdit_add_cuda_test target_name src_file)
  add_executable(${target_name} ${src_file})
  target_link_libraries(${target_name} PRIVATE ferrite_dit CUDA::cudart)
  if(MSVC)
    target_compile_definitions(${target_name} PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
    target_compile_options(${target_name} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:/W4 /EHsc /utf-8>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4,/utf-8>)
  else()
    # Per-language options so .cu test sources (nvcc) get -Wall -Wextra forwarded cleanly
    # through -Xcompiler exactly like the library targets (FD-W33c).
    target_compile_options(${target_name} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
  endif()
endfunction()

# Wave-19..24 Photo/Color/Sculpt tests (Wave FD-W20b..W24).
fdit_add_cuda_test(test_auto_balance       tests/test_auto_balance.cpp)
fdit_add_cuda_test(test_color_match        tests/test_color_match.cpp)
fdit_add_cuda_test(test_color_wheels       tests/test_color_wheels.cpp)
fdit_add_cuda_test(test_dehaze_clarity     tests/test_dehaze_clarity.cpp)
fdit_add_cuda_test(test_dodge_burn         tests/test_dodge_burn.cpp)
fdit_add_cuda_test(test_dodge_burn_v2      tests/test_dodge_burn_v2.cpp)
fdit_add_cuda_test(test_freq_sep           tests/test_freq_sep.cpp)
fdit_add_cuda_test(test_guided_diff_mask   tests/test_guided_diff_mask.cpp)
fdit_add_cuda_test(test_highlight_recovery tests/test_highlight_recovery.cpp)
fdit_add_cuda_test(test_hsl_selective      tests/test_hsl_selective.cpp)
fdit_add_cuda_test(test_layer_stack        tests/test_layer_stack.cpp)
fdit_add_cuda_test(test_lens_optics        tests/test_lens_optics.cpp)
fdit_add_cuda_test(test_local_tonemap      tests/test_local_tonemap.cpp)
fdit_add_cuda_test(test_normal_masks       tests/test_normal_masks.cpp)
fdit_add_cuda_test(test_optical_sculpt     tests/test_optical_sculpt.cpp)
fdit_add_cuda_test(test_output_sharpen     tests/test_output_sharpen.cpp)
fdit_add_cuda_test(test_skin_harmonize     tests/test_skin_harmonize.cpp)
fdit_add_cuda_test(test_skin_retouch       tests/test_skin_retouch.cpp)
fdit_add_cuda_test(test_tone_curve         tests/test_tone_curve.cpp)
fdit_add_cuda_test(test_white_balance      tests/test_white_balance.cpp)
# FD-Q21 Zero-Python Pure-CUDA Qwen-Image-2.1 stack tests (W1..W5d).
fdit_add_cuda_test(test_qwen21_vae         tests/test_qwen21_vae.cpp)
fdit_add_cuda_test(test_qwen21_dit         tests/test_qwen21_dit.cpp)
fdit_add_cuda_test(test_qwen21_fun_ctrl    tests/test_qwen21_fun_ctrl.cpp)
fdit_add_cuda_test(test_qwen3vl_te         tests/test_qwen3vl_te.cpp)
fdit_add_cuda_test(test_qwen21_pipeline    tests/test_qwen21_pipeline.cpp)
fdit_add_cuda_test(test_qwen21_tokenizer   tests/test_qwen21_tokenizer.cpp)
# Wave FD-W31f zero-workspace CUDA-Graph-safe uint8 <-> float32 bridge test.
fdit_add_cuda_test(test_u8_f32_bridge      tests/test_u8_f32_bridge.cpp)
# Wave FD-W33a/b/c: Ideogram 4.6 Dev engine suite + Qwen3-VL TE 13-tap multilayer extraction.
fdit_add_cuda_test(test_ideogram46         tests/test_ideogram46.cu)
fdit_add_cuda_test(test_qwen3vl_te_13tap   tests/test_qwen3vl_te_13tap.cu)
# Wave FD-W34a: Ideogram 4.6 SoL verification + ABBA benchmark suite.
fdit_add_cuda_test(test_ideogram46_sol     tests/test_ideogram46_sol.cu)
# Wave FD-W35: Pure-CUDA 26MP 3D-NTSS Relight Compositor verification suite.
fdit_add_cuda_test(test_ntss_relight       tests/test_ntss_relight.cu)
# Mirror the tokenizer unit test at the top level of the build tree so runtime gates can
# execute <build>/test_qwen21_tokenizer directly; libferrite_dit.so is mirrored there too,
# so BUILD_RPATH "$ORIGIN" keeps resolving the shared library (FD-Q21-W5d).
add_custom_command(TARGET test_qwen21_tokenizer POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          $<TARGET_FILE:test_qwen21_tokenizer>
          ${CMAKE_BINARY_DIR}/$<TARGET_FILE_NAME:test_qwen21_tokenizer>)
# Mirror the Wave FD-W33a/b/c unit tests at the top level of the build tree so runtime gates can
# execute <build>/test_ideogram46 and <build>/test_qwen3vl_te_13tap directly; libferrite_dit.so is
# mirrored there too, so BUILD_RPATH "$ORIGIN" keeps resolving the shared library.
add_custom_command(TARGET test_ideogram46 POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          $<TARGET_FILE:test_ideogram46>
          ${CMAKE_BINARY_DIR}/$<TARGET_FILE_NAME:test_ideogram46>)
add_custom_command(TARGET test_qwen3vl_te_13tap POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          $<TARGET_FILE:test_qwen3vl_te_13tap>
          ${CMAKE_BINARY_DIR}/$<TARGET_FILE_NAME:test_qwen3vl_te_13tap>)
# Mirror the Wave FD-W34a SoL suite at the top level of the build tree so runtime gates can
# execute <build>/test_ideogram46_sol directly; libferrite_dit.so is mirrored there too, so
# BUILD_RPATH "$ORIGIN" keeps resolving the shared library.
add_custom_command(TARGET test_ideogram46_sol POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          $<TARGET_FILE:test_ideogram46_sol>
          ${CMAKE_BINARY_DIR}/$<TARGET_FILE_NAME:test_ideogram46_sol>)
add_custom_command(TARGET test_ntss_relight POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          $<TARGET_FILE:test_ntss_relight>
          ${CMAKE_BINARY_DIR}/$<TARGET_FILE_NAME:test_ntss_relight>)

if(UNIX)
  set(FDIT_TEST_TARGETS
    test_fwht256 ferrite_dit_cli test_samplers test_flux3_comfy_loader test_optical_v4 test_face_roi
    test_zimage test_depth_bokeh test_ben3 test_fcedit test_decflow test_ot_tone test_helmlab
    test_pore_graft test_halo_3d test_vision3_grain test_crystal_grade test_vision_metrics
    test_mask_bank test_spatial_lut test_optical_fingerprint test_mask_feather test_editorial_grade
    # Wave-19..24 + FD-Q21 unit tests
    test_auto_balance test_color_match test_color_wheels test_dehaze_clarity
    test_dodge_burn test_dodge_burn_v2 test_freq_sep test_guided_diff_mask
    test_highlight_recovery test_hsl_selective test_layer_stack test_lens_optics
    test_local_tonemap test_normal_masks test_optical_sculpt test_output_sharpen
    test_skin_harmonize test_skin_retouch test_tone_curve test_white_balance
    test_qwen21_vae test_qwen21_dit test_qwen21_fun_ctrl test_qwen3vl_te
    test_qwen21_pipeline test_qwen21_tokenizer test_u8_f32_bridge
    # Wave FD-W33a/b/c Ideogram 4.6 + Qwen3-VL TE 13-tap tests
    test_ideogram46 test_qwen3vl_te_13tap
    # Wave FD-W34a Ideogram 4.6 SoL verification + ABBA suite
    test_ideogram46_sol
    # Wave FD-W35 26MP 3D-NTSS Relight Compositor test
    test_ntss_relight)
  set_target_properties(${FDIT_TEST_TARGETS} PROPERTIES BUILD_RPATH "$ORIGIN")
endif()

