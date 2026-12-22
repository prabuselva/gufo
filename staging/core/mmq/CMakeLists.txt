# Vendored GGML MMQ tier (Q4_K/Q5_K/Q5_1/Q8_0 routed + dense GEMM).
#
# Fork-side home for the tree that upstream's layer split removed from
# src/models/qwen38_flash_next/kernels/rocm/mmq. Keeping it under the
# fork-only staging/ tree means upstream never creates or edits this path, so
# future upstream merges see no delete/modify conflict. The only consumers are
# the staging model kernels (gemma4, qwen36_a3b), which link
# gufo_qwen38_flash_next_mmq by name and `#include "qfn_mmq.h"` from the SYSTEM
# include directory this target exports. See VENDOR.md for provenance.

add_library(gufo_qwen38_flash_next_mmq STATIC EXCLUDE_FROM_ALL
  qfn_ggml_stubs.hip.cpp
  qfn_mmq.hip.cpp
  mmid.hip.cpp
  mmvq.hip.cpp
  moe_wave32.hip.cpp
  quantize.hip.cpp)

set_source_files_properties(
  qfn_ggml_stubs.hip.cpp qfn_mmq.hip.cpp mmid.hip.cpp
  mmvq.hip.cpp moe_wave32.hip.cpp quantize.hip.cpp
  PROPERTIES LANGUAGE HIP)

set_target_properties(gufo_qwen38_flash_next_mmq PROPERTIES
  HIP_STANDARD 17
  HIP_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON)

target_compile_definitions(gufo_qwen38_flash_next_mmq PRIVATE
  GGML_HIP_NO_VMM ENGINE_ENABLE_HIP=1)

target_compile_options(gufo_qwen38_flash_next_mmq PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:${GUFO_CLANG_OPTION}-O3;${GUFO_CLANG_OPTION}-ffast-math;${GUFO_CLANG_OPTION}-fno-finite-math-only;-Wno-unused-value;-Wno-unused-command-line-argument>)

target_include_directories(gufo_qwen38_flash_next_mmq SYSTEM PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(gufo_qwen38_flash_next_mmq PUBLIC hip::host roc::hipblas)
