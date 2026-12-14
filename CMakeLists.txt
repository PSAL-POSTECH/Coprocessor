cmake_minimum_required(VERSION 3.16)
project(Coprocessor CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(CheckIPOSupported)
check_ipo_supported(RESULT CP_IPO)

# src/cp.cc: the bodies of include/cp/*.hpp, hidden so every model library keeps its own copy.
add_library(cp STATIC src/cp.cc)
target_include_directories(cp PUBLIC include)
target_compile_features(cp PUBLIC cxx_std_17)
set_target_properties(cp PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  INTERPROCEDURAL_OPTIMIZATION ${CP_IPO})

function(cp_add_model name source)
  add_library(${name} SHARED ${source})
  target_link_libraries(${name} PRIVATE cp)
  set_target_properties(${name} PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    INTERPROCEDURAL_OPTIMIZATION ${CP_IPO})
endfunction()

cp_add_model(print_args examples/print_args/print_args.cc)
# examples/exp_unit: the smallest cp model, the README's tutorial: one component, one instruction, one pipeline.
cp_add_model(exp_unit examples/exp_unit/exp_unit.cc)
cp_add_model(tpu examples/tpu/tpu.cc)
cp_add_model(tpuv6e examples/tpuv6e/tpuv6e.cc)
cp_add_model(tpuv3 examples/tpuv3/tpuv3.cc)
# examples/tpuv6e and examples/tpuv3 are the tpu example's units, its matrix unit among them, as tpu/<unit>.hpp.
target_include_directories(tpuv6e PRIVATE examples)
target_include_directories(tpuv3 PRIVATE examples)
# -ffp-contract=off keeps the other units' sums a product rounded, then a sum rounded; the matrix unit's own fused multiply-adds are written out.
target_compile_options(tpuv6e PRIVATE -ffp-contract=off)
target_compile_options(tpuv3 PRIVATE -ffp-contract=off)
# The matrix unit needs AVX2 and FMA on x86-64, and the dot product (sdot) on aarch64.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(tpuv6e PRIVATE -mavx2 -mfma)
  target_compile_options(tpuv3 PRIVATE -mavx2 -mfma)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  target_compile_options(tpuv6e PRIVATE -march=armv8.2-a+dotprod)
  target_compile_options(tpuv3 PRIVATE -march=armv8.2-a+dotprod)
endif()
cp_add_model(pipelined tests/pipeline/pipelined.cc)

cp_add_model(reports tests/contract/reports.cc)
cp_add_model(timing tests/contract/timing.cc)

# tests/contract: one source built twice under the same class name, hidden and not.
foreach(which 1 2)
  cp_add_model(same_name_${which} tests/contract/same_name.cc)
  target_compile_definitions(same_name_${which} PRIVATE WHICH=${which})
  cp_add_model(same_name_default_${which} tests/contract/same_name.cc)
  target_compile_definitions(same_name_default_${which} PRIVATE WHICH=${which})
  set_target_properties(same_name_default_${which} PROPERTIES
    CXX_VISIBILITY_PRESET default
    VISIBILITY_INLINES_HIDDEN OFF)
endforeach()

# tests/contract: a descriptor written by hand, with `ready` and without; three libraries a caller must refuse.
cp_add_model(ready_only tests/contract/by_hand.cc)
target_compile_definitions(ready_only PRIVATE READY=1)
cp_add_model(no_optional tests/contract/by_hand.cc)
target_compile_definitions(no_optional PRIVATE READY=0)
cp_add_model(null_descriptor tests/contract/refused.cc)
target_compile_definitions(null_descriptor PRIVATE WHICH=1)
cp_add_model(other_abi tests/contract/refused.cc)
target_compile_definitions(other_abi PRIVATE WHICH=2)

# tests/contract: the checks that need no simulator.
add_executable(direct tests/contract/direct.cc)
target_link_libraries(direct PRIVATE cp ${CMAKE_DL_LIBS})
set_target_properties(direct PROPERTIES INTERPROCEDURAL_OPTIMIZATION ${CP_IPO})
add_executable(counters tests/contract/counters.cc)
target_link_libraries(counters PRIVATE cp)
set_target_properties(counters PROPERTIES INTERPROCEDURAL_OPTIMIZATION ${CP_IPO})
add_executable(route_once tests/contract/route_once.cc)
target_link_libraries(route_once PRIVATE cp)
set_target_properties(route_once PROPERTIES INTERPROCEDURAL_OPTIMIZATION ${CP_IPO})
add_executable(reexecute tests/contract/reexecute.cc)
target_link_libraries(reexecute PRIVATE cp)
set_target_properties(reexecute PROPERTIES INTERPROCEDURAL_OPTIMIZATION ${CP_IPO})

# tests/tpu: the tpu units' counters, read through the descriptor with no simulator.
add_executable(tpu_ports tests/tpu/ports.cc)
target_link_libraries(tpu_ports PRIVATE cp ${CMAKE_DL_LIBS})
set_target_properties(tpu_ports PROPERTIES INTERPROCEDURAL_OPTIMIZATION ${CP_IPO})
# tests/tpuv6e: the tpuv6e model's counters as its statistics list them, with no simulator.
add_executable(tpuv6e_ports tests/tpuv6e/ports.cc)
target_link_libraries(tpuv6e_ports PRIVATE cp ${CMAKE_DL_LIBS})
set_target_properties(tpuv6e_ports PROPERTIES INTERPROCEDURAL_OPTIMIZATION ${CP_IPO})
# tests/tpuv3: the same, of the tpuv3 model.
add_executable(tpuv3_ports tests/tpuv3/ports.cc)
target_link_libraries(tpuv3_ports PRIVATE cp ${CMAKE_DL_LIBS})
set_target_properties(tpuv3_ports PROPERTIES INTERPROCEDURAL_OPTIMIZATION ${CP_IPO})

add_executable(timing_probe tools/timing_probe.cc)
target_link_libraries(timing_probe PRIVATE cp ${CMAKE_DL_LIBS})
set_target_properties(timing_probe PROPERTIES INTERPROCEDURAL_OPTIMIZATION ${CP_IPO})
