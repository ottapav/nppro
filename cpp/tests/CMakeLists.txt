# The core is built for plain x86-64 (or whatever the compiler targets) and for AVX2.
# Both must give the same bits.
add_compile_options(-fno-exceptions -fno-rtti)  # the core needs neither
set(ISAS base)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  list(APPEND ISAS avx2)
endif()

foreach(isa ${ISAS})
  # tests/test_cpp_*.py load this one and compare it with numba on random arguments
  add_library(core_calls_${isa} SHARED core_calls.cpp engine_calls.cpp face_calls.cpp
              setup_calls.cpp)
  target_link_libraries(core_calls_${isa} PRIVATE nppro_core)

  # the recorded calls, without Python
  add_executable(test_kernels_${isa} test_kernels.cpp)
  target_link_libraries(test_kernels_${isa} PRIVATE core_calls_${isa})
  foreach(precision float32 float64)
    set(name kernels_${precision}_${isa})
    add_test(NAME ${name} COMMAND test_kernels_${isa}
             ${PROJECT_SOURCE_DIR}/tests/golden/calls/kernels_${precision}.json)
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  endforeach()

  # the recorded solves, without Python
  add_executable(test_solve_${isa} test_solve.cpp)
  target_link_libraries(test_solve_${isa} PRIVATE core_calls_${isa} nppro_core)
  foreach(kind solve penalty soft)
    add_test(NAME ${kind}_${isa} COMMAND test_solve_${isa}
             ${PROJECT_SOURCE_DIR}/tests/golden/calls/${kind}.json)
    set_tests_properties(${kind}_${isa} PROPERTIES SKIP_RETURN_CODE 77)
  endforeach()
endforeach()

add_executable(test_face test_face.cpp)
target_link_libraries(test_face PRIVATE nppro_core)
file(GLOB sequences CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/tests/golden/face/*)
foreach(sequence ${sequences})
  cmake_path(GET sequence FILENAME name)
  add_test(NAME ${name} COMMAND test_face ${sequence})
endforeach()

if(TARGET core_calls_avx2)
  target_compile_options(core_calls_avx2 PRIVATE -march=x86-64-v3)
  target_compile_definitions(test_kernels_avx2 PRIVATE NEEDS_AVX2)
  target_compile_definitions(test_solve_avx2 PRIVATE NEEDS_AVX2)
endif()
