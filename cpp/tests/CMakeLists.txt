# The kernels are built for plain x86-64 (or whatever the compiler targets) and for AVX2.
# Both must give the same bits.
set(ISAS base)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  list(APPEND ISAS avx2)
endif()

foreach(isa ${ISAS})
  # tests/test_cpp_kernels.py loads this one and compares it with numba on random arguments
  add_library(kernel_calls_${isa} SHARED kernel_calls.cpp)
  target_link_libraries(kernel_calls_${isa} PRIVATE nppro_core)

  # the recorded calls, without Python
  add_executable(test_kernels_${isa} test_kernels.cpp)
  target_link_libraries(test_kernels_${isa} PRIVATE kernel_calls_${isa})
  foreach(precision float32 float64)
    set(name kernels_${precision}_${isa})
    add_test(NAME ${name} COMMAND test_kernels_${isa}
             ${PROJECT_SOURCE_DIR}/tests/golden/calls/kernels_${precision}.json)
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  endforeach()
endforeach()

if(TARGET kernel_calls_avx2)
  target_compile_options(kernel_calls_avx2 PRIVATE -march=x86-64-v3)
  target_compile_definitions(test_kernels_avx2 PRIVATE NEEDS_AVX2)
endif()
