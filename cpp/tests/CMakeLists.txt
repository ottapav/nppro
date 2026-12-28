# The core is built for plain x86-64 (or whatever the compiler targets) and for AVX2.
# Both must give the same bits.
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions;-fno-rtti>")  # the core needs neither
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

# the library with the C interface: the stored problems, the examples, and what it needs of the system
add_library(nppro_base SHARED $<TARGET_OBJECTS:nppro>)  # tests/test_cpp_library.py loads these two
set_target_properties(nppro_base PROPERTIES LINKER_LANGUAGE C)
target_link_libraries(nppro_base PRIVATE m)
if(TARGET core_calls_avx2)
  add_library(nppro_avx2 SHARED ../src/capi.cpp)
  target_link_libraries(nppro_avx2 PRIVATE nppro_core)
  target_compile_options(nppro_avx2 PRIVATE -march=x86-64-v3)
endif()
add_executable(test_library test_library.cpp)
target_link_libraries(test_library PRIVATE nppro nppro_core)
file(GLOB problems CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/tests/golden/problems/*)
foreach(problem ${problems})
  cmake_path(GET problem FILENAME name)
  add_test(NAME library_${name} COMMAND test_library ${problem})
endforeach()

file(GLOB examples CONFIGURE_DEPENDS ../examples/*.c)
foreach(example ${examples})
  cmake_path(GET example STEM name)
  add_executable(example_${name} ${example})
  target_compile_options(example_${name} PRIVATE -std=c99 -Wall -Wextra -pedantic)
  target_link_libraries(example_${name} PRIVATE nppro)
  add_test(NAME example_${name} COMMAND example_${name})
endforeach()

if(CMAKE_NM AND CMAKE_BUILD_TYPE STREQUAL Release)
  add_test(NAME library_symbols
           COMMAND ${CMAKE_COMMAND} -DNM=${CMAKE_NM} -DLIBRARY=$<TARGET_FILE:nppro>
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/symbols.cmake)
  add_test(NAME library_installed
           COMMAND ${CMAKE_COMMAND} -DBUILD=${PROJECT_BINARY_DIR} -DCC=${CMAKE_C_COMPILER}
                   -DEXAMPLES=${CMAKE_CURRENT_SOURCE_DIR}/../examples
                   -P ${CMAKE_CURRENT_SOURCE_DIR}/installed.cmake)
endif()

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
