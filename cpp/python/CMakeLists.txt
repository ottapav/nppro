# The Python modules nppro.core._cpp_base, for plain x86-64 or whatever the compiler targets, and
# nppro.core._cpp_avx2. Two modules and not one with both: the linker keeps one copy of an inline
# function, so code for AVX2 could end up in the plain core.
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module Development.SABIModule)
find_package(nanobind CONFIG REQUIRED)

set(ISAS base)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  list(APPEND ISAS avx2)
endif()

foreach(isa ${ISAS})
  add_library(core_${isa} OBJECT ../src/core.cpp)
  target_link_libraries(core_${isa} PRIVATE nppro_core)
  set_target_properties(core_${isa} PROPERTIES POSITION_INDEPENDENT_CODE ON
                                               CXX_VISIBILITY_PRESET hidden)
  # one binary for Python 3.12 and later
  nanobind_add_module(_cpp_${isa} STABLE_ABI NB_STATIC module.cpp)
  target_include_directories(_cpp_${isa} PRIVATE ../src)
  target_compile_definitions(_cpp_${isa} PRIVATE NPPRO_MODULE=_cpp_${isa})
  target_link_libraries(_cpp_${isa} PRIVATE core_${isa})
  install(TARGETS _cpp_${isa} DESTINATION nppro/core)
endforeach()

if(TARGET core_avx2)
  target_compile_options(core_avx2 PRIVATE -march=x86-64-v3)
endif()
