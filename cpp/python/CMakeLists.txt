# The Python modules nppro.core._cpp_base, for plain x86-64 or whatever the compiler targets, and
# nppro.core._cpp_avx2. Two modules and not one with both: the linker keeps one copy of an inline
# function, so code for AVX2 could end up in the plain core.
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module Development.SABIModule)
find_package(nanobind CONFIG REQUIRED)

set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)  # Windows: no C++ runtime to install

# The functions of single modules of the core, which only the tests of the reference call. The
# package needs none of them: wheels are built without (pyproject.toml).
option(NPPRO_REFERENCE "put the functions that the reference in Python calls into the module" ON)

# The settings as variables that benchmarks/sweep.py can change. Never for a release.
option(NPPRO_SWEEP "make the settings changeable at run time" OFF)

set(ISAS base)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  list(APPEND ISAS avx2)
endif()

foreach(isa ${ISAS})
  # one binary for Python 3.12 and later; NOMINSIZE: for speed (-O3) and not for size;
  # NB_DOMAIN: Python loads both modules, and each has classes of these names
  nanobind_add_module(_cpp_${isa} STABLE_ABI NB_STATIC NOMINSIZE NB_DOMAIN nppro_${isa}
                      checks.cpp module.cpp solver.cpp)
  target_link_libraries(_cpp_${isa} PRIVATE nppro_core)
  target_compile_definitions(_cpp_${isa} PRIVATE NPPRO_MODULE=_cpp_${isa}
                             NPPRO_VERSION="${PROJECT_VERSION}"
                             NPPRO_REFERENCE=$<BOOL:${NPPRO_REFERENCE}>)
  if(NPPRO_SWEEP)
    target_compile_definitions(_cpp_${isa} PRIVATE NPPRO_SWEEP)
  endif()
  install(TARGETS _cpp_${isa} DESTINATION nppro/core)
endforeach()

if(TARGET _cpp_avx2)
  target_compile_options(_cpp_avx2 PRIVATE $<$<BOOL:${MSVC}>:/clang:>-march=x86-64-v3)
endif()
