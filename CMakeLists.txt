# The C++ port of nppro.core (docs/cpp-port.md): the library with the C interface nppro.h, its tests,
# and the modules for the Python package.
cmake_minimum_required(VERSION 3.24)
file(STRINGS src/nppro/__init__.py NPPRO_VERSION REGEX "^__version__")
string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" NPPRO_VERSION "${NPPRO_VERSION}")
project(nppro VERSION ${NPPRO_VERSION} LANGUAGES CXX)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# The headers of the core, with the flags that are part of its specification: no contraction, so
# that every compiler and instruction set gives the bits of the reference.
# The warnings show every change of precision: which one a sum has is part of the specification.
add_library(nppro_core INTERFACE)
target_include_directories(nppro_core INTERFACE cpp/src cpp/include)
if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL GNU)  # g++, clang++
  target_compile_options(nppro_core INTERFACE
    -ffp-contract=off -fno-math-errno -Wall -Wextra -Wconversion -Wdouble-promotion -Wshadow)
  if(CMAKE_SIZEOF_VOID_P EQUAL 4)  # counters of 64 bits hold numbers of variables and rows
    target_compile_options(nppro_core INTERFACE -Wno-conversion)
  endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES Clang)  # clang-cl
  target_compile_options(nppro_core INTERFACE /clang:-ffp-contract=off /clang:-fno-math-errno /W3)
else()
  message(FATAL_ERROR "nppro needs g++ or clang. With Visual Studio: cmake -T ClangCL, or the "
                      "environment variable CMAKE_GENERATOR_TOOLSET=ClangCL for pip.")
endif()

if(SKBUILD)  # built by pip or uv: pyproject.toml
  add_subdirectory(cpp/python)
else()
  if(PROJECT_IS_TOP_LEVEL)
    include(CTest)  # -DBUILD_TESTING=OFF: only the library. Here, or ctest finds no tests
  endif()
  add_subdirectory(cpp)
endif()
