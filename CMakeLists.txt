# The C++ port of nppro.core (docs/cpp-port.md): its tests, and the modules for the Python package.
cmake_minimum_required(VERSION 3.24)
project(nppro LANGUAGES CXX)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# The headers of the core, with the flags that are part of its specification: no contraction, so
# that every compiler and instruction set gives the bits of the reference; no exceptions, no RTTI.
# The warnings show every change of precision: which one a sum has is part of the specification.
add_library(nppro_core INTERFACE)
target_include_directories(nppro_core INTERFACE cpp/src)
target_compile_options(nppro_core INTERFACE
  -ffp-contract=off -fno-math-errno -fno-exceptions -fno-rtti -Wall -Wextra -Wconversion
  -Wdouble-promotion -Wshadow)

if(SKBUILD)  # built by pip or uv: pyproject.toml
  add_subdirectory(cpp/python)
elseif(PROJECT_IS_TOP_LEVEL)
  enable_testing()
  add_subdirectory(cpp/tests)
endif()
