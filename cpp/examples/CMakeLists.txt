# A program that uses the installed library:
#   cmake -B build -DCMAKE_PREFIX_PATH=<where nppro is installed> && cmake --build build
cmake_minimum_required(VERSION 3.24)
project(nppro_examples LANGUAGES C)
find_package(nppro CONFIG REQUIRED)
add_executable(mpc mpc.c)
target_link_libraries(mpc PRIVATE nppro::nppro)
