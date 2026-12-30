# Toolchain file: bare Cortex-M with arm-none-eabi-gcc and newlib. CPU is cortex-m4 or cortex-m7.
#   cmake --toolchain cpp/embedded/cortex-m.cmake -DCPU=cortex-m4 ...
# The programs run on the emulated board of qemu (board.ld, run.sh); the library runs on any.
set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR arm)
set(CPU cortex-m7 CACHE STRING "cortex-m4 (single precision unit) or cortex-m7 (double)")
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES CPU)
set(CMAKE_C_COMPILER arm-none-eabi-gcc)
set(CMAKE_CXX_COMPILER arm-none-eabi-g++)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

if(CPU STREQUAL cortex-m4)
  set(fpu fpv4-sp-d16)
  set(board mps2-an386)
else()
  set(fpu fpv5-d16)
  set(board mps2-an500)
endif()
set(flags "-mcpu=${CPU} -mthumb -mfloat-abi=hard -mfpu=${fpu} -ffunction-sections -fdata-sections -Wno-psabi")
set(CMAKE_C_FLAGS_INIT "${flags}")
set(CMAKE_CXX_FLAGS_INIT "${flags}")
set(CMAKE_EXE_LINKER_FLAGS_INIT
    "--specs=rdimon.specs -T ${CMAKE_CURRENT_LIST_DIR}/board.ld -Wl,--gc-sections -Wl,--no-warn-rwx-segments")
set(CMAKE_CROSSCOMPILING_EMULATOR ${CMAKE_CURRENT_LIST_DIR}/run.sh ${board})
