# What the library takes from outside: a few functions of C, none that allocates memory, and no C++
# library. So a solve cannot allocate, and a C program can link it.
execute_process(COMMAND ${NM} -u ${LIBRARY} OUTPUT_VARIABLE symbols COMMAND_ERROR_IS_FATAL ANY)
string(REGEX MATCHALL "U [^\n]+" symbols "${symbols}")
list(TRANSFORM symbols REPLACE "U _?" "")
list(FILTER symbols EXCLUDE REGEX "^(log2|pow|exp2|fmod|sqrt|rint|bcmp|memcmp|memcpy|memmove|memset|bzero)$")
list(FILTER symbols EXCLUDE REGEX "^_*(stack_chk_(fail|guard)|GLOBAL_OFFSET_TABLE_)$")
list(FILTER symbols EXCLUDE REGEX "^_*aeabi_[a-z0-9]+$")  # the arithmetic of the compiler, for ARM
if(symbols)
  message(FATAL_ERROR "the library needs: ${symbols}")
endif()
