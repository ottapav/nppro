// One C function that calls any kernel by name, for the recorded calls and for Python (ctypes).
#pragma once

#include <cstddef>

extern "C" {

// The arguments of a kernel by kind, each in the order of the reference's signature.
struct KernelArgs {
  void* array[4];
  std::ptrdiff_t rows[4], cols[4];  // the shape of each array; cols = 1 for a vector
  std::ptrdiff_t integer[4];
  double number[3];
};

// bits: 32 or 64, the precision of the arrays. Returns 0, or 1 if there is no such kernel.
#if defined(__GNUC__)
__attribute__((visibility("default")))
#endif
int kernel_call(const char* name, int bits, const KernelArgs* args, double* result);
}
