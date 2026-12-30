// One C function that calls any ported function by name, for the recorded calls and for Python.
#pragma once

#include <cstddef>

extern "C" {

// The arguments of a call by kind, each in the order of the reference's signature. A struct (Csr,
// Factor, RowFactor, Tree, Plan, Params, Weights, Policy, Scaling, Output, Penalties, SoftRows,
// PresolveMap, MapState) stands as its fields, a Workspace as n, m, its A if that is a Csr, and its
// buffers fbuf, ibuf, bbuf, cnt and plan.
struct CoreArgs {
  void* array[72];
  std::ptrdiff_t rows[72], cols[72];  // the last two dimensions; cols = 1 for a vector
  std::ptrdiff_t integer[20];         // and booleans
  double number[20];
  int bits;           // 32 or 64: the precision of the arrays
  int single;         // 1: numbers whose type the caller chooses are given in single precision
  char storage;       // of the first argument, if it is H or A: 'd' dense, 's' Csr, 'f' Factor
  char storage_a;     // of A, if H comes first or A is in a Workspace
  double result[20];  // the numbers of a struct in its order
};

// Returns 0, or 1 if there is no such function ("module.name") for these arguments.
#if defined(__GNUC__)
__attribute__((visibility("default")))
#endif
int core_call(const char* name, CoreArgs* args);
}
