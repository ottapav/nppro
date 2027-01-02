# NPPro from C

The solver is also a C library: one header, [`nppro.h`](../cpp/include/nppro.h), which documents every
function and struct. It has no dependencies, not even a C++ library, and no global state. It never
allocates memory: the program asks for the size and provides it. For the same problem it gives the
same result as the Python package, to the last bit.

## Build and install

A compiler for C++17 (g++ or clang; not MSVC yet) and CMake 3.24 or newer:

```bash
cmake -B build -DBUILD_TESTING=OFF
cmake --build build
cmake --install build --prefix ~/.local
```

* `-DBUILD_SHARED_LIBS=ON` makes a shared library instead of a static one.
* `-DCMAKE_CXX_FLAGS=-march=x86-64-v3` (AVX2, processors since about 2013) or `-march=native` makes larger
  problems faster. The results stay the same.

* `-DNPPRO_DOUBLE=OFF`, `-DNPPRO_SINGLE=OFF`, `-DNPPRO_SPARSE=OFF` and `-DNPPRO_LEAST_SQUARES=OFF` leave out what
  a program does not need ([below](#a-small-library)).

In a CMake project: `find_package(nppro CONFIG REQUIRED)` and `target_link_libraries(app PRIVATE nppro::nppro)`.
Otherwise: `cc app.c -lnppro -lm`.

## Use

```c
#include <nppro.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
  const double H[] = {2.0, 0.0, 0.0, 2.0}, f[] = {-2.0, -5.0}, A[] = {1.0, 1.0}, ubA[] = {2.0};
  const nppro_problem p = {.n = 2, .m = 1, .H.values = H, .f = f, .A.values = A, .ubA = ubA};

  const size_t size = nppro_size(&p, NULL);
  void *memory = malloc(size);
  nppro_solver *solver;
  if (nppro_setup(memory, size, &p, NULL, &solver) != NPPRO_OK) return 1;

  nppro_result r;
  if (nppro_solve(solver, &r) == NPPRO_OPTIMAL) printf("%g %g\n", r.x[0], r.x[1]);  /* 0.25 1.75 */

  const double tighter[] = {1.0};
  nppro_update(solver, &(nppro_problem){.ubA = tighter});  /* the rest stays */
  nppro_solve(solver, &r);                                 /* from the last solution */
  free(memory);
}
```

[`cpp/examples/mpc.c`](../cpp/examples/mpc.c) is a small model predictive controller, with a
`CMakeLists.txt` that uses the installed library.

* **Everything that is zero is absent or the default**, in the problem and in the options.
* **Matrices are by rows**, dense or sparse (`row_start`, `column`). `H` has both triangles.
* **The data are copied.** The solver lies in the memory given to it, which must stay in place.
* **Single precision** has the same functions and structs with the suffix `_f32`.
* **Threads:** different solvers are independent; one solver is for one thread at a time.
* **Time limit:** the library has no clock of its own. Give one in the options; it can also stop a solve from
  outside, by returning `INFINITY`.

## What it covers

QPs, LPs, least squares, also with ranges and robust, and bounds that may be violated at a price;
every status, multipliers and certificates; new vectors, new matrices and changes of low rank with a warm start;
derivatives of the solution. Only in Python: presolve, which is done once and offline, and the outer loop of
nonlinear least squares, whose steps are `nppro_update` with a new `C`.

### New matrices

`nppro_update` takes new matrices like new vectors, for a model that changes with time or is linearized at
every step:

```c
nppro_update(solver, &(nppro_problem){.H.values = H, .A.values = A, .f = f, .lbA = lbA, .ubA = ubA});
```

* The next solve starts from the last solution and its active constraints; only the factor is built again.
* No memory is needed beyond that of the setup. So the sizes and the storage stay, and a sparse matrix can have
  other entries, but not more of them: at the setup, give the fullest pattern, with zeros where needed.
* `H`, `C` and the weights `wx`, `wA` can only be replaced, not added: give them at the setup.
* An `H` that is not convex is refused with `NPPRO_NOT_CONVEX`, and the problem stays as it was.

A change of low rank costs less than a new matrix:

* `nppro_update_hessian` adds terms `g·vvᵀ` to a dense `H`, for example those of a BFGS step.
* `nppro_add_rows` and `nppro_remove_rows` change the rows of a least-squares problem, for a fit that follows its
  measurements: recursive least squares, with forgetting, or a moving window. The number of rows is not limited,
  because they are not stored.

### Checkpoints

The solver lies in the memory of the program, with all that it knows. So a copy of the `nppro_size` bytes is a
checkpoint, and copied back **to the same place** it makes the solver go on from that moment, to the last bit:

```c
memcpy(saved, memory, size);  /* then try something */
memcpy(memory, saved, size);  /* and return */
```

### Derivatives

How the solution depends on the data, for tuning a controller or for training through a QP. `nppro_gradient` gives
the gradient of a scalar `L(x)` with respect to all data at once, `nppro_derivative` the change of the solution
for one change of the data. Each costs a solve with the factor that is there:

```c
void *work = malloc(nppro_derivative_size(solver));
nppro_gradient_result g;
if (nppro_gradient(solver, work, nppro_derivative_size(solver), dL_dx, &g) == NPPRO_OK) use(g.f, g.ubA);
```

The gradients of the matrices have rank two; [`nppro.h`](../cpp/include/nppro.h) gives them as products of these
vectors.

## A small library

The library contains a solver for every storage and both precisions. A controller needs one of them:

| Contents (x86-64, g++ 13) | Fast (`Release`) | `-O2` | Small (`MinSizeRel`) |
|---|---|---|---|
| everything | 2100 kB | 1330 kB | 960 kB |
| dense, double precision | 252 kB | 159 kB | 123 kB |
| dense, single precision | 278 kB | 161 kB | 124 kB |
| A warm solve in double precision, 20 variables, 10 rows | 4.8 µs | 6.4 µs | 11 µs |

`-O2` is a good choice for a controller: a third smaller, and 1 to 34 % slower on five QPs with 4 to 100
variables. The smallest build takes about twice the time. The results are the same, to the last bit.

```bash
cmake -B build -DBUILD_TESTING=OFF -DNPPRO_SINGLE=OFF -DNPPRO_SPARSE=OFF -DNPPRO_LEAST_SQUARES=OFF \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG"
```

`nppro_setup` refuses a problem that needs a part left out, with `NPPRO_NOT_BUILT`, and `nppro_size` returns 0.
A function of a precision left out is missing when the program is linked. The presets `small` and `small_f32`
build and test such libraries.

## Microcontrollers

The library runs on a bare Cortex-M: it needs no operating system, no heap and no files, and it works with 32-bit
addresses (`n + m` up to about 5000). The code for dense problems, g++ 13, version 2.1.0:

| | `-O2` | Small (`-Os`) |
|---|---|---|
| Cortex-M7, double precision | 91 kB | 74 kB |
| Cortex-M4, single precision | 114 kB | 87 kB |

A model predictive controller with as many rows as variables, warm-started in a closed loop with disturbances
([`measure.c`](../cpp/embedded/measure.c), `-O2`). The stack stays at about 2 kB for every size:

| QP | M7, double: memory | instructions, median | worst | M4, single: memory | instructions, median | worst |
|---|---|---|---|---|---|---|
| 5 × 5 | 21 kB | 24 000 | 67 000 | 13 kB | 126 000 | 367 000 |
| 10 × 10 | 34 kB | 54 000 | 208 000 | 20 kB | 323 000 | 1 195 000 |
| 20 × 20 | 68 kB | 146 000 | 643 000 | 40 kB | 962 000 | 3 853 000 |
| 40 × 40 | 165 kB | 500 000 | 2 572 000 | 95 kB | 3 508 000 | 17 168 000 |

The memory in the table is that of 2.1.0; the log of a solve adds 1.6 kB since 2.4.0.

These are instructions counted by an emulator, **not times**: a real board has not been measured. The Cortex-M4
needs five to seven times as many, because the solver adds up in double precision also when the data are single,
and this processor computes that in software. So prefer a processor with a double-precision unit.

To build the library, and to run its tests on the
emulated boards of qemu:

```bash
sudo apt install gcc-arm-none-eabi libnewlib-arm-none-eabi libstdc++-arm-none-eabi-newlib qemu-system-arm
cmake --preset cortex-m7 && cmake --build --preset cortex-m7      # or cortex-m4
ctest --preset cortex-m7
```

The toolchain file is [`cpp/embedded/cortex-m.cmake`](../cpp/embedded/cortex-m.cmake).

## Memory

A solver for a dense QP holds `2n² + n(m + p) + p²` numbers with `p = min(m, n + 1)`, the data included, and
about 120 for every variable and row: 0.4 MB for 100 variables and 50 rows in double precision. The room to
order a sparse problem, a tenth more, is left out with `no_prediction = 1`. `nppro_size` gives the exact
number before anything is allocated, and the solver never needs more.
