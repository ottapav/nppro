# The C++ core and its reference

The package runs on a core in C++17 with a plain C interface, since 2.0.0. `nppro.core`, in Python and
compiled by numba, is its **reference**: the specification that tests and development use, not a
dependency of the package. This page says how the two correspond, where the border is and how it is
tested. The acceptance classes (A–F) are in [MASTER_PLAN.md](../MASTER_PLAN.md) §7.4, the
measurements that led to the port in [ROADMAP.md](../ROADMAP.md) §11.2.

The code is in `cpp/src`, one header per module of `core`, with the names of the reference.
**A change of an algorithm goes into the reference first, and into `cpp/src` in the same pull request.** The
job `bits` in CI compares the two, to the last bit, once the pull request is marked ready for review.

## Build

A C program needs no Python: `solver.hpp` does what `nppro.Solver` does (setup, new data, solve,
result) in memory of the caller, and `capi.cpp` offers it as [`nppro.h`](c-interface.md).

```bash
sudo apt install cmake ninja-build g++ clang      # CMake 3.24 or newer
cmake --preset gcc                                # or clang, cpp20, small, small_f32, sanitize
cmake --build --preset gcc
ctest --preset gcc                                # the recorded calls and problems, the C library
export NPPRO_CPP_BUILD=build/gcc
pytest tests/test_cpp_library.py                  # the C library against the reference
NPPRO_BACKEND=numba pytest tests/test_cpp_*.py    # each module against the reference
```

The package builds the core with scikit-build-core (`pyproject.toml`), with g++ or clang; with Visual
Studio its clang, `CMAKE_GENERATOR_TOOLSET=ClangCL` in the environment. `NPPRO_BACKEND=numba` makes it
run on the reference (`core/backend.py`), if numba is installed.

```bash
uv sync --group dev                               # again after a change in cpp/
.venv/bin/pytest                                  # the package
NPPRO_BACKEND=numba .venv/bin/pytest              # on the reference, and the bits of both
```

## The Python module

* **`cpp/python/solver.cpp` is what users run**: the complete solver (`cpp/src/solver.hpp`, `nodes.hpp`) as a class.
  `nppro.Solver` (`convex/solver.py`) checks what the user gives, hands it over and makes the `Result`
  ([the record](decisions/M14-one-solver.md)). Presolve maps its data with the functions of `presolve_map.hpp`.
* **Its reference is `convex/_reference.py`**, the same solver set up in Python on the functions of `core`. The
  tests compare the two to the last bit over random sequences of changes (`tests/test_solver_bits.py`), and look
  at the inside of a solve there. With `NPPRO_BACKEND=numba` it is `nppro.Solver`.
* The functions of `core` that the reference calls are marked `@jit_entry`, some 30 of them: the three
  complete calls, and small ones for setup, presolve and updates. Without numba each is replaced by
  the function of the same name in C++ (`cpp/python/module.cpp`), which works in the arrays that Python allocated.
* The functions behind them (`@jit`) stay plain Python that nothing calls. `tests/test_backend.py` checks
  that none with a loop runs: a new call from Python needs `@jit_entry` and a line in `module.cpp`.
* A call runs without the GIL. In the main thread the clock takes it for a moment, and lets Python run the
  handlers of signals; an exception from one ends the solve and is passed on.
* There are two modules, for plain x86-64 and for AVX2; the processor decides, `NPPRO_ISA=base` forces
  the plain one. One binary serves Python 3.12 and later (stable ABI).

## Differences from the reference

What differs in form, not in results:

* A choice of storage (`jit.by_storage`) is an overload. The dense and the sparse version of a function
  of `metric` are one template on the accessors of `data`; `Factor` has its own.
* A number whose type the caller chooses (a sum that it starts, a factor `alpha`) is a template
  parameter: numba keeps `float32` where a caller passes one, and so does the port.
* The workspace is a struct of pointers that `workspace::carve` finds in the buffers of the caller, in
  the layout of the reference. `A` is always `w.A` and is not passed next to it.
* `path::search` keeps its state in a struct, where the reference passes some twenty arrays and numbers.
* The clock is a function that the caller gives (`Params::clock`), so the core needs no Python.
* The timers (`NPPRO_PROFILE`), the trace and the checks of `invariants` are not ported.
* `setup.hpp`, `ldl::make_plan` and `data::from_rows` are in NumPy in the reference, with sums in the same order.
* The library allocates nothing. `solver::lay_out` is the one place that knows the arrays of a solver: it runs
  once without memory to count, and once to give them out. `cpp/tests/symbols.cmake` checks that
  the library calls no function that allocates.
* `cpp/src/settings.hpp` is generated: `python tools/cpp_settings.py --update` after a change of
  `core/settings.py`.

Every test runs twice, on code for plain x86-64 and for AVX2. Both give the same bits, so a library
can hold both and choose at run time.

## The border

One call solves a QP, an LP or a least-squares problem completely:

```
code, measures, has_cert, counts = refinement.minimize_refined(
    H, H0, w, weights, params, max_iter, scaling, out, wanted)
```

Every argument is plain data and maps to a struct of pointers and numbers:

| Argument | Struct | Made by |
|---|---|---|
| `H` | an array, `metric.Factor` (least squares) or `data.Csr` | `setup.scaled`, `setup.factor_metric` |
| `H0` | an empty array: the identity metric of Phase I | – |
| `w` | `Workspace`: views of three flat buffers and the counters | `Workspace.allocate`, sizes from `_counts` |
| `weights` | `prox.Weights` | `prox.choose_weights` (compiled) |
| `params` | `Params` | `EngineRun.__init__` from `Options` |
| `scaling` | `scaling.Scaling` | `scaling.compute` |
| `out` | `measure.Output`, the caller's buffers | the caller |
| `wanted` | `refinement.Tolerances`, in the units of the problem | `EngineRun.__init__` from `Options` |
| result | `refinement.Report` with `Measures` and `Counts` | – |

The codes are those of `engine.py` (`OPTIMAL` … `SUBOPTIMAL`). `CONTINUE = -1` never leaves the engine.

A problem with bounds crossed at a price (`wx`, `wA`) is solved by a second call of the same kind,
`penalty.minimize(H, H0, w, P, weights, params, max_iter, scaling, out, wanted)`, which calls the
first for each choice of sides. `P` is `penalty.Penalties`: the weights and five buffers, made by
`Penalties.allocate`. It returns the report and the constant of the penalties, which the caller adds
to the objective.

A fit of soft rows (`lbC`, `ubC`, and `wC` for a robust one) is solved by a third,
`soft.minimize(H, H0, w, S, policy, params, scaling, out, wanted, warm)`, which also calls the first,
once for each choice of rows that are fitted and rows that push with their largest force (these are in
the linear term it writes to `w.f`, and it puts that of the problem back at the end). `S` is `soft.SoftRows`: the rows, their factor
(`rows.RowFactor`) and scratch, made by `SoftRows.allocate`. `H` is a triangular `metric.Factor` that the
call writes itself, so it also chooses the proximal weights, by `prox.Policy`. It returns the report and
the weights of the fit that `H` holds at the end, for the derivatives.

Nothing in them allocates memory for data or raises. The clock and the
interrupt flag are the only contact with the outside (`jit.clock`, `cnt[INTERRUPT]`): a callback in C++.

## What is in C++, and what is not

| Part | State |
|---|---|
| `kernels`, `pairs`, `data`, `metric`, `face`, `ldl` (but `make_plan`), `rules`, `path`, `cycle`, `certificate`, `start`, `engine`, `predict`, `prox`, `driver`, `measure`, `refinement`, `penalty`, `rows`, `soft` | C++, one call per solve |
| `scaling`, `presolve_map`, `sensitivity` | C++, called before and after a solve |
| `workspace` (sizes, layout), `setup`, `ldl.make_plan` | Python around C++ loops, outside a solve; all in C++ in the C library |
| `api`, `problem`, `options`, `result`, `presolve`, `derivative` | Python |
| the log of `engine`, `profile`, `invariants` | for development, in the reference only |
| `discrete` (`propagate`), a prototype | Python |

NumPy products of undefined order are left in one place, outside the compiled calls:
`setup.compressed_target` (a new target `d` of a tall fit). A port matches it to rounding (class D),
not bitwise.

## Arithmetic

* No fast-math and no contraction (`-ffp-contract=off`). Every sum is a loop; its order is part of
  the specification.
* **A literal is a double.** A sum that starts at `0.0` is a `double` also for `float` data; one that
  starts at an array entry has the type of the array. A product of two array entries has
  their type before it is added. In `gemv`: `double s = 0.0; s += M[i*ld + j] * x[j];`. In
  `trsv_unit`: `T s = b[i];`.
* `np.float64(x)` widens and is the only way it is written. A bare `float(x)` is a lint error
  (`tests/test_translation_lint.py`): numba ignores it for a `float32`.
* Pure Python (`NUMBA_DISABLE_JIT=1`) gives the bits of the compiled code for `float64`. For `float32` it
  does not (NumPy keeps `float32` where numba widens), so the reference is the compiled code.
* A sum may be computed in another way if the bits stay: C++ adds four rows of a matrix to a vector in one
  pass (`kernels::add_four_rows`), and takes the error of a product from a fused multiply-add where the
  processor has one (`pairs::two_product`).
* Divisions are safe by the invariants of ROADMAP §11.3.
* A dyadic weight that gets close to underflow moves into the entries of its row
  (`kernels._settle`); in `float` the thresholds are zero and it never happens.
* `//` and `%` have non-negative operands.

## Types

| Data | Type |
|---|---|
| codes: working set, `dep` | `int8` |
| positions, variables, rows, orders of acceptance | `int32` (`IntArray`) |
| row pointers and positions of `data.Csr`, counters | `int64` |
| all else | `T` (`float` or `double`) |

No integer travels in a float buffer. `np.int64(...)` around a constant argument only keeps numba
from compiling a second copy; it has no meaning for a port.

## The workspace

Row-major. `W` is `n' × (n'+p)`, `[U | X]`; `n' = n + 1` (the last variable is Phase I's `κ`),
`p = min(m, n')`. Constraints share one index, variables first; `x, lb, ub` and `y, lbA, ubA, dy` are the
two parts of `val, lo, hi, dv`. **Aliasing is part of the design**: `kernels.dyadic_delete` gets `W`
both as the factor and as the rows that follow, so its pointers must not be `restrict`. The rows of
`kernels.dyadic_add_rows` are always an array of their own: there `restrict` is safe, and a C++ compiler
needs it to vectorize the loop.

Most vectors have a second life as scratch. Between two uses of the first meaning:

| Buffer | Meaning | Also scratch of |
|---|---|---|
| `tmp` | reduced gradient `ĝ` by variable | `face.free_var`, `prox` (step), `measure` |
| `w` | – | the face solve, `path` (breakpoints, gradient on the path), `predict` |
| `hd` | `(H + ρI)d` by position | `path`, `measure` |
| `mu`, `vslack`, `vside` | multipliers, virtual perturbation | `predict`, `face.change_metric` (between solves) |
| `dv`, `dy` | rates of the constraints | `path` (displacement), `engine.restore`, `predict`, `measure` (`dy`) |
| `zb`, `sb` | block of rows that join the factor | `path` (`N`, Gram factor), `predict` (`zb`), `measure` (`sb`) |
| `rb`, `cb` | residuals of that block | `predict` (`rb`), a row that joins by itself |
| `t`, `u`, `v` | – | the face updates |
| `order` | rows of the factor before a rebuild | `face.remove_rows` |
| `r`, `cap` | weights and caps of a prediction | – |
| `safe` | last checked feasible point, for a stop at a limit (`rules.pull_back`) | – |
| `best` | feasible point that a proposed one has to beat (`driver`, `penalty`) | – |
| tails of `fbuf`, `ibuf` | the projected path (`path.views`, `state_views`, `explicit_views`) | `predict` |

`x`, `ws`, `lam_A` and the factor (`W`, `RS`, `perm`, `pos`, `rows`, `rpos`, `cnt[NF]`, `cnt[K]`) carry over from
one solve to the next: that is the warm start.

## Tests a port reads without Python

`tests/golden`, written by `tests/golden_*.py`, JSON and raw little-endian arrays:

| Directory | Content | Class |
|---|---|---|
| `calls/kernels_*.json` | every kernel, both precisions: arguments, arrays written, result; read by `cpp/tests/test_kernels.cpp` | A, bitwise |
| `face` | sequences of factor updates with every direction; read by `cpp/tests/test_face.cpp`, which finds the same bits | B |
| `calls/solve.json` | the first call above for each storage, both precisions and each way a solve ends, with prediction on and off; read by `cpp/tests/test_solve.cpp` | C |
| `calls/penalty.json` | the second call: penalized rows and variables, a QP, an LP and a fit | C |
| `calls/soft.json` | the third call: soft rows with and without constraints, a support vector machine, robust fits, each way a solve ends | C |
| `problems` | problems with their solution, also a fit, soft rows, a robust fit and penalized bounds | C, D |

`python tests/golden_calls.py` records the calls again. A new record is a decision: it changes the
specification.
