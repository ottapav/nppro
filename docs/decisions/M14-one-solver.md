# One solver for Python and C (begun 2027-01-01)

**Question.** A 5 x 5 QP took about 120 us from Python and 9 us from C. Two thirds of it is the set-up in Python, a second
implementation of what `cpp/src/solver.hpp` does (`MASTER_PLAN.md` §0.3, step 6). How does Python come to use the
solver of the C library?

**Decision.** `nppro.Solver` becomes a thin class around it. The set-up in Python stays as the reference that the tests
compare with, like the rest of `nppro.core` (owner, 2027-01-01). No fast path for some problems beside the
general way, and no release with two ways: `nppro.Solver` changes in one step, when the new class can do everything.

| Step | |
|---|---|
| 1. The complete solver as a class of the Python module, for plain problems | **done** |
| 2. Its memory can move: another number of rows `C`, more entries of a sparse matrix, the first weights; `fork`, pickling, checkpoints, `set_bounds` | **done** |
| 3. Presolved problems, derivatives | **done** |
| 4. `nppro.Solver` is the new class; the set-up in Python is the reference | **done** |
| 5. The checks of `Problem` faster: they took longer than the rest by then | **done** |

## Step 1

* `cpp/python/solver.cpp` holds one solver in one block of memory: setup, new data, solve. The checks of what the user gives and
  the `Result` are in Python (`convex/solver.py`, `convex/_outcome.py`; the second serves the reference too).
* **What `nppro_result` lacks.** The counters, the reasons of a failure and the measures against their tolerances are in
  `solver::Account`, a part of the solver that the C interface does not show: its structs cannot grow before 3.0.
* **Ctrl-C.** No handler is installed and taken back any more. The clock, asked every 16 iterations, lets Python run the
  pending handlers. If that is Python's own for Ctrl-C, the solve ends as `INTERRUPTED`; any other exception is passed
  on. So small problems can be interrupted too, and a Ctrl-C that comes too late for the solve is an ordinary
  `KeyboardInterrupt` after it, where the flag swallowed it. Outside the main thread the clock does not take the GIL,
  also with a time limit: it reads the clock of C++.
* **Two modules** (plain and AVX2) are loaded in one process, so each has its own nanobind domain.

**Checked.** Random sequences of 19 kinds of problems, dense and sparse, in both precisions, with every change of data: each
field of each result has the same bits as in the reference, counters, certificate and message included. What both
refuse they refuse with the same words (`tests/test_solver_bits.py`).

## Step 2

* **One operation, `copy` (`cpp/src/nodes.hpp`), serves everything that needs other memory.** A solver is one block that holds
  pointers into itself. A copy has the same arrays at other places, so its pointers are set again from the layout,
  which has one function (`lay_out`). Where the two shapes differ, an array of another size stays empty and the update
  that asked for the shape fills it. So: a fork is a copy; a pickle is the block, copied when it is loaded; more rows `C`, more
  entries of a sparse matrix, the first weights, and rows that come to a fit of few are a copy with another shape. If the new
  data are refused the copy is dropped, and the old solver is as it was.
* A checkpoint is the part of the block that the workspace takes: one `memcpy` each way.
* Results are views of the block and keep it alive, also after the solver moved.
* A pickle is of one version of nppro; another one refuses it.
* The C interface has none of this. It needs no code of it, so the library is as small as before.

**Changed in the reference, for the same bits.** `fork` keeps the factor, where the copy began cold. Rows that come
to a fit of at most `n` rows begin from the scaled rows that are held. An empty checkpoint is refused; it gave back
whatever was in the memory.

## Step 3

* **A presolved problem** is a layer in front of the core (`convex/_postsolve.py`): it holds the original bounds, maps them to
  those of the reduced problem, and maps multipliers, working set and certificate back with the functions there
  were. The core sees an ordinary problem.
* **Derivatives** are those of the C library. Gradients with respect to `H`, `A` and `C` have rank two and are formed
  when they are read, as before.

## Step 4

* `nppro.Solver` is the C++ solver (`convex/solver.py`). The class it was is `ReferenceSolver` (`convex/_reference.py`), which the tests use
  that look inside a solve, and which `NPPRO_BACKEND=numba` makes `nppro.Solver`, as for every function of `core`.
* **The reference follows the C++ code to the bit everywhere**: a new target `d` of a tall fit, several terms of `update_hessian` at once,
  rows added as a block. NumPy multiplied there, in an order of its own.
* **A refusal costs nothing.** The tests of a new `H`, of terms with a negative weight and of rows to remove need memory for a
  factor. The C library takes that of the solver, which then has to build its factor again. Python lends memory for the
  call, so the factor and the solution stay; BFGS updates keep their factor for the same reason.
* `n = 0` is a problem for the C library too: its rows say whether 0 is feasible.
* One setting less (`INTERRUPTIBLE_SIZE`): no signal handler is installed any more.
* **Compared with the reference** on 10 000 problems of 14 hard families and 230 real ones (Maros-Meszaros, HiGHS), each cold and after a change of
  `f`, a third of them presolved: 28 920 solves, no bit differs.

## Step 5

* Each array is looked at once, in C++ (`cpp/python/checks.cpp`): is there a NaN, an infinity, a number that is not 0? NumPy took a pass and an
  array for each question. The checks and their messages stay in Python, with NumPy as the reference.
* `H` is compared with its transpose by tiles, and measured only if they differ.
* The set-up in C++ reads `H` by tiles too, looks for infinities by the bits of the numbers, and takes memory that is already 0. It was 1 ms
  slower than the one in Python at 450 variables and 300 rows, and now takes the same. A closed loop of model
  predictive control with up to 450 variables takes the same time as with 2.2.0, warm and cold, and 0.6 to 0.8 of it with 45.

## Costs

The modules are 0.7 MB larger than before, because they hold the functions for the reference as well. A pickled solver is
loaded by the same version only.

## Measurements

Median us on a cloud VM, random QPs, 2.2.0 and with all steps. The last column of each pair is new.

| n x m | `Problem` | | `Solver` | | and `solve` | | `solve_qp` | | `update(f)`, `solve` | | memory, kB | |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 x 1 | 29 | 9 | 70 | 10 | 86 | 17 | 138 | 40 | 16 | 8 | 12 | 15 |
| 5 x 5 | 31 | 9 | 69 | 11 | 87 | 19 | 151 | 43 | 16 | 9 | 18 | 22 |
| 10 x 20 | 32 | 10 | 79 | 14 | 107 | 28 | 165 | 53 | 19 | 12 | 33 | 40 |
| 20 x 40 | 33 | 14 | 86 | 22 | 143 | 55 | 216 | 84 | 26 | 14 | 68 | 82 |
| 50 x 100 | 42 | 19 | 146 | 82 | 440 | 350 | 530 | 385 | 106 | 72 | 233 | 273 |
| 200 x 200 | 140 | 135 | 1050 | 1100 | 4450 | 4550 | 4800 | 4800 | 570 | 510 | 1908 | 2157 |

C takes 9 us for a cold 5 x 5 solve, set-up included. What Python adds is the objects: a `Problem` with its own copies of the
arrays, a `Result` with copies. The memory is 10 to 25 % larger: the plan of the sparse Newton systems and the scratch of the setup
are inside.
