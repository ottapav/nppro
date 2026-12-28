# Development

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv -e . --group dev
.venv/bin/pytest
.venv/bin/ruff check
.venv/bin/mypy
```

`NPPRO_CHECK=1` compiles invariant checks into the engine, `NPPRO_TRACE=1` logs every
iteration, and `NPPRO_PROFILE=1` times the parts of the engine. Each of them turns the
on-disk cache off.

## Tests

The test suite checks

* every `OPTIMAL` result against an independent KKT oracle, and every certificate with
  `certificate_residuals`;
* the factor updates, operation by operation, against a dense reference factor;
* random problems and operation sequences (Hypothesis), in float64 and float32.

Nearly all of a compiled run goes into compiling the core, once after every change of a core
source; the tests themselves take less than a minute. So develop without the compiler, and run the
compiled suite before a release or after a change of types:

```bash
NUMBA_DISABLE_JIT=1 .venv/bin/pytest -n auto    # every test as plain Python, about a minute
.venv/bin/pytest --ignore=tests/test_compile.py # the compiled core
.venv/bin/pytest tests/test_compile.py          # one compiled copy per type and storage
```

CI also analyses the code without running it: `ruff` and `mypy --strict` for Python, `clang-format`
and `clang-tidy` for `cpp/` (job `cpp-lint`), and CodeQL for both and for the workflows. For C++:

```bash
uv sync --group cpp
cmake --preset clang
.venv/bin/clang-format -i cpp/src/*.hpp cpp/tests/*.[ch]pp
.venv/bin/clang-tidy -p build/clang --quiet cpp/tests/*.cpp   # about two minutes
```

A test that checks a property of machine code (allocation, speed) is marked `compiled_only`; one
that replaces a compiled-in constant, or needs a compiled variant of its own, is marked
`python_only` (`tests/inside.py`).

CI does the same: the job `fast` runs `ruff`, `mypy --strict` and the plain Python run with
coverage, and the compiled jobs start when it passes, on Linux for Python 3.12 to 3.15 and on
Windows for 3.12 and 3.15. macOS has a workflow of its own (`macos.yml`), because its runners are often
not available. The test sets of the [benchmarks](benchmarks.md#test-sets) are
regression tests as well.

## Package layout

<!-- layout:start -->
```
src/nppro/           NPPro – Newton Projection with Proportioning for convex QP, LP and least squares
  testing.py         Random test problems with known ("planted") solutions
  convex/            The convex solver: QP, LP, least squares and support vector machines
    api.py           Public entry points: Solver, solve_qp, solve_ls and solve_lp
    certificates.py  Independent check of the certificates a Result carries
    _checks.py       Checks of the arrays a caller passes in: one rule for every entry point
    _compile.py      Compile the solver ahead of the first solve (nppro.compile)
    derivative.py    Derivatives of the solution with respect to the data (Solver.derivative, .gradient)
    _engine_run.py   The state of the engine runs of one Solver, and one run
    _interrupt.py    Ctrl-C support for Solver.solve (status INTERRUPTED)
    kkt.py           KKT residuals – the independent optimality oracle
    options.py       Solver options
    presolve.py      Presolve as a separate, explicit step
    problem.py       Problem data for NPPro
    result.py        Solver result and status
    sparse.py        Sparse matrices: CsrMatrix, the form in which a Problem keeps them
  core/              The compiled core: kernels, the face factor, the engine and the loops around it
    arrays.py        Shared type aliases
    backend.py       The choice of the compiled core: numba, or the C++ port
    certificate.py   Certificates of infeasibility, implicit equalities and unboundedness
    cycle.py         Exact detection of a cycling run (Brent's algorithm on the state of the engine)
    data.py          Data access: every read of A by the core
    driver.py        One solve: feasible start, Phase I if needed, then the proximal loop
    engine.py        The active-set loop: one routine for QP, LP and the Phase I LP
    face.py          The dyadic face factor W = [U | X] with R_S and its operations
    invariants.py    Invariants of the working set, checked at every iteration under NPPRO_CHECK=1
    jit.py           What compiles the functions of the core: numba, or nothing where the C++ port runs
    kernels.py       In-place numba kernels for the face factor
    ldl.py           Sparse Newton system of the prediction: a quasi-definite LDLᵀ with a fixed ordering
    measure.py       Residuals of the original problem at the end of a solve
    metric.py        Metric access: every read of H by the core
    pairs.py         Products and sums carried in pairs of numbers: the residuals of a solution
    path.py          Projected path search: many constraints per Newton direction
    penalty.py       Exact (L1) penalties: a bound that may be crossed at a price
    predict.py       Prediction of the working set: block changes of rows and bounds before the first face
    presolve_map.py  The data map and the postsolve of a presolved problem
    profile.py       Timers around the parts of the engine, compiled in with NPPRO_PROFILE=1 (else nothing)
    prox.py          Proximal loop for a semidefinite Hessian
    refinement.py    A solve to the tolerances in the units of the problem: run, measure, refine
    rows.py          The row factor of least squares: [C | d] as UᵀDU, rows rotated in and out
    rules.py         Pure decision rules of the active-set loop
    scaling.py       Ruiz equilibration of the problem data
    sensitivity.py   Linear solves with the KKT matrix of the final face, for derivatives of the solution
    settings.py      Every numerical threshold and internal limit of the solver, in one place
    setup.py         Setup of the workspace matrices: scaling of sparse rows and the least-squares factor
    soft.py          Soft least squares: rows lo ≤ Cx ≤ hi that cost ½·dist² when they are violated
    start.py         Feasible start: clip, classify, forcing rows, Phase I setup
    workspace.py     Static workspace: every buffer the solver touches, allocated once
    wset.py          Changes of the working set, in one place
  discrete/          Mixed-integer layer on the convex solver: a prototype, not in the wheel
    miqp.py          Mixed-integer test families and a brute-force oracle
    propagate.py     Bound propagation from row activities, for the tree search to come
    tree.py          Reference branch and bound over the node operations of nppro.Solver
  nonlinear/         Nonlinear least squares, as a sequence of the fits that nppro.convex solves
    nls.py           Nonlinear least squares under bounds and affine constraints: min ½‖r(x)‖²
```
<!-- layout:end -->

The package has layers, each a folder that runs without the ones above it: `core` (compiled
with numba), `convex` (the solver) and, side by side on top of it, `nonlinear` (nonlinear least
squares) and `discrete` (a prototype, not in the released wheel). A layer
imports only from the ones below, and none of their modules with a leading underscore.
`tests/test_architecture.py` checks both. The block above is generated from the module docstrings
(`python tools/package_layout.py --update`); a test fails when it is stale.

What the C++ version of `core` in `cpp/` has to reproduce, how to build it and how it is tested is in
[Porting the core to C++](cpp-port.md).

The design and the open work are in the [roadmap](../ROADMAP.md), the reasons of single decisions in
`docs/decisions`, and what was tried on the way in the [milestones](history.md).

## Numerical thresholds

All tuned constants (tolerances, margins, pass limits) and the precision-dependent defaults of
`Options` are in `src/nppro/core/settings.py`, grouped by the module that uses them, with units
and the reason for the value. They are compiled in: after an edit the next import compiles the
core again. A test fails if another module defines a floating-point constant of its own. What a
user should set per solve belongs in `Options`.
