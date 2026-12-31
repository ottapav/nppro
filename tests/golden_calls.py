"""Golden calls: recorded calls of the compiled core, for a C++ version of the same functions.

A port is tested bottom-up (MASTER_PLAN §7.4), and at both ends the border is a function call
with plain data: the kernels (class A: the same bits), and the calls that solve a problem (class
C: the same path), ``refinement.minimize_refined`` and around it ``penalty.minimize`` (bounds
crossed at a price) and ``soft.minimize`` (soft rows of a fit). They have one format, one JSON
file per group:

* ``{"format": 1, "calls": [...]}``, each call with ``name``, ``function`` (module and name in
  ``nppro.core``), ``args`` (by parameter name), ``after`` (the arrays that the call wrote, by
  parameter name) and ``returns``;
* an array is ``{"dtype": "float64", "shape": [r, c], "data": [...]}``, row-major; a struct is
  ``{"struct": "Csr", "fields": {...}}`` with the fields of the class of that name;
* an argument that is the same array as an earlier one is ``{"same": "M"}``, the name of that one;
* numbers are the shortest decimals that give the same double, infinities ``"inf"`` and ``"-inf"``.

A workspace is written as the problem it holds (:data:`STATE`) and soft rows as the rows and their
factor (``SoftRows.state``), without the scratch: a port allocates its own.

``python tests/golden_calls.py`` records the corpus again.
"""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from nppro.convex.api import Solver
from nppro.convex.options import Options
from nppro.convex.problem import Problem
from nppro.convex.sparse import CsrMatrix
from nppro.core import (
    data,
    kernels,
    measure,
    metric,
    penalty,
    prox,
    refinement,
    scaling,
    soft,
)
from nppro.core import workspace as ws
from nppro.core.arrays import DType, FloatArray
from nppro.core.penalty import Penalties
from nppro.core.soft import SoftRows
from nppro.core.workspace import Workspace
from nppro.testing import (
    random_infeasible,
    random_lp,
    random_psd_qp,
    random_qp,
    random_unbounded_psd_qp,
)

__all__ = [
    "FORMAT", "corpus", "kernel_calls", "penalty_calls", "read", "replay", "soft_calls",
    "solve_calls", "write",
]  # fmt: skip

FORMAT = 1
#: What a workspace holds when a solve starts: the scaled problem, the start (``val``: ``x``, then
#: the rows' slots) and the pattern of the sparse Newton systems.
STATE = ("f", "lo", "hi", "val", "A", "plan")
#: What a solve leaves in it, besides the outputs: the working set.
RESULT = ("ws",)

type Call = dict[str, Any]

_STRUCTS: dict[str, Any] = {
    c.__name__: c
    for c in (
        data.Csr, metric.Factor, prox.Weights, scaling.Scaling, measure.Output, measure.Measures,
        refinement.Counts, refinement.Report, refinement.Tolerances, ws.Params, Penalties,
        prox.Policy,
    )
}  # fmt: skip


# --------------------------------------------------------------------------- the format
def _number(v: Any) -> Any:
    """Return a number as JSON holds it."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    v = float(v)
    return v if math.isfinite(v) else repr(v)


def encode(v: Any) -> Any:
    """Return ``v`` (a number, an array, a struct or a workspace) as plain JSON data."""
    if isinstance(v, np.ndarray):
        flat = [_number(x) for x in v.ravel()]
        return {"dtype": v.dtype.name, "shape": list(v.shape), "data": flat}
    if isinstance(v, Workspace):
        fields = {k: encode(getattr(v, k)) for k in STATE}
        return {"struct": "Workspace", "fields": fields}
    if isinstance(v, SoftRows):
        fields = {k: encode(x) for k, x in v.state().items()}
        return {"struct": "SoftRows", "fields": fields}
    if hasattr(v, "_asdict"):
        fields = {k: encode(x) for k, x in v._asdict().items()}
        return {"struct": type(v).__name__, "fields": fields}
    if isinstance(v, tuple):
        return [encode(x) for x in v]
    return None if v is None else _number(v)


def decode(v: Any) -> Any:
    """Undo :func:`encode`."""
    if isinstance(v, list):
        return tuple(decode(x) for x in v)
    if isinstance(v, str):
        return float(v)
    if not isinstance(v, dict):
        return v
    if "data" in v:
        dtype = np.dtype(v["dtype"])
        convert = float if dtype.kind == "f" else int
        return np.array([convert(x) for x in v["data"]], dtype=dtype).reshape(v["shape"])
    fields = {k: decode(x) for k, x in v["fields"].items()}
    if v["struct"] == "SoftRows":
        return SoftRows.restore(**fields)
    if v["struct"] != "Workspace":
        return _STRUCTS[v["struct"]](**fields)
    f, A = fields["f"], fields["A"]
    sparse = isinstance(A, data.Csr)
    w = Workspace.allocate(f.size - 1, A.shape[0], f.dtype.type, dense_a=not sparse)
    for k in ("f", "lo", "hi", "val"):
        getattr(w, k)[:] = fields[k]
    if sparse:
        w = w._replace(A=A)
    else:
        w.A_dense[:] = A
    return w._replace(plan=fields["plan"])


def write(directory: str | Path, group: str, calls: list[Call]) -> Path:
    """Write the calls as ``directory/group.json``, one call per line."""
    path = Path(directory) / f"{group}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ",\n".join(json.dumps(c, allow_nan=False) for c in calls)
    path.write_text(f'{{"format": {FORMAT}, "calls": [\n{lines}\n]}}\n', encoding="utf-8")
    return path


def read(path: str | Path) -> list[Call]:
    """Read the calls of a group."""
    content = json.loads(Path(path).read_text(encoding="utf-8"))
    if content["format"] != FORMAT:
        raise ValueError(f"unknown format of golden calls: {content['format']}")
    calls: list[Call] = content["calls"]
    return calls


# --------------------------------------------------------------------------- recording
def _written(before: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
    """Return what the call wrote: the arrays that changed, the outputs, the working set."""
    after = {}
    for k, v in args.items():
        if isinstance(v, Workspace):
            after[k] = {name: encode(getattr(v, name)) for name in RESULT}
        elif isinstance(v, SoftRows):
            after[k] = {"active": encode(v.active), "target": encode(v.target)}
        elif isinstance(v, (np.ndarray, measure.Output)) and encode(v) != before[k]:
            after[k] = encode(v)
    return after


def record(
    name: str, module: Any, function: str, *args: Any, names: Iterable[str] | None = None
) -> Call:
    """Call ``module.function(*args)`` and return the record; ``names`` of the arguments."""
    fn = getattr(module, function)
    if names is None:
        names = inspect.signature(getattr(fn, "py_func", fn)).parameters
    named = dict(zip(names, args, strict=True))
    before = {k: encode(v) for k, v in named.items()}
    first = {id(v): k for k, v in reversed(named.items()) if isinstance(v, np.ndarray)}
    same = {k: first[id(v)] for k, v in named.items() if first.get(id(v), k) != k}
    before |= {k: {"same": other} for k, other in same.items()}
    returned = fn(*args)
    return {
        "name": name,
        "function": f"{module.__name__.rsplit('.', 1)[1]}.{function}",
        "args": before,
        "after": _written(before, {k: v for k, v in named.items() if k not in same}),
        "returns": encode(returned),
    }


def arguments(call: Call) -> dict[str, Any]:
    """Return the recorded arguments by name; one that was the same array as another is it again."""
    args: dict[str, Any] = {}
    for k, v in call["args"].items():
        args[k] = args[v["same"]] if isinstance(v, dict) and "same" in v else decode(v)
    return args


def replay(call: Call) -> Call:
    """Make the recorded call again and return the new record."""
    module, function = call["function"].split(".")
    owner = {"kernels": kernels, "refinement": refinement, "penalty": penalty, "soft": soft}[module]
    args = arguments(call)
    return record(call["name"], owner, function, *args.values(), names=args)


# --------------------------------------------------------------------------- the corpus
def kernel_calls(dtype: DType) -> list[Call]:
    """One call of every kernel (two where it can fail), on factors as the solver holds them."""
    rng = np.random.default_rng(20)
    n, p = 9, 6  # more than two blocks of four, and a rest

    def draw(*shape: int) -> FloatArray:
        out: FloatArray = np.asarray(rng.standard_normal(shape), dtype=dtype)
        return out

    def factor(size: int, width: int) -> FloatArray:
        M = np.triu(0.4 * draw(size, width), 1)
        M[np.arange(size), np.arange(size)] = np.exp(draw(size))
        return M.astype(dtype)

    eps = float(np.finfo(dtype).eps)
    W, RS = factor(n, n + p), factor(p, p)
    v = draw(n)
    whole, gap = W.copy(), W.copy()
    gap[4, 4:] = 0.0
    weights = np.array([0.5, 2.0, 0.0, 1.0, 3.0], dtype=dtype)
    calls: list[tuple[Any, ...]] = [
        ("machine_eps", W),
        ("rounding_gamma", 40, eps),
        ("half_digits", eps),
        ("diag_ratio", RS, p),
        ("kappa", RS, p),
        ("dependent_tol2_from_kappa", 1e3, 1e-4, eps),
        ("evidenced_tol2", 1e3, eps),
        ("dependent_tol2", RS, p, 1e-4, eps),
        ("trsv_unit", W, n, draw(n)),
        ("trsv_unit_t", W, n, draw(n)),
        ("div_diag", W, n, draw(n)),
        ("ldl_solve", W, n, draw(n)),
        ("gemv_xt", W, n, p, draw(n), draw(p)),
        ("gemv_x", W, n, p, draw(p), draw(n)),
        ("gemv", draw(p, n), draw(n), n, draw(p)),
        ("gemv_t_add", draw(p, n), draw(p), n, draw(n)),
        ("dyadic_delete", W.copy(), 2, n, W.copy(), n, n + p),
        ("dyadic_delete", W.copy(), n - 1, n, W.copy(), n, n + p),  # nothing to rotate
        ("trmv_unit", factor(n, n).T.copy(), draw(n), draw(n)),
        ("trmv_unit_t_add", factor(n, n).T.copy(), draw(n), draw(n)),
        ("dyadic_add_row", W.copy(), n, draw(n + p), 0.5),
        ("dyadic_remove_row", _with_row(W, v), n, v.copy(), 1.0, draw(n), draw(n), eps),
        ("dyadic_remove_row", RS.copy(), p, 100.0 * draw(p), 1.0, draw(p), draw(p), eps),  # refused
        ("scale_into", draw(p, n), np.exp2(np.arange(p)).astype(dtype), draw(n), 0.25, draw(p, n)),
        # five rows, a group of four and one more, into a factor with an empty pivot: one row of
        # weight zero; then four rows of a triangle, zero before column 2
        ("dyadic_add_rows", gap, n, draw(5, n + p), weights, 5, n + p, 0),
        ("dyadic_add_rows", W.copy(), n, np.triu(draw(4, n), 2), np.exp(draw(4)), 4, n, 2),
        ("dyadic_delete", whole, 2, n, whole, n, n + p),  # as the solver calls it: [U | X] is one
    ]
    return [
        record(f"{name}_{k}", kernels, name, *(_c_order(a) for a in args))
        for k, (name, *args) in enumerate(calls)
    ]


def _c_order(a: Any) -> Any:
    return np.ascontiguousarray(a) if isinstance(a, np.ndarray) else a


def _with_row(W: FloatArray, v: FloatArray) -> FloatArray:
    """Return a copy of the factor ``W`` with the row ``v`` added: it can be removed again."""
    out = W.copy()
    kernels.dyadic_add_row(out, v.size, v.copy(), 1.0)
    return out


def solve_calls() -> list[Call]:
    """Solves of small problems: every storage, both precisions, every way a solve can end."""
    rng = np.random.default_rng(7)
    C, d = rng.standard_normal((14, 6)), rng.standard_normal(14)
    dependent = C.copy()
    dependent[:, 5] = dependent[:, 0] + dependent[:, 1]
    A, f = rng.standard_normal((3, 6)), np.zeros(6)

    def fit(C: FloatArray, d: FloatArray) -> Problem:
        return Problem(None, f, A, lb=-0.3, ub=0.4, lbA=-0.5, ubA=0.5, C=C, d=d)

    def near_copies(n: int, m: int, k: int, rank: int, seed: int) -> Problem:
        """A semidefinite QP with ``k`` of its rows twice, 1e-6 apart."""
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((m, n))
        A = np.vstack([A, A[:k] + 1e-6 * rng.standard_normal((k, n))])
        x = rng.standard_normal(n)
        y = A @ x
        G = rng.standard_normal((rank, n))
        slack = rng.random(m + k) * (rng.random(m + k) < 0.5)
        return Problem(G.T @ G, rng.standard_normal(n), A, x - 3, x + 3, y - slack, y + slack)

    # the engine reaches the limit of releases in a row before a face is minimized
    one_row = Problem(
        None, [-2, 1, 3, 0, -3], C=[[7, 8, 6, 7, 3]], d=[3],
        lb=[-1, -1, -1e4, -1e4, 0], ub=[1e4, 2, 3, 2, 1],
    )  # fmt: skip
    engine_only = Options(predict=False)
    qp = random_qp(12, 6, seed=1)[0]
    lp = random_lp(10, 7, seed=2)[0]
    psd = random_psd_qp(10, 5, rank=6, seed=3)[0]
    cases: dict[str, tuple[Problem, Options | None]] = {
        "qp": (qp, None),
        "qp_no_prediction": (qp, engine_only),
        "qp_degenerate": (
            random_qp(14, 9, seed=4, degenerate_fraction=0.3, equality_fraction=0.2)[0],
            engine_only,
        ),
        "qp_refined": (
            random_qp(10, 5, seed=5, cond=1e6)[0], Options(predict=False, tol_dual=1e-13, tol_rel=0)
        ),
        "qp_sparse": (_sparse(qp), None),
        "qp_float32": (random_qp(12, 6, seed=1, dtype=np.float32)[0], engine_only),
        "psd": (psd, None),
        "psd_no_prediction": (psd, engine_only),
        "psd_larger_weights": (near_copies(6, 3, 2, 2, seed=197), None),  # both, then optimal
        "psd_weight_undone": (near_copies(8, 5, 2, 3, seed=303), None),  # the larger one ends worse
        "lp": (lp, None),
        "lp_no_prediction": (lp, engine_only),
        "lp_sparse": (_sparse(lp), engine_only),
        "fit_tall": (fit(C, d), None),
        "fit_wide": (fit(C[:4], d[:4]), None),
        "fit_dependent": (fit(dependent, d), None),
        "fit_one_row": (one_row, None),
        "infeasible": (random_infeasible(8, 5, seed=6)[0], None),
        "unbounded": (random_unbounded_psd_qp(8, 4, rank=4, seed=7)[0], None),
        "iteration_limit": (qp, Options(predict=False, max_iter=3)),
    }  # fmt: skip
    calls = []
    for name, (problem, options) in cases.items():
        e = Solver(problem, options)._eng
        args = (e.H, e.H0, e.w, e.weights, e.params, e.max_iter, e.scaling, e.raw, e.wanted)
        calls.append(record(name, refinement, "minimize_refined", *args))
    return calls


def penalty_calls() -> list[Call]:
    """Solves with bounds crossed at a price: rows and variables, with a prediction and without."""
    rng = np.random.default_rng(8)
    A, f = rng.standard_normal((7, 5)), 3.0 * rng.standard_normal(5)
    y = A @ rng.standard_normal(5)
    H, C, d = (
        np.diag([4.0, 1.0, 0.5, 2.0, 1.0]),
        rng.standard_normal((9, 5)),
        rng.standard_normal(9),
    )
    hard = np.where(np.arange(7) < 2, np.inf, 0.4)  # the first two rows are hard
    rows: dict[str, Any] = {"A": A, "lbA": y - 0.2, "ubA": y + 0.2}
    lasso: dict[str, Any] = {"C": C, "d": d, "lb": 0.0, "ub": 0.0, "wx": 0.8}
    zero = np.zeros(5)
    engine_only = Options(predict=False)
    cases: dict[str, tuple[Problem, Options | None]] = {
        "rows": (Problem(H, f, **rows, wA=hard), None),
        "rows_no_prediction": (Problem(H, f, **rows, wA=hard), engine_only),
        "rows_float32": (Problem(H, f, **rows, wA=hard, dtype=np.float32), engine_only),
        "rows_lp": (Problem(None, zero, **rows, wA=1.0), None),
        "variables": (Problem(H, f, lb=-0.1, ub=0.1, wx=0.5), None),
        "variables_and_rows": (Problem(H, f, **rows, lb=-0.1, ub=0.1, wx=0.5, wA=hard), None),
        "lasso": (Problem(None, zero, **lasso), None),
        "infeasible": (
            Problem(H, f, A[[0, 0, 1]], lbA=[1, -9, 0], ubA=[9, 0, 0], wA=[np.inf, np.inf, 1]), None
        ),
        "unbounded": (Problem(None, f, lb=0.0, wx=0.1), None),
        "iteration_limit": (Problem(H, f, **rows, wA=hard), Options(predict=False, max_iter=2)),
    }  # fmt: skip
    calls = []
    for name, (problem, options) in cases.items():
        s = Solver(problem, options)
        e = s._eng
        args = (e.H, e.H0, e.w, s._penalties, e.weights, e.params, e.max_iter, e.scaling, e.raw)
        calls.append(record(name, penalty, "minimize", *args, e.wanted))
    return calls


def soft_calls() -> list[Call]:
    """Fits of soft rows: with and without constraints, from nothing and from a given start."""
    rng = np.random.default_rng(9)
    C, mid = rng.standard_normal((16, 5)), 2.0 * rng.standard_normal(16)
    kind = np.arange(16) % 4  # both bounds, upper, lower, an ordinary row of least squares
    lo = np.where(kind == 1, -np.inf, mid - 0.3 * (kind != 3))
    hi = np.where(kind == 2, np.inf, mid + 0.3 * (kind != 3))
    f, A = 0.2 * rng.standard_normal(5), rng.standard_normal((3, 5))
    margin = np.r_[np.zeros(5), np.ones(16)]  # a support vector machine: rows 0 and y·x ≥ 1
    machine = np.vstack([0.3 * np.eye(5), C])
    above = np.r_[np.zeros(5), np.full(16, np.inf)]
    hard: dict[str, Any] = {"A": A, "lbA": -0.2, "ubA": 0.3, "lb": -0.5, "ub": 0.6}
    limits = np.where(np.arange(16) % 5 == 0, np.inf, 0.4)

    def fit(C: FloatArray, lo: FloatArray, hi: FloatArray, **more: Any) -> Problem:
        return Problem(None, more.pop("f", f), C=C, lbC=lo, ubC=hi, **more)

    engine_only = Options(predict=False)
    cases: dict[str, tuple[Problem, Options | None, bool]] = {
        "free": (fit(C, lo, hi), None, False),
        "free_started": (fit(C, lo, hi), None, True),
        "free_float32": (fit(C, lo, hi, dtype=np.float32), None, False),
        "svm": (fit(machine, margin, above, f=np.zeros(5)), None, False),
        "constrained": (fit(C, lo, hi, **hard), None, False),
        "constrained_started": (fit(C, lo, hi, **hard), None, True),
        "constrained_no_prediction": (fit(C, lo, hi, **hard), engine_only, False),
        "few_rows": (fit(C[:3], lo[:3], hi[:3], lb=-0.5, ub=0.6), None, False),
        "unbounded": (fit(C[:3], lo[:3], hi[:3]), None, False),
        "infeasible": (fit(C, lo, hi, A=A[[0, 0]], lbA=[1, -9], ubA=[9, 0]), None, False),
        "iteration_limit": (fit(C, lo, hi, **hard), Options(max_iter=2), False),
        "robust": (fit(C, lo, hi, wC=limits), None, False),
        "robust_constrained": (fit(C, lo, hi, wC=limits, **hard), None, False),
        "robust_unbounded": (fit(C, lo, hi, wC=0.01), None, False),
    }
    calls = []
    for name, (problem, options, warm) in cases.items():
        s = Solver(problem, options)
        e = s._eng
        if warm:
            e.w.x[:] = 0.4
        args = (e.H, e.H0, e.w, s._soft, e.policy, e.run_params, e.scaling, e.raw, e.wanted)
        calls.append(record(name, soft, "minimize", *args, warm))
    return calls


def _sparse(p: Problem) -> Problem:
    """Return ``p`` with the diagonal of ``H`` and a third of the entries of ``A``, held sparse."""
    A = np.asarray(p.A) * (np.add.outer(np.arange(p.m), np.arange(p.n)) % 3 == 0)
    H = None if p.H is None else CsrMatrix.from_dense(np.diag(np.diag(np.asarray(p.H))), p.dtype)
    lb, ub = np.maximum(p.lb, -5.0), np.minimum(p.ub, 5.0)
    y = A @ np.clip(np.zeros(p.n), lb, ub)
    return Problem(H, p.f, CsrMatrix.from_dense(A, p.dtype), lb, ub, y - 1.0, y + 1.0)


def corpus() -> dict[str, Callable[[], list[Call]]]:
    """Return the recorders of the committed groups by name."""
    return {
        "kernels_float64": lambda: kernel_calls(np.float64),
        "kernels_float32": lambda: kernel_calls(np.float32),
        "solve": solve_calls,
        "penalty": penalty_calls,
        "soft": soft_calls,
    }


if __name__ == "__main__":
    target = Path(__file__).parent / "golden" / "calls"
    for group, recorder in corpus().items():
        print(write(target, group, recorder()))
