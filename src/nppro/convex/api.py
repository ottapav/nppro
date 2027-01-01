"""The one-shot functions: ``solve_qp``, ``solve_ls``, ``solve_svm`` and ``solve_lp``.

Each is a :class:`~nppro.Solver` that is used once.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from nppro.convex import _checks
from nppro.convex._choice import Solver
from nppro.convex.options import Options
from nppro.convex.presolve import presolve as _presolve
from nppro.convex.problem import MatrixLike, Problem
from nppro.convex.result import Result
from nppro.core.arrays import DType

__all__ = ["solve_lp", "solve_ls", "solve_qp", "solve_svm"]


def solve_qp(
    H: MatrixLike,
    f: ArrayLike,
    A: MatrixLike | None = None,
    lb: ArrayLike | None = None,
    ub: ArrayLike | None = None,
    lbA: ArrayLike | None = None,
    ubA: ArrayLike | None = None,
    *,
    wx: ArrayLike | None = None,
    wA: ArrayLike | None = None,
    x0: ArrayLike | None = None,
    options: Options | None = None,
    presolve: bool = False,
    dtype: DType = np.float64,
) -> Result:
    """Solve ``min ½ xᵀHx + fᵀx  s.t.  lb ≤ x ≤ ub,  lbA ≤ A x ≤ ubA`` with ``H ⪰ 0``.

    Parameters
    ----------
    H, f
        Hessian (symmetric positive semidefinite) and linear term.
    A, lbA, ubA
        Affine constraints ``lbA ≤ A x ≤ ubA`` (default: unbounded rows).
    lb, ub
        Box bounds (default: unbounded).
    wx, wA
        Weights of bounds of ``x`` and ``A x`` that may be violated at the cost
        ``weight·distance`` (exact penalty; default ``inf``: hard bounds). ``lb = ub = 0`` with
        ``wx = μ`` is the term ``μ‖x‖₁``.
    x0
        Starting point (default: the origin). It is clipped into the box; if
        it violates the affine constraints, a Phase I finds a feasible start.
    options
        :class:`~nppro.Options`.
    presolve
        Reduce the rows of ``A`` first (:func:`nppro.presolve`, all reductions). The result
        still refers to the original problem. For repeated solves call
        :func:`nppro.presolve` once and use :class:`~nppro.Solver`.
    dtype
        ``numpy.float64`` (default) or ``numpy.float32``.

    Returns
    -------
    Result
        The solution with multipliers following ``H x + f + lam_x + Aᵀ lam_A = 0``.
        The arrays are copies and can be kept.

    Raises
    ------
    ValueError
        For inconsistent or non-finite data (see :class:`~nppro.Problem`), or
        if ``H`` is not positive semidefinite (see :class:`Solver`).

    Examples
    --------
    >>> import numpy as np
    >>> r = solve_qp(np.eye(2), [-2.0, -2.0], ub=1.0)
    >>> r.status.name, r.x.tolist()
    ('OPTIMAL', [1.0, 1.0])
    >>> r = solve_qp(np.eye(2), [-2.0, -2.0], A=[[1.0, 1.0]], ubA=1.0)
    >>> r.status.name, np.round(r.x, 6).tolist()
    ('OPTIMAL', [0.5, 0.5])
    """
    problem = Problem(H, f, A, lb, ub, lbA, ubA, wx=wx, wA=wA, dtype=dtype)
    return Solver(_presolve(problem) if presolve else problem, options).solve(x0).copy()


def solve_ls(
    C: MatrixLike,
    d: ArrayLike | None = None,
    A: MatrixLike | None = None,
    lb: ArrayLike | None = None,
    ub: ArrayLike | None = None,
    lbA: ArrayLike | None = None,
    ubA: ArrayLike | None = None,
    *,
    lbC: ArrayLike | None = None,
    ubC: ArrayLike | None = None,
    wC: ArrayLike | None = None,
    wx: ArrayLike | None = None,
    wA: ArrayLike | None = None,
    x0: ArrayLike | None = None,
    options: Options | None = None,
    presolve: bool = False,
    dtype: DType = np.float64,
) -> Result:
    """Solve the least-squares problem ``min ½‖Cx − d‖²  s.t.  lb ≤ x ≤ ub,  lbA ≤ A x ≤ ubA``.

    The quadratic term stays a factor: the solver computes ``Cᵀ(Cx)`` and factors ``C``
    by QR, never the product ``CᵀC``, so its accuracy depends on ``κ(C)``, not ``κ(C)²``
    (:class:`~nppro.Problem` with ``C``), up to ``κ(C)`` of about 1e13 (1e10 with several active
    rows). A rank-deficient ``C`` (fewer rows than variables, or dependent columns) is fine: the
    fit is minimal, and ``x`` is one of its solutions.

    With ``lbC`` and ``ubC`` instead of ``d`` the rows of ``C`` are *soft*: the objective is
    ``½ Σ dist(C_i x, [lbC_i, ubC_i])²``, so a row costs only when it leaves its range, and
    ``lbC_i = ubC_i`` is a target. Soft and hard constraints combine.

    With ``wC`` the fit is *robust*, for data with outliers: a row costs ``½·dist²`` up to the
    distance ``wC_i`` and goes on linearly beyond it (the loss of Huber), so that no row pulls
    with more than the force ``wC_i``.

    Parameters
    ----------
    C, d
        The fit: ``C`` of shape ``(mc, n)``, ``d`` of shape ``(mc,)``.
    lbC, ubC
        Ranges of the rows of ``C`` (shape ``(mc,)`` or scalar; a side not given is infinite).
    wC
        Largest forces of the rows of ``C`` (shape ``(mc,)`` or scalar; default ``inf``), next to
        targets or ranges.
    A, lbA, ubA, lb, ub, wx, wA, x0, options, presolve, dtype
        As in :func:`solve_qp`.

    Returns
    -------
    Result
        As in :func:`solve_qp`: the multipliers follow ``Cᵀ(Cx − d) + lam_x + Aᵀ lam_A = 0``,
        and ``Result.objective`` is ``½‖Cx − d‖²`` (soft rows: ``Cx`` minus its nearest point
        in the range takes the place of ``Cx − d``; with ``wC`` it is clipped to ``±wC`` in the
        multipliers, and the objective is the loss above).

    Examples
    --------
    >>> r = solve_ls([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [1.0, 2.0, 2.0], lb=0.0)
    >>> r.status.name, np.round(r.x, 6).tolist()
    ('OPTIMAL', [0.666667, 1.666667])

    A soft limit ``x ≤ 1`` next to the target ``x = 3``:

    >>> solve_ls([[1.0], [1.0]], lbC=[3.0, -np.inf], ubC=[3.0, 1.0]).x.tolist()
    [2.0]

    The mean of four numbers follows an outlier, the robust fit hardly does:

    >>> C, d = np.ones((4, 1)), [1.0, 2.0, 3.0, 50.0]
    >>> solve_ls(C, d).x.tolist(), solve_ls(C, d, wC=1.5).x.tolist()
    ([14.0], [2.5])
    """
    # a sparse C is not an array: ask for its own shape
    shape: tuple[int, ...] = C.shape if hasattr(C, "shape") else np.asarray(C).shape
    if len(shape) != 2:
        raise ValueError(f"C must be a 2-D matrix, got shape {shape}")
    if d is None and lbC is None and ubC is None:
        raise ValueError("give the targets d, or the ranges lbC and ubC")
    problem = Problem(
        None, np.zeros(shape[1]), A, lb, ub, lbA, ubA, C=C, d=d, lbC=lbC, ubC=ubC, wC=wC, wx=wx,
        wA=wA, dtype=dtype,
    )  # fmt: skip
    return Solver(_presolve(problem) if presolve else problem, options).solve(x0).copy()


def solve_svm(
    X: MatrixLike,
    y: ArrayLike,
    rho: ArrayLike = 1.0,
    lb: ArrayLike | None = None,
    ub: ArrayLike | None = None,
    *,
    loss: Literal["squared_hinge", "hinge"] = "squared_hinge",
    x0: ArrayLike | None = None,
    options: Options | None = None,
    dtype: DType = np.float64,
) -> Result:
    """Train a linear support vector machine, by default with the **squared** hinge loss.

    With the hinge ``h_i = max(0, 1 − y_i X_iw)`` of sample ``i`` and ``lb ≤ w ≤ ub``:

    * ``loss="squared_hinge"``: ``min ½‖ρ∘w‖² + ½ Σ_i h_i²``, by :func:`solve_ls` with soft
      rows. The time grows slowly with the number of samples.
    * ``loss="hinge"``: ``min ½‖ρ∘w‖² + Σ_i h_i``, the standard machine, by :func:`solve_qp`
      with penalized rows. The influence of a sample is limited (``−lam_A`` holds the dual
      variables, from 0 to 1), so outliers weigh less. It takes about one iteration per
      sample: for up to a few thousand samples.

    The class of a new sample ``x`` is the sign of ``xᵀw``. The weight ``C`` of the losses in
    ``½‖w‖² + C Σ_i loss_i``, as other libraries define it (``loss_i = h_i²`` or ``h_i``), is
    ``C = 1/(2ρ²)`` for the squared hinge and ``C = 1/ρ²`` for the hinge.

    Parameters
    ----------
    X : array_like or sparse matrix of shape (samples, n)
        Features, one sample per row. For an intercept add a column of ones.
    y : array_like of shape (samples,)
        Labels, ``-1`` or ``+1``.
    rho : float or array_like of shape (n,)
        Regularization of each weight; ``0`` for one that is not regularized (an intercept).
    lb, ub : array_like of shape (n,) or scalar, optional
        Bounds of the weights.
    loss : {"squared_hinge", "hinge"}
        The loss of a sample, see above.
    x0, options, dtype
        As in :func:`solve_qp`.

    Returns
    -------
    Result
        ``Result.x`` holds the weights ``w``.

    Examples
    --------
    >>> X = [[1.0, 0.0], [1.0, 1.0], [1.0, 3.0], [1.0, 4.0]]
    >>> w = solve_svm(X, [-1, -1, 1, 1], rho=[0.0, 0.1]).x
    >>> np.sign(np.asarray(X) @ w).tolist()
    [-1.0, -1.0, 1.0, 1.0]
    """
    if loss not in ("squared_hinge", "hinge"):
        raise ValueError(f"loss must be 'squared_hinge' or 'hinge', got {loss!r}")
    Xd = _checks.array(X.toarray() if hasattr(X, "toarray") else X, "X", dtype, finite=True)
    if Xd.ndim != 2:
        raise ValueError(f"X must be a 2-D matrix, got shape {Xd.shape}")
    labels = _checks.array(y, "y", dtype)
    if labels.shape != (Xd.shape[0],) or not np.all(np.abs(labels) == 1.0):
        raise ValueError(f"y must hold {Xd.shape[0]} labels -1 or +1")
    weights = _checks.weights(rho, "rho", Xd.shape[1], dtype)
    rows = labels[:, None] * Xd
    if loss == "hinge":
        H = np.diag(weights**2) if np.any(weights) else None  # nothing regularized: an LP
        problem = Problem(H, np.zeros(weights.size), rows, lb, ub, lbA=1.0, wA=1.0, dtype=dtype)
        return Solver(problem, options).solve(x0).copy()
    ridge = np.diag(weights)[weights > 0.0]
    k = ridge.shape[0]
    return solve_ls(
        np.vstack([rows, ridge]),
        lb=lb, ub=ub, x0=x0, options=options, dtype=dtype,
        lbC=np.concatenate([np.ones(labels.size), np.zeros(k)]),
        ubC=np.concatenate([np.full(labels.size, np.inf), np.zeros(k)]),
    )  # fmt: skip


def solve_lp(
    f: ArrayLike,
    A: MatrixLike | None = None,
    lb: ArrayLike | None = None,
    ub: ArrayLike | None = None,
    lbA: ArrayLike | None = None,
    ubA: ArrayLike | None = None,
    *,
    wx: ArrayLike | None = None,
    wA: ArrayLike | None = None,
    x0: ArrayLike | None = None,
    options: Options | None = None,
    presolve: bool = False,
    dtype: DType = np.float64,
) -> Result:
    """Solve the linear program ``min fᵀx  s.t.  lb ≤ x ≤ ub,  lbA ≤ A x ≤ ubA``.

    The arguments and the result are those of :func:`solve_qp` without ``H``.
    ``INFEASIBLE`` and ``UNBOUNDED`` come with a verified certificate in
    ``Result.certificate``.

    Examples
    --------
    >>> r = solve_lp([-1.0, -1.0], A=[[1.0, 2.0]], ubA=3.0, lb=0.0)
    >>> r.status.name, np.round(r.x, 6).tolist()
    ('OPTIMAL', [3.0, 0.0])
    """
    problem = Problem(None, f, A, lb, ub, lbA, ubA, wx=wx, wA=wA, dtype=dtype)
    return Solver(_presolve(problem) if presolve else problem, options).solve(x0).copy()
