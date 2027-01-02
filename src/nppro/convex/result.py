"""Solver result and status."""

import enum
from dataclasses import dataclass
from typing import NamedTuple, Self

import numpy as np

from nppro.core import engine, journal
from nppro.core.arrays import FloatArray, Int8Array, Int64Array
from nppro.core.workspace import JOURNAL_HEAD, JOURNAL_WIDTH

__all__ = ["STAT_NAMES", "LogLine", "NodeState", "Result", "Status"]

# order of Result.stats (the counters EV_* of nppro.core.workspace)
STAT_NAMES = ("releases", "zero_steps", "degenerate_points", "virtual_steps", "prediction_solves",
              "newton_solves", "factorizations")  # fmt: skip


class Status(enum.Enum):
    """Outcome of a solve."""

    OPTIMAL = "optimal"
    """A KKT point was found, and its residuals, measured on the problem as given (unscaled),
    are within the tolerances of :class:`~nppro.Options`."""
    SUBOPTIMAL = "suboptimal"
    """The solver stopped at a KKT point of its working set, but the violation of a bound, the
    stationarity residual or the duality gap misses its tolerance, and solving on from there does
    not help any more: usually the tolerance is below what the rounding errors of this problem
    allow. ``Result.x`` is usually far more accurate than a failure; ``Result.message`` names
    every term that misses, and says by how much."""
    INFEASIBLE = "infeasible"
    """The constraints admit no point."""
    UNBOUNDED = "unbounded"
    """The objective is unbounded below (an LP or a semidefinite QP, never a strictly convex QP)."""
    MAX_ITER = "iteration limit reached"
    """``Options.max_iter`` was hit; ``Result.x`` is the last feasible iterate. If the limit came
    before a feasible point was found, it violates constraints: ``Result.message`` says so and
    ``Result.primal_residual`` by how much."""
    TIME_LIMIT = "time limit reached"
    """``Options.time_limit`` was hit; ``Result.x`` as for ``MAX_ITER``."""
    NUMERICAL_ERROR = "numerical error"
    """The linear algebra broke down, or the run cycled (the working set and the iterate
    repeated exactly); ``Result.x`` is the last good iterate and ``Result.message`` says which."""
    INTERRUPTED = "interrupted"
    """The solve was stopped by Ctrl-C (SIGINT) in the main thread; ``Result.x`` as for
    ``MAX_ITER``. The interrupt is consumed: the process is not interrupted again."""


class LogLine(NamedTuple):
    """One line of :attr:`Result.log`: a stage that ran, or a rescue.

    The stages are ``start``, ``predict``, ``phase1``, ``run`` (the active-set loop, with its
    proximal passes) and ``check``; every other name is a rescue (:mod:`nppro.core.journal`).
    """

    stage: str
    """The name of the stage or rescue."""
    outcome: str
    """How it ended; empty for most rescues."""
    times: int
    """Proximal passes of a ``run``; how often a rescue happened in a row."""
    newton_solves: int
    """Newton solves of this stage. Their sum over the lines is ``events["newton_solves"]``."""
    factorizations: int
    """Factors built from the data in this stage (the same for ``events["factorizations"]``)."""
    violation: float | None = None
    """``start``, ``predict``, ``phase1``, ``run``: the largest violation of a row when the
    stage ended, relative to its bound, in the scaled problem the core works on."""
    primal: float | None = None
    """``check``: the residuals in the units of the problem, as in :class:`Result`."""
    dual: float | None = None
    gap: float | None = None
    factor: float | None = None
    """``refine``: of the dual tolerances. ``restart``, ``reweight``: the proximal weight."""


_ROWS = ("rows hold", "rows violated", "inconsistent", "infeasible")
_CORRECTIONS = ("", "moved", "outside", "blocked")
_WITH_VIOLATION = ("start", "predict", "phase1", "run")


_STATUSES = {
    engine.OPTIMAL: Status.OPTIMAL,
    engine.SUBOPTIMAL: Status.SUBOPTIMAL,
    engine.MAX_ITER: Status.MAX_ITER,
    engine.NUMERICAL_ERROR: Status.NUMERICAL_ERROR,
    engine.INFEASIBLE: Status.INFEASIBLE,
    engine.UNBOUNDED: Status.UNBOUNDED,
    engine.TIME_LIMIT: Status.TIME_LIMIT,
    engine.INTERRUPTED: Status.INTERRUPTED,
}


def _outcome_name(stage: str, code: int) -> str:
    if stage == "start":
        return _ROWS[code]
    if stage == "predict":
        return "point proposed" if code else "no point"
    if stage in ("phase1", "run", "check"):
        return _STATUSES[code].name
    if stage == "restart":
        return f"attempt {code + 1}"
    if stage == "restore":
        return _CORRECTIONS[code]
    return ""


def _log_lines(words: Int64Array) -> tuple[LogLine, ...]:
    """Decode the journal of a workspace (:mod:`nppro.core.journal`), head first."""
    lines = []
    for i in range(int(words[journal.LINES])):
        at = JOURNAL_HEAD + i * JOURNAL_WIDTH
        line = words[at : at + JOURNAL_WIDTH]
        stage = journal.STAGES[int(line[journal.STAGE])]
        values = [float(v) for v in line[journal.VALUE : journal.VALUE + 3].view(np.float64)]
        named: dict[str, float] = {}
        if stage in _WITH_VIOLATION:
            named = {"violation": values[0]}
        elif stage == "check":
            named = {"primal": values[0], "dual": values[1], "gap": values[2]}
        elif stage in ("restart", "refine", "reweight"):
            named = {"factor": values[0]}
        lines.append(
            LogLine(
                stage,
                _outcome_name(stage, int(line[journal.OUTCOME])),
                int(line[journal.COUNT]),
                int(line[journal.NEWTON]),
                int(line[journal.FACTORS]),
                **named,
            )
        )
    return tuple(lines)


@dataclass(frozen=True, slots=True, kw_only=True)
class Result:
    """Solution returned by the solver.

    Attributes
    ----------
    status : Status
        Outcome of the solve.
    x : ndarray of shape (n,)
        Primal solution (or best iterate when not optimal).
    lam_x : ndarray of shape (n,)
        Multipliers of the box constraints.
    lam_A : ndarray of shape (m,)
        Multipliers of the affine constraints.
    objective : float
        Objective value at ``x``.
    iterations : int
        Number of active-set iterations (Newton solves) of the main run, summed
        over its proximal passes.
    outer_iterations : int
        Proximal passes of the main run: 1 for a strictly convex QP or an LP,
        more for a semidefinite ``H`` (ROADMAP §6.6).
    phase1_iterations : int
        Iterations of the Phase I run that found a feasible start (0 if the
        starting point was already feasible).
    restart_iterations : int
        Iterations (Phase I included) of the attempts that failed numerically and were
        discarded for a restart from the last iterate. ``iterations`` counts only the last
        attempt, so ``iterations + phase1_iterations + restart_iterations`` is the work of the
        engine (with the prediction: ``events["newton_solves"]``).
    restarts : int
        Number of restarts (at most 3 per solve; a refinement solve that restarts adds its own).
    updates : int
        Number of factor updates (add/remove of a variable or row) over every engine
        run of the solve: Phase I, the proximal passes, a discarded attempt, refinement.
    refactorizations : int
        Number of factor rebuilds from scratch, over the same runs as ``updates`` (all of the solve,
        with those of the prediction: ``events["factorizations"]``).
    working_set : ndarray of int8, shape (n + m,), or None
        Final working set: variables first, then affine rows. Codes: 0 free,
        -1 at lower bound, +1 at upper bound, 2 equality, 3 dependent row.
    stats : ndarray of int64, shape (7,), or None
        Event counts of the solve, over every engine run (:data:`STAT_NAMES` gives the order,
        :attr:`events` a dict): iterations that released constraints, steps of length zero,
        degenerate points met (each starts a virtual perturbation), the steps among the
        zero-length ones that a virtual slack blocked, the Newton solves that predicted the
        working set before the first iteration (``Options.predict``), all Newton solves
        (what ``Options.max_iter`` limits), and the factors built from the data, those of the
        prediction included: each costs as much as many Newton solves. The counts only describe
        the path; that limit is the one decision that reads them.
    certificate : ndarray of shape (n + m,), or None
        Variables first, then rows. ``INFEASIBLE``: a Farkas vector
        ``(z, y)`` with ``z + Aᵀy = 0`` and ``Σ ub·z⁺ − lb·z⁻ + … < 0``.
        ``UNBOUNDED``: the ray ``(d, A d)``. ``OPTIMAL``: the accumulated
        implicit-equality certificate (all zero if none was found). ``None``
        when there is nothing to certify (inverted bounds, iteration limit,
        numerical error). Check it with :func:`nppro.certificate_residuals`.
    primal_residual, dual_residual, duality_gap : float
        At ``x``, in the units of the problem (of the reduced problem for a presolved one):
        the largest bound violation, ``‖H x + f + lam_x + Aᵀ lam_A‖∞`` and
        ``|xᵀHx + fᵀx + Σ bound·multiplier|``, as benchmarks measure them. ``inf`` for
        ``INFEASIBLE`` and ``UNBOUNDED``.
    journal : ndarray of int64, or None
        The record behind :attr:`log`, as the core wrote it.
    solve_time : float
        Wall-clock time in seconds.
    message : str
        Human-readable detail about the outcome.

    Notes
    -----
    Multipliers follow the convention ``H x + f + lam_x + Aᵀ lam_A = 0``,
    where a multiplier is non-negative at an active upper bound, non-positive
    at an active lower bound and zero for an inactive constraint.

    A result returned by :meth:`Solver.solve` holds read-only views of the
    solver's buffers, valid until the next solve; :meth:`copy` keeps them.
    The one-shot functions return copies.
    """

    status: Status
    x: FloatArray
    lam_x: FloatArray
    lam_A: FloatArray
    objective: float
    iterations: int = 0
    outer_iterations: int = 0
    updates: int = 0
    refactorizations: int = 0
    phase1_iterations: int = 0
    restart_iterations: int = 0
    restarts: int = 0
    working_set: Int8Array | None = None
    stats: Int64Array | None = None
    certificate: FloatArray | None = None
    primal_residual: float = float("inf")
    dual_residual: float = float("inf")
    duality_gap: float = float("inf")
    solve_time: float = 0.0
    message: str = ""
    journal: Int64Array | None = None

    def copy(self) -> Self:
        """Return a result that owns copies of all its arrays."""
        fields = {name: getattr(self, name) for name in self.__slots__}
        for name, value in fields.items():
            if isinstance(value, np.ndarray):
                fields[name] = value.copy()
        return type(self)(**fields)

    @property
    def events(self) -> dict[str, int]:
        """The event counts of :attr:`stats` by name (empty if not recorded)."""
        if self.stats is None:
            return {}
        return {k: int(v) for k, v in zip(STAT_NAMES, self.stats, strict=True)}

    @property
    def log(self) -> tuple[LogLine, ...]:
        """How the solve went: one :class:`LogLine` for each stage and rescue, in order.

        Empty where the core did not run (inconsistent bounds of a presolved problem). The log
        holds at most 24 lines; if a solve has more, the last line is kept and
        :attr:`log_omitted` counts those left out before it.
        """
        return () if self.journal is None else _log_lines(self.journal)

    @property
    def log_omitted(self) -> int:
        """How many lines of the log did not fit (0 for all but very long solves)."""
        return 0 if self.journal is None else int(self.journal[journal.OMITTED])

    def explain(self) -> str:
        """Return :attr:`log` as a table, one line for each stage and rescue."""
        rows = [f"{'stage':<16}{'outcome':<16}{'times':>6}{'solves':>8}{'factors':>8}  residuals"]
        lines = self.log
        for k, line in enumerate(lines):
            if line.violation is not None:
                tail = f"violation {line.violation:.1e}"
            elif line.primal is not None:
                tail = f"{line.primal:.1e} / {line.dual:.1e} / {line.gap:.1e}"
            elif line.factor is not None:
                tail = f"factor {line.factor:.1e}"
            else:
                tail = ""
            if k == len(lines) - 1 and self.log_omitted:
                rows.append(f"... {self.log_omitted} lines left out ...")
            times = str(line.times) if line.times else ""
            rows.append(
                f"{line.stage:<16}{line.outcome:<16}{times:>6}{line.newton_solves:>8}"
                f"{line.factorizations:>8}  {tail}".rstrip()
            )
        return "\n".join(rows)

    @property
    def ok(self) -> bool:
        """``True`` if the solve finished with :attr:`Status.OPTIMAL` (within the tolerances).

        :attr:`Status.SUBOPTIMAL` is not ``ok``: check ``primal_residual``,
        ``dual_residual`` and ``duality_gap`` and decide whether that accuracy suffices.
        """
        return self.status is Status.OPTIMAL

    def summary(self) -> str:
        """One line: status, objective, the work of the solve, residuals and time."""
        work = f"{self.iterations} it"
        if self.phase1_iterations:
            work += f" + {self.phase1_iterations} Phase I"
        if self.restarts:
            work += f" + {self.restart_iterations} discarded ({self.restarts} restart)"
        return (
            f"nppro: {self.status.name}, objective {self.objective:.10g}, {work}, "
            f"{self.updates} updates, {self.refactorizations} rebuilds, residuals "
            f"{self.primal_residual:.1e} / {self.dual_residual:.1e} / {self.duality_gap:.1e}, "
            f"{1e3 * self.solve_time:.3g} ms"
        )

    def __repr__(self) -> str:
        return (
            f"Result(status={self.status.name}, objective={self.objective:.6g}, "
            f"iterations={self.iterations}, solve_time={self.solve_time:.3g}s)"
        )


class NodeState(NamedTuple):
    """The warm-start state of a solver at one moment: ``O(n + m)`` numbers, no factor.

    ``x`` is the iterate in the units of the problem. ``ws`` is the working set in the
    unified index (variables, the Phase I slot, rows; the codes of
    :mod:`nppro.core.workspace`). The next :meth:`Solver.solve` derives its working set from
    ``x`` (the start pass), so ``x`` alone restores a node; ``ws`` is kept for diagnostics and
    for the cost model of ``nppro.discrete``.
    """

    x: FloatArray
    ws: Int8Array
