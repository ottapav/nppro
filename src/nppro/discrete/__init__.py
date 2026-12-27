"""Mixed-integer layer on the convex solver: a prototype, not in the wheel (MASTER_PLAN §6.2).

Stage P (prototype): the reference tree of experiment E1. The public API of the layer
(``MIProblem``, ``solve_miqp``) follows in E2; until then this package is internal.
"""

from nppro.discrete.tree import NodeLog, TreeResult, TreeRules, branch_and_bound

__all__ = ["NodeLog", "TreeResult", "TreeRules", "branch_and_bound"]
