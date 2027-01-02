# Every setting on trial (2027-01-02)

Step 4 of the plan (`MASTER_PLAN.md` §0.3): the sweep that removed 27 settings by hand is a script,
what repeated another setting is gone, and every setting that stays has a test that notices a change.
43 settings are left.

## 1. The sweep

`benchmarks/sweep.py` needs a build in which the settings are variables (`NPPRO_SWEEP=ON`, never
for a release). It multiplies one setting at a time by 0.1 and by 10 and either

* solves fixed cases (`benchmarks/sweep_cases.py`, 20 kinds; `--mat` adds Maros–Mészáros problems
  and their LPs) and reports results lost and won, Newton solves and time, or
* runs the test suite (`--tests`) and reports the first test that fails. A test that fails only
  because the Python reference did not get the change is set aside.

## 2. What went

Measured with 49 settings on 10 000 cases (500 of each kind) and on 112 real problems up to 500
variables and rows.

| gone | was | now |
|---|---|---|
| `SMALL_SQUARE` | 1e-200 | the square of `SMALL_WEIGHT` |
| `COST_LIMITS`, `SCALE_LIMITS` | 2^±20, 2^±40 | `SCALE_LIMIT` = 2^40, and its square root for `c` |
| `CYCLE_STALL_CAP` | 64 | `2·CYCLE_START` |
| `PARALLEL_ROWS` | 64 | `4·ROUNDING` |
| `PROX_SHRINK` | 0.1 | `PROX_SLOW`: the same step |
| `TARGET_ERROR` | 20 | `ROUNDING` (16) |

These are merges: no mechanism went. Only `TARGET_ERROR` changes a number, to the stricter side of the
range measured for it (up to 20 the error of `x` stayed within 2.3 of its bound). Against 2.3.0, 16 500
solves have the same bits, and 10 000 cases of the sweep the same statuses, objectives and counts.

## 3. Tests

`benchmarks/sweep.py --tests` finds a failing test for all 43. Nine settings had none and got one in
`tests/test_settings.py`: `PROX_FLOOR`, `DIRECT_MARGIN`, `FACTOR_DIRECT_MARGIN`, `PROX_FINISH`,
`PREDICT_SHRINK`, `SYMMETRY_RTOL`, `SMALL_WEIGHT`, `CYCLE_START`, `VIRTUAL_LEVEL`.

What such a test shows differs:

* `FIT_BLOCK` only steers speed. The suite notices it only when it is made zero (the solve does not
  end). No test of results can do better.
* `SMALL_WEIGHT`, `SYMMETRY_RTOL`, `CYCLE_START` and `VIRTUAL_LEVEL` are tested by their value or
  threshold. That holds them in place; it does not show that they are worth having.
* `test_prox_floor` and `test_predict_shrink` count passes and Newton solves, with some slack.

## 4. Open

* **Rule 3 is not applied yet.** A setting that has a test need not earn its place. On the 10 000 cases
  several change no result and no count at a factor of ten, among them `PROX_FLOOR`, `SYMMETRY_RTOL`,
  `VIRTUAL_LEVEL` and `SMALL_WEIGHT`. The first three guard cases that the sweep may not reach.
  `PROX_FLOOR` with its code is the nearest candidate: with the shrinking of the proximal weight
  switched off, the 112 real problems cost 2 % more Newton solves and none is lost, which is below
  the 5 % that rule 3 asks of a mechanism.
* **Not tried on the large sets** (QPLIB, MIPLIB relaxations): those run in CI only.
