# The search of the prediction orders its events (2027-01-01)

**Question.** With many rows and few variables most of a cold solve is the line search of the prediction: 65 % at
20 x 5000, 70 % at 50 x 2000. It passes about 50 rows, and for each it looked at all `m` to find the next one and
moved all `m` values. Is that necessary?

**No.** A row that is passed changes the next event of no other row; only a variable that stops changes them all.

**Decision** (`line.py`, `line.hpp`). The events of the rows lie in a heap (two at the same place: the smaller index
first, so the order is that of before), and the values `y` are moved only when a variable stops and at the end.
Most walks end at the minimizer of the piece they start on, so the heap first takes the events up to that
minimizer, or up to the next stop. If the walk goes on beyond, because rows stop to count, it takes all. There is no
setting. The held rows of the engine keep their scan: after each of their events the direction changes, and with it
every rate.

**Measured** against `main` `5ce7497`, cold, one thread, best of 11, mean of 3 random problems, ms; the same Newton
solves:

| n x m | before | after | |
|---|---|---|---|
| QP 20 x 500 | 0.59 | 0.54 | 0.92 |
| QP 20 x 5000 | 6.1 | 3.89 | 0.64 |
| QP 20 x 50000 | 90.76 | 37.49 | 0.41 |
| QP 50 x 2000 | 5.23 | 3.84 | 0.73 |
| QP 100 x 1000 | 7.1 | 6.21 | 0.87 |
| QP 200 x 300 | 11.61 | 11.44 | 0.99 |
| QP 400 x 400 | 62.22 | 64.26 | 1.03 |
| LP 50 x 1000 | 5.76 | 4.91 | 0.85 |
| LP 200 x 300 | 16.84 | 16.72 | 0.99 |
| LP 200 x 600 | 26.9 | 26.21 | 0.97 |

Results: the same Newton solves within 1 in 1000 on 14 families of 1000 problems. On 63 Maros-Meszaros problems in 3
orders, as QP and as LP, and 82 HiGHS LPs at 1e-6 and 1e-9, 10 of 920 statuses differ, 5 in each direction, all
at the limit of the precision; every objective is the same. The last digits differ because `y` is moved once instead of 50
times.

**Rejected**

| | Why |
|---|---|
| a heap of all events at the start | LPs in which many variables stop fill it again and again: 6 % slower at 200 x 300 |
| to collect up to the minimizer every time it moves | many collections: most of the gain at 50 x 2000 is lost |
| a vectorized scan for the next event | simpler, half of the gain at 20 x 5000 |
