# The prediction keeps the products of its rows (2027-01-01)

**Question.** Every build of the Newton matrix `H_F + rho I + sum sigma_j a_j a_j'` of the prediction forms the
sum over the rows anew, about a third of a cold dense solve. Between two builds all `sigma_j` change by one common
factor at most, and few rows and variables change. Can the sum be kept?

**Decision.** Yes, by one rule for all shapes (`predict._products`). `P = sum (sigma_j / penalty) a_j a_j'` is kept for
the rows and the free variables of the last build, where `penalty` is `sigma_j |a_j|^2`, the same for every row:

1. The variables that stay come first in `perm`; their part of `P` is moved together.
2. The rows that changed enter or leave that part.
3. The variables that join are new rows of `P`, summed over the present rows.

If at least as many rows changed as there are, no variable stays, and step 3 forms `P` anew. So this is no case of
its own, there is no setting, and a build never takes more products than before.

- **Place.** Below the diagonal of `W`. The factor uses the upper triangle only; with NaN written below it 8 600
  solves (factor updates, LPs, fits, single precision) kept every bit. The zeros that three functions wrote there are
  gone. New is one list of `n` integers.
- **Marks.** `w.rpos` tells the rows in `P`. The face uses it too, so a face that is given up is invalidated before the
  next pass. Without that the results stay right, but some solves take three times the Newton steps.
- Least squares still rotate their rows in: no product `C'C` is formed.

**Measured** against `main` `5ce7497`, one thread, best of 9, mean of 3 random problems, ms. The Newton solves are equal.

| n x m | QP before | after | | n x m | LP before | after |
|---|---|---|---|---|---|---|
| 200 x 20 | 1.34 | 1.33 | | 100 x 70 | 0.97 | 0.97 |
| 200 x 100 | 4.48 | 3.97 | | 200 x 100 | 3.29 | 3.08 |
| 200 x 200 | 9.05 | 7.80 | | 300 x 150 | 7.82 | 7.21 |
| 400 x 200 | 33.1 | 27.9 | | 500 x 200 | 21.8 | 20.1 |
| 200 x 1000 | 27.2 | 24.1 | | 200 x 300 | 16.7 | 15.2 |
| 400 x 400 | 61.6 | 51.2 | | 200 x 600 | 26.2 | 23.6 |
| 400 x 800 | 106 | 89 | | 50 x 1000 | 5.69 | 5.50 |

- **Real problems:** 63 Maros-Meszaros problems in 3 orders, as QP and as LP, and 82 LPs of the HiGHS tests, at 1e-6 and
  1e-9: no status and no objective differs. Those above 2 ms take 0.96 to 0.98 of the time on average, the total is
  the same.
- **Digits:** 14 families of 1000 random problems (degenerate, semidefinite, ill-conditioned, nearly dependent, badly
  scaled, infeasible, penalized, sparse, single precision), with more and with fewer rows than variables. Statuses
  differ only at the limit of the precision, as often one way as the other: `H` with condition 1e9, 16 000 problems, 304 are
  solved only before and 332 only after; nearly dependent rows, 80 000 solves, 85 get a
  definite status only before and 77 only after.

**Rejected**

| | Why |
|---|---|
| products for all variables | simpler, but dense LPs with fewer rows than variables take up to 1.44 times the time: near a vertex few variables are free |
| the same only from `n` rows on | two ways to build the matrix, and no gain for fewer rows |
| variables in their order, new ones added row by row | needs a setting for the cost of a variable, and half of the gain is lost at 400 x 200 |
