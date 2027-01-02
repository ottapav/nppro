/* A small model predictive controller: a mass on a line is moved to the origin by a force of at
   most 1, with a speed of at most 0.5. Every step solves one QP, from the solution of the step
   before.

       cc mpc.c -lnppro -lm */
#include <math.h>
#include <nppro.h>
#include <stdio.h>
#include <stdlib.h>

#define N 20 /* steps of the prediction */
#define DT 0.1

int main(void) {
  /* the state after step k + 1 for the forces u[0..k]: position and speed are linear in u */
  static double H[N * N], A[N * N], P[N * N];
  double f[N], lb[N], ub[N], lbA[N], ubA[N];
  for (int k = 0; k < N; ++k) {
    lb[k] = -1.0;
    ub[k] = 1.0;
    for (int i = 0; i <= k; ++i) {
      A[k * N + i] = DT;                      /* speed */
      P[k * N + i] = DT * DT * (k - i + 0.5); /* position */
    }
  }
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      H[i * N + j] = i == j ? 1e-3 : 0.0;
      for (int k = 0; k < N; ++k) H[i * N + j] += P[k * N + i] * P[k * N + j];
    }
  }
  double position = 1.0, speed = 0.0;
  nppro_problem p = {.n = N, .m = N, .H.values = H, .A.values = A, .lb = lb, .ub = ub};

  const size_t size = nppro_size(&p, NULL);
  void* memory = malloc(size);
  nppro_solver* solver;
  if (memory == NULL || nppro_setup(memory, size, &p, NULL, &solver) != NPPRO_OK) return 1;
  printf("a solver of %zu bytes\n", size);

  for (int step = 0; step < 60; ++step) {
    for (int i = 0; i < N; ++i) {
      lbA[i] = -0.5 - speed;
      ubA[i] = 0.5 - speed;
      f[i] = 0.0;
      for (int k = i; k < N; ++k) f[i] += P[k * N + i] * (position + (k + 1) * DT * speed);
    }
    nppro_result r;
    nppro_update(solver, &(nppro_problem){.f = f, .lbA = lbA, .ubA = ubA});
    if (nppro_solve(solver, &r) != NPPRO_OPTIMAL) return 1;
    if (step % 10 == 0) {
      printf("position %6.3f  speed %6.3f  force %6.3f  iterations %d\n", position, speed, r.x[0],
             (int)r.iterations);
    }
    position += DT * speed + 0.5 * DT * DT * r.x[0];
    speed += DT * r.x[0];
  }
  /* how the last solve went, one line for each stage */
  nppro_log_line lines[NPPRO_LOG_LINES];
  const int64_t count = nppro_log(solver, lines, NPPRO_LOG_LINES, NULL);
  for (int64_t i = 0; i < count; ++i) {
    printf("stage %d  outcome %d  Newton solves %d\n", (int)lines[i].stage, (int)lines[i].outcome,
           (int)lines[i].newton_solves);
  }
  free(memory);
  printf("position %6.3f  speed %6.3f\n", position, speed);
  return fabs(position) < 0.02 && fabs(speed) < 0.02 ? 0 : 1;
}
