/* What a solve costs on a microcontroller: the memory of the solver, the stack, and the instructions
   of the first solve and of the later ones, in the closed loop of examples/mpc.c with a disturbance.

   qemu counts instructions, not cycles (run.sh: 1 instruction is 1 ns, the timer has 25 MHz). A
   Cortex-M7 needs about one cycle for each or fewer, a Cortex-M4 one or more: a real board tells. */
#include <nppro.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#if NPPRO_DOUBLE
typedef double real;
#define NAME(name) name
#else
typedef float real;
#define NAME(name) name##_f32
#endif

#define MOST 40    /* steps of the prediction */
#define STEPS 200  /* of the closed loop */
#define PER_TICK 40
#define PAINT 0xA5A5A5A5U

#define SYST_CSR (*(volatile uint32_t*)0xE000E010)
#define SYST_RVR (*(volatile uint32_t*)0xE000E014)
#define SYST_CVR (*(volatile uint32_t*)0xE000E018)

static real H[MOST * MOST], A[MOST * MOST], P[MOST * MOST];
static real f[MOST], lb[MOST], ub[MOST], lbA[MOST], ubA[MOST];

static uint32_t* stack_pointer(void) {
  uint32_t* sp;
  __asm volatile("mov %0, sp" : "=r"(sp));
  return sp;
}

static void model(int n, real dt) {
  for (int k = 0; k < n; ++k) {
    lb[k] = -1;
    ub[k] = 1;
    for (int i = 0; i < n; ++i) {
      A[k * n + i] = i <= k ? dt : 0;                                 /* speed */
      P[k * n + i] = i <= k ? dt * dt * ((real)(k - i) + (real)0.5) : 0; /* position */
    }
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      real sum = i == j ? (real)1e-3 : 0;
      for (int k = 0; k < n; ++k) sum += P[k * n + i] * P[k * n + j];
      H[i * n + j] = sum;
    }
  }
}

static int compare(const void* a, const void* b) {
  const uint32_t x = *(const uint32_t*)a, y = *(const uint32_t*)b;
  return (x > y) - (x < y);
}

static int measure(int n) {
  const real dt = (real)2.0 / (real)n;
  static uint32_t ticks[STEPS];
  model(n, dt);
  NAME(nppro_problem) p = {.n = n, .m = n, .H.values = H, .A.values = A, .lb = lb, .ub = ub};
  const size_t size = NAME(nppro_size)(&p, NULL);
  void* memory = malloc(size);
  NAME(nppro_solver) * solver;
  if (memory == NULL || NAME(nppro_setup)(memory, size, &p, NULL, &solver) != NPPRO_OK) return 1;
  real position = 1, speed = 0;
  uint32_t noise = 1, first = 0;
  uint32_t* const low = stack_pointer() - 4096; /* 16 kB below here */
  for (uint32_t* at = low; at < stack_pointer() - 16; ++at) *at = PAINT;
  for (int step = 0; step < STEPS; ++step) {
    for (int i = 0; i < n; ++i) {
      lbA[i] = (real)-0.5 - speed;
      ubA[i] = (real)0.5 - speed;
      f[i] = 0;
      for (int k = i; k < n; ++k) f[i] += P[k * n + i] * (position + (real)(k + 1) * dt * speed);
    }
    NAME(nppro_problem) changes = {.f = f, .lbA = lbA, .ubA = ubA};
    NAME(nppro_result) r;
    SYST_CVR = 0;
    const uint32_t start = SYST_CVR;
    NAME(nppro_update)(solver, &changes);
    const nppro_status status = NAME(nppro_solve)(solver, &r);
    ticks[step] = (start - SYST_CVR) & 0xFFFFFF;
    if (status != NPPRO_OPTIMAL) return 1;
    if (step == 0) first = ticks[0];
    noise = noise * 1664525U + 1013904223U;
    const real push = step % 25 == 0 ? (real)(noise >> 16) / 65536 - (real)0.5 : 0;
    position += dt * speed + (real)0.5 * dt * dt * r.x[0];
    speed += dt * r.x[0];
    position += push;
  }
  const uint32_t* used = low;
  while (*used == PAINT) ++used;
  const long stack = (long)(stack_pointer() - used) * 4;
  qsort(ticks + 1, STEPS - 1, sizeof ticks[0], compare);
  printf("%3d x %-3d %8u B %7ld B %9lu %9lu %9lu\n", n, n, (unsigned)size, stack,
         (unsigned long)first * PER_TICK / 1000, (unsigned long)ticks[STEPS / 2] * PER_TICK / 1000,
         (unsigned long)ticks[STEPS - 1] * PER_TICK / 1000);
  free(memory);
  return 0;
}

int main(void) {
  SYST_RVR = 0xFFFFFF;
  SYST_CSR = 5; /* on, with the clock of the processor */
  printf("                                     thousands of instructions\n");
  printf("  QP          solver     stack     first    median     worst\n");
  return measure(5) || measure(10) || measure(20) || measure(40);
}
