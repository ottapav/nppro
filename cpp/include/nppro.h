/* NPPro: convex quadratic and linear programs and constrained least squares, by an active-set
   method.

   The C interface of the solver. There is no global state, and the library never allocates memory:
   the caller asks for the size, provides the memory, and the solver lives in it.

       nppro_problem p = {.n = 2, .H.values = H, .f = f, .ub = ub};
       void *memory = malloc(nppro_size(&p, NULL));
       nppro_solver *solver;
       nppro_result r;
       if (nppro_setup(memory, nppro_size(&p, NULL), &p, NULL, &solver) != NPPRO_OK) ...
       nppro_solve(solver, &r);                                    first solve
       nppro_update(solver, &(nppro_problem){.f = f_new});
       nppro_solve(solver, &r);                                    from the last solution
       free(memory);

   Structs start as zeros: what is not set is absent. The names without a suffix work in double,
   those with _f32 in single precision. */
#ifndef NPPRO_H
#define NPPRO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* How a solve ended. */
typedef enum nppro_status {
  NPPRO_OPTIMAL = 0,
  NPPRO_MAX_ITER = 1,        /* stopped at max_iter */
  NPPRO_NUMERICAL_ERROR = 2, /* the problem is too ill-conditioned for the precision */
  NPPRO_INFEASIBLE = 3,      /* no point satisfies the constraints */
  NPPRO_UNBOUNDED = 4,       /* the objective falls forever */
  NPPRO_TIME_LIMIT = 5,      /* stopped at time_limit */
  NPPRO_SUBOPTIMAL = 7       /* the best point found, but a residual misses its tolerance */
} nppro_status;

/* What nppro_setup and nppro_update return. */
typedef enum nppro_error {
  NPPRO_OK = 0,
  NPPRO_BAD_ARGUMENT = 1, /* a NaN, an infinite entry, a wrong size, data that do not go together */
  NPPRO_BAD_MEMORY = 2,   /* too few bytes, or not aligned to 8 */
  NPPRO_NOT_CONVEX = 3,   /* H has a negative eigenvalue */
  NPPRO_NOT_BUILT = 4,    /* the library was built without sparse matrices or least squares */
  NPPRO_NO_DERIVATIVE = 5 /* there is no optimal solution of the present data, or not only one */
} nppro_error;

/* The settings. 0 is the default everywhere. */
typedef struct nppro_options {
  int64_t max_iter;  /* Newton solves of one call of nppro_solve; 0: a limit from the size */
  double tol_primal; /* violation of a bound, relative to max(1, |bound|); 0: 1e-9 (_f32: 1e-4) */
  double tol_dual;   /* absolute part of the tolerance on the residuals; 0: 1e-9 (_f32: 1e-4) */
  double tol_rel;    /* relative part; 0: as tol_dual, negative: none */
  /* prox_rho, gamma_x, gamma_y and refactor_every have no effect since 2.2.0, where the solver has
     fixed values for them. They keep the layout and will be removed in 3.0.0. */
  double prox_rho;
  double gamma_x;
  double gamma_y;
  double time_limit;              /* seconds for one call of nppro_solve; 0: none. It needs clock */
  double (*clock)(void* context); /* the time in seconds; INFINITY stops the solve */
  void* context;                  /* given to clock */
  int64_t refactor_every;
  int no_prediction; /* 1: do not predict the working set of a cold start */
  int no_scaling;    /* 1: do not equilibrate the problem */
} nppro_options;

/* ------------------------------------------------------------------------ double precision */

/* A matrix by rows. Dense: all entries in values, row_start and column are NULL. Sparse: row i has
   the entries row_start[i] to row_start[i + 1] - 1 of values, in the columns column[...], which
   ascend. */
typedef struct nppro_matrix {
  const double* values;
  const int64_t* row_start; /* (rows + 1) */
  const int64_t* column;    /* from 0 */
} nppro_matrix;

/* The problem

       min  1/2 x'Hx + f'x                    lb <= x <= ub,   lbA <= Ax <= ubA
       min  1/2 |Cx - d|^2 + f'x              the same constraints: least squares

   What is NULL is absent: no H (a linear program), f = 0, d = 0, no bound. INFINITY in a bound is
   no bound either. H is symmetric and both triangles are given; it must be positive semidefinite.

   More kinds of least squares: with lbC and ubC in place of d a row of C costs nothing inside its
   range, and half the squared distance outside. With wC a row pushes with the force wC at most: its
   cost goes on linearly (robust to outliers).

   A bound with a weight in wx or wA (INFINITY: none) may be violated: it costs the weight times the
   distance. Not together with lbC, ubC or wC.

   x0 is the point to start from. */
typedef struct nppro_problem {
  int64_t n;  /* variables */
  int64_t m;  /* rows of A */
  int64_t mc; /* rows of C */
  nppro_matrix H;
  const double* f;
  nppro_matrix A;
  const double *lb, *ub;   /* (n) */
  const double *lbA, *ubA; /* (m) */
  const double* C;         /* (mc x n), dense */
  const double* d;         /* (mc) */
  const double *lbC, *ubC; /* (mc) */
  const double* wC;        /* (mc) */
  const double *wx, *wA;   /* (n), (m) */
  const double* x0;        /* (n) */
} nppro_problem;

/* The result, in the units of the problem. The arrays are in the memory of the solver and hold
   until the next call of nppro_solve or nppro_update.

   lam_x and lam_A are the multipliers, positive at an upper bound: Hx + f + lam_x + A'lam_A = 0.
   working_set has the variables, then the rows: 0 free, -1 at the lower bound, 1 at the upper, 2 an
   equality, 3 a row that depends on others. certificate, also n + m numbers, or NULL: the proof of
   NPPRO_INFEASIBLE (multipliers that no point can satisfy; NULL if a lower bound is above its upper
   bound) or of NPPRO_UNBOUNDED (a ray d, then A d). */
typedef struct nppro_result {
  nppro_status status;
  const double *x, *lam_x, *lam_A;
  const int8_t* working_set;
  const double* certificate;
  double objective;
  double primal_residual, dual_residual, duality_gap;
  int64_t iterations;
  int64_t newton_solves;
} nppro_result;

/* The log of a solve has one line for each stage that ran and for each rescue it needed, in the
   order in which they ended. */
typedef enum nppro_stage {
  /* the stages */
  NPPRO_STAGE_START = 0,   /* outcome: 0 rows hold, 1 violated, 2 inconsistent, 3 infeasible.
                              values[0]: the largest violation of a row, relative to its bound */
  NPPRO_STAGE_PREDICT = 1, /* outcome: 1 if it proposed a point. values[0]: violation */
  NPPRO_STAGE_PHASE1 = 2,  /* outcome: nppro_status (6: interrupted). values[0]: violation left */
  NPPRO_STAGE_RUN = 3,     /* the active-set loop; outcome: nppro_status; count: proximal passes.
                              values[0]: violation */
  NPPRO_STAGE_CHECK = 4,   /* outcome: nppro_status. values: primal, dual and gap residual in the
                              units of the problem, INFINITY without a point */
  /* the rescues */
  NPPRO_STAGE_RESTART = 5,  /* after a numerical error; outcome: 1, 2 or 3 for the second to the
                               fourth attempt. values[0]: its proximal weight */
  NPPRO_STAGE_REFINE = 6,   /* on with tighter dual tolerances; values[0]: their factor */
  NPPRO_STAGE_UNDO = 7,     /* a refinement failed: again with the tolerances given */
  NPPRO_STAGE_RESTORE = 8,  /* the active rows were put back onto their bounds; outcome: 1 moved,
                               2 outside, 3 up to a blocking constraint */
  NPPRO_STAGE_REBUILD = 9,  /* the factor did not fit its rows and was built from the data */
  NPPRO_STAGE_DROP_PREDICTION = 10, /* the predicted point was worse than the start */
  NPPRO_STAGE_PULL_BACK = 11,       /* x went back towards the last feasible point */
  NPPRO_STAGE_KEEP_BETTER = 12,     /* the point before the last restart was the better one */
  NPPRO_STAGE_RAY_CHECK = 13,       /* unbounded: looking for a feasible point first */
  NPPRO_STAGE_REWEIGHT = 14         /* the proximal weight had shrunk too far; values[0]: it now */
} nppro_stage;

#define NPPRO_LOG_LINES 24 /* the most lines that a log holds */

typedef struct nppro_log_line {
  nppro_stage stage;
  int32_t outcome; /* see nppro_stage; 0 where it says nothing */
  int64_t count;   /* proximal passes of a run, repetitions of a rescue */
  /* of this stage; the sums over the lines are those of the solve. A rescue has 0: its work is in
     the stage it is part of */
  int64_t newton_solves, factorizations;
  double values[3];
} nppro_log_line;

/* A solver. It lies in the memory given to nppro_setup, which must not be moved. All that it knows
   is there: a copy of the nppro_size() bytes is a checkpoint. Copied back to the same place, it
   makes the solver go on from that moment, with the same bits. */
typedef struct nppro_solver nppro_solver;

/* The bytes that a solver for this problem needs, all it will ever use. It depends on the sizes, on
   the storage and on which data are given, not on their values, except that weights and forces that
   are all INFINITY count as absent. 0 if an argument is bad, or if the library was built without
   what the problem needs. */
size_t nppro_size(const nppro_problem* problem, const nppro_options* options);

/* Make a solver in memory, which is aligned to 8 bytes and holds nppro_size() bytes. The data are
   copied: nothing of the problem is needed afterwards. options: NULL for the defaults. */
nppro_error nppro_setup(void* memory, size_t bytes, const nppro_problem* problem,
                        const nppro_options* options, nppro_solver** solver);

/* Change data: those that are not NULL in changes. The sizes stay and are not read. Vectors that
   were absent can be given; H, C, d, lbC, ubC, wC and the weights wx and wA only to a problem that
   had them, or the same kind of rows, at setup.

   A matrix stays dense or sparse. A sparse one can have other entries, but not more than at setup
   (else NPPRO_BAD_MEMORY). The next solve starts from the last solution, and the scaling stays that
   of the setup. The factor is built again for a new H, C or A.

   After an error the problem has not changed. */
nppro_error nppro_update(nppro_solver* solver, const nppro_problem* changes);

/* Add to a dense H the terms g[k] v v', where v is row k of V (count x n) and g[k] of either sign
   (g NULL: all 1): a quasi-Newton step, a new measurement. If H is positive definite and no g[k] is
   negative, the factor is updated with O(n^2) operations a term; else it is built again.
   NPPRO_NOT_CONVEX, and no change of the problem, if the new H is not convex. */
nppro_error nppro_update_hessian(nppro_solver* solver, int64_t count, const double* V,
                                 const double* g);

/* Add rows to a least-squares problem, C (count x n) with the targets d: recursive least squares.
   The cost of the old rows is first multiplied by forget (at most 1, more than 0). Or remove rows,
   given as they were added: a moving window. O(n^2) a row, and rows are not stored: afterwards a
   new d needs a new C.

   Only for a fit with d, without ranges and limits, that had more rows than variables at setup
   (rows of zeros count). NPPRO_NOT_CONVEX, and no change, if the rows left would not determine x.
 */
nppro_error nppro_add_rows(nppro_solver* solver, int64_t count, const double* C, const double* d,
                           double forget);
nppro_error nppro_remove_rows(nppro_solver* solver, int64_t count, const double* C,
                              const double* d);

/* Solve, from the last solution and working set if there is one (x0 replaces the point). No memory
   is allocated. One solver is for one thread at a time; different ones are independent. */
nppro_status nppro_solve(nppro_solver* solver, nppro_result* result);

/* The log of the last nppro_solve (none before the first). Writes the first of its lines to lines,
   at most capacity of them (lines may be NULL with capacity 0), and returns how many the log has,
   at most NPPRO_LOG_LINES. A log that ran full keeps its last line up to date: omitted, if not
   NULL, gets the number of lines left out before it. */
int64_t nppro_log(const nppro_solver* solver, nppro_log_line* lines, int64_t capacity,
                  int64_t* omitted);

/* Derivatives of the solution of the last nppro_solve, which was optimal, with respect to the data.
   They are those of the final working set. Where an active constraint has a zero multiplier (or a
   soft row is exactly at the end of its range) that is one of the one-sided derivatives.

   They need memory for one call, nppro_derivative_size() bytes aligned to 8. The results are in it.
   Not after nppro_add_rows or nppro_remove_rows: NPPRO_NO_DERIVATIVE, until C is new. */
size_t nppro_derivative_size(const nppro_solver* solver);

/* The change of the solution to first order, for changes of the data: of H, f, A, the bounds, d,
   lbC, ubC and wC (NULL: none; all finite). H and A may be dense or sparse. */
typedef struct nppro_derivative_result {
  const double *x, *lam_x, *lam_A;
} nppro_derivative_result;

nppro_error nppro_derivative(nppro_solver* solver, void* memory, size_t bytes,
                             const nppro_problem* changes, nppro_derivative_result* result);

/* The gradient of a scalar L(x) with respect to all data at once, from v = dL/dx (n). Where a pair
   of bounds is equal, each gets half. NULL is what the problem does not have.

   Those of the matrices have rank two, with x and lam_A of the solution:

       dL/dH = (f x' + x f') / 2
       dL/dA = lam_A f' - (lbA + ubA) x'
       dL/dC = force f' - d x' */
typedef struct nppro_gradient_result {
  const double *f, *lb, *ub, *lbA, *ubA;
  const double* d;              /* least squares; with ranges lbC + ubC */
  const double *lbC, *ubC, *wC; /* with ranges or limits */
  const double* force;          /* of the rows of C at the solution, for dL/dC: C x - d */
} nppro_gradient_result;

nppro_error nppro_gradient(nppro_solver* solver, void* memory, size_t bytes, const double* v,
                           nppro_gradient_result* result);

/* ----------------------------------------------------------------- single precision: the same */

typedef struct nppro_matrix_f32 {
  const float* values;
  const int64_t* row_start; /* (rows + 1) */
  const int64_t* column;    /* from 0 */
} nppro_matrix_f32;

typedef struct nppro_problem_f32 {
  int64_t n;  /* variables */
  int64_t m;  /* rows of A */
  int64_t mc; /* rows of C */
  nppro_matrix_f32 H;
  const float* f;
  nppro_matrix_f32 A;
  const float *lb, *ub;   /* (n) */
  const float *lbA, *ubA; /* (m) */
  const float* C;         /* (mc x n), dense */
  const float* d;         /* (mc) */
  const float *lbC, *ubC; /* (mc) */
  const float* wC;        /* (mc) */
  const float *wx, *wA;   /* (n), (m) */
  const float* x0;        /* (n) */
} nppro_problem_f32;

typedef struct nppro_result_f32 {
  nppro_status status;
  const float *x, *lam_x, *lam_A;
  const int8_t* working_set;
  const float* certificate;
  double objective;
  double primal_residual, dual_residual, duality_gap;
  int64_t iterations;
  int64_t newton_solves;
} nppro_result_f32;

typedef struct nppro_solver_f32 nppro_solver_f32;

size_t nppro_size_f32(const nppro_problem_f32* problem, const nppro_options* options);

nppro_error nppro_setup_f32(void* memory, size_t bytes, const nppro_problem_f32* problem,
                            const nppro_options* options, nppro_solver_f32** solver);

nppro_error nppro_update_f32(nppro_solver_f32* solver, const nppro_problem_f32* changes);

nppro_error nppro_update_hessian_f32(nppro_solver_f32* solver, int64_t count, const float* V,
                                     const float* g);

nppro_error nppro_add_rows_f32(nppro_solver_f32* solver, int64_t count, const float* C,
                               const float* d, double forget);

nppro_error nppro_remove_rows_f32(nppro_solver_f32* solver, int64_t count, const float* C,
                                  const float* d);

nppro_status nppro_solve_f32(nppro_solver_f32* solver, nppro_result_f32* result);

int64_t nppro_log_f32(const nppro_solver_f32* solver, nppro_log_line* lines, int64_t capacity,
                      int64_t* omitted);

size_t nppro_derivative_size_f32(const nppro_solver_f32* solver);

typedef struct nppro_derivative_result_f32 {
  const float *x, *lam_x, *lam_A;
} nppro_derivative_result_f32;

nppro_error nppro_derivative_f32(nppro_solver_f32* solver, void* memory, size_t bytes,
                                 const nppro_problem_f32* changes,
                                 nppro_derivative_result_f32* result);

typedef struct nppro_gradient_result_f32 {
  const float *f, *lb, *ub, *lbA, *ubA;
  const float* d;
  const float *lbC, *ubC, *wC;
  const float* force;
} nppro_gradient_result_f32;

nppro_error nppro_gradient_f32(nppro_solver_f32* solver, void* memory, size_t bytes, const float* v,
                               nppro_gradient_result_f32* result);

#ifdef __cplusplus
}
#endif

#endif
