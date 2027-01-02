// Every threshold and internal limit of the solver: generated from nppro/core/settings.py, which
// gives the reasons, by tools/cpp_settings.py. Do not edit.
// clang-format off
#pragma once

#include <limits>
#include <type_traits>

#include "arrays.hpp"

// In the build of benchmarks/sweep.py (CMake: NPPRO_SWEEP) the settings are variables.
#ifdef NPPRO_SWEEP
#include <cstring>
#define NPPRO_SETTING inline
#else
#define NPPRO_SETTING inline constexpr
#endif

namespace nppro::settings {

NPPRO_SETTING double INF = std::numeric_limits<double>::infinity();
template <class T>
NPPRO_SETTING double TOLERANCE = std::is_same_v<T, float> ? 0.0001 : 1e-09;
NPPRO_SETTING Index ITERATIONS_PER_SIZE = 10;
NPPRO_SETTING Index ITERATIONS_BASE = 100;
NPPRO_SETTING Index ITERATIONS_PROXIMAL = 4;
NPPRO_SETTING double PREDICT_SHARE = 0.5;
template <class T>
NPPRO_SETTING double PROX_WEIGHTS[2] = {std::is_same_v<T, float> ? 0.001 : 1e-06, std::is_same_v<T, float> ? 0.01 : 0.0001};
template <class T>
NPPRO_SETTING double PROX_FLOOR = std::is_same_v<T, float> ? 1.0 : 0.0001;
template <class T>
NPPRO_SETTING double DIRECT_MARGIN = std::is_same_v<T, float> ? 1e-05 : 1e-11;
NPPRO_SETTING double REFINE_MARGIN = 4.0;
NPPRO_SETTING double REFINE_GAIN = 2.0;
NPPRO_SETTING double ROUNDING = 16.0;
NPPRO_SETTING double SMALL_WEIGHT = 1e-100;
NPPRO_SETTING double SYMMETRY_RTOL = 1e-06;
NPPRO_SETTING Index RUIZ_ITERATIONS = 15;
NPPRO_SETTING double RUIZ_TOL = 0.1;
NPPRO_SETTING double SCALE_LIMIT = 1099511627776.0;
NPPRO_SETTING double GAMMA = 1.0;
NPPRO_SETTING Index ENGINE_TIME_CHECK = 16;
NPPRO_SETTING Index ENGINE_N_VIRTUAL = 1;
NPPRO_SETTING Index ENGINE_N_SAME_FACE = 4;
NPPRO_SETTING Index ENGINE_N_RESTORE = 2;
NPPRO_SETTING Index CYCLE_START = 32;
NPPRO_SETTING Index CYCLE_CONFIRM = 2;
NPPRO_SETTING double VIRTUAL_LEVEL = 1e-06;
NPPRO_SETTING double FACTOR_DIRECT_MARGIN = 10.0;
NPPRO_SETTING double FACTOR_RANK = 100.0;
NPPRO_SETTING Index PATH_ROW_SHARE = 8;
NPPRO_SETTING double PROX_SLOW = 0.1;
NPPRO_SETTING double PROX_FINISH = 0.01;
NPPRO_SETTING Index SETTLE_MOVES = 4;
NPPRO_SETTING double PREDICT_GROWTH = 10.0;
NPPRO_SETTING double PREDICT_MAX_RATIO = -0.75;
NPPRO_SETTING Index PREDICT_MAX_PASSES = 40;
NPPRO_SETTING double PREDICT_PASS_TOL = 0.1;
NPPRO_SETTING double PREDICT_WEIGHT = 0.001;
NPPRO_SETTING double PREDICT_SHRINK = 0.01;
NPPRO_SETTING double PREDICT_SETTLED = 1e-06;
NPPRO_SETTING Index PREDICT_UPDATE_COST = 8;
NPPRO_SETTING double LDL_ENTRY_COST = 64.0;
NPPRO_SETTING Index FIT_LEAF = 4;
NPPRO_SETTING Index FIT_BLOCK = 4;
NPPRO_SETTING Index SENSITIVITY_REFINEMENTS = 20;

#ifdef NPPRO_SWEEP
inline void scale_one(double& x, double by) { x *= by; }

// A count stays one: rounded, and moved by at least one where the factor is not 1.
inline void scale_one(Index& x, double by) {
  auto out = static_cast<Index>(static_cast<double>(x) * by + 0.5);
  if (out == x && by != 1.0) out += by > 1.0 ? 1 : -1;
  x = out < 0 ? 0 : out;
}

// Multiply the setting of this name; false if there is none.
inline bool scale(const char* name, double by) {
  if (std::strcmp(name, "TOLERANCE") == 0) { scale_one(TOLERANCE<float>, by); scale_one(TOLERANCE<double>, by); return true; }
  if (std::strcmp(name, "ITERATIONS_PER_SIZE") == 0) { scale_one(ITERATIONS_PER_SIZE, by); return true; }
  if (std::strcmp(name, "ITERATIONS_BASE") == 0) { scale_one(ITERATIONS_BASE, by); return true; }
  if (std::strcmp(name, "ITERATIONS_PROXIMAL") == 0) { scale_one(ITERATIONS_PROXIMAL, by); return true; }
  if (std::strcmp(name, "PREDICT_SHARE") == 0) { scale_one(PREDICT_SHARE, by); return true; }
  if (std::strcmp(name, "PROX_WEIGHTS") == 0) { scale_one(PROX_WEIGHTS<float>[0], by); scale_one(PROX_WEIGHTS<float>[1], by); scale_one(PROX_WEIGHTS<double>[0], by); scale_one(PROX_WEIGHTS<double>[1], by); return true; }
  if (std::strcmp(name, "PROX_FLOOR") == 0) { scale_one(PROX_FLOOR<float>, by); scale_one(PROX_FLOOR<double>, by); return true; }
  if (std::strcmp(name, "DIRECT_MARGIN") == 0) { scale_one(DIRECT_MARGIN<float>, by); scale_one(DIRECT_MARGIN<double>, by); return true; }
  if (std::strcmp(name, "REFINE_MARGIN") == 0) { scale_one(REFINE_MARGIN, by); return true; }
  if (std::strcmp(name, "REFINE_GAIN") == 0) { scale_one(REFINE_GAIN, by); return true; }
  if (std::strcmp(name, "ROUNDING") == 0) { scale_one(ROUNDING, by); return true; }
  if (std::strcmp(name, "SMALL_WEIGHT") == 0) { scale_one(SMALL_WEIGHT, by); return true; }
  if (std::strcmp(name, "SYMMETRY_RTOL") == 0) { scale_one(SYMMETRY_RTOL, by); return true; }
  if (std::strcmp(name, "RUIZ_ITERATIONS") == 0) { scale_one(RUIZ_ITERATIONS, by); return true; }
  if (std::strcmp(name, "RUIZ_TOL") == 0) { scale_one(RUIZ_TOL, by); return true; }
  if (std::strcmp(name, "SCALE_LIMIT") == 0) { scale_one(SCALE_LIMIT, by); return true; }
  if (std::strcmp(name, "GAMMA") == 0) { scale_one(GAMMA, by); return true; }
  if (std::strcmp(name, "ENGINE_TIME_CHECK") == 0) { scale_one(ENGINE_TIME_CHECK, by); return true; }
  if (std::strcmp(name, "ENGINE_N_VIRTUAL") == 0) { scale_one(ENGINE_N_VIRTUAL, by); return true; }
  if (std::strcmp(name, "ENGINE_N_SAME_FACE") == 0) { scale_one(ENGINE_N_SAME_FACE, by); return true; }
  if (std::strcmp(name, "ENGINE_N_RESTORE") == 0) { scale_one(ENGINE_N_RESTORE, by); return true; }
  if (std::strcmp(name, "CYCLE_START") == 0) { scale_one(CYCLE_START, by); return true; }
  if (std::strcmp(name, "CYCLE_CONFIRM") == 0) { scale_one(CYCLE_CONFIRM, by); return true; }
  if (std::strcmp(name, "VIRTUAL_LEVEL") == 0) { scale_one(VIRTUAL_LEVEL, by); return true; }
  if (std::strcmp(name, "FACTOR_DIRECT_MARGIN") == 0) { scale_one(FACTOR_DIRECT_MARGIN, by); return true; }
  if (std::strcmp(name, "FACTOR_RANK") == 0) { scale_one(FACTOR_RANK, by); return true; }
  if (std::strcmp(name, "PATH_ROW_SHARE") == 0) { scale_one(PATH_ROW_SHARE, by); return true; }
  if (std::strcmp(name, "PROX_SLOW") == 0) { scale_one(PROX_SLOW, by); return true; }
  if (std::strcmp(name, "PROX_FINISH") == 0) { scale_one(PROX_FINISH, by); return true; }
  if (std::strcmp(name, "SETTLE_MOVES") == 0) { scale_one(SETTLE_MOVES, by); return true; }
  if (std::strcmp(name, "PREDICT_GROWTH") == 0) { scale_one(PREDICT_GROWTH, by); return true; }
  if (std::strcmp(name, "PREDICT_MAX_RATIO") == 0) { scale_one(PREDICT_MAX_RATIO, by); return true; }
  if (std::strcmp(name, "PREDICT_MAX_PASSES") == 0) { scale_one(PREDICT_MAX_PASSES, by); return true; }
  if (std::strcmp(name, "PREDICT_PASS_TOL") == 0) { scale_one(PREDICT_PASS_TOL, by); return true; }
  if (std::strcmp(name, "PREDICT_WEIGHT") == 0) { scale_one(PREDICT_WEIGHT, by); return true; }
  if (std::strcmp(name, "PREDICT_SHRINK") == 0) { scale_one(PREDICT_SHRINK, by); return true; }
  if (std::strcmp(name, "PREDICT_SETTLED") == 0) { scale_one(PREDICT_SETTLED, by); return true; }
  if (std::strcmp(name, "PREDICT_UPDATE_COST") == 0) { scale_one(PREDICT_UPDATE_COST, by); return true; }
  if (std::strcmp(name, "LDL_ENTRY_COST") == 0) { scale_one(LDL_ENTRY_COST, by); return true; }
  if (std::strcmp(name, "FIT_LEAF") == 0) { scale_one(FIT_LEAF, by); return true; }
  if (std::strcmp(name, "FIT_BLOCK") == 0) { scale_one(FIT_BLOCK, by); return true; }
  if (std::strcmp(name, "SENSITIVITY_REFINEMENTS") == 0) { scale_one(SENSITIVITY_REFINEMENTS, by); return true; }
  return false;
}
#endif

}  // namespace nppro::settings
