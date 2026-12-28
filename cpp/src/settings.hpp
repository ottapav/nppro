// Every threshold and internal limit of the solver: generated from nppro/core/settings.py, which
// gives the reasons, by tools/cpp_settings.py. Do not edit.
// clang-format off
#pragma once

#include <limits>
#include <type_traits>

#include "arrays.hpp"

namespace nppro::settings {

inline constexpr double INF = std::numeric_limits<double>::infinity();
template <class T>
inline constexpr double TOLERANCE = std::is_same_v<T, float> ? 0.0001 : 1e-09;
inline constexpr Index ITERATIONS_PER_SIZE = 10;
inline constexpr Index ITERATIONS_BASE = 100;
inline constexpr Index ITERATIONS_PROXIMAL = 4;
inline constexpr double PREDICT_SHARE = 0.5;
template <class T>
inline constexpr double PROX_WEIGHTS[2] = {std::is_same_v<T, float> ? 0.001 : 1e-06, std::is_same_v<T, float> ? 0.01 : 0.0001};
template <class T>
inline constexpr double PROX_LAST_WEIGHT = std::is_same_v<T, float> ? 0.1 : 0.01;
template <class T>
inline constexpr double PROX_FLOOR = std::is_same_v<T, float> ? 1.0 : 0.0001;
template <class T>
inline constexpr double DIRECT_MARGIN = std::is_same_v<T, float> ? 1e-05 : 1e-11;
inline constexpr double DIRECT_MARGIN_GIVEN = 0.01;
inline constexpr double PARALLEL_ROWS = 64.0;
inline constexpr Index INTERRUPTIBLE_SIZE = 40;
inline constexpr Index REFINE_TRIES = 2;
inline constexpr double REFINE_MARGIN = 4.0;
inline constexpr double REFINE_CUT = 10.0;
inline constexpr double REFINE_GAIN = 2.0;
inline constexpr double ROUNDING = 16.0;
inline constexpr double SMALL_WEIGHT = 1e-100;
inline constexpr double SMALL_SQUARE = 1e-200;
inline constexpr double SYMMETRY_RTOL = 1e-06;
inline constexpr Index RUIZ_ITERATIONS = 15;
inline constexpr double RUIZ_TOL = 0.1;
inline constexpr double COST_LIMITS[2] = {9.5367431640625e-07, 1048576.0};
inline constexpr double SCALE_LIMITS[2] = {9.094947017729282e-13, 1099511627776.0};
inline constexpr Index ENGINE_TIME_CHECK = 16;
inline constexpr Index ENGINE_MAX_REFINE = 10;
inline constexpr Index ENGINE_N_VIRTUAL = 1;
inline constexpr Index ENGINE_N_SAME_FACE = 4;
inline constexpr Index ENGINE_N_RESTORE = 2;
inline constexpr double ENGINE_ROW_VIOLATION = 100.0;
inline constexpr Index CYCLE_START = 32;
inline constexpr Index CYCLE_CONFIRM = 2;
inline constexpr Index CYCLE_STALL_CAP = 64;
inline constexpr double VIRTUAL_LEVEL = 1e-06;
inline constexpr double VIRTUAL_NOISE = 1024.0;
template <class T>
inline constexpr double FACE_TAU_DEP = std::is_same_v<T, float> ? 0.003 : 1e-06;
inline constexpr double FACE_CANCEL = 0.0001;
inline constexpr double FACE_REORTH = 1e-06;
inline constexpr double FACE_RESTORE = 4.0;
inline constexpr double PROVE_MARGIN = 2.0;
inline constexpr double FACTOR_DIRECT_MARGIN = 100.0;
inline constexpr double FACTOR_RANK = 100.0;
inline constexpr Index PATH_ROW_SHARE = 8;
inline constexpr double PATH_VANISHED = 1e-12;
inline constexpr double PROX_SLOW = 0.1;
inline constexpr double PROX_SHRINK = 0.1;
inline constexpr double PROX_RAISE = 100.0;
inline constexpr double PROX_FINISH = 0.01;
inline constexpr Index SETTLE_MOVES = 4;
inline constexpr double PREDICT_GROWTH = 10.0;
inline constexpr double PREDICT_FAST_GROWTH = 100.0;
inline constexpr double PREDICT_SLOW = 0.3;
inline constexpr double PREDICT_LOWER = 0.01;
inline constexpr double PREDICT_MAX_RATIO = -0.75;
inline constexpr Index PREDICT_MAX_PASSES = 40;
inline constexpr Index PREDICT_MAX_SOLVES = 150;
inline constexpr Index PREDICT_MAX_FAILS = 3;
inline constexpr double PREDICT_PASS_TOL = 0.1;
inline constexpr double PREDICT_STUCK = 0.5;
inline constexpr Index PREDICT_MAX_MISSES = 6;
inline constexpr double PREDICT_WEIGHT = 0.001;
inline constexpr Index PREDICT_EASY = 15;
inline constexpr Index PREDICT_VERY_EASY = 3;
inline constexpr double PREDICT_SHRINK = 0.1;
inline constexpr double PREDICT_RAISE = 10.0;
inline constexpr double PREDICT_SETTLED = 1e-06;
inline constexpr double PREDICT_NOISE = 64.0;
inline constexpr double PREDICT_NEAR = 0.03;
inline constexpr Index PREDICT_UPDATE_COST = 8;
inline constexpr double PREDICT_PIVOT = 10000.0;
inline constexpr double LDL_ENTRY_COST = 64.0;
inline constexpr Index LDL_MAX_REFINE = 10;
inline constexpr double LDL_REFINE_GAIN = 2.0;
inline constexpr Index FIT_LEAF = 4;
inline constexpr Index FIT_BLOCK = 4;
inline constexpr double TARGET_ERROR = 20.0;
inline constexpr double PENALTY_ROUNDING = 8.0;
inline constexpr double PENALTY_PROGRESS = 1e-12;
inline constexpr Index SENSITIVITY_REFINEMENTS = 20;

}  // namespace nppro::settings
