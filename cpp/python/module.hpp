// The parts of the Python module that are in a file of their own.
#pragma once

#include <nanobind/nanobind.h>

void define_checks(nanobind::module_& m);        // checks.cpp
void define_solver(const nanobind::module_& m);  // solver.cpp
