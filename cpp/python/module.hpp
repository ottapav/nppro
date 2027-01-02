// The parts of the Python module that are in a file of their own.
#pragma once

#include <nanobind/nanobind.h>

// The address of an array without elements: NULL would mean that it is not given.
const void* nothing();

void define_checks(nanobind::module_& m);        // checks.cpp
void define_solver(const nanobind::module_& m);  // solver.cpp
