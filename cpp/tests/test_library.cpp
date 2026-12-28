// Solves a stored problem (tests/golden/problems, written by tests/golden_problems.py) through
// nppro.h and compares the result with the recorded one: acceptance class C, to rounding.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "json.hpp"
#include "nppro.h"

namespace {

bool check(bool condition, const char* what) {
  if (!condition) std::printf("differs: %s\n", what);
  return condition;
}

template <class E>
std::vector<E> read(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  const std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
  std::vector<E> out(bytes.size() / sizeof(E));
  std::copy(bytes.begin(), bytes.end(), reinterpret_cast<char*>(out.data()));
  return out;
}

bool near(const std::vector<double>& expected, const double* got, double tol) {
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (!(std::abs(expected[i] - got[i]) <= tol * std::max(1.0, std::abs(expected[i]))))
      return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string directory = std::string(argv[1]) + "/";
  const std::ifstream file(directory + "manifest.json");
  std::stringstream text;
  text << file.rdbuf();
  const Json manifest = JsonReader(text.str()).read();
  std::map<std::string, std::vector<double>> data;
  for (const auto& [name, path] : manifest.at("files").fields) {
    if (name != "ws") data[name] = read<double>(directory + path.text);
  }
  const auto ws = read<std::int8_t>(directory + manifest.at("files").at("ws").text);
  const auto of = [&](const char* name) {
    const auto found = data.find(name);
    return found == data.end() ? nullptr : found->second.data();
  };
  nppro_problem p{};
  p.n = static_cast<std::int64_t>(manifest.at("n").value());
  p.m = static_cast<std::int64_t>(manifest.at("m").value());
  p.H.values = of("H");
  p.A.values = of("A");
  p.C = of("C");
  p.mc = p.C == nullptr ? 0 : static_cast<std::int64_t>(data["C"].size()) / p.n;
  p.f = of("f");
  p.lb = of("lb");
  p.ub = of("ub");
  p.lbA = of("lbA");
  p.ubA = of("ubA");
  p.d = of("d");
  p.lbC = of("lbC");
  p.ubC = of("ubC");
  p.wC = of("wC");
  p.wx = of("wx");
  p.wA = of("wA");
  nppro_options options{};
  options.no_prediction = 1;  // as recorded

  std::vector<double> memory(nppro_size(&p, &options) / sizeof(double) + 1);
  nppro_solver* solver = nullptr;
  if (!check(nppro_setup(memory.data(), memory.size() * sizeof(double), &p, &options, &solver) ==
                 NPPRO_OK,
             "setup")) {
    return 1;
  }
  nppro_result r{};
  bool ok = check(nppro_solve(solver, &r) == NPPRO_OPTIMAL, "status");
  const double objective = manifest.at("objective").value();
  const double iterations = manifest.at("iterations").value();
  ok &= check(std::abs(r.objective - objective) <= 1e-7 * std::max(1.0, std::abs(objective)),
              "objective");
  ok &= check(near(data["x"], r.x, 1e-6), "x");
  ok &= check(near(data["lam_x"], r.lam_x, 1e-5), "lam_x");
  ok &= check(near(data["lam_A"], r.lam_A, 1e-5), "lam_A");
  ok &= check(std::equal(ws.begin(), ws.end(), r.working_set), "working set");
  ok &= check(
      std::abs(static_cast<double>(r.iterations) - iterations) <= std::max(3.0, 0.3 * iterations),
      "iterations");
  // from the solution: nothing left to do but to find that out
  const std::vector<double> f(static_cast<std::size_t>(p.n));
  nppro_problem changes{};
  changes.f = p.f == nullptr ? f.data() : p.f;
  ok &= check(nppro_update(solver, &changes) == NPPRO_OK, "update");
  ok &= check(nppro_solve(solver, &r) == NPPRO_OPTIMAL, "status of the second solve");
  ok &= check(near(data["x"], r.x, 1e-6), "x of the second solve");
  return ok ? 0 : 1;
}
