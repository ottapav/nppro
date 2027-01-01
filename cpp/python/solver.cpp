// The complete solver (solver.hpp) as a class of the Python module: Solver32 and Solver64. Python
// checks what the user gives (nppro/convex/_native.py); here it has the type and shape needed.
#include "solver.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>

#include "module.hpp"

namespace nb = nanobind;

namespace {

namespace solver = nppro::solver;
using nppro::Index;

// The elements of an array of one precision and size; nothing is copied.
template <class E>
const E* elements(nb::handle array, std::int64_t size) {
  nb::ndarray<const E, nb::c_contig, nb::device::cpu> out;
  constexpr bool CONVERT = false;  // that would be a copy
  if (!nb::try_cast(array, out, CONVERT)) throw nb::type_error("an array of another type");
  if (static_cast<std::int64_t>(out.size()) != size)
    throw nb::value_error("an array of other size");
  return out.data();
}
std::int64_t length(nb::handle array, int axis = 0) {
  return nb::cast<std::int64_t>(array.attr("shape")[nb::int_(axis)]);
}

// What the clock of a solve looks at.
struct Watch {
  bool signals = false;  // it runs in the main thread, where Python runs the handlers of signals
  bool limited = false;
  std::int64_t* interrupt = nullptr;
};

// Seconds. If the handler of a signal raises, the solve is asked to stop.
double clock(void* context) {
  const auto& watch = *static_cast<const Watch*>(context);
  if (watch.signals) {
    const nb::gil_scoped_acquire gil;
    if (PyErr_CheckSignals() != 0) *watch.interrupt = 1;
  }
  if (!watch.limited) return 0.0;
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration<double>(now).count();
}

// Whether the error that is set is Ctrl-C with the handler of Python: a status, and no exception.
bool ctrl_c() {
  if (PyErr_ExceptionMatches(PyExc_KeyboardInterrupt) == 0) return false;
  nb::python_error raised;  // (takes the error)
  const auto signal = nb::module_::import_("signal");
  const nb::object handler = signal.attr("getsignal")(signal.attr("SIGINT"));
  if (handler.is(signal.attr("default_int_handler"))) return true;
  raised.restore();
  return false;
}

template <class T>
class Solver {
  using Interface = solver::Interface<T>;
  using Given = typename Interface::Matrix;
  using Problem = typename Interface::Problem;

 public:
  // data: the matrices H, C, A and the vectors in the order of read(); None: absent.
  Solver(const nb::tuple& data, const nb::tuple& options) {
    watch_ = std::make_unique<Watch>();
    const nb::object f = data[3], A = data[2], C = data[1];
    n_ = length(f);
    m_ = A.is_none() ? 0 : length(A);
    mc_ = C.is_none() ? 0 : length(C);
    Problem p = read(data);
    p.n = n_;
    p.m = m_;
    p.mc = mc_;
    nppro_options o{};
    o.max_iter = nb::cast<std::int64_t>(options[0]);
    o.tol_primal = nb::cast<double>(options[1]);
    o.tol_dual = nb::cast<double>(options[2]);
    o.tol_rel = nb::cast<double>(options[3]);
    o.time_limit = nb::cast<double>(options[4]);
    o.no_prediction = nb::cast<bool>(options[5]) ? 1 : 0;
    o.no_scaling = nb::cast<bool>(options[6]) ? 1 : 0;
    o.clock = clock;
    o.context = watch_.get();
    watch_->limited = o.time_limit > 0.0;
    bytes_ = solver::size<T>(&p, &o);
    memory_.reset(new std::int64_t[bytes_ / sizeof(std::int64_t) + 1]);  // (setup clears it)
    // (the solver is at the beginning of the memory, also one that is refused)
    solver_ = reinterpret_cast<Base*>(memory_.get());
    Base* made = nullptr;
    check(solver::setup<T>(memory_.get(), bytes_, &p, &o, &made));
    watch_->interrupt = &solver_->account.counters[nppro::workspace::INTERRUPT];
  }

  void update(const nb::tuple& data) {
    const Problem p = read(data);
    check(solver_->update(solver_, &p));
  }

  void update_hessian(nb::handle V, nb::handle g) {
    const std::int64_t count = length(V);
    check(solver_->low_rank(solver_, count, elements<T>(V, count * n_), elements<T>(g, count)));
  }

  // forget = 0: remove the rows
  void change_rows(nb::handle C, nb::handle d, double forget) {
    const std::int64_t count = length(C);
    const nppro_error error =
        solver_->rows(solver_, count, elements<T>(C, count * n_), elements<T>(d, count), forget);
    if (error == NPPRO_NOT_CONVEX) {
      throw nb::value_error("without these rows C would be rank deficient; nothing was removed");
    }
    check(error);
  }

  // Solve, and return the fields of refinement.Report with the objective of the problem.
  // signals: it is called in the main thread.
  nb::tuple solve(bool signals) {
    watch_->signals = signals;
    typename Interface::Result result{};
    {
      const nb::gil_scoped_release no_gil;
      solver_->solve(solver_, &result);
    }
    if (PyErr_Occurred() != nullptr && !ctrl_c()) throw nb::python_error();
    const auto& [code, q, has_cert, n] = solver_->account.report;
    return nb::make_tuple(
        static_cast<int>(code),
        nb::make_tuple(q.primal, q.violation, q.dual, q.gap, q.dual_scale, q.gap_scale,
                       result.objective),
        has_cert, nb::make_tuple(n.iterations, n.passes, n.phase1, n.discarded, n.restarts));
  }

  // x, lam_x, lam_A, the working set, the certificate and the counters: what every solve writes to.
  nb::tuple arrays(nb::handle self) const {
    const auto& out = *solver_->account.out;
    return nb::make_tuple(view(self, out.x, n_), view(self, out.lam_x, n_),
                          view(self, out.lam_A, m_), view(self, out.ws.data, n_ + m_),
                          view(self, out.cert, n_ + m_),
                          view(self, solver_->account.counters, nppro::workspace::N_COUNTERS));
  }

  nb::tuple tolerances() const {
    const auto& t = solver_->account.tolerances;
    return nb::make_tuple(t.primal, t.dual, t.rel);
  }

  std::size_t bytes() const { return bytes_; }

 private:
  using Base = typename Interface::Solver;

  std::int64_t n_ = 0, m_ = 0, mc_ = 0;
  std::size_t bytes_ = 0;
  std::unique_ptr<std::int64_t[]> memory_;  // (every array of a solver is aligned to 8 bytes)
  std::unique_ptr<Watch> watch_;            // its place does not change
  Base* solver_ = nullptr;

  static Given matrix(nb::handle M, std::int64_t rows, std::int64_t cols) {
    if (M.is_none()) return {};
    if (!nb::hasattr(M, "indptr")) return {elements<T>(M, rows * cols), nullptr, nullptr};
    const nb::object values = M.attr("data");
    return {elements<T>(values, length(values)), elements<std::int64_t>(M.attr("indptr"), rows + 1),
            elements<std::int64_t>(M.attr("indices"), length(values))};
  }

  Problem read(const nb::tuple& data) const {
    Problem p{};
    if (data.size() != 15) throw nb::type_error("3 matrices and 12 vectors are needed");
    p.H = matrix(data[0], n_, n_);
    p.A = matrix(data[2], m_, n_);
    const auto take = [&](std::size_t at, std::int64_t size) -> const T* {
      const nb::object value = data[at];
      return value.is_none() ? nullptr : elements<T>(value, size);
    };
    p.C = take(1, mc_ * n_);
    std::size_t at = 3;
    for (const T** v : {&p.f, &p.lb, &p.ub}) *v = take(at++, n_);
    for (const T** v : {&p.lbA, &p.ubA}) *v = take(at++, m_);
    for (const T** v : {&p.d, &p.lbC, &p.ubC, &p.wC}) *v = take(at++, mc_);
    p.wx = take(at++, n_);
    p.wA = take(at++, m_);
    p.x0 = take(at++, n_);
    return p;
  }

  void check(nppro_error error) const {
    if (error == NPPRO_OK) return;
    if (error == NPPRO_BAD_MEMORY) {
      throw nb::value_error("a sparse matrix with more entries than at the setup");
    }
    if (error != NPPRO_NOT_CONVEX) throw nb::value_error("the core refused the data");
    std::array<char, 240> text{};
    const double floor = solver_->account.floor;
    std::snprintf(text.data(), text.size(),
                  "H is not positive semidefinite: it has an eigenvalue below %.3g (%.0e times its "
                  "largest entry, the tolerance of this test); only convex problems are supported",
                  floor, nppro::settings::PROX_WEIGHTS<T>[1]);
    throw nb::value_error(text.data());
  }

  template <class E>
  static nb::object view(nb::handle owner, const E* data, std::int64_t size) {
    return nb::cast(nb::ndarray<nb::numpy, const E, nb::ndim<1>>(
        data, {static_cast<std::size_t>(size)}, owner));
  }
};

template <class T>
void define(const nb::module_& m, const char* name) {
  nb::class_<Solver<T>>(m, name)
      .def(nb::init<const nb::tuple&, const nb::tuple&>())
      .def("update", &Solver<T>::update)
      .def("update_hessian", &Solver<T>::update_hessian)
      .def("change_rows", &Solver<T>::change_rows)
      .def("solve", &Solver<T>::solve)
      .def("arrays", [](nb::handle self) { return nb::cast<Solver<T>&>(self).arrays(self); })
      .def_prop_ro("tolerances", &Solver<T>::tolerances)
      .def_prop_ro("bytes", &Solver<T>::bytes);
}

}  // namespace

void define_solver(const nb::module_& m) {
  define<float>(m, "Solver32");
  define<double>(m, "Solver64");
}
