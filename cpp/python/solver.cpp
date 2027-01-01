// The complete solver (solver.hpp) as a class of the Python module: Solver32 and Solver64. Python
// checks what the user gives (nppro/convex/_native.py); here it has the type and shape needed.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string_view.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string_view>
#include <utility>
#include <vector>

#include "module.hpp"
#include "nodes.hpp"

namespace nb = nanobind;

namespace {

namespace solver = nppro::solver;
using nppro::Index;

// Arrays that Python made for a call: they live until it ends.
using Kept = std::vector<nb::object>;

// The elements of an array of one precision and size, by rows. If they lie in another way (a
// transposed matrix, a column) they are copied.
template <class E>
const E* elements(nb::handle array, std::int64_t size, Kept& kept) {
  nb::ndarray<const E, nb::c_contig, nb::device::cpu> out;
  constexpr bool CONVERT = false;
  if (!nb::try_cast(array, out, CONVERT)) {
    kept.push_back(nb::module_::import_("numpy").attr("ascontiguousarray")(array));
    if (!nb::try_cast(kept.back(), out, CONVERT)) throw nb::type_error("an array of another type");
  }
  if (static_cast<std::int64_t>(out.size()) != size)
    throw nb::value_error("an array of other size");
  return size > 0 ? out.data() : static_cast<const E*>(nothing());
}

template <class E>
E* writeable(nb::handle array, std::int64_t size) {
  nb::ndarray<E, nb::c_contig, nb::device::cpu> out;
  constexpr bool CONVERT = false;
  if (!nb::try_cast(array, out, CONVERT)) throw nb::type_error("no writeable array of this type");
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

// Seconds: of Python in its main thread, where it then also runs the handlers of signals. If one of
// them raises, the solve is asked to stop. Elsewhere no thread has to wait for the GIL.
double clock(void* context) {
  const auto& watch = *static_cast<const Watch*>(context);
  if (watch.signals) {
    const nb::gil_scoped_acquire gil;
    try {
      const double now = nb::cast<double>(nb::module_::import_("time").attr("perf_counter")());
      if (PyErr_CheckSignals() == 0) return now;
    } catch (nb::python_error& raised) {
      raised.restore();
    }
    *watch.interrupt = 1;
    return 0.0;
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
  using Base = typename Interface::Solver;

 public:
  // data: the matrices H, C, A and the vectors in the order of read(); None: absent.
  Solver(const nb::tuple& data, const nb::tuple& options) {
    const nb::object f = data[3], A = data[2], C = data[1];
    n_ = length(f);
    m_ = A.is_none() ? 0 : length(A);
    Kept kept;
    Problem p = read(data, C.is_none() ? 0 : length(C), kept);
    p.n = n_;
    p.m = m_;
    p.mc = C.is_none() ? 0 : length(C);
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
    kind_ = {p.C != nullptr, solver::is_sparse(p.H), solver::is_sparse(p.A)};
    operations_ = solver::operations<T>(p);
    const std::size_t size = solver::size<T>(&p, &o);
    if (size == 0) throw nb::value_error("the problem is too large for the memory of this machine");
    block_ = Block(size);
    // (the solver is at the beginning of the memory, also one that is refused)
    solver_ = static_cast<Base*>(block_.data());
    Base* made = nullptr;
    check(solver::setup<T>(block_.data(), block_.bytes, &p, &o, &made, false), solver_);
    watch();
  }

  // Take new data. True if they needed other memory: arrays() are other ones then.
  bool update(const nb::tuple& data) {
    const nb::object C = data[1];
    const solver::Shape now = operations_->shape(solver_);
    const std::int64_t mc = C.is_none() ? now.mc : length(C);
    Kept kept;
    const Problem p = read(data, mc, kept);
    solver::Shape wanted = now;
    bool moves = false;
    if (p.C != nullptr && (mc != now.mc || now.rows_change)) {
      wanted.mc = static_cast<Index>(mc);
      wanted.rows_change = false;
      moves = true;
    }
    if (solver::is_sparse(p.H) && p.H.row_start[n_] > now.nnz_h) {
      wanted.nnz_h = static_cast<Index>(p.H.row_start[n_]);
      moves = true;
    }
    if (solver::is_sparse(p.A) && p.A.row_start[m_] > now.nnz_a) {
      wanted.nnz_a = static_cast<Index>(p.A.row_start[m_]);
      moves = true;
    }
    if (!now.penalized && (solver::any_finite(p.wx, now.n) || solver::any_finite(p.wA, now.m))) {
      wanted.penalized = true;
      moves = true;
    }
    return change(moves, wanted, [&](Base* s) {
      const Loan loan(*operations_, s, given(p.H) ? n_ : -1);
      return s->update(s, &p);
    });
  }

  void update_hessian(nb::handle V, nb::handle g) {
    Kept kept;
    const std::int64_t count = length(V);
    const Loan loan(*operations_, solver_, n_);
    check(solver_->low_rank(solver_, count, elements<T>(V, count * n_, kept),
                            elements<T>(g, count, kept)),
          solver_);
  }

  // forget = 0: remove the rows. True as for update().
  bool change_rows(nb::handle C, nb::handle d, double forget) {
    const std::int64_t count = length(C);
    Kept kept;
    const T* rows = elements<T>(C, count * n_, kept);
    const T* target = elements<T>(d, count, kept);
    solver::Shape wanted = operations_->shape(solver_);
    const bool moves = !wanted.tri();
    wanted.rows_change = wanted.rows_change || moves;
    return change(moves, wanted, [&](Base* s) {
      const Loan loan(*operations_, s, forget == 0.0 ? n_ : -1);
      const nppro_error error = s->rows(s, count, rows, target, forget);
      if (error == NPPRO_NOT_CONVEX) {
        throw nb::value_error("without these rows C would be rank deficient; nothing was removed");
      }
      return error;
    });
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

  // ---------------------------------------------------------------- the nodes of a tree
  void set_bounds(nb::handle index, nb::handle lb, nb::handle ub) {
    Kept kept;
    const std::int64_t count = length(index);
    const T* lower = lb.is_none() ? nullptr : elements<T>(lb, count, kept);
    const T* upper = ub.is_none() ? nullptr : elements<T>(ub, count, kept);
    check(operations_->set_bounds(solver_, count, elements<std::int64_t>(index, count, kept), lower,
                                  upper),
          solver_);
  }
  void snapshot(nb::handle x, nb::handle ws) const {
    operations_->snapshot(solver_, writeable<T>(x, n_), writeable<std::int8_t>(ws, n_ + 1 + m_));
  }
  std::size_t state_bytes() const { return operations_->state_bytes(solver_); }
  void save(nb::handle state) const {
    operations_->save(solver_, writeable<std::int64_t>(state, state_size()));
  }
  bool restore(nb::handle state) {
    return operations_->restore(solver_, writeable<std::int64_t>(state, state_size()));
  }

  // ---------------------------------------------------------------- derivatives
  // The change of x, lam_x and lam_A for a change of the data.
  nb::tuple derivative(const nb::tuple& data) {
    Kept kept;
    const Problem changes = read(data, operations_->shape(solver_).mc, kept);
    typename Interface::Derivative out{};
    const auto memory = scratch();
    derive(solver_->derivative(solver_, memory.get(), &changes, &out));
    return nb::make_tuple(own(out.x, n_), own(out.lam_x, n_), own(out.lam_A, m_));
  }

  // The gradient by f, lb, ub, lbA, ubA, d, lbC, ubC, wC, and the forces of the rows of a fit.
  nb::tuple gradient(nb::handle v) {
    typename Interface::Gradient out{};
    const auto memory = scratch();
    Kept kept;
    derive(solver_->gradient(solver_, memory.get(), elements<T>(v, n_, kept), &out));
    const std::int64_t mc = operations_->shape(solver_).mc;
    return nb::make_tuple(own(out.f, n_), own(out.lb, n_), own(out.ub, n_), own(out.lbA, m_),
                          own(out.ubA, m_), own(out.d, mc), own(out.lbC, mc), own(out.ubC, mc),
                          own(out.wC, mc), own(out.force, mc));
  }

  bool optimal() const { return operations_->optimal(solver_); }

  // ---------------------------------------------------------------- a presolved problem
  // map: the fields of presolve_map.PresolveMap. How far x is from the original bounds.
  nb::tuple violation(const nb::tuple& map, nb::handle lb, nb::handle ub, nb::handle lbA,
                      nb::handle ubA) const {
    Kept kept;
    const std::int64_t m = length(lbA);
    const auto rows = static_cast<Index>(m);
    const auto n = static_cast<Index>(n_);
    const auto v = operations_->violation(
        solver_,
        {elements<std::int8_t>(map[0], m, kept), elements<std::int32_t>(map[1], m, kept),
         elements<T>(map[2], m, kept)},
        {{elements<T>(lb, n_, kept), n},
         {elements<T>(ub, n_, kept), n},
         {elements<T>(lbA, m, kept), rows},
         {elements<T>(ubA, m, kept), rows}});
    return nb::make_tuple(v.absolute, v.relative);
  }
  // The working set of the workspace and the state of its active rows.
  nb::tuple codes() const {
    const solver::Codes codes = operations_->codes(solver_);
    return nb::make_tuple(view(codes.ws, n_ + 1 + m_), view(codes.dep, m_));
  }

  // A solver of its own with the same data and state.
  Solver copy() const {
    Solver out(*this, solver_, operations_->shape(solver_));
    return out;
  }

  // What load() makes a solver of, in another process too, but of the same version.
  nb::tuple dump() const {
    return nb::make_tuple(VERSION, n_, m_, watch_->limited,
                          nb::make_tuple(kind_.fit, kind_.sparse_h, kind_.sparse_a),
                          nb::bytes(static_cast<const char*>(block_.data()), block_.bytes));
  }
  static Solver load(const nb::tuple& from) {
    if (nb::cast<std::string_view>(from[0]) != VERSION) other_version();
    const auto bytes = nb::cast<nb::bytes>(from[5]);
    Solver out;
    out.n_ = nb::cast<std::int64_t>(from[1]);
    out.m_ = nb::cast<std::int64_t>(from[2]);
    out.watch_->limited = nb::cast<bool>(from[3]);
    const auto kind = nb::cast<nb::tuple>(from[4]);
    out.kind_ = {nb::cast<bool>(kind[0]), nb::cast<bool>(kind[1]), nb::cast<bool>(kind[2])};
    // a problem with matrices like these
    const T value{};
    const std::int64_t place = 0;
    Problem p{};
    if (out.kind_.fit) p.C = &value;
    if (out.kind_.sparse_h) p.H.row_start = &place;
    if (out.kind_.sparse_a) p.A.row_start = &place;
    out.operations_ = solver::operations<T>(p);
    const Block saved(bytes.size());  // (a copy that is aligned)
    std::memcpy(saved.data(), bytes.data(), bytes.size());
    const auto* old = static_cast<const Base*>(saved.data());
    const solver::Shape shape = out.operations_->shape(old);
    if (out.operations_->size(shape) != bytes.size()) other_version();
    return Solver(out, old, shape);
  }

  // x, lam_x, lam_A, the working set, the certificate and the counters: what every solve writes to.
  nb::tuple arrays() const {
    const auto& out = *solver_->account.out;
    return nb::make_tuple(view(out.x, n_), view(out.lam_x, n_), view(out.lam_A, m_),
                          view(out.ws.data, n_ + m_), view(out.cert, n_ + m_),
                          view(solver_->account.counters, nppro::workspace::N_COUNTERS));
  }

  nb::tuple tolerances() const {
    const auto& t = solver_->account.tolerances;
    return nb::make_tuple(t.primal, t.dual, t.rel);
  }

  std::size_t bytes() const { return block_.bytes; }

  // The bytes of a solver for a QP or an LP with dense matrices.
  static std::size_t footprint(std::int64_t n, std::int64_t m, bool qp) {
    if (n < 0 || m < 0 || std::max(n, m) > solver::LARGEST) {
      throw nb::value_error("n and m must not be negative");
    }
    solver::Shape shape{};
    shape.n = static_cast<Index>(n);
    shape.m = static_cast<Index>(m);
    shape.has_h = qp;
    shape.nnz_h = qp ? shape.n * shape.n : 0;
    shape.nnz_a = shape.m * shape.n;
    shape.predict = true;
    return solver::operations<T>(Problem{})->size(shape);
  }

 private:
  static constexpr const char* VERSION = NPPRO_VERSION;

  // Memory that lives as long as the solver or a view of it. (Every array is aligned to 8 bytes.)
  struct Block {
    nb::capsule owner;
    std::size_t bytes = 0;
    Block() = default;
    explicit Block(std::size_t size)
        : owner(cleared(size), [](void* at) noexcept { std::free(at); }), bytes(size) {}
    static void* cleared(std::size_t size) {
      void* out = std::calloc(size / sizeof(std::int64_t) + 1, sizeof(std::int64_t));
      if (out == nullptr) throw std::bad_alloc();
      return out;
    }
    void* data() const { return owner.data(); }
  };
  // Memory for the tests of one call, so that the solver keeps its factor if it refuses. size < 0:
  // none.
  class Loan {
   public:
    Loan(const solver::Operations<T>& operations, Base* solver, std::int64_t size)
        : operations_(operations), solver_(solver) {
      if (size < 0) return;
      memory_.reset(new double[static_cast<std::size_t>((size + 1) * (size + 2))]);
      operations_.lend(solver_, memory_.get());
    }
    ~Loan() { operations_.lend(solver_, nullptr); }
    Loan(const Loan&) = delete;
    Loan& operator=(const Loan&) = delete;

   private:
    const solver::Operations<T>& operations_;
    Base* solver_;
    std::unique_ptr<double[]> memory_;
  };
  static bool given(const Given& M) { return !solver::is_absent(M); }

  struct Kind {
    bool fit = false, sparse_h = false, sparse_a = false;
  };

  std::int64_t n_ = 0, m_ = 0;
  Kind kind_;
  const solver::Operations<T>* operations_ = nullptr;
  Block block_;
  std::unique_ptr<Watch> watch_ = std::make_unique<Watch>();  // its place does not change
  Base* solver_ = nullptr;

  Solver() = default;

  // The solver at from in memory of its own.
  Solver(const Solver& like, const Base* from, const solver::Shape& shape)
      : n_(like.n_), m_(like.m_), kind_(like.kind_), operations_(like.operations_) {
    watch_->limited = like.watch_->limited;
    block_ = Block(operations_->size(shape));
    solver_ = operations_->copy(from, block_.data(), shape, watch_.get());
    watch();
  }

  // Memory for one call for a derivative.
  std::unique_ptr<std::int64_t[]> scratch() const {
    return std::unique_ptr<std::int64_t[]>(
        new std::int64_t[solver_->derivative_bytes / sizeof(std::int64_t) + 1]);
  }
  void derive(nppro_error error) const {
    if (error == NPPRO_NO_DERIVATIVE) {
      throw nb::value_error(
          "the solution has no derivative here: it is not unique, or the active constraints are "
          "nearly dependent");
    }
    check(error, solver_);
  }
  // A copy for Python in double; None for what the problem does not have.
  static nb::object own(const T* data, std::int64_t size) {
    if (data == nullptr) return nb::none();
    const auto count = static_cast<std::size_t>(size);
    auto values = std::make_unique<double[]>(count + 1);
    std::copy_n(data, count, values.get());
    const nb::capsule owner(values.get(),
                            [](void* at) noexcept { delete[] static_cast<double*>(at); });
    return nb::cast(nb::ndarray<nb::numpy, double, nb::ndim<1>>(values.release(), {count}, owner));
  }

  [[noreturn]] static void other_version() {
    throw nb::value_error("this solver was saved by another version of nppro");
  }

  void watch() { watch_->interrupt = &solver_->account.counters[nppro::workspace::INTERRUPT]; }

  // Apply f to the solver, or to a copy with the wanted shape that replaces it if f succeeds.
  template <class F>
  bool change(bool moves, const solver::Shape& wanted, const F& f) {
    if (!moves) {
      check(f(solver_), solver_);
      return false;
    }
    Block block(operations_->size(wanted));
    Base* moved = operations_->copy(solver_, block.data(), wanted, watch_.get());
    check(f(moved), moved);
    block_ = std::move(block);
    solver_ = moved;
    watch();
    return true;
  }

  std::int64_t state_size() const {
    return static_cast<std::int64_t>(state_bytes() / sizeof(std::int64_t) + 1);
  }

  static Given matrix(nb::handle M, std::int64_t rows, std::int64_t cols, Kept& kept) {
    if (M.is_none()) return {};
    if (!nb::hasattr(M, "indptr")) return {elements<T>(M, rows * cols, kept), nullptr, nullptr};
    const nb::object values = M.attr("data");
    return {elements<T>(values, length(values), kept),
            elements<std::int64_t>(M.attr("indptr"), rows + 1, kept),
            elements<std::int64_t>(M.attr("indices"), length(values), kept)};
  }

  Problem read(const nb::tuple& data, std::int64_t mc, Kept& kept) const {
    Problem p{};
    if (data.size() != 15) throw nb::type_error("3 matrices and 12 vectors are needed");
    p.H = matrix(data[0], n_, n_, kept);
    p.A = matrix(data[2], m_, n_, kept);
    const auto take = [&](std::size_t at, std::int64_t size) -> const T* {
      const nb::object value = data[at];
      return value.is_none() ? nullptr : elements<T>(value, size, kept);
    };
    p.C = take(1, mc * n_);
    std::size_t at = 3;
    for (const T** v : {&p.f, &p.lb, &p.ub}) *v = take(at++, n_);
    for (const T** v : {&p.lbA, &p.ubA}) *v = take(at++, m_);
    for (const T** v : {&p.d, &p.lbC, &p.ubC, &p.wC}) *v = take(at++, mc);
    p.wx = take(at++, n_);
    p.wA = take(at++, m_);
    p.x0 = take(at++, n_);
    return p;
  }

  static void check(nppro_error error, const Base* solver) {
    if (error == NPPRO_OK) return;
    const char* range = solver->account.inverted;
    if (error != NPPRO_NOT_CONVEX && range == nullptr) {
      throw nb::value_error("the core refused the data");
    }
    if (error != NPPRO_NOT_CONVEX && std::string_view(range) == "lbC") {
      throw nb::value_error("lbC must not exceed ubC");
    }
    std::array<char, 240> text{};
    if (error != NPPRO_NOT_CONVEX) {
      std::snprintf(text.data(), text.size(),
                    "%s: a bound that may be violated must have lower <= upper", range);
      throw nb::value_error(text.data());
    }
    std::snprintf(text.data(), text.size(),
                  "H is not positive semidefinite: it has an eigenvalue below %.3g (%.0e times its "
                  "largest entry, the tolerance of this test); only convex problems are supported",
                  solver->account.floor, nppro::settings::PROX_WEIGHTS<T>[1]);
    throw nb::value_error(text.data());
  }

  template <class E>
  nb::object view(const E* data, std::int64_t size) const {
    return nb::cast(nb::ndarray<nb::numpy, const E, nb::ndim<1>>(
        data, {static_cast<std::size_t>(size)}, block_.owner));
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
      .def("arrays", &Solver<T>::arrays)
      .def("set_bounds", &Solver<T>::set_bounds, nb::arg(), nb::arg().none(), nb::arg().none())
      .def("snapshot", &Solver<T>::snapshot)
      .def("save", &Solver<T>::save)
      .def("restore", &Solver<T>::restore)
      .def("derivative", &Solver<T>::derivative)
      .def("gradient", &Solver<T>::gradient)
      .def_prop_ro("optimal", &Solver<T>::optimal)
      .def("violation", &Solver<T>::violation)
      .def("codes", &Solver<T>::codes)
      .def("copy", &Solver<T>::copy)
      .def("dump", &Solver<T>::dump)
      .def_static("load", &Solver<T>::load)
      .def_static("footprint", &Solver<T>::footprint)
      .def_prop_ro("state_bytes", &Solver<T>::state_bytes)
      .def_prop_ro("tolerances", &Solver<T>::tolerances)
      .def_prop_ro("bytes", &Solver<T>::bytes);
}

}  // namespace

void define_solver(const nb::module_& m) {
  define<float>(m, "Solver32");
  define<double>(m, "Solver64");
}
