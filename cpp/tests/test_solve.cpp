// Acceptance class C: replay the recorded solves (tests/golden/calls, written by
// tests/golden_calls.py). The status, the working set and the counts must be the same, the numbers
// the same to rounding: another compiler or processor may round them differently.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "core_calls.hpp"
#include "json.hpp"
#include "workspace.hpp"

namespace {

using nppro::Index;
using nppro::Matrix;
namespace workspace = nppro::workspace;

// The arguments of a call in the order of core_calls.hpp, and their memory.
class Arguments {
 public:
  explicit Arguments(const Json& call) {
    const Json& args = call.at("args");
    c.storage = storage(args.at("H"));
    c.storage_a = storage(args.at("w").at("fields").at("A"));
    c.bits = args.at("w").at("fields").at("f").at("dtype").text == "float32" ? 32 : 64;
    for (const auto& [name, arg] : args.fields) take(name, arg);
  }

  // Whether the array of that name (of the outputs, or "ws" of the workspace) is as recorded, its
  // entries to digits times their size.
  bool same(const std::string& name, const Json& recorded, double digits) const {
    const std::vector<Json>& expected = recorded.at("data").items;
    double size = 1.0;
    for (const Json& v : expected) size = std::max(size, std::abs(v.value()));
    for (std::size_t i = 0; i < expected.size(); ++i) {
      if (!(std::abs(entry(place_.at(name), i) - expected[i].value()) <= digits * size)) {
        return false;
      }
    }
    return true;
  }

  CoreArgs c{};

 private:
  struct Place {
    const void* data;
    std::string type;
  };

  static char storage(const Json& arg) {
    const Json* kind = arg.find("struct");
    return kind == nullptr ? 'd' : kind->text == "Csr" ? 's' : 'f';
  }

  static double entry(const Place& p, std::size_t i) {
    if (p.type == "int8") return static_cast<const std::int8_t*>(p.data)[i];
    if (p.type == "float32") return nppro::wide(static_cast<const float*>(p.data)[i]);
    return static_cast<const double*>(p.data)[i];
  }

  // Room for an array of zeros, as the next argument.
  template <class E>
  E* room(std::size_t rows, std::size_t cols = 1) {
    auto& all = std::get<std::deque<std::vector<E>>>(memory_);
    E* data = all.emplace_back(rows * cols).data();
    c.array[arrays_] = data;
    c.rows[arrays_] = static_cast<std::ptrdiff_t>(rows);
    c.cols[arrays_] = static_cast<std::ptrdiff_t>(cols);
    ++arrays_;
    return data;
  }

  template <class E>
  static void fill(E* to, const Json& array) {
    for (const Json& v : array.at("data").items) *to++ = static_cast<E>(v.value());
  }

  template <class E>
  void take_array(const std::string& name, const Json& arg) {
    const std::vector<Json>& shape = arg.at("shape").items;
    const auto rows = static_cast<std::size_t>(shape[0].number);
    E* data = room<E>(rows, shape.size() > 1 ? static_cast<std::size_t>(shape[1].number) : 1);
    fill(data, arg);
    place_[name] = {data, arg.at("dtype").text};
  }

  // The recorded problem in a new workspace.
  template <class T>
  void take_workspace(const Json& fields) {
    const auto n1 = static_cast<Index>(fields.at("f").at("shape").items[0].number);
    const Index m = static_cast<Index>(fields.at("lo").at("shape").items[0].number) - n1;
    const bool dense = c.storage_a == 'd';
    c.integer[integers_++] = n1 - 1;
    c.integer[integers_++] = m;
    if (!dense) take("A", fields.at("A"));
    const workspace::Counts size = workspace::counts(n1 - 1, m, dense);
    nppro::Buffers<T> b{};
    b.f = {room<T>(static_cast<std::size_t>(size.floats)), size.floats};
    b.i = {room<std::int32_t>(static_cast<std::size_t>(size.ints)), size.ints};
    b.b = {room<std::int8_t>(static_cast<std::size_t>(size.bytes)), size.bytes};
    b.cnt = room<std::int64_t>(static_cast<std::size_t>(workspace::N_COUNTERS));
    take("plan", fields.at("plan"));
    if (dense) {
      const auto w = workspace::carve<Matrix<T>>(n1 - 1, m, b);
      fill(w.A.data, fields.at("A"));
      start(w, fields);
    } else {
      const nppro::Csr<T> elsewhere{};
      start(workspace::carve<nppro::Csr<T>>(n1 - 1, m, b, &elsewhere), fields);
    }
  }

  // The recorded soft rows with new scratch, in the order of soft::SoftRows.
  void take_soft(const Json& fields) {
    const std::vector<Json>& shape = fields.at("C").at("shape").items;
    const auto mc = static_cast<std::size_t>(shape[0].number);
    const auto n = static_cast<std::size_t>(shape[1].number);
    for (const char* name : {"C", "lo", "hi", "cap", "W", "scale", "s"})
      take(name, fields.at(name));
    constexpr std::size_t BLOCK = nppro::settings::FIT_BLOCK;
    room<double>(BLOCK, n + 1);
    for (const std::size_t size : {BLOCK, n + 1, n}) room<double>(size);
    for (const char* name : {"active", "target", "fresh"}) take(name, fields.at(name));
    room<std::int8_t>(mc);
    room<double>(mc);
    room<std::int64_t>(mc);
    for (const std::size_t size : {n, n, n, mc, n, mc, n, mc, mc, n, 4 * mc}) room<double>(size);
    constexpr std::size_t TRIANGLES = 64;  // more than rows::rotate_in_tree has at a time
    room<double>(TRIANGLES * (n + 1) * (n + 1));
    room<std::int64_t>(TRIANGLES);
  }

  template <class W>
  void start(const W& w, const Json& fields) {
    fill(w.f, fields.at("f"));
    fill(w.lo, fields.at("lo"));
    fill(w.hi, fields.at("hi"));
    fill(w.val, fields.at("val"));
    std::fill(w.pos, w.pos + w.n1, -1);
    std::fill(w.rpos, w.rpos + w.m, -1);
    std::fill(w.cap, w.cap + w.m, HUGE_VAL);
    place_["w.ws"] = {w.ws, "int8"};
  }

  void take(const std::string& name, const Json& arg) {
    if (arg.find("data") != nullptr) {
      const std::string& type = arg.at("dtype").text;
      if (type == "float64") take_array<double>(name, arg);
      if (type == "float32") take_array<float>(name, arg);
      if (type == "int8") take_array<std::int8_t>(name, arg);
      if (type == "int32") take_array<std::int32_t>(name, arg);
      if (type == "int64") take_array<std::int64_t>(name, arg);
    } else if (arg.find("same") != nullptr) {  // H0, the H of a linear program: no rows
      c.array[arrays_++] = nullptr;
    } else if (const Json* kind = arg.find("struct")) {
      const Json& fields = arg.at("fields");
      if (kind->text == "SoftRows") {
        take_soft(fields);
      } else if (kind->text != "Workspace") {
        for (const auto& [field, value] : fields.fields) take(field, value);
      } else if (c.bits == 32) {
        take_workspace<float>(fields);
      } else {
        take_workspace<double>(fields);
      }
    } else if (arg.kind == Json::Kind::array) {  // the shape of a Csr
      for (const Json& v : arg.items) take(name, v);
    } else if (arg.integer || arg.kind == Json::Kind::boolean) {
      c.integer[integers_++] = static_cast<std::ptrdiff_t>(arg.number);
    } else {
      c.number[numbers_++] = arg.value();
    }
  }

  std::tuple<std::deque<std::vector<double>>, std::deque<std::vector<float>>,
             std::deque<std::vector<std::int8_t>>, std::deque<std::vector<std::int32_t>>,
             std::deque<std::vector<std::int64_t>>>
      memory_;
  std::map<std::string, Place> place_;  // the last array of each name: an output
  std::size_t arrays_ = 0, integers_ = 0, numbers_ = 0;
};

// The numbers of a report in the order of its fields, then what penalties add to the objective, or
// the proximal weights of soft rows.
void flatten(const Json& v, std::vector<double>& out) {
  if (v.kind == Json::Kind::array) {
    for (const Json& item : v.items) flatten(item, out);
  } else if (v.kind == Json::Kind::object) {
    for (const auto& [name, field] : v.at("fields").fields) flatten(field, out);
  } else {
    out.push_back(v.value());
  }
}

// The first thing that differs, or null.
const char* replay(const Json& call) {
  Arguments args(call);
  if (core_call(call.at("function").text.c_str(), &args.c) != 0) return "call: it is not ported";
  const Json& returns = call.at("returns");
  const Json& first = returns.kind == Json::Kind::array ? returns.items.at(0) : returns;
  std::vector<double> report;
  flatten(first, report);
  // the status, the measures with the objective last, the counts; then what is not in the report
  const std::size_t objective = first.at("fields").at("measures").at("fields").fields.size();
  const std::size_t rest = report.size();
  report.clear();
  flatten(returns, report);
  const double* got = args.c.result;
  if (got[0] != report[0]) return "status";
  for (std::size_t k = objective + 1; k < rest; ++k) {
    if (got[k] != report[k]) return "counts";
  }
  const double digits = args.c.bits == 32 ? 1e-3 : 1e-9;
  double size = std::max(1.0, std::abs(report[objective]));
  for (std::size_t k = rest; k < report.size(); ++k) size = std::max(size, std::abs(report[k]));
  if (!(std::abs(got[objective] - report[objective]) <= digits * size)) return "objective";
  for (std::size_t k = rest; k < report.size(); ++k) {
    if (!(std::abs(got[k] - report[k]) <= digits * size)) return "shift or weight";
  }
  const Json& after = call.at("after");
  if (!args.same("w.ws", after.at("w").at("ws"), 0.0)) return "working set";
  if (const Json* rows = after.find("S")) {  // which soft rows are fitted, and to what
    if (!args.same("active", rows->at("active"), 0.0)) return "set of fitted rows";
    if (!args.same("target", rows->at("target"), digits)) return "target";
  }
  const Json& out = after.at("out").at("fields");
  if (!args.same("ws", out.at("ws"), 0.0)) return "public working set";
  for (const char* name : {"x", "lam_x", "lam_A", "cert"}) {
    if (!args.same(name, out.at(name), digits)) return name;
  }
  return nullptr;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
#if defined(NEEDS_AVX2)
  if (!__builtin_cpu_supports("avx2")) return 77;  // skipped
#endif
  const std::ifstream file(argv[1]);
  std::stringstream text;
  text << file.rdbuf();
  const std::string source = text.str();
  if (source.empty()) return 2;
  const Json root = JsonReader(source).read();
  if (root.at("format").number != 1.0) return 2;
  int total = 0, wrong = 0;
  for (const Json& call : root.at("calls").items) {
    ++total;
    const char* difference = replay(call);
    if (difference == nullptr) continue;
    ++wrong;
    std::printf("%s: another %s\n", call.at("name").text.c_str(), difference);
  }
  std::printf("%d of %d solves are as recorded\n", total - wrong, total);
  return wrong == 0 && total > 0 ? 0 : 1;
}
