// Replay a recorded sequence of operations of the face factor (tests/golden/face, written by
// tests/golden_face.py): the codes, and after every solve the direction, its image under the metric
// and the multipliers. The reference demands the same bits of itself, and so does this test.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "face.hpp"
#include "json.hpp"
#include "wset.hpp"

namespace {

using nppro::Index;
using nppro::Matrix;
using Work = nppro::Workspace<Matrix<double>>;
namespace face = nppro::face;
namespace workspace = nppro::workspace;

constexpr double TAU = 1e-4;
constexpr int REJECTED = -1;  // the row lies in the span of the factor rows

std::string read(const std::string& path) {
  const std::ifstream file(path, std::ios::binary);
  std::stringstream text;
  text << file.rdbuf();
  return text.str();
}

std::vector<double> numbers(const std::string& path) {
  const std::string bytes = read(path);
  std::vector<double> out(bytes.size() / sizeof(double));
  bytes.copy(reinterpret_cast<char*>(out.data()), bytes.size());
  return out;
}

// The memory of a workspace, as Workspace.allocate of the reference sets it up.
class Memory {
 public:
  Memory(Index n, Index m) {
    const workspace::Counts c = workspace::counts(n, m, true);
    f_.resize(static_cast<std::size_t>(c.floats));
    i_.resize(static_cast<std::size_t>(c.ints));
    b_.resize(static_cast<std::size_t>(c.bytes));
    cnt_.resize(static_cast<std::size_t>(workspace::N_COUNTERS));
    w = workspace::carve<Matrix<double>>(
        n, m, {{f_.data(), c.floats}, {i_.data(), c.ints}, {b_.data(), c.bytes}, cnt_.data(), {}});
    face::invalidate(w);
  }
  Work w{};

 private:
  std::vector<double> f_;
  std::vector<std::int32_t> i_;
  std::vector<std::int8_t> b_;
  std::vector<std::int64_t> cnt_;
};

int apply(const Json& op, Matrix<const double> H, const Work& w) {
  const std::string& kind = op.at("op").text;
  const auto index = [&](const char* key) { return static_cast<Index>(op.at(key).number); };
  if (kind == "reset") return face::reset(H, w, 0.0, TAU);
  if (kind == "fix") {
    w.ws[index("i")] = workspace::LOWER;
    return face::fix_var(H, w, index("i"), TAU);
  }
  if (kind == "free") {
    w.ws[index("i")] = workspace::FREE;
    return face::free_var(H, w, index("i"), 0.0);
  }
  if (kind == "add") {
    const Index j = index("j");
    nppro::wset::set_code(w, w.n1 + j, workspace::UPPER);
    face::add_rows(w, TAU, H.rows > 0, face::Rows::fresh, 1);
    if (w.rpos[j] < 0) return REJECTED;
    face::count_updates(w, 1);
    return face::OK;
  }
  if (kind == "remove") {
    if (w.rpos[index("j")] < 0) return face::INVALID;
    w.ws[w.n1 + index("j")] = workspace::FREE;
    face::remove_rows(w);
    return face::OK;
  }
  if (kind == "solve") {
    Index i = 0;
    for (const Json& g : op.at("g").items) w.g[i++] = g.value();
    face::newton_direction(H, w);
    return face::OK;
  }
  return -100;
}

// recorded: pairs of a variable or row and its value, in the order of the factor
bool same(const Json& recorded, const std::int32_t* index, const double* value, Index count) {
  if (static_cast<Index>(recorded.items.size()) != count) return false;
  Index r = 0;
  for (const Json& pair : recorded.items) {
    if (static_cast<std::int32_t>(pair.items[0].number) != index[r]) return false;
    const double expected = pair.items[1].value();
    if (!(expected == value[r])) return false;
    ++r;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string directory = argv[1];
  const std::string source = read(directory + "/ops.json");
  if (source.empty()) return 2;
  const Json root = JsonReader(source).read();
  if (root.at("format").number != 1.0) return 2;
  const auto n = static_cast<Index>(root.at("n").number);
  const auto m = static_cast<Index>(root.at("m").number);
  const bool hm = root.at("hmetric").number != 0.0;

  const std::vector<double> H = hm ? numbers(directory + "/H.bin") : std::vector<double>();
  const std::vector<double> A = numbers(directory + "/A.bin");
  const Index nh = hm ? n : 0;
  if (static_cast<Index>(H.size()) != nh * nh || static_cast<Index>(A.size()) != m * (n + 1)) {
    return 2;
  }
  const Memory memory(n, m);
  const Work& w = memory.w;
  std::copy(A.begin(), A.end(), w.A.data);
  if (hm) w.ws[n] = workspace::FIXED;  // kappa is never free with the H metric

  int at = 0;
  for (const Json& op : root.at("ops").items) {
    const int code = apply(op, {H.data(), nh, nh, nh}, w);
    bool ok = code == static_cast<int>(op.at("code").number);
    if (ok && op.find("d") != nullptr) {
      ok = same(op.at("d"), w.perm, w.d, w.cnt[workspace::NF]) &&
           same(op.at("hd"), w.perm, w.hd, w.cnt[workspace::NF]) &&
           same(op.at("lam"), w.rows, w.lam, w.cnt[workspace::K]);
    }
    if (!ok) {
      std::printf("operation %d (%s) differs, code %d\n", at, op.at("op").text.c_str(), code);
      return 1;
    }
    ++at;
  }
  std::printf("%d operations have the recorded results\n", at);
  return at > 0 ? 0 : 1;
}
