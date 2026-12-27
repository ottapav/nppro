// Acceptance class A: replay the recorded calls of the kernels. Every number must have the same
// bits.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "json.hpp"
#include "kernel_calls.hpp"

namespace {

template <class T>
std::vector<T> values(const Json& array) {
  std::vector<T> out;
  for (const Json& x : array.at("data").items) out.push_back(static_cast<T>(x.value()));
  return out;
}

template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

template <class T>
bool replay(const Json& call) {
  KernelArgs args{};
  std::map<std::string, std::vector<T>> arrays;
  std::map<std::string, std::size_t> place;
  std::size_t integers = 0, numbers = 0;
  for (const auto& [name, arg] : call.at("args").fields) {
    if (arg.kind == Json::Kind::object) {
      const std::size_t k = place.size();
      place[name] = k;
      if (const Json* other = arg.find("same")) {  // the array of an earlier argument
        const std::size_t j = place.at(other->text);
        args.array[k] = args.array[j];
        args.rows[k] = args.rows[j];
        args.cols[k] = args.cols[j];
        continue;
      }
      const std::vector<Json>& shape = arg.at("shape").items;
      arrays[name] = values<T>(arg);
      args.array[k] = arrays[name].data();
      args.rows[k] = static_cast<std::ptrdiff_t>(shape[0].number);
      args.cols[k] = shape.size() > 1 ? static_cast<std::ptrdiff_t>(shape[1].number) : 1;
    } else if (arg.integer) {
      args.integer[integers++] = static_cast<std::ptrdiff_t>(arg.number);
    } else {
      args.number[numbers++] = arg.value();
    }
  }
  std::map<std::string, std::vector<T>> expected = arrays;  // what is not listed must not change
  for (const auto& [name, array] : call.at("after").fields) expected[name] = values<T>(array);

  double result = 0.0;
  const std::string function = call.at("function").text.substr(std::strlen("kernels."));
  if (kernel_call(function.c_str(), 8 * static_cast<int>(sizeof(T)), &args, &result) != 0) {
    return false;
  }
  for (const auto& [name, array] : arrays) {
    if (!same_bits(array, expected[name])) return false;
  }
  const Json& returns = call.at("returns");
  return returns.kind == Json::Kind::null ||
         same_bits(std::vector<double>{result}, std::vector<double>{returns.value()});
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
#if defined(NEEDS_AVX2)
  if (!__builtin_cpu_supports("avx2")) return 77;  // skipped
#endif
  std::ifstream file(argv[1]);
  std::stringstream text;
  text << file.rdbuf();
  const std::string source = text.str();
  if (source.empty()) {
    std::printf("cannot read %s\n", argv[1]);
    return 2;
  }
  const Json root = JsonReader(source).read();
  if (root.at("format").number != 1.0) {
    std::printf("unknown format of golden calls\n");
    return 2;
  }
  const bool narrow = std::strstr(argv[1], "float32") != nullptr;
  int total = 0, wrong = 0;
  for (const Json& call : root.at("calls").items) {
    ++total;
    if (narrow ? replay<float>(call) : replay<double>(call)) continue;
    ++wrong;
    std::printf("%s differs\n", call.at("name").text.c_str());
  }
  std::printf("%d of %d calls have the recorded bits\n", total - wrong, total);
  return wrong == 0 && total > 0 ? 0 : 1;
}
