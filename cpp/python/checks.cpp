// What Python has to know of an array before it accepts it (nppro/convex/_checks.py), in one pass.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "module.hpp"

namespace nb = nanobind;

namespace {

// f(elements, size) for an array of either precision whose elements have no gaps between them;
// None for any other.
template <class... Order, class F>
nb::object with_elements(nb::handle array, const F& f) {
  constexpr bool CONVERT = false;
  nb::ndarray<const double, nb::device::cpu, Order...> wide;
  if (nb::try_cast(array, wide, CONVERT)) return f(wide);
  nb::ndarray<const float, nb::device::cpu, Order...> narrow;
  if (nb::try_cast(array, narrow, CONVERT)) return f(narrow);
  return nb::none();
}

// 1: there is a NaN, 2: an infinity, 4: a minus infinity, 8: a number that is not 0. The sum of
// these.
nb::object contents(nb::handle array) {
  return with_elements<nb::c_contig>(array, [](const auto& a) {
    const auto* v = a.data();
    using T = std::decay_t<decltype(v[0])>;
    // by the bits of the numbers: integers go through the vector units, comparisons that can trap
    // do not
    using Bits = std::conditional_t<sizeof(T) == 8, std::uint64_t, std::uint32_t>;
    constexpr Bits MAGNITUDE = std::numeric_limits<Bits>::max() / 2;
    const auto bits = [](T x) {
      Bits b = 0;
      std::memcpy(&b, &x, sizeof(b));
      return b;
    };
    const Bits high = bits(std::numeric_limits<T>::infinity());
    const Bits low = bits(-std::numeric_limits<T>::infinity());
    const auto flag = [](bool is, unsigned bit) { return is ? Bits{bit} : Bits{0}; };
    const std::size_t size = a.size();
    Bits found = 0;
    for (std::size_t i = 0; i < size; ++i) {
      const Bits b = bits(v[i]), magnitude = b & MAGNITUDE;
      found |= flag(magnitude > high, 1) | flag(b == high, 2) | flag(b == low, 4) |
               flag(magnitude != 0, 8);
    }
    return nb::int_(static_cast<int>(found));
  });
}

// max |H - H'| and max |H| of a square matrix of finite numbers; (0, 0) if it is symmetric, as most
// are.
nb::object asymmetry(nb::handle matrix) {
  return with_elements<nb::c_contig>(matrix, [](const auto& a) -> nb::object {
    if (a.ndim() != 2 || a.shape(0) != a.shape(1)) return nb::none();
    const std::size_t n = a.shape(0);
    const auto* v = a.data();
    using T = std::decay_t<decltype(v[0])>;
    // f(H[i][k], H[k][i]) for the lower triangle, by tiles: both are read by short rows
    const auto pairs = [v, n](const auto& f) {
      constexpr std::size_t TILE = 16;
      for (std::size_t top = 0; top < n; top += TILE) {
        for (std::size_t left = 0; left <= top; left += TILE) {
          for (std::size_t i = top; i < std::min(top + TILE, n); ++i) {
            for (std::size_t k = left; k < std::min(left + TILE, n); ++k) {
              f(v[i * n + k], v[k * n + i]);
            }
          }
        }
      }
    };
    bool same = true;
    pairs([&same](T x, T y) { same &= x == y; });
    T difference = 0, largest = 0;
    if (!same) {
      pairs([&](T x, T y) {
        difference = std::max(difference, std::abs(x - y));
        largest = std::max({largest, std::abs(x), std::abs(y)});
      });
    }
    return nb::make_tuple(static_cast<double>(difference), static_cast<double>(largest));
  });
}

}  // namespace

void define_checks(nb::module_& m) {
  m.def("contents", &contents);
  m.def("asymmetry", &asymmetry);
}
