// A reader for the JSON of tests/golden: enough for files that Python wrote, no more.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

struct Json {
  enum class Kind { null, boolean, number, string, array, object };
  Kind kind = Kind::null;
  double number = 0.0;
  bool integer = false;  // a number written without a fraction or an exponent
  std::string text;      // of a string; a number that is not finite is the string "inf", "-inf"
  std::vector<Json> items;
  std::vector<std::pair<std::string, Json>> fields;  // in the order of the file

  const Json* find(const char* key) const {
    for (const auto& f : fields) {
      if (f.first == key) return &f.second;
    }
    return nullptr;
  }
  const Json& at(const char* key) const {
    const Json* found = find(key);
    if (found == nullptr) std::abort();
    return *found;
  }
  double value() const {
    return kind == Kind::string ? std::strtod(text.c_str(), nullptr) : number;
  }
};

class JsonReader {
 public:
  explicit JsonReader(const std::string& source) : p_(source.c_str()) {}

  Json read() {
    skip();
    Json v;
    if (*p_ == '{') {
      v.kind = Json::Kind::object;
      for (++p_, skip(); *p_ != '}'; skip()) {
        std::string key = read().text;
        v.fields.emplace_back(std::move(key), read());
        need(*p_ != '\0');
      }
      ++p_;
    } else if (*p_ == '[') {
      v.kind = Json::Kind::array;
      for (++p_, skip(); *p_ != ']'; skip()) v.items.push_back(read());
      ++p_;
    } else if (*p_ == '"') {
      v.kind = Json::Kind::string;
      for (++p_; *p_ != '"'; ++p_) {
        need(*p_ != '\0' && *p_ != '\\');  // no escapes in these files
        v.text += *p_;
      }
      ++p_;
    } else if (*p_ == 't' || *p_ == 'f' || *p_ == 'n') {
      v.kind = *p_ == 'n' ? Json::Kind::null : Json::Kind::boolean;
      v.number = *p_ == 't' ? 1.0 : 0.0;
      while (*p_ >= 'a' && *p_ <= 'z') ++p_;
    } else {
      v.kind = Json::Kind::number;
      char* end = nullptr;
      v.number = std::strtod(p_, &end);
      need(end != p_);
      v.integer = std::string(p_, static_cast<std::size_t>(end - p_)).find_first_of(".eE") ==
                  std::string::npos;
      p_ = end;
    }
    return v;
  }

 private:
  static void need(bool condition) {
    if (!condition) std::abort();
  }
  void skip() {
    while (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == ',' || *p_ == ':') ++p_;
  }
  const char* p_;
};
