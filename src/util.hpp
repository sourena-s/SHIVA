#pragma once
#include <cstdint>
#include <cstdio>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <zlib.h>

namespace pg {

struct Error : std::runtime_error {
  explicit Error(const std::string& m) : std::runtime_error(m) {}
};

[[noreturn]] void fail(const std::string& msg);
void log_msg(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void set_log_file(const std::string& path);
void close_log();

std::vector<std::string> split_ws(const std::string& s);
std::vector<std::string> split_char(const std::string& s, char c);
std::string trim(const std::string& s);
bool starts_with(const std::string& s, const std::string& p);
bool ends_with(const std::string& s, const std::string& p);
std::string to_lower(std::string s);
// Canonical chromosome label: strips a "chr" prefix and leading zeros, and maps
// 23/24/25/26 and x/y/xy/m/mt to X/Y/XY/MT, so that "chr1", "01" and "1" match.
std::string norm_chr(const std::string& chr);
bool parse_double(const std::string& s, double& out);
bool is_missing_token(const std::string& s);  // NA, nan, ., empty

// Reads plain or gzip-compressed text, line by line.
class LineReader {
 public:
  explicit LineReader(const std::string& path);
  ~LineReader();
  LineReader(const LineReader&) = delete;
  LineReader& operator=(const LineReader&) = delete;
  bool next(std::string& line);
  const std::string& path() const { return path_; }
  size_t line_no() const { return line_no_; }

 private:
  gzFile f_ = nullptr;
  std::string path_;
  size_t line_no_ = 0;
  std::vector<char> buf_;
};

class TsvWriter {
 public:
  explicit TsvWriter(const std::string& path);
  ~TsvWriter();
  TsvWriter(const TsvWriter&) = delete;
  TsvWriter& operator=(const TsvWriter&) = delete;
  void write(const std::string& s);
  void flush();
  const std::string& path() const { return path_; }

 private:
  FILE* f_ = nullptr;
  std::string path_;
};

// Collects the first exception thrown inside an OpenMP region so it can be
// rethrown outside (exceptions must not escape a parallel region).
class OmpException {
 public:
  template <class F>
  void run(F&& f) {
    try {
      f();
    } catch (...) {
      std::lock_guard<std::mutex> lk(mu_);
      if (!ep_) ep_ = std::current_exception();
    }
  }
  void rethrow() {
    if (ep_) std::rethrow_exception(ep_);
  }

 private:
  std::exception_ptr ep_;
  std::mutex mu_;
};

std::string fmt_g(double v, int prec = 6);  // NA for non-finite
double wall_seconds();

}  // namespace pg
