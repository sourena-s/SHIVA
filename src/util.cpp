#include "util.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdlib>
#include <cstring>

namespace pg {

static FILE* g_log = nullptr;

void set_log_file(const std::string& path) {
  if (g_log) fclose(g_log);
  g_log = fopen(path.c_str(), "w");
}

void close_log() {
  if (g_log) fclose(g_log);
  g_log = nullptr;
}

void log_msg(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  va_list ap2;
  va_copy(ap2, ap);
  vfprintf(stderr, fmt, ap);
  fputc('\n', stderr);
  if (g_log) {
    vfprintf(g_log, fmt, ap2);
    fputc('\n', g_log);
    fflush(g_log);
  }
  va_end(ap2);
  va_end(ap);
}

void fail(const std::string& msg) { throw Error(msg); }

std::vector<std::string> split_ws(const std::string& s) {
  std::vector<std::string> out;
  size_t i = 0, n = s.size();
  while (i < n) {
    while (i < n && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    if (i >= n) break;
    size_t j = i;
    while (j < n && !std::isspace(static_cast<unsigned char>(s[j]))) ++j;
    out.emplace_back(s.substr(i, j - i));
    i = j;
  }
  return out;
}

std::vector<std::string> split_char(const std::string& s, char c) {
  std::vector<std::string> out;
  size_t start = 0;
  while (true) {
    size_t pos = s.find(c, start);
    if (pos == std::string::npos) {
      out.emplace_back(s.substr(start));
      break;
    }
    out.emplace_back(s.substr(start, pos - start));
    start = pos + 1;
  }
  return out;
}

std::string trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

bool starts_with(const std::string& s, const std::string& p) {
  return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

bool ends_with(const std::string& s, const std::string& p) {
  return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

std::string to_lower(std::string s) {
  for (auto& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return s;
}

std::string norm_chr(const std::string& chr) {
  std::string c = to_lower(trim(chr));
  if (starts_with(c, "chr")) c = c.substr(3);
  size_t z = 0;
  while (z + 1 < c.size() && c[z] == '0') ++z;
  c = c.substr(z);
  if (c == "23" || c == "x") return "X";
  if (c == "24" || c == "y") return "Y";
  if (c == "25" || c == "xy" || c == "par" || c == "par1" || c == "par2") return "XY";
  if (c == "26" || c == "m" || c == "mt") return "MT";
  return c;
}

bool is_missing_token(const std::string& s) {
  if (s.empty() || s == "." ) return true;
  std::string l = to_lower(s);
  return l == "na" || l == "nan" || l == "-nan";
}

bool parse_double(const std::string& s, double& out) {
  if (is_missing_token(s)) return false;
  char* end = nullptr;
  out = std::strtod(s.c_str(), &end);
  return end && *end == '\0' && end != s.c_str();
}

LineReader::LineReader(const std::string& path) : path_(path), buf_(1 << 20) {
  f_ = gzopen(path.c_str(), "rb");
  if (!f_) fail("cannot open file: " + path);
  gzbuffer(f_, 1 << 20);
}

LineReader::~LineReader() {
  if (f_) gzclose(f_);
}

bool LineReader::next(std::string& line) {
  line.clear();
  while (true) {
    char* r = gzgets(f_, buf_.data(), static_cast<int>(buf_.size()));
    if (!r) {
      if (line.empty()) return false;
      break;
    }
    size_t len = std::strlen(r);
    line.append(r, len);
    if (len > 0 && r[len - 1] == '\n') break;
    if (gzeof(f_)) break;
  }
  while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
  ++line_no_;
  return true;
}

TsvWriter::TsvWriter(const std::string& path) : path_(path) {
  f_ = fopen(path.c_str(), "w");
  if (!f_) fail("cannot write file: " + path);
  setvbuf(f_, nullptr, _IOFBF, 1 << 20);
}

TsvWriter::~TsvWriter() {
  if (f_) fclose(f_);
}

void TsvWriter::write(const std::string& s) { fwrite(s.data(), 1, s.size(), f_); }
void TsvWriter::flush() { fflush(f_); }

std::string fmt_g(double v, int prec) {
  if (!std::isfinite(v)) return "NA";
  char b[64];
  snprintf(b, sizeof(b), "%.*g", prec, v);
  return b;
}

double wall_seconds() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

}  // namespace pg
