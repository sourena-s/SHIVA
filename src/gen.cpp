// Oxford GEN reader (.gen or .gen.gz). Accepts the classic 5 leading
// columns (SNPID RSID POS A B) and the 6-column variant with a leading
// chromosome. Each sample has 3 probabilities P(AA) P(AB) P(BB); an all-zero
// triple means missing.
#include <cstdlib>

#include "genosource.hpp"
#include "sample.hpp"
#include "util.hpp"

namespace pg {

namespace {

class GenSource : public GenoSource {
 public:
  GenSource(const std::string& path, const std::string& sample_path, const std::string& chrom)
      : path_(path), chrom_(chrom) {
    if (sample_path.empty()) fail("--gen needs --sample");
    SampleFile sf = SampleFile::read(sample_path);
    fid_ = sf.fid;
    iid_ = sf.iid;
    rewind();
  }
  size_t num_variants() const override { return 0; }
  std::string describe() const override {
    return "GEN " + path_ + " (" + std::to_string(iid_.size()) + " samples)";
  }
  void rewind() override { in_ = std::make_unique<LineReader>(path_); }

  bool next_raw(RawVariant& rv) override {
    std::string line;
    while (in_->next(line)) {
      if (trim(line).empty()) continue;
      // Parse only the leading columns here; the probabilities are decoded later.
      size_t pos = 0;
      std::vector<std::string> head;
      const size_t ncols = count_fields(line);
      const size_t N = iid_.size();
      size_t lead;
      if (ncols == 5 + 3 * N)
        lead = 5;
      else if (ncols == 6 + 3 * N)
        lead = 6;
      else
        fail(path_ + " line " + std::to_string(in_->line_no()) + ": " + std::to_string(ncols) +
             " columns does not match " + std::to_string(N) + " samples");
      for (size_t k = 0; k < lead; ++k) head.push_back(next_field(line, pos));
      size_t o = 0;
      if (lead == 6) {
        rv.info.chrom = head[0];
        o = 1;
      } else {
        rv.info.chrom = chrom_.empty() ? "NA" : chrom_;
      }
      rv.info.id = head[o];
      rv.info.rsid = head[o + 1];
      rv.info.pos = static_cast<uint32_t>(std::strtoul(head[o + 2].c_str(), nullptr, 10));
      rv.info.a1 = head[o + 3];
      rv.info.a2 = head[o + 4];
      rv.text = line.substr(pos);
      rv.skip = false;
      return true;
    }
    return false;
  }

  void decode(const RawVariant& rv, float* p0, float* p1, float* p2,
              uint8_t* miss) const override {
    const char* s = rv.text.c_str();
    char* end = nullptr;
    const size_t N = iid_.size();
    for (size_t i = 0; i < N; ++i) {
      const double a = std::strtod(s, &end);
      s = end;
      const double b = std::strtod(s, &end);
      s = end;
      const double c = std::strtod(s, &end);
      s = end;
      if (a + b + c <= 0.0)
        put_missing(static_cast<int>(i), p0, p1, p2, miss);
      else
        put_diploid(static_cast<int>(i), a, b, c, p0, p1, p2, miss);
    }
  }

 private:
  static size_t count_fields(const std::string& s) {
    size_t n = 0;
    bool in = false;
    for (char ch : s) {
      const bool ws = (ch == ' ' || ch == '\t');
      if (!ws && !in) ++n;
      in = !ws;
    }
    return n;
  }
  static std::string next_field(const std::string& s, size_t& pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t')) ++pos;
    const size_t a = pos;
    while (pos < s.size() && s[pos] != ' ' && s[pos] != '\t') ++pos;
    return s.substr(a, pos - a);
  }

  std::string path_, chrom_;
  std::unique_ptr<LineReader> in_;
};

}  // namespace

std::unique_ptr<GenoSource> open_gen(const std::string& path, const std::string& sample_path,
                                     const std::string& chrom) {
  return std::make_unique<GenSource>(path, sample_path, chrom);
}

}  // namespace pg
