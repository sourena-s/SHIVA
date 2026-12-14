// PLINK 1 binary fileset reader (.bed/.bim/.fam), SNP-major mode.
// Hard calls are delivered as one-hot probabilities over copies of A2
// (the second allele in .bim), matching the BGEN "allele B" convention.
#include <cstdio>

#include "genosource.hpp"
#include "util.hpp"

namespace pg {

namespace {

class BedSource : public GenoSource {
 public:
  explicit BedSource(const std::string& prefix) : prefix_(prefix) {
    {
      LineReader fam(prefix + ".fam");
      std::string line;
      while (fam.next(line)) {
        auto f = split_ws(line);
        if (f.empty()) continue;
        if (f.size() < 2) fail(".fam line has fewer than 2 columns");
        fid_.push_back(f[0]);
        iid_.push_back(f[1]);
      }
    }
    {
      LineReader bim(prefix + ".bim");
      std::string line;
      while (bim.next(line)) {
        auto f = split_ws(line);
        if (f.empty()) continue;
        if (f.size() < 6) fail(".bim line has fewer than 6 columns");
        VariantInfo v;
        v.chrom = f[0];
        v.id = f[1];
        v.rsid = f[1];
        v.pos = static_cast<uint32_t>(std::stoul(f[3]));
        v.a1 = f[4];  // A1
        v.a2 = f[5];  // A2
        bim_.push_back(v);
      }
    }
    f_ = fopen((prefix + ".bed").c_str(), "rb");
    if (!f_) fail("cannot open " + prefix + ".bed");
    unsigned char magic[3];
    if (fread(magic, 1, 3, f_) != 3 || magic[0] != 0x6c || magic[1] != 0x1b || magic[2] != 0x01)
      fail(prefix + ".bed is not a SNP-major PLINK 1 .bed file");
    bytes_per_ = (iid_.size() + 3) / 4;
    rewind();
  }
  ~BedSource() override {
    if (f_) fclose(f_);
  }
  size_t num_variants() const override { return bim_.size(); }
  std::string describe() const override {
    return "PLINK .bed " + prefix_ + " (" + std::to_string(iid_.size()) + " samples, " +
           std::to_string(bim_.size()) + " variants)";
  }
  void rewind() override {
    fseeko(f_, 3, SEEK_SET);
    idx_ = 0;
  }
  bool next_raw(RawVariant& rv) override {
    if (idx_ >= bim_.size()) return false;
    rv.info = bim_[idx_++];
    rv.bytes.resize(bytes_per_);
    if (fread(rv.bytes.data(), 1, bytes_per_, f_) != bytes_per_) fail("truncated .bed file");
    rv.skip = false;
    return true;
  }
  void decode(const RawVariant& rv, float* p0, float* p1, float* p2,
              uint8_t* miss) const override {
    // 2-bit codes: 00 hom A1 (2 copies A1 = 0 copies A2), 01 missing, 10 het, 11 hom A2.
    const size_t N = iid_.size();
    for (size_t i = 0; i < N; ++i) {
      const int code = (rv.bytes[i >> 2] >> ((i & 3) * 2)) & 3;
      const int fi = static_cast<int>(i);
      switch (code) {
        case 0: put_diploid(fi, 1, 0, 0, p0, p1, p2, miss); break;
        case 1: put_missing(fi, p0, p1, p2, miss); break;
        case 2: put_diploid(fi, 0, 1, 0, p0, p1, p2, miss); break;
        default: put_diploid(fi, 0, 0, 1, p0, p1, p2, miss); break;
      }
    }
  }

 private:
  std::string prefix_;
  std::vector<VariantInfo> bim_;
  FILE* f_ = nullptr;
  size_t bytes_per_ = 0, idx_ = 0;
};

}  // namespace

std::unique_ptr<GenoSource> open_bed(const std::string& prefix) {
  return std::make_unique<BedSource>(prefix);
}

}  // namespace pg
