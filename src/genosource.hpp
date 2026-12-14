#pragma once
// Common interface for genotype inputs (BGEN, GEN, PLINK .bed).
// Every source delivers, per biallelic variant and analysed sample, the
// probabilities of carrying 0, 1 or 2 copies of the SECOND allele
// (BGEN/GEN allele B, PLINK A2), plus a missing flag.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace pg {

struct VariantInfo {
  std::string chrom, id, rsid, a1, a2;
  uint32_t pos = 0;
  const std::string& name() const { return rsid.empty() || rsid == "." ? id : rsid; }
};

// A chunk of variants, probabilities stored structure-of-arrays:
// p[(v * 3 + g) * N + i] = P(sample i has g copies of the tested allele at variant v)
// (the file's second allele unless --ref-last; info.a2 always names the tested allele).
struct ProbBlock {
  size_t N = 0, nvar = 0;
  std::vector<VariantInfo> info;
  std::vector<float> p;
  std::vector<uint8_t> miss;  // miss[v * N + i]
  std::vector<int> nmiss;     // per variant
  float* probs(size_t v) { return p.data() + v * 3 * N; }
  const float* probs(size_t v) const { return p.data() + v * 3 * N; }
  uint8_t* missing(size_t v) { return miss.data() + v * N; }
  const uint8_t* missing(size_t v) const { return miss.data() + v * N; }
  void reserve(size_t n_samples, size_t max_var);
};

struct RawVariant {
  VariantInfo info;
  std::vector<uint8_t> bytes;
  uint32_t ulen = 0;   // uncompressed length when known
  std::string text;    // for text formats
  bool skip = false;   // e.g. multi-allelic
};

class GenoSource {
 public:
  virtual ~GenoSource() = default;
  const std::vector<std::string>& sample_iids() const { return iid_; }
  const std::vector<std::string>& sample_fids() const { return fid_; }
  size_t num_file_samples() const { return iid_.size(); }
  // Replaces the sample IDs (same order), e.g. after "FID_IID" labels embedded in
  // a BGEN file have been resolved against the phenotype file.
  void rename_samples(std::vector<std::string> fid, std::vector<std::string> iid);
  // Total variant count if known up front, else 0.
  virtual size_t num_variants() const = 0;
  virtual std::string describe() const = 0;

  // map[file_sample] = analysis index (or -1 to drop); n = number analysed.
  void set_sample_map(const std::vector<int>& map, size_t n);
  // sex per analysis sample: 1 male, 2 female, 0 unknown (used for haploid coding).
  void set_haploid_dosage(int d) { haploid_dosage_ = d; }
  // By default the tested allele is the file's second allele (BGEN/GEN allele B,
  // PLINK A2), i.e. the first allele is the reference. With ref_last the first
  // allele is tested instead (REGENIE's default, PLINK's A1); the alleles are then
  // swapped in the variant information so that "allele 2" is always the tested one.
  void set_ref_last(bool v) { ref_last_ = v; }

  // Reads the next variant's raw record. Returns false at end of file.
  virtual bool next_raw(RawVariant& rv) = 0;
  // Decodes a raw record into probabilities for analysed samples. Thread-safe.
  virtual void decode(const RawVariant& rv, float* p0, float* p1, float* p2,
                      uint8_t* miss) const = 0;
  virtual void rewind() = 0;

  // Reads and decodes up to max_var biallelic variants into blk. Returns count.
  size_t read_chunk(size_t max_var, ProbBlock& blk);
  size_t n_analysed() const { return n_analysed_; }
  size_t skipped_multiallelic() const { return skipped_; }

 protected:
  // Stores one decoded haploid/diploid sample probability triple.
  void put_diploid(int file_idx, double pAA, double pAB, double pBB, float* p0, float* p1,
                   float* p2, uint8_t* miss) const;
  void put_haploid(int file_idx, double pA, double pB, float* p0, float* p1, float* p2,
                   uint8_t* miss) const;
  void put_missing(int file_idx, float* p0, float* p1, float* p2, uint8_t* miss) const;

  std::vector<std::string> iid_, fid_;
  std::vector<int> map_;
  size_t n_analysed_ = 0;
  int haploid_dosage_ = 2;
  bool ref_last_ = false;
  size_t skipped_ = 0;
};

std::unique_ptr<GenoSource> open_bgen(const std::string& path, const std::string& sample_path);
std::unique_ptr<GenoSource> open_gen(const std::string& path, const std::string& sample_path,
                                     const std::string& chrom);
std::unique_ptr<GenoSource> open_bed(const std::string& prefix);

}  // namespace pg
