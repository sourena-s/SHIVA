#include "genosource.hpp"

#include <algorithm>

#include "util.hpp"

namespace pg {

void ProbBlock::reserve(size_t n_samples, size_t max_var) {
  N = n_samples;
  p.resize(max_var * 3 * n_samples);
  miss.resize(max_var * n_samples);
  nmiss.resize(max_var);
  info.resize(max_var);
}

void GenoSource::rename_samples(std::vector<std::string> fid, std::vector<std::string> iid) {
  if (fid.size() != iid_.size() || iid.size() != iid_.size())
    fail("internal: rename_samples size mismatch");
  fid_ = std::move(fid);
  iid_ = std::move(iid);
}

void GenoSource::set_sample_map(const std::vector<int>& map, size_t n) {
  if (map.size() != iid_.size()) fail("sample map size does not match genotype file");
  map_ = map;
  n_analysed_ = n;
}

void GenoSource::put_diploid(int file_idx, double pAA, double pAB, double pBB, float* p0,
                             float* p1, float* p2, uint8_t* miss) const {
  const int a = map_[file_idx];
  if (a < 0) return;
  const double s = pAA + pAB + pBB;
  if (!(s > 0.0)) {
    put_missing(file_idx, p0, p1, p2, miss);
    return;
  }
  if (ref_last_) std::swap(pAA, pBB);  // count the first allele instead of the second
  // Renormalise (BGEN rounding can leave sums slightly off 1).
  p0[a] = static_cast<float>(pAA / s);
  p1[a] = static_cast<float>(pAB / s);
  p2[a] = static_cast<float>(pBB / s);
  miss[a] = 0;
}

void GenoSource::put_haploid(int file_idx, double pA, double pB, float* p0, float* p1, float* p2,
                             uint8_t* miss) const {
  // A hemizygous call of the counted allele has dosage 1 or 2 (--haploid-dosage).
  // put_diploid applies --ref-last, so with dosage 1 the pair is pre-swapped here to
  // end up as (P(0 copies), P(1 copy), 0) of the counted allele.
  if (haploid_dosage_ == 1) {
    if (ref_last_)
      put_diploid(file_idx, 0.0, pA, pB, p0, p1, p2, miss);
    else
      put_diploid(file_idx, pA, pB, 0.0, p0, p1, p2, miss);
  } else {
    put_diploid(file_idx, pA, 0.0, pB, p0, p1, p2, miss);
  }
}

void GenoSource::put_missing(int file_idx, float* p0, float* p1, float* p2, uint8_t* miss) const {
  const int a = map_[file_idx];
  if (a < 0) return;
  p0[a] = p1[a] = p2[a] = 0.0f;
  miss[a] = 1;
}

size_t GenoSource::read_chunk(size_t max_var, ProbBlock& blk) {
  if (map_.empty()) fail("internal: sample map not set");
  std::vector<RawVariant> raws;
  raws.reserve(max_var);
  while (raws.size() < max_var) {
    RawVariant rv;
    if (!next_raw(rv)) break;
    if (rv.skip) {
      ++skipped_;
      continue;
    }
    raws.push_back(std::move(rv));
  }
  const size_t n = raws.size();
  const size_t N = n_analysed_;
  if (blk.N != N || blk.info.size() < n) blk.reserve(N, std::max(max_var, n));
  blk.nvar = n;
  OmpException oe;
#pragma omp parallel for schedule(dynamic, 4)
  for (long v = 0; v < static_cast<long>(n); ++v) {
    oe.run([&] {
      float* pr = blk.probs(v);
      uint8_t* ms = blk.missing(v);
      std::fill(ms, ms + N, 1);
      decode(raws[v], pr, pr + N, pr + 2 * N, ms);
      int nm = 0;
      for (size_t i = 0; i < N; ++i) nm += ms[i];
      blk.nmiss[v] = nm;
      blk.info[v] = std::move(raws[v].info);
      if (ref_last_) std::swap(blk.info[v].a1, blk.info[v].a2);
    });
  }
  oe.rethrow();
  return n;
}

}  // namespace pg
