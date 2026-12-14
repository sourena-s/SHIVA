#pragma once
// Compute backend: dense matrix storage, GEMM and genotype-moment
// construction, either on the host (BLAS + OpenMP) or on an NVIDIA GPU
// (cuBLAS + CUDA kernels). All matrices are column-major doubles.
#include <array>
#include <memory>
#include <string>
#include <vector>

#include "genosource.hpp"

namespace pg {

struct DMat {
  double* p = nullptr;
  size_t r = 0, c = 0, ld = 0;
  bool owner = false;
};

// Sub-block view (no copy).
DMat dsub(const DMat& m, size_t r0, size_t nr, size_t c0, size_t nc);

// How per-sample genotype moments are built from probabilities.
// For state s in {0,1,2} copies of allele B, the encoded vector is
// x(s) = enc[s][0..k0-1], optionally followed by enc[s][..] * E_i (interaction).
// Per variant the output has ncol() columns:
//   k means E[x_a], then T = k(k+1)/2 second moments E[x_a x_b] (a<=b),
//   then T products E[x_a] E[x_b].
struct MomentSpec {
  int k0 = 1;
  double enc[3][2] = {{0, 0}, {1, 0}, {2, 0}};
  const double* E = nullptr;  // length N, interaction variable (null = none)
  // Per-variant replacement probabilities for missing samples (empty = zeros).
  const std::vector<std::array<float, 3>>* fill = nullptr;
  int k() const { return E ? 2 * k0 : k0; }
  int tri() const { return k() * (k() + 1) / 2; }
  int ncol() const { return k() + 2 * tri(); }
};

class Backend {
 public:
  virtual ~Backend() = default;
  virtual bool gpu() const = 0;
  virtual std::string name() const = 0;
  virtual DMat alloc(size_t r, size_t c) = 0;
  virtual void release(DMat& m) = 0;
  // Copy a full host matrix (leading dimension = dst.r) into dst.
  virtual void upload(DMat& dst, const double* src) = 0;
  virtual void download(const DMat& src, double* dst) = 0;
  // C = alpha * op(A) * op(B) + beta * C
  virtual void gemm(bool ta, bool tb, double alpha, const DMat& A, const DMat& B, double beta,
                    DMat& C) = 0;
  // Build moment columns for variants [v0, v0+nv) of blk into out (N x nv*ncol).
  virtual void build_moments(const ProbBlock& blk, size_t v0, size_t nv, const MomentSpec& spec,
                             DMat& out) = 0;
  // dst = diag(w) * src, with w a host vector of length src.r.
  virtual void row_scale(const DMat& src, const double* w, DMat& dst) = 0;
  // dst = src .* src (elementwise square)
  virtual void square(const DMat& src, DMat& dst) = 0;
  virtual void sync() {}
};

std::unique_ptr<Backend> make_backend(const std::string& device);

// RAII holder for a backend matrix.
class DBuf {
 public:
  DBuf() = default;
  DBuf(Backend* be, size_t r, size_t c) : be_(be), m_(be->alloc(r, c)) {}
  ~DBuf() {
    if (be_) be_->release(m_);
  }
  DBuf(const DBuf&) = delete;
  DBuf& operator=(const DBuf&) = delete;
  DBuf(DBuf&& o) noexcept : be_(o.be_), m_(o.m_) {
    o.be_ = nullptr;
    o.m_ = DMat{};
  }
  DBuf& operator=(DBuf&& o) noexcept {
    if (this != &o) {
      if (be_) be_->release(m_);
      be_ = o.be_;
      m_ = o.m_;
      o.be_ = nullptr;
      o.m_ = DMat{};
    }
    return *this;
  }
  DMat& m() { return m_; }
  const DMat& m() const { return m_; }
  bool empty() const { return m_.p == nullptr; }

 private:
  Backend* be_ = nullptr;
  DMat m_;
};

// Host-side helper used by the CPU backend and for small fallbacks.
void build_moments_host(const ProbBlock& blk, size_t v0, size_t nv, const MomentSpec& spec,
                        double* out, size_t ld);

}  // namespace pg
