#include "backend.hpp"

#include <cstring>

#include "linalg.hpp"
#include "util.hpp"

namespace pg {

#ifdef PG_HAVE_CUDA
std::unique_ptr<Backend> make_cuda_backend();  // backend_cuda.cu
int cuda_device_count();
#endif

DMat dsub(const DMat& m, size_t r0, size_t nr, size_t c0, size_t nc) {
  if (r0 + nr > m.r || c0 + nc > m.c) fail("internal: sub-matrix out of range");
  DMat s;
  s.p = m.p + r0 + c0 * m.ld;
  s.r = nr;
  s.c = nc;
  s.ld = m.ld;
  s.owner = false;
  return s;
}

void build_moments_host(const ProbBlock& blk, size_t v0, size_t nv, const MomentSpec& spec,
                        double* out, size_t ld) {
  const size_t N = blk.N;
  const int k0 = spec.k0, k = spec.k(), T = spec.tri(), nc = spec.ncol();
#pragma omp parallel for schedule(static)
  for (long vv = 0; vv < static_cast<long>(nv); ++vv) {
    const size_t v = v0 + vv;
    const float* p = blk.probs(v);
    const uint8_t* ms = blk.missing(v);
    double* base = out + static_cast<size_t>(vv) * nc * ld;
    float fill[3] = {0, 0, 0};
    if (spec.fill) {
      const auto& f = (*spec.fill)[v];
      fill[0] = f[0];
      fill[1] = f[1];
      fill[2] = f[2];
    }
    for (size_t i = 0; i < N; ++i) {
      double ps[3];
      if (ms[i]) {
        ps[0] = fill[0];
        ps[1] = fill[1];
        ps[2] = fill[2];
      } else {
        ps[0] = p[i];
        ps[1] = p[N + i];
        ps[2] = p[2 * N + i];
      }
      const double e = spec.E ? spec.E[i] : 0.0;
      double m[4] = {0, 0, 0, 0}, s2[10] = {0};
      for (int s = 0; s < 3; ++s) {
        double x[4];
        for (int a = 0; a < k0; ++a) {
          x[a] = spec.enc[s][a];
          if (spec.E) x[k0 + a] = spec.enc[s][a] * e;
        }
        int t = 0;
        for (int a = 0; a < k; ++a) {
          m[a] += ps[s] * x[a];
          for (int b = a; b < k; ++b) s2[t++] += ps[s] * x[a] * x[b];
        }
      }
      int t = 0;
      for (int a = 0; a < k; ++a) base[a * ld + i] = m[a];
      for (int a = 0; a < k; ++a)
        for (int b = a; b < k; ++b, ++t) {
          base[(k + t) * ld + i] = s2[t];
          base[(k + T + t) * ld + i] = m[a] * m[b];
        }
    }
  }
}

namespace {

class CpuBackend : public Backend {
 public:
  bool gpu() const override { return false; }
  std::string name() const override { return "CPU (BLAS + OpenMP)"; }
  DMat alloc(size_t r, size_t c) override {
    DMat m;
    m.r = r;
    m.c = c;
    m.ld = r ? r : 1;
    m.p = new double[std::max<size_t>(1, r * c)];
    m.owner = true;
    return m;
  }
  void release(DMat& m) override {
    if (m.owner) delete[] m.p;
    m = DMat{};
  }
  void upload(DMat& dst, const double* src) override {
    if (dst.r == 0) return;
    for (size_t j = 0; j < dst.c; ++j) std::memcpy(dst.p + j * dst.ld, src + j * dst.r, dst.r * sizeof(double));
  }
  void download(const DMat& src, double* dst) override {
    if (src.r == 0) return;
    for (size_t j = 0; j < src.c; ++j) std::memcpy(dst + j * src.r, src.p + j * src.ld, src.r * sizeof(double));
  }
  void gemm(bool ta, bool tb, double alpha, const DMat& A, const DMat& B, double beta,
            DMat& C) override {
    const size_t m = ta ? A.c : A.r, k = ta ? A.r : A.c, n = tb ? B.r : B.c;
    if (C.r != m || C.c != n || (tb ? B.c : B.r) != k) fail("internal: gemm shape mismatch");
    dgemm(ta, tb, static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), alpha, A.p,
          static_cast<int>(A.ld), B.p, static_cast<int>(B.ld), beta, C.p, static_cast<int>(C.ld));
  }
  void build_moments(const ProbBlock& blk, size_t v0, size_t nv, const MomentSpec& spec,
                     DMat& out) override {
    if (out.r != blk.N || out.c < nv * spec.ncol()) fail("internal: moment buffer too small");
    build_moments_host(blk, v0, nv, spec, out.p, out.ld);
  }
  void row_scale(const DMat& src, const double* w, DMat& dst) override {
    if (dst.r != src.r || dst.c != src.c) fail("internal: row_scale shape mismatch");
#pragma omp parallel for schedule(static)
    for (long j = 0; j < static_cast<long>(src.c); ++j)
      for (size_t i = 0; i < src.r; ++i) dst.p[i + j * dst.ld] = w[i] * src.p[i + j * src.ld];
  }
  void square(const DMat& src, DMat& dst) override {
    if (dst.r != src.r || dst.c != src.c) fail("internal: square shape mismatch");
#pragma omp parallel for schedule(static)
    for (long j = 0; j < static_cast<long>(src.c); ++j)
      for (size_t i = 0; i < src.r; ++i) {
        const double x = src.p[i + j * src.ld];
        dst.p[i + j * dst.ld] = x * x;
      }
  }
};

}  // namespace

std::unique_ptr<Backend> make_backend(const std::string& device) {
#ifdef PG_HAVE_CUDA
  if (device != "cpu") {
    if (cuda_device_count() > 0) return make_cuda_backend();
    if (device == "gpu") fail("--device gpu requested but no CUDA device is available");
  }
#else
  if (device == "gpu") fail("--device gpu requested but this build has no CUDA support (rebuild with -DPG_CUDA=ON)");
#endif
  return std::make_unique<CpuBackend>();
}

}  // namespace pg
