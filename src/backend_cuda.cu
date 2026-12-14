// NVIDIA GPU backend: cuBLAS GEMM and a moment-building kernel that turns
// genotype probabilities (float, uploaded once per chunk) into the per-sample
// moment columns consumed by the batched association statistics.
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <string>

#include "backend.hpp"
#include "util.hpp"

namespace pg {

#define CUDA_OK(x)                                                                   \
  do {                                                                               \
    cudaError_t e_ = (x);                                                            \
    if (e_ != cudaSuccess) fail(std::string("CUDA error: ") + cudaGetErrorString(e_)); \
  } while (0)
#define CUBLAS_OK(x)                                                    \
  do {                                                                  \
    cublasStatus_t s_ = (x);                                            \
    if (s_ != CUBLAS_STATUS_SUCCESS) fail("cuBLAS error " + std::to_string(int(s_))); \
  } while (0)

static const size_t kMaxGridY = 32768;

int cuda_device_count() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
  return n;
}

struct MomentParams {
  int k0, k, T, nc;
  double enc[3][2];
};

__global__ void moments_kernel(const float* __restrict__ probs, const uint8_t* __restrict__ miss,
                               const float* __restrict__ fill, const double* __restrict__ E,
                               size_t N, size_t nv, MomentParams P, double* __restrict__ out,
                               size_t ld) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  const size_t v = blockIdx.y;
  if (i >= N || v >= nv) return;
  const float* p = probs + v * 3 * N;
  double ps[3];
  if (miss[v * N + i]) {
    ps[0] = fill ? fill[3 * v] : 0.0;
    ps[1] = fill ? fill[3 * v + 1] : 0.0;
    ps[2] = fill ? fill[3 * v + 2] : 0.0;
  } else {
    ps[0] = p[i];
    ps[1] = p[N + i];
    ps[2] = p[2 * N + i];
  }
  const double e = E ? E[i] : 0.0;
  double m[4] = {0, 0, 0, 0}, s2[10];
  for (int t = 0; t < 10; ++t) s2[t] = 0.0;
  for (int s = 0; s < 3; ++s) {
    double x[4];
    for (int a = 0; a < P.k0; ++a) {
      x[a] = P.enc[s][a];
      if (E) x[P.k0 + a] = P.enc[s][a] * e;
    }
    int t = 0;
    for (int a = 0; a < P.k; ++a) {
      m[a] += ps[s] * x[a];
      for (int b = a; b < P.k; ++b) s2[t++] += ps[s] * x[a] * x[b];
    }
  }
  double* base = out + v * P.nc * ld;
  int t = 0;
  for (int a = 0; a < P.k; ++a) base[a * ld + i] = m[a];
  for (int a = 0; a < P.k; ++a)
    for (int b = a; b < P.k; ++b, ++t) {
      base[(P.k + t) * ld + i] = s2[t];
      base[(P.k + P.T + t) * ld + i] = m[a] * m[b];
    }
}

__global__ void row_scale_kernel(const double* __restrict__ src, size_t lds,
                                 const double* __restrict__ w, double* __restrict__ dst,
                                 size_t ldd, size_t r, size_t c) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  const size_t j = blockIdx.y;
  if (i < r && j < c) dst[i + j * ldd] = w[i] * src[i + j * lds];
}

__global__ void square_kernel(const double* __restrict__ src, size_t lds, double* __restrict__ dst,
                              size_t ldd, size_t r, size_t c) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  const size_t j = blockIdx.y;
  if (i < r && j < c) {
    const double x = src[i + j * lds];
    dst[i + j * ldd] = x * x;
  }
}

namespace {

class CudaBackend : public Backend {
 public:
  CudaBackend() {
    CUDA_OK(cudaSetDevice(0));
    CUBLAS_OK(cublasCreate(&h_));
    cudaDeviceProp prop;
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    name_ = std::string("GPU ") + prop.name + " (cuBLAS)";
  }
  ~CudaBackend() override {
    cudaFree(dprobs_);
    cudaFree(dmiss_);
    cudaFree(dfill_);
    cudaFree(dE_);
    cudaFree(dw_);
    cublasDestroy(h_);
  }
  bool gpu() const override { return true; }
  std::string name() const override { return name_; }

  DMat alloc(size_t r, size_t c) override {
    DMat m;
    m.r = r;
    m.c = c;
    m.ld = r ? r : 1;
    CUDA_OK(cudaMalloc(&m.p, std::max<size_t>(1, r * c) * sizeof(double)));
    m.owner = true;
    return m;
  }
  void release(DMat& m) override {
    if (m.owner && m.p) cudaFree(m.p);
    m = DMat{};
  }
  void upload(DMat& dst, const double* src) override {
    if (dst.r == 0 || dst.c == 0) return;
    CUDA_OK(cudaMemcpy2D(dst.p, dst.ld * sizeof(double), src, dst.r * sizeof(double),
                         dst.r * sizeof(double), dst.c, cudaMemcpyHostToDevice));
  }
  void download(const DMat& src, double* dst) override {
    if (src.r == 0 || src.c == 0) return;
    CUDA_OK(cudaMemcpy2D(dst, src.r * sizeof(double), src.p, src.ld * sizeof(double),
                         src.r * sizeof(double), src.c, cudaMemcpyDeviceToHost));
  }
  void gemm(bool ta, bool tb, double alpha, const DMat& A, const DMat& B, double beta,
            DMat& C) override {
    const int m = static_cast<int>(ta ? A.c : A.r), k = static_cast<int>(ta ? A.r : A.c);
    const int n = static_cast<int>(tb ? B.r : B.c);
    if (C.r != static_cast<size_t>(m) || C.c != static_cast<size_t>(n))
      fail("internal: gemm shape mismatch");
    if (m == 0 || n == 0) return;
    CUBLAS_OK(cublasDgemm(h_, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n,
                          k, &alpha, A.p, static_cast<int>(A.ld), B.p, static_cast<int>(B.ld),
                          &beta, C.p, static_cast<int>(C.ld)));
  }
  void build_moments(const ProbBlock& blk, size_t v0, size_t nv, const MomentSpec& spec,
                     DMat& out) override {
    const size_t N = blk.N;
    if (out.r != N || out.c < nv * spec.ncol()) fail("internal: moment buffer too small");
    grow(reinterpret_cast<void**>(&dprobs_), cap_probs_, nv * 3 * N * sizeof(float));
    grow(reinterpret_cast<void**>(&dmiss_), cap_miss_, nv * N);
    CUDA_OK(cudaMemcpy(dprobs_, blk.probs(v0), nv * 3 * N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(dmiss_, blk.missing(v0), nv * N, cudaMemcpyHostToDevice));
    float* dfill = nullptr;
    if (spec.fill) {
      std::vector<float> f(3 * nv);
      for (size_t v = 0; v < nv; ++v)
        for (int s = 0; s < 3; ++s) f[3 * v + s] = (*spec.fill)[v0 + v][s];
      grow(reinterpret_cast<void**>(&dfill_), cap_fill_, f.size() * sizeof(float));
      CUDA_OK(cudaMemcpy(dfill_, f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice));
      dfill = dfill_;
    }
    double* dE = nullptr;
    if (spec.E) {
      if (spec.E != hostE_ || N != nE_) {
        grow(reinterpret_cast<void**>(&dE_), cap_E_, N * sizeof(double));
        CUDA_OK(cudaMemcpy(dE_, spec.E, N * sizeof(double), cudaMemcpyHostToDevice));
        hostE_ = spec.E;
        nE_ = N;
      }
      dE = dE_;
    }
    MomentParams P;
    P.k0 = spec.k0;
    P.k = spec.k();
    P.T = spec.tri();
    P.nc = spec.ncol();
    std::memcpy(P.enc, spec.enc, sizeof(P.enc));
    // A grid dimension is limited to 65535 blocks, so launch in slices of variants.
    dim3 block(256);
    for (size_t s0 = 0; s0 < nv; s0 += kMaxGridY) {
      const size_t ns = std::min(kMaxGridY, nv - s0);
      dim3 grid(static_cast<unsigned>((N + 255) / 256), static_cast<unsigned>(ns));
      moments_kernel<<<grid, block>>>(dprobs_ + s0 * 3 * N, dmiss_ + s0 * N,
                                      dfill ? dfill + 3 * s0 : nullptr, dE, N, ns, P,
                                      out.p + s0 * P.nc * out.ld, out.ld);
      CUDA_OK(cudaGetLastError());
    }
  }
  void row_scale(const DMat& src, const double* w, DMat& dst) override {
    if (dst.r != src.r || dst.c != src.c) fail("internal: row_scale shape mismatch");
    grow(reinterpret_cast<void**>(&dw_), cap_w_, src.r * sizeof(double));
    CUDA_OK(cudaMemcpy(dw_, w, src.r * sizeof(double), cudaMemcpyHostToDevice));
    for (size_t c0 = 0; c0 < src.c; c0 += kMaxGridY) {
      const size_t ncol = std::min(kMaxGridY, src.c - c0);
      dim3 grid(static_cast<unsigned>((src.r + 255) / 256), static_cast<unsigned>(ncol));
      row_scale_kernel<<<grid, 256>>>(src.p + c0 * src.ld, src.ld, dw_, dst.p + c0 * dst.ld, dst.ld,
                                      src.r, ncol);
      CUDA_OK(cudaGetLastError());
    }
  }
  void square(const DMat& src, DMat& dst) override {
    if (dst.r != src.r || dst.c != src.c) fail("internal: square shape mismatch");
    for (size_t c0 = 0; c0 < src.c; c0 += kMaxGridY) {
      const size_t ncol = std::min(kMaxGridY, src.c - c0);
      dim3 grid(static_cast<unsigned>((src.r + 255) / 256), static_cast<unsigned>(ncol));
      square_kernel<<<grid, 256>>>(src.p + c0 * src.ld, src.ld, dst.p + c0 * dst.ld, dst.ld, src.r,
                                   ncol);
      CUDA_OK(cudaGetLastError());
    }
  }
  void sync() override { CUDA_OK(cudaDeviceSynchronize()); }

 private:
  static void grow(void** p, size_t& cap, size_t need) {
    if (need <= cap) return;
    if (*p) cudaFree(*p);
    CUDA_OK(cudaMalloc(p, need));
    cap = need;
  }
  cublasHandle_t h_{};
  std::string name_;
  float* dprobs_ = nullptr;
  uint8_t* dmiss_ = nullptr;
  float* dfill_ = nullptr;
  double* dE_ = nullptr;
  double* dw_ = nullptr;
  size_t cap_probs_ = 0, cap_miss_ = 0, cap_fill_ = 0, cap_E_ = 0, nE_ = 0, cap_w_ = 0;
  const double* hostE_ = nullptr;
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend() { return std::make_unique<CudaBackend>(); }

}  // namespace pg
