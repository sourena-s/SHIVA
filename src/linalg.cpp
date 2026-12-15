#include "linalg.hpp"

#include <algorithm>
#include <cmath>

#include "util.hpp"

extern "C" {
void dgemm_(const char* ta, const char* tb, const int* m, const int* n, const int* k,
            const double* alpha, const double* A, const int* lda, const double* B,
            const int* ldb, const double* beta, double* C, const int* ldc);
void dgemv_(const char* t, const int* m, const int* n, const double* alpha, const double* A,
            const int* lda, const double* x, const int* incx, const double* beta, double* y,
            const int* incy);
void dpotrf_(const char* uplo, const int* n, double* A, const int* lda, int* info);
void dpotrs_(const char* uplo, const int* n, const int* nrhs, const double* A, const int* lda,
             double* B, const int* ldb, int* info);
void dpotri_(const char* uplo, const int* n, double* A, const int* lda, int* info);
void dsyevd_(const char* jobz, const char* uplo, const int* n, double* A, const int* lda,
             double* w, double* work, const int* lwork, int* iwork, const int* liwork,
             int* info);
}

namespace pg {

void dgemm(bool ta, bool tb, int m, int n, int k, double alpha, const double* A, int lda,
           const double* B, int ldb, double beta, double* C, int ldc) {
  if (m == 0 || n == 0) return;
  if (k == 0) {
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < m; ++i) C[i + static_cast<size_t>(j) * ldc] *= beta;
    return;
  }
  const char a = ta ? 'T' : 'N', b = tb ? 'T' : 'N';
  dgemm_(&a, &b, &m, &n, &k, &alpha, A, &lda, B, &ldb, &beta, C, &ldc);
}

Mat matmul(const Mat& A, const Mat& B, bool ta, bool tb) {
  const size_t m = ta ? A.c : A.r;
  const size_t k = ta ? A.r : A.c;
  const size_t kb = tb ? B.c : B.r;
  const size_t n = tb ? B.r : B.c;
  if (k != kb) fail("matmul: dimension mismatch");
  Mat C(m, n);
  dgemm(ta, tb, static_cast<int>(m), static_cast<int>(n), static_cast<int>(k), 1.0, A.data(),
        static_cast<int>(std::max<size_t>(1, A.r)), B.data(),
        static_cast<int>(std::max<size_t>(1, B.r)), 0.0, C.data(),
        static_cast<int>(std::max<size_t>(1, m)));
  return C;
}

Vec matvec(const Mat& A, const Vec& x, bool ta) {
  const int m = static_cast<int>(A.r), n = static_cast<int>(A.c);
  Vec y(ta ? A.c : A.r, 0.0);
  if (A.r == 0 || A.c == 0) return y;
  const char t = ta ? 'T' : 'N';
  const double one = 1.0, zero = 0.0;
  const int inc = 1;
  dgemv_(&t, &m, &n, &one, A.data(), &m, x.data(), &inc, &zero, y.data(), &inc);
  return y;
}

double dot(const double* a, const double* b, size_t n) {
  double s = 0.0;
  for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

bool cholesky(Mat& A) {
  if (A.r != A.c) fail("cholesky: not square");
  if (A.r == 0) return true;
  int n = static_cast<int>(A.r), info = 0;
  const char u = 'L';
  dpotrf_(&u, &n, A.data(), &n, &info);
  if (info != 0) return false;
  for (size_t j = 1; j < A.c; ++j)
    for (size_t i = 0; i < j; ++i) A(i, j) = 0.0;
  return true;
}

bool cholesky_full_rank(Mat& A, const Vec& before) {
  if (!cholesky(A)) return false;
  for (size_t i = 0; i < A.r; ++i)
    if (!(A(i, i) * A(i, i) > 1e-10 * before[i])) return false;
  return true;
}

void chol_solve(const Mat& L, Mat& B) {
  if (L.r == 0 || B.c == 0) return;
  int n = static_cast<int>(L.r), nrhs = static_cast<int>(B.c), info = 0;
  const char u = 'L';
  dpotrs_(&u, &n, &nrhs, L.data(), &n, B.data(), &n, &info);
  if (info != 0) fail("chol_solve failed");
}

void chol_solve(const Mat& L, Vec& b) {
  if (L.r == 0) return;
  int n = static_cast<int>(L.r), nrhs = 1, info = 0;
  const char u = 'L';
  dpotrs_(&u, &n, &nrhs, L.data(), &n, b.data(), &n, &info);
  if (info != 0) fail("chol_solve failed");
}

double chol_logdet(const Mat& L) {
  double s = 0.0;
  for (size_t i = 0; i < L.r; ++i) s += std::log(L(i, i));
  return 2.0 * s;
}

void symmetrize_from_lower(Mat& A) {
  for (size_t j = 0; j < A.c; ++j)
    for (size_t i = 0; i < j; ++i) A(i, j) = A(j, i);
}

bool spd_inverse(Mat& A) {
  if (A.r == 0) return true;
  int n = static_cast<int>(A.r), info = 0;
  const char u = 'L';
  dpotrf_(&u, &n, A.data(), &n, &info);
  if (info != 0) return false;
  dpotri_(&u, &n, A.data(), &n, &info);
  if (info != 0) return false;
  symmetrize_from_lower(A);
  return true;
}

void sym_eig(const Mat& A, Vec& vals, Mat& V) {
  int n = static_cast<int>(A.r), info = 0;
  V = A;
  vals.assign(A.r, 0.0);
  if (n == 0) return;
  const char jobz = 'V', u = 'L';
  int lwork = -1, liwork = -1, iwq = 0;
  double wq = 0.0;
  dsyevd_(&jobz, &u, &n, V.data(), &n, vals.data(), &wq, &lwork, &iwq, &liwork, &info);
  lwork = static_cast<int>(wq) + 1;
  liwork = iwq + 1;
  std::vector<double> work(lwork);
  std::vector<int> iwork(liwork);
  dsyevd_(&jobz, &u, &n, V.data(), &n, vals.data(), work.data(), &lwork, iwork.data(), &liwork,
          &info);
  if (info != 0) fail("eigen decomposition failed");
}

Vec sym_eigvals(const Mat& A) {
  int n = static_cast<int>(A.r), info = 0;
  Mat W = A;
  Vec vals(A.r, 0.0);
  if (n == 0) return vals;
  const char jobz = 'N', u = 'L';
  int lwork = -1, liwork = -1, iwq = 0;
  double wq = 0.0;
  dsyevd_(&jobz, &u, &n, W.data(), &n, vals.data(), &wq, &lwork, &iwq, &liwork, &info);
  lwork = static_cast<int>(wq) + 1;
  liwork = iwq + 1;
  std::vector<double> work(lwork);
  std::vector<int> iwork(liwork);
  dsyevd_(&jobz, &u, &n, W.data(), &n, vals.data(), work.data(), &lwork, iwork.data(), &liwork,
          &info);
  if (info != 0) fail("eigenvalue computation failed");
  return vals;
}

int sym_pinv(Mat& A, double tol) {
  Vec w;
  Mat V;
  sym_eig(A, w, V);
  const size_t n = A.r;
  double wmax = 0.0;
  for (double x : w) wmax = std::max(wmax, std::fabs(x));
  int rank = 0;
  Mat out(n, n);
  for (size_t k = 0; k < n; ++k) {
    if (w[k] <= tol * wmax || w[k] <= 0) continue;
    ++rank;
    const double inv = 1.0 / w[k];
    for (size_t j = 0; j < n; ++j)
      for (size_t i = 0; i < n; ++i) out(i, j) += V(i, k) * V(j, k) * inv;
  }
  A = out;
  return rank;
}

}  // namespace pg
