#pragma once
#include <cstdint>
// Small dense linear algebra on column-major double matrices, backed by
// BLAS/LAPACK. Column-major matches both Fortran BLAS and cuBLAS.
#include <cstddef>
#include <vector>

namespace pg {

struct Mat {
  size_t r = 0, c = 0;
  std::vector<double> v;
  Mat() = default;
  Mat(size_t rows, size_t cols, double fill = 0.0) : r(rows), c(cols), v(rows * cols, fill) {}
  double& operator()(size_t i, size_t j) { return v[i + j * r]; }
  double operator()(size_t i, size_t j) const { return v[i + j * r]; }
  double* col(size_t j) { return v.data() + j * r; }
  const double* col(size_t j) const { return v.data() + j * r; }
  double* data() { return v.data(); }
  const double* data() const { return v.data(); }
  void resize(size_t rows, size_t cols, double fill = 0.0) {
    r = rows;
    c = cols;
    v.assign(rows * cols, fill);
  }
  static Mat identity(size_t n) {
    Mat m(n, n);
    for (size_t i = 0; i < n; ++i) m(i, i) = 1.0;
    return m;
  }
};

using Vec = std::vector<double>;

// C = alpha * op(A) * op(B) + beta * C, with raw column-major pointers.
void dgemm(bool ta, bool tb, int m, int n, int k, double alpha, const double* A, int lda,
           const double* B, int ldb, double beta, double* C, int ldc);
// Convenience: returns op(A)*op(B).
Mat matmul(const Mat& A, const Mat& B, bool ta = false, bool tb = false);
Vec matvec(const Mat& A, const Vec& x, bool ta = false);
double dot(const double* a, const double* b, size_t n);

// In-place Cholesky (lower). Returns false if not positive definite.
bool cholesky(Mat& A);
// Cholesky factor of a cross-product matrix from which other columns (covariates) were projected
// out. Returns false when a column is, up to rounding, a combination of the covariates and the
// preceding columns: its remaining sum of squares is below 1e-10 of `before`, the diagonal before
// projection. Plain cholesky() can succeed on such a matrix because of rounding errors.
bool cholesky_full_rank(Mat& A, const Vec& before);
// Solve A x = b given the Cholesky factor from cholesky(); b may have many columns.
void chol_solve(const Mat& L, Mat& B);
void chol_solve(const Mat& L, Vec& b);
double chol_logdet(const Mat& L);
// Inverse of a symmetric positive-definite matrix. Returns false if not PD.
bool spd_inverse(Mat& A);
// Inverse via eigen decomposition, dropping eigenvalues <= tol * max. Returns rank.
int sym_pinv(Mat& A, double tol = 1e-10);
// Eigenvalues (ascending) of a symmetric matrix.
Vec sym_eigvals(const Mat& A);
// Eigen decomposition: values ascending, vectors in columns of V.
void sym_eig(const Mat& A, Vec& vals, Mat& V);
void symmetrize_from_lower(Mat& A);

}  // namespace pg
