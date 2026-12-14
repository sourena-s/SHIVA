#pragma once
#include <cstdint>
#include <vector>

#include "linalg.hpp"

namespace pg {

// Null model fits (no genotype term) over rows with mask[i] != 0.
struct NullFit {
  Vec gamma;          // covariate effects
  Vec mu;             // fitted mean (linear predictor incl. offset for linear, prob. for logistic)
  Vec resid;          // y - mu (0 outside mask)
  Vec w;              // variance weights: 1 (linear) or mu(1-mu) (logistic); 0 outside mask
  double sigma2 = 1;  // residual variance (linear, ML estimate)
  double loglik = 0;
  size_t n = 0;
  bool converged = true;
  Mat CtWC_chol;      // Cholesky of C' W C over the mask
};

NullFit fit_linear_null(const Vec& y, const Mat& C, const std::vector<uint8_t>& mask,
                        const Vec* offset = nullptr);
// `warn`: log a message when IRLS does not converge (switch off inside per-variant loops).
NullFit fit_logistic_null(const Vec& y, const Mat& C, const std::vector<uint8_t>& mask,
                          const Vec* offset = nullptr, int max_iter = 100, bool warn = true);

// Firth-penalised logistic regression of y on Z (columns), with optional offset,
// over rows in mask. Parameters listed in `fixed_zero` are held at 0.
// Returns the penalised log-likelihood; beta receives the estimates.
struct FirthResult {
  Vec beta;
  double pen_loglik = 0;
  bool converged = false;
};
FirthResult firth_logistic(const Vec& y, const Mat& Z, const std::vector<uint8_t>& mask,
                           const Vec* offset, const std::vector<int>& fixed_zero,
                           const Vec* start = nullptr, int max_iter = 200);

double log1pexp(double x);

}  // namespace pg
