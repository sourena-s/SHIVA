#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pg {

double norm_cdf(double z);
double norm_sf(double z);
double log_norm_sf(double z);  // natural log of upper tail, accurate for large z
double dnorm(double z);

// log of regularized upper incomplete gamma Q(a, x).
double log_gamma_q(double a, double x);
double chi2_sf(double x, double df);
double chi2_log10_sf(double x, double df);  // log10 p, accurate in far tail
double chi2_pdf(double x, double df);
// Upper quantile: x such that P(chi2_df > x) = p.
double chi2_isf(double p, double df);
// The same from the natural log of p (works for p below the smallest double).
double chi2_isf_logp(double logp, double df);

double beta_pdf(double x, double a, double b);

// ACAT (Cauchy combination). Weights may be empty (equal weights).
double acat(const std::vector<double>& p, const std::vector<double>& w = {});
double acat(const double* p, const double* w, size_t n);  // w may be null (equal weights)

// Tail probability P(Q > q) for Q = sum_j lambda_j * chi2_1 (central).
// Uses Imhof numerical inversion, switching to a saddlepoint approximation
// in the far tail where inversion loses precision. lambdas <= 0 are ignored.
double mixchisq_sf(double q, const std::vector<double>& lambda);
double mixchisq_sf_imhof(double q, const std::vector<double>& lambda, bool* ok = nullptr);
double mixchisq_sf_spa(double q, const std::vector<double>& lambda);
double mixchisq_sf_liu(double q, const std::vector<double>& lambda);

struct LiuParams {
  double muQ, sigmaQ, muX, sigmaX, l, d;
};
LiuParams liu_params_mod(const std::vector<double>& lambda);

}  // namespace pg
