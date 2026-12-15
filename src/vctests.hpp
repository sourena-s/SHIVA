#pragma once
#include <cstdint>
// Variance-component and combination tests for a set of variants.
// Inputs are the standardised weighted score vector Us (length m) and its null
// covariance Phi (m x m): Us = W U / sigma, Phi = W (G~' V G~) W, so that
// Us ~ N(0, Phi) under the null hypothesis.
#include <vector>

#include "linalg.hpp"

namespace pg {

double skat_pvalue(const Vec& Us, const Mat& Phi);

// Small-sample adjustment for binary traits (Lee, Emond et al. 2012, as in the SKAT
// package): Usim (m x B) holds B draws of the weighted score vector under the null,
// with the exact Bernoulli distribution of the outcomes. A statistic's null distribution
// is a chi-square matched to its exact mean and to the variance and excess kurtosis of
// its resampled values.
struct AdjChi {
  double mu = 0, var = 0, df = 1;
  double sf(double q) const;
  double isf(double p) const;
};
AdjChi adj_chi(double mean, const std::vector<double>& qsim);
double skat_pvalue_adj(const Vec& Us, const Mat& Phi, const Mat& Usim);
double burden_pvalue(const Vec& Us, const Mat& Phi);  // (1'Us)^2 / (1'Phi 1) ~ chi2_1

struct SkatoResult {
  double p_skato = 1.0;
  std::vector<double> rho, p_rho;  // per-rho p-values
};
// SKAT-O over the SKAT package's "optimal.adj" grid (Lee et al. 2012).
SkatoResult skato(const Vec& Us, const Mat& Phi, const Mat* Usim = nullptr);

// Three-moment chi-square approximation of a chi-square mixture. Cheap and monotone in
// q: used as a fixed transformation of the statistics inside permutation tests.
struct Mom3 {
  double c1 = 0, c2 = 0, c3 = 0;  // sums of lambda, lambda^2, lambda^3
  double sf(double q) const;
};
Mom3 mom3(const Vec& lambda);
// The SKAT-O grid of rho values, and the moments of Q_rho = (1-rho) Q_skat + rho Q_burden.
const std::vector<double>& skato_rho_grid();
std::vector<Mom3> skato_rho_moments(const Mat& Phi);

// ACAT-V (Liu et al. 2019): Cauchy combination of the single-variant tests
// U_j^2 / K_jj with weights dbeta(maf_j; a, b)^2 * maf_j * (1 - maf_j).
// Ultra-rare variants are expected to have been collapsed by the caller.
double acatv(const Vec& U, const Mat& K, const std::vector<double>& maf, double a, double b);

}  // namespace pg
