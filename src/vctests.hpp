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
double burden_pvalue(const Vec& Us, const Mat& Phi);  // (1'Us)^2 / (1'Phi 1) ~ chi2_1

struct SkatoResult {
  double p_skato = 1.0;
  std::vector<double> rho, p_rho;  // per-rho p-values
};
// SKAT-O over the SKAT package's "optimal.adj" grid (Lee et al. 2012).
SkatoResult skato(const Vec& Us, const Mat& Phi);

// ACAT-V (Liu et al. 2019): Cauchy combination of the single-variant tests
// U_j^2 / K_jj with weights dbeta(maf_j; a, b)^2 * maf_j * (1 - maf_j).
// Ultra-rare variants are expected to have been collapsed by the caller.
double acatv(const Vec& U, const Mat& K, const std::vector<double>& maf, double a, double b);

}  // namespace pg
