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

// ACAT-V (Liu et al. 2019). Per-variant chi2_1 statistics z2[j] = Us_j^2 / Phi_jj.
// Variants with mac <= ultra_rare_mac are collapsed into one burden test.
double acatv(const Vec& U, const Mat& K, const std::vector<double>& maf,
             const std::vector<double>& mac, double a, double b, double ultra_rare_mac);

}  // namespace pg
