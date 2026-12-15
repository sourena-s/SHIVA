#pragma once
// Per-variant GLM with genotype uncertainty ("missing data likelihood").
//
// Individual i has S possible genotype states with probabilities P[i,s] and
// encoded genotype vectors x_is (k-dim). The model is
//   eta_is = c_i' gamma + x_is' beta (+ offset_i)
//   L_i    = sum_s P[i,s] f(y_i | eta_is)
// with f Gaussian (variance exp(tau)) or Bernoulli (logit link).
// S = 1 gives an ordinary GLM (used for expected dosages / hard calls).
// Parameters are ordered [gamma (p), beta (k), tau (linear only)].
#include <cstdint>
#include <vector>

#include "linalg.hpp"

namespace pg {

struct MixData {
  size_t n = 0;
  int p = 0, k = 0, S = 1;
  bool binary = false;
  Vec y, off;  // off empty = no offset
  Mat C;       // n x p
  Vec P;       // n*S state probabilities
  Vec X;       // n*S*k encoded genotypes, X[(i*S+s)*k + a]
  int dim() const { return p + k + (binary ? 0 : 1); }
};

struct MixEval {
  double ll = 0;
  Vec grad;
  Mat info;  // observed information (Louis) or complete-data information
};

// complete=false: observed information by Louis' formula; true: E-step-weighted complete-data info.
bool mix_eval(const MixData& d, const Vec& th, bool complete, MixEval& out);
double mix_loglik(const MixData& d, const Vec& th);

struct MixFit {
  Vec th;
  double ll = 0;
  Mat info;  // observed information at the solution (all parameters)
  bool converged = false;
  int iters = 0;
};

// free[j] != 0 means parameter j is estimated; others stay at th0[j].
MixFit mix_fit_ml(const MixData& d, const std::vector<uint8_t>& free, Vec th0, int max_iter,
                  double tol);
MixFit mix_fit_em(const MixData& d, const std::vector<uint8_t>& free, Vec th0, int max_iter,
                  double tol);

// SNPTEST replaces the score test by an EM likelihood-ratio test when MixScore::info_ratio (its
// "info" column) is below this value; the quadratic approximation is unreliable there.
constexpr double kMinScoreInfo = 0.1;

struct MixScore {
  bool ok = false;
  bool collinear = false;  // tested effects not estimable even from fully observed genotypes
  double info_ratio = 0;   // det(observed) / det(complete-data) efficient information
  double chi2 = 0;
  Vec U;      // score for tested parameters
  Mat Istar;  // efficient information for tested parameters
};
// Score test of `tested` (held at 0 in th0) at a fit where `free` parameters were estimated.
MixScore mix_score(const MixData& d, const Vec& th0, const std::vector<int>& tested,
                   const std::vector<uint8_t>& free);

// Starting values: covariate-only fit (beta = 0) via ordinary GLM.
Vec mix_null_start(const MixData& d);

}  // namespace pg
