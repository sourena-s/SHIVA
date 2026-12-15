#pragma once
#include <map>
#include <string>
#include <vector>

#include "backend.hpp"
#include "genosource.hpp"
#include "glm.hpp"
#include "options.hpp"
#include "pheno.hpp"

namespace pg {

void run_step1(const Options& opt, GenoSource& geno, Dataset& ds, Backend& be);
void run_step2(const Options& opt, GenoSource& geno, Dataset& ds, Backend& be);

// LOCO predictions for one phenotype, aligned to the analysis samples.
struct LocoPred {
  std::map<std::string, Vec> by_chr;  // chromosome label -> N values
  const Vec& get(const std::string& chr) const;
};
// Reads <pred.list> and returns predictions per phenotype name.
std::map<std::string, LocoPred> read_pred_list(const std::string& path, const Dataset& ds);

// Null model for one (phenotype, chromosome) in step 2, with LOCO offset.
struct Step2Null {
  bool bt = false;
  std::vector<uint8_t> mask;
  size_t n = 0;
  Vec r;        // residual: y - fitted (QT: after removing LOCO and covariates; BT: y - mu)
  Vec v;        // variance weights (QT: 1; BT: mu(1-mu)) on mask
  Vec mu;       // BT fitted probabilities
  Vec offset;   // LOCO offset (BT: logit scale)
  Vec y;        // masked phenotype
  double sigma2 = 1.0;  // QT residual variance (n - p denominator)
  Mat CtVC_chol;        // Cholesky of C' V C over the mask
  DBuf L;               // N x a weights on the backend: [m, r, v, v*C]
  int a = 0;
};
Step2Null make_step2_null(const Dataset& ds, size_t j, const Vec& loco, Backend& be);

// Single-vector association test (dosage x already mean-imputed, length N).
struct Step2Stat {
  double beta = 0, se = 0, chi2 = 0, log10p = 0;
  std::string note;
};
Step2Stat step2_test_vector(const Dataset& ds, const Step2Null& nul, const Vec& x,
                            const Options& opt);
// Score U = x'r and its variance x'Vx - x'VC (C'VC)^-1 C'Vx for a dense vector x.
void step2_score_parts(const Dataset& ds, const Step2Null& nul, const Vec& x, double& U, double& Var);
// Finishes a test from the score U and its variance Var (BT: applies SPA/Firth when needed).
Step2Stat step2_finish(const Dataset& ds, const Step2Null& nul, double U, double Var,
                       const Vec* x_dense, const Options& opt);

}  // namespace pg
