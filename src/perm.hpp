#pragma once
// Shared pieces of the permutation tests (--perm): exchangeability design,
// per-phenotype permutation context and Freedman-Lane residual permutation.
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "backend.hpp"
#include "genosource.hpp"
#include "linalg.hpp"
#include "options.hpp"
#include "permtree.hpp"
#include "pheno.hpp"

namespace pg {

// Block rows aligned to the analysed samples (empty = all samples exchangeable).
struct PermDesign {
  std::vector<std::vector<long long>> eb;
  EbMode mode = EbMode::Within;
};
PermDesign load_perm_design(const Options& opt, const GenoSource& geno, const Dataset& ds);

// What is needed to permute one phenotype's residuals.
struct PermPheno {
  std::vector<uint8_t> mask;
  std::vector<uint32_t> rows;  // analysis indices with a non-missing phenotype
  size_t n = 0;
  PermTree tree;
  DBuf Cm;                     // N x p covariates, zero outside the mask
};
// Builds the tree for phenotype j's samples; logs it and rejects unusable designs.
PermPheno make_perm_pheno(const Options& opt, const PermDesign& pd, const Dataset& ds, size_t j,
                          Backend& be);

// The same permutations are used everywhere for a given (seed, phenotype, batch).
// Random stream of permutation b of a batch: each permutation has its own stream, so
// batches are drawn in parallel and the result does not depend on the thread count.
std::mt19937_64 perm_rng(uint64_t seed, size_t pheno, long batch, long b);
// --perm-batch after the memory cap; `copies` N x B double matrices are held at once.
long perm_batch_size(const Options& opt, size_t N, int copies);
// --perm-dump: writes the first permutations of a phenotype to {out}.perms.txt.
void dump_permutations(const Options& opt, const Dataset& ds, const PermPheno& pp,
                       const std::string& pheno, size_t pheno_index);

// Freedman-Lane step: draws B permutations of r (residuals of the covariate-only
// model, 0 outside the mask) from the tree and re-residualises them on the
// covariates. Column b of Rv (N x B, on the backend) becomes H P_b r and rrb[b] its
// sum of squares. PR (N x B, host) and Td (p x B, backend) are scratch space.
void permuted_residuals(Backend& be, const PermPheno& pp, const Vec& r, double rr,
                        const Mat& CtC_chol, uint64_t seed, size_t pheno, long batch, long B, Mat& PR, DMat Rv,
                        DBuf& Td, Vec& rrb);

}  // namespace pg
