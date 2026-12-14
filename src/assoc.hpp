#pragma once
#include <string>
#include <unordered_set>
#include <vector>

#include "backend.hpp"
#include "genosource.hpp"
#include "options.hpp"
#include "pheno.hpp"

namespace pg {

struct VariantSummary {
  double eaf = 0, maf = 0, info = 1;
  size_t n_called = 0;
};

// Encoding x(s) for s = 0,1,2 copies of allele B under a genetic model.
MomentSpec model_spec(GeneticModel m);
std::vector<std::string> model_param_names(GeneticModel m);

VariantSummary summarize_variant(const float* p, const uint8_t* miss, size_t N);
std::unordered_set<std::string> read_extract(const std::string& path);
size_t auto_chunk(size_t N, int ncol, size_t requested);

// Adds expected additive dosages of the named variants to ds.C (conditional analysis).
void add_condition_covariates(const Options& opt, GenoSource& geno, Dataset& ds,
                              std::unordered_set<std::string>& cond_ids);

void run_assoc(const Options& opt, GenoSource& geno, Dataset& ds, Backend& be);
void run_assoc_perm(const Options& opt, GenoSource& geno, Dataset& ds, Backend& be);
void run_mpheno(const Options& opt, GenoSource& geno, Dataset& ds, Backend& be);

}  // namespace pg
