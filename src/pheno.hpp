#pragma once
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

#include "genosource.hpp"
#include "linalg.hpp"
#include "options.hpp"

namespace pg {

// Analysis samples with their phenotypes and covariates, aligned to the
// genotype file (analysis order = genotype file order restricted to kept samples).
struct Dataset {
  size_t N = 0;
  std::vector<std::string> fid, iid;
  std::vector<int> geno_map;  // genotype-file sample index -> analysis index or -1

  std::vector<std::string> pheno_names;
  Mat Y;                     // N x q, NaN = missing
  std::vector<bool> is_bt;   // per phenotype (binary coded 0/1 in Y)

  Mat C;                     // N x p, column 0 is the intercept
  std::vector<std::string> covar_names;
  std::vector<int> sex;      // 1 male, 2 female, 0 unknown

  int interaction_col = -1;  // column of C used for SNP x E (or -1)

  // Rows with a non-missing value for phenotype j.
  std::vector<uint8_t> pheno_mask(size_t j) const;
};

Dataset build_dataset(const Options& opt, GenoSource& geno);
std::unordered_set<std::string> read_id_list(const std::string& path);

// Reduces C to a full-column-rank subset (keeps the intercept). Returns kept names.
void drop_collinear(Mat& C, std::vector<std::string>& names, const std::vector<uint8_t>* mask);

}  // namespace pg
