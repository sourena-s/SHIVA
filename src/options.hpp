#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace pg {

enum class Mode { None, Assoc, MultiPheno, Step1, Step2 };
enum class Method { Threshold, Expected, Score, ML, EM, NewML };
enum class GeneticModel { Additive, Dominant, Recessive, General, Heterozygote };
enum class BtCorrection { None, SPA, Firth };
enum class BurdenBuild { Max, Sum, CompHet };

struct Options {
  // inputs
  std::string bgen, gen, bed, sample, gen_chr;
  std::string pheno_file, covar_file, keep_file, remove_file, extract_file;
  std::vector<std::string> pheno_names, covar_names;
  bool force_bt = false, force_qt = false;
  int haploid_dosage = 2;
  bool ref_last = false;  // test the first allele instead of the second

  // runtime
  std::string out = "plink2_gpu";
  std::string device = "auto";  // auto | cpu | gpu
  int threads = 0;
  size_t chunk = 0;  // variants per chunk; 0 = automatic
  Mode mode = Mode::None;

  // SNPTEST-style association
  Method method = Method::Score;
  std::vector<GeneticModel> models{GeneticModel::Additive};
  double call_threshold = 0.9;
  std::vector<std::string> condition_ids;
  std::string condition_list;
  std::string interaction;  // covariate name (or "sex")
  bool full_output = false;
  double min_maf = 0.0, min_info = 0.0;
  int max_iter = 50;
  double tol = 1e-8;

  // REGENIE step 1
  int bsize = 1000;
  int cv_folds = 5;
  std::vector<double> h2_grid{0.01, 0.25, 0.5, 0.75, 0.99};
  uint64_t seed = 1;

  // REGENIE step 2
  std::string pred_list;
  BtCorrection bt_correction = BtCorrection::SPA;
  double pthresh = 0.05;
  double min_mac = 5.0;

  // gene-based
  std::string anno_file, set_list, mask_def;
  std::vector<double> aaf_bins;
  BurdenBuild build_mask = BurdenBuild::Max;
  std::vector<std::string> vc_tests;
  double vc_max_aaf = 0.01;
  double vc_beta_a = 1.0, vc_beta_b = 25.0;
  double ultra_rare_mac = 10.0;
  // Binary traits, SKAT / SKAT-O: resampling small-sample adjustment (B draws; 0 = use the
  // REGENIE-style variance correction instead).
  long vc_resample = 10000;

  // adaptive permutation (PALM-style exchangeability blocks)
  bool perm = false;
  std::string eb_file;
  bool eb_within = false, eb_whole = false;  // PALM -within / -whole (one-column block files)
  long perm_max = 100000;
  long perm_batch = 1000;
  long perm_hits = 10;
  long perm_dump = 0;
  bool perm_tail = false;      // --perm-tail: GPD tail p-value at the permutation cap
  bool perm_max_set = false;

  bool gene_based() const { return !set_list.empty(); }
};

Options parse_options(int argc, char** argv);
void print_usage();
const char* method_name(Method m);
const char* model_name(GeneticModel m);

}  // namespace pg
