#include "options.hpp"

#include <cstdio>
#include <cstdlib>
#include <set>

#include "util.hpp"

namespace pg {

const char* method_name(Method m) {
  switch (m) {
    case Method::Threshold: return "threshold";
    case Method::Expected: return "expected";
    case Method::Score: return "score";
    case Method::ML: return "ml";
    case Method::EM: return "em";
    case Method::NewML: return "newml";
  }
  return "?";
}

const char* model_name(GeneticModel m) {
  switch (m) {
    case GeneticModel::Additive: return "add";
    case GeneticModel::Dominant: return "dom";
    case GeneticModel::Recessive: return "rec";
    case GeneticModel::General: return "gen";
    case GeneticModel::Heterozygote: return "het";
  }
  return "?";
}

void print_usage() {
  fprintf(stderr, R"(SHIVA 0.1.0 - Statistical Hub for Integrated Variant Analysis
GWAS on Oxford BGEN/GEN data with optional NVIDIA GPU acceleration

Genotype input (one of):
  --bgen FILE [--sample FILE]   BGEN v1.1/v1.2/v1.3 (none/zlib/zstd)
  --gen FILE --sample FILE      Oxford GEN (.gen or .gen.gz); --gen-chr CHR for 5-column files
  --bed PREFIX                  PLINK 1 .bed/.bim/.fam (hard calls)

Phenotypes and covariates:
  --pheno FILE --pheno-name A[,B..]   plink-style table (FID IID ... or IID ...);
                                      without --pheno, columns are taken from --sample
  --covar FILE --covar-name A[,B..]   ranges like PC1-PC10 are expanded
  --keep FILE / --remove FILE         sample IDs (IID, or FID IID)
  --extract FILE                      variant IDs or rsIDs to analyse
  --bt | --qt                         force binary / quantitative (default: auto-detect)
  --haploid-dosage 1|2                dosage of a hemizygous ALT call (default 2)
  --ref-last                          test the FIRST allele of each variant (REGENIE's default and
                                      PLINK's A1). Default: the second allele is tested, i.e. the
                                      first is the reference (SNPTEST, UK Biobank BGEN, REGENIE --ref-first)

Analysis (choose one):
  --assoc                SNPTEST-style single-variant association
      --method threshold|expected|score|ml|em|newml   (default score)
      --model add,dom,rec,gen,het                      (default add; comma list allowed)
      --call-threshold X       hard-call threshold for --method threshold (0.9)
      --condition ID[,ID..] | --condition-list FILE    conditional analysis
      --interaction NAME       SNP x covariate interaction (NAME in --covar-name, or "sex")
      --full                   also report covariate effects (ml/em/newml)
      --min-maf X --min-info X
      --perm [--eb FILE] [--within] [--whole] [--perm-max N (100000)] [--perm-batch B (1000)] [--perm-hits H (10)]
                               adaptive permutation p-values (Freedman-Lane; methods expected/score).
                               --eb takes FSL PALM exchangeability blocks: one column of block indices
                               (shuffle within blocks by default, --whole shuffles blocks as units, both
                               flags together do both) or PALM multi-level columns (positive index =
                               its sub-blocks shuffle as wholes, negative = they stay in place)
      --perm-tail              tests still short of --perm-hits at --perm-max (default 10000 with
                               this flag) get TAIL_P from a generalised Pareto fit to the largest
                               permuted statistics (exponential or heavier tail)
  --mpheno-joint         joint multi-phenotype test (quantitative traits, expected dosage)
  --step1                REGENIE-style step 1: whole-genome ridge regression, LOCO predictions
      --bsize N (1000) --cv K (5) --h2-grid a,b,..
  --step2 --pred FILE    REGENIE-style step 2 using LOCO predictions from --step1
      --bt-correction spa|firth|none (spa) --pthresh P (0.05) --min-mac M (5)
      Gene-based: --anno-file F --set-list F --mask-def F [--aaf-bins a,b,..]
                  [--build-mask max|sum|comphet] [--vc-tests skat,skato,skato-acat,acatv,acato]
                  [--vc-maxAAF X (0.01)] [--vc-weights a,b (1,25)] [--ultra-rare-mac M (10)]
                  [--vc-resample B (10000)]  binary traits: draws for the SKAT/SKAT-O
                                            small-sample adjustment (0 = variance correction only)
                  (--aaf-bins default: 0.01; add 1 for a mask of all annotated variants)
                  [--perm [--eb FILE] ...]  adaptive permutation p-values for every gene test
                                            (quantitative traits; options as for --assoc --perm)

Runtime:
  --out PREFIX  --threads N  --device auto|cpu|gpu  --chunk N
)");
}

static std::vector<std::string> expand_names(const std::string& arg) {
  std::vector<std::string> out;
  for (const auto& tok : split_char(arg, ',')) {
    // Expand PC1-PC10 style ranges.
    const auto dash = tok.find('-');
    if (dash != std::string::npos && dash > 0 && dash + 1 < tok.size()) {
      const std::string a = tok.substr(0, dash), b = tok.substr(dash + 1);
      size_t ia = a.size(), ib = b.size();
      while (ia > 0 && isdigit(static_cast<unsigned char>(a[ia - 1]))) --ia;
      while (ib > 0 && isdigit(static_cast<unsigned char>(b[ib - 1]))) --ib;
      if (ia < a.size() && ib < b.size() && a.substr(0, ia) == b.substr(0, ib)) {
        const int lo = std::atoi(a.c_str() + ia), hi = std::atoi(b.c_str() + ib);
        if (lo <= hi) {
          for (int k = lo; k <= hi; ++k) out.push_back(a.substr(0, ia) + std::to_string(k));
          continue;
        }
      }
    }
    if (!tok.empty()) out.push_back(tok);
  }
  return out;
}

static std::vector<double> parse_list(const std::string& s) {
  std::vector<double> v;
  for (const auto& t : split_char(s, ',')) {
    double x;
    if (!parse_double(t, x)) fail("not a number: " + t);
    v.push_back(x);
  }
  return v;
}

Options parse_options(int argc, char** argv) {
  Options o;
  std::set<std::string> no_arg = {"--ref-last", "--perm", "--perm-tail", "--within", "--whole", "--assoc", "--mpheno-joint", "--step1", "--step2", "--bt",
                                  "--qt", "--full", "--help", "-h"};
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (k == "--help" || k == "-h") {
      print_usage();
      std::exit(0);
    }
    std::string v;
    if (!no_arg.count(k)) {
      if (i + 1 >= argc) fail("missing value for " + k);
      v = argv[++i];
    }
    if (k == "--bgen") o.bgen = v;
    else if (k == "--gen") o.gen = v;
    else if (k == "--gen-chr") o.gen_chr = v;
    else if (k == "--bed") o.bed = v;
    else if (k == "--sample") o.sample = v;
    else if (k == "--pheno") o.pheno_file = v;
    else if (k == "--pheno-name") o.pheno_names = expand_names(v);
    else if (k == "--covar") o.covar_file = v;
    else if (k == "--covar-name") o.covar_names = expand_names(v);
    else if (k == "--keep") o.keep_file = v;
    else if (k == "--remove") o.remove_file = v;
    else if (k == "--extract") o.extract_file = v;
    else if (k == "--bt") o.force_bt = true;
    else if (k == "--qt") o.force_qt = true;
    else if (k == "--ref-last") o.ref_last = true;
    else if (k == "--haploid-dosage") {
      o.haploid_dosage = std::atoi(v.c_str());
      if (o.haploid_dosage != 1 && o.haploid_dosage != 2) fail("--haploid-dosage must be 1 or 2");
    } else if (k == "--out") o.out = v;
    else if (k == "--device") {
      o.device = to_lower(v);
      if (o.device != "auto" && o.device != "cpu" && o.device != "gpu")
        fail("--device must be auto, cpu or gpu");
    } else if (k == "--threads") o.threads = std::atoi(v.c_str());
    else if (k == "--chunk") o.chunk = static_cast<size_t>(std::atol(v.c_str()));
    else if (k == "--assoc") o.mode = Mode::Assoc;
    else if (k == "--mpheno-joint") o.mode = Mode::MultiPheno;
    else if (k == "--step1") o.mode = Mode::Step1;
    else if (k == "--step2") o.mode = Mode::Step2;
    else if (k == "--method") {
      const std::string m = to_lower(v);
      if (m == "threshold") o.method = Method::Threshold;
      else if (m == "expected") o.method = Method::Expected;
      else if (m == "score") o.method = Method::Score;
      else if (m == "ml") o.method = Method::ML;
      else if (m == "em") o.method = Method::EM;
      else if (m == "newml") o.method = Method::NewML;
      else fail("unknown --method " + v);
    } else if (k == "--model") {
      o.models.clear();
      for (const auto& t : split_char(to_lower(v), ',')) {
        if (t == "add" || t == "additive" || t == "1") o.models.push_back(GeneticModel::Additive);
        else if (t == "dom" || t == "dominant" || t == "2") o.models.push_back(GeneticModel::Dominant);
        else if (t == "rec" || t == "recessive" || t == "3") o.models.push_back(GeneticModel::Recessive);
        else if (t == "gen" || t == "general" || t == "genotypic" || t == "4") o.models.push_back(GeneticModel::General);
        else if (t == "het" || t == "heterozygote" || t == "5") o.models.push_back(GeneticModel::Heterozygote);
        else fail("unknown --model " + t);
      }
    } else if (k == "--call-threshold") o.call_threshold = std::atof(v.c_str());
    else if (k == "--condition") o.condition_ids = split_char(v, ',');
    else if (k == "--condition-list") o.condition_list = v;
    else if (k == "--interaction") o.interaction = v;
    else if (k == "--full") o.full_output = true;
    else if (k == "--min-maf") o.min_maf = std::atof(v.c_str());
    else if (k == "--min-info") o.min_info = std::atof(v.c_str());
    else if (k == "--max-iter") o.max_iter = std::atoi(v.c_str());
    else if (k == "--bsize") o.bsize = std::atoi(v.c_str());
    else if (k == "--cv") o.cv_folds = std::atoi(v.c_str());
    else if (k == "--h2-grid") o.h2_grid = parse_list(v);
    else if (k == "--seed") o.seed = std::strtoull(v.c_str(), nullptr, 10);
    else if (k == "--pred") o.pred_list = v;
    else if (k == "--bt-correction") {
      const std::string m = to_lower(v);
      if (m == "spa") o.bt_correction = BtCorrection::SPA;
      else if (m == "firth") o.bt_correction = BtCorrection::Firth;
      else if (m == "none") o.bt_correction = BtCorrection::None;
      else fail("unknown --bt-correction " + v);
    } else if (k == "--pthresh") o.pthresh = std::atof(v.c_str());
    else if (k == "--min-mac") o.min_mac = std::atof(v.c_str());
    else if (k == "--anno-file") o.anno_file = v;
    else if (k == "--set-list") o.set_list = v;
    else if (k == "--mask-def") o.mask_def = v;
    else if (k == "--aaf-bins") o.aaf_bins = parse_list(v);
    else if (k == "--build-mask") {
      const std::string m = to_lower(v);
      if (m == "max") o.build_mask = BurdenBuild::Max;
      else if (m == "sum") o.build_mask = BurdenBuild::Sum;
      else if (m == "comphet") o.build_mask = BurdenBuild::CompHet;
      else fail("unknown --build-mask " + v);
    } else if (k == "--vc-tests") {
      o.vc_tests = split_char(to_lower(v), ',');
      for (const auto& t : o.vc_tests)
        if (t != "skat" && t != "skato" && t != "skato-acat" && t != "acatv" && t != "acato")
          fail("unknown test in --vc-tests: " + t);
    } else if (k == "--vc-maxAAF" || k == "--vc-maxaaf") o.vc_max_aaf = std::atof(v.c_str());
    else if (k == "--vc-weights") {
      auto w = parse_list(v);
      if (w.size() != 2) fail("--vc-weights needs two values a,b");
      o.vc_beta_a = w[0];
      o.vc_beta_b = w[1];
    } else if (k == "--perm") o.perm = true;
    else if (k == "--perm-tail") o.perm_tail = true;
    else if (k == "--eb") o.eb_file = v;
    else if (k == "--within") o.eb_within = true;
    else if (k == "--whole") o.eb_whole = true;
    else if (k == "--perm-max") {
      o.perm_max = std::atol(v.c_str());
      o.perm_max_set = true;
    }
    else if (k == "--perm-batch") o.perm_batch = std::atol(v.c_str());
    else if (k == "--perm-hits") o.perm_hits = std::atol(v.c_str());
    else if (k == "--perm-dump") o.perm_dump = std::atol(v.c_str());
    else if (k == "--ultra-rare-mac") o.ultra_rare_mac = std::atof(v.c_str());
    else if (k == "--vc-resample") {
      o.vc_resample = std::atol(v.c_str());
      if (o.vc_resample != 0 && o.vc_resample < 1000) fail("--vc-resample needs 0 or at least 1000 draws");
    }
    else fail("unknown option " + k + " (see --help)");
  }
  const int ngeno = !o.bgen.empty() + !o.gen.empty() + !o.bed.empty();
  if (ngeno != 1) fail("give exactly one of --bgen, --gen, --bed");
  if (o.mode == Mode::None) fail("choose an analysis: --assoc, --mpheno-joint, --step1 or --step2");
  if (o.force_bt && o.force_qt) fail("--bt and --qt are mutually exclusive");
  if (o.pheno_names.empty()) fail("--pheno-name is required");
  if (o.mode == Mode::Step2 && o.pred_list.empty()) fail("--step2 needs --pred");
  for (double h : o.h2_grid)
    if (!(h > 0.0 && h < 1.0)) fail("--h2-grid values must lie strictly between 0 and 1");
  if (o.h2_grid.empty()) fail("--h2-grid is empty");
  for (double b : o.aaf_bins)
    if (!(b > 0.0 && b <= 1.0)) fail("--aaf-bins values must be in (0, 1]");
  if (!(o.pthresh > 0.0 && o.pthresh <= 1.0)) fail("--pthresh must be in (0, 1]");
  if (!(o.call_threshold > 1.0 / 3.0 && o.call_threshold <= 1.0)) fail("--call-threshold must be in (1/3, 1]");
  if (o.bsize < 2) fail("--bsize must be at least 2");
  if (o.gene_based() && (o.anno_file.empty() || o.mask_def.empty()))
    fail("gene-based tests need --anno-file, --set-list and --mask-def");
  if (!o.eb_file.empty() && !o.perm) fail("--eb is used with --perm");
  if ((o.eb_within || o.eb_whole) && o.eb_file.empty()) fail("--within / --whole need a block file (--eb)");
  if (o.perm_tail && !o.perm) fail("--perm-tail needs --perm");
  if (o.perm_tail && !o.perm_max_set) o.perm_max = 10000;  // tail fit from 10,000 permutations
  if (o.perm_tail && o.perm_max < 1000) fail("--perm-tail needs --perm-max of at least 1000");
  if (o.perm) {
    const bool gene_perm = (o.mode == Mode::Step2 && o.gene_based());
    if (o.mode != Mode::Assoc && !gene_perm)
      fail("--perm is available with --assoc, and with gene-based tests in --step2 (--set-list)");
    if (o.mode == Mode::Assoc && o.method != Method::Expected && o.method != Method::Score)
      fail("--perm supports --method expected or score");
    if (o.perm_batch < 1 || o.perm_max < o.perm_batch || o.perm_hits < 1)
      fail("--perm needs --perm-batch >= 1, --perm-max >= --perm-batch and --perm-hits >= 1");
  }
  if (o.mode == Mode::Assoc && o.method == Method::NewML) {
    for (auto m : o.models)
      if (m != GeneticModel::Additive) fail("--method newml supports only --model add (as in SNPTEST)");
  }
  return o;
}

}  // namespace pg
