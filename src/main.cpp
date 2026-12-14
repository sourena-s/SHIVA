#include <omp.h>

#include <cstdio>
#include <exception>

#include "assoc.hpp"
#include "backend.hpp"
#include "options.hpp"
#include "pheno.hpp"
#include "regenie.hpp"
#include "util.hpp"

using namespace pg;

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage();
    return 1;
  }
  try {
    Options opt = parse_options(argc, argv);
    set_log_file(opt.out + ".log");
    if (opt.threads > 0) omp_set_num_threads(opt.threads);
    log_msg("plink2_gpu 0.1.0");
    {
      std::string cmd;
      for (int i = 1; i < argc; ++i) cmd += std::string(" ") + argv[i];
      log_msg("Options:%s", cmd.c_str());
    }
    log_msg("Threads: %d", omp_get_max_threads());

    std::unique_ptr<GenoSource> geno;
    if (!opt.bgen.empty()) geno = open_bgen(opt.bgen, opt.sample);
    else if (!opt.gen.empty()) geno = open_gen(opt.gen, opt.sample, opt.gen_chr);
    else geno = open_bed(opt.bed);
    log_msg("Genotypes: %s", geno->describe().c_str());

    auto be = make_backend(opt.device);
    log_msg("Compute backend: %s", be->name().c_str());

    Dataset ds = build_dataset(opt, *geno);
    const double t0 = wall_seconds();
    switch (opt.mode) {
      case Mode::Assoc:
        if (opt.perm) run_assoc_perm(opt, *geno, ds, *be);
        else run_assoc(opt, *geno, ds, *be);
        break;
      case Mode::MultiPheno: run_mpheno(opt, *geno, ds, *be); break;
      case Mode::Step1: run_step1(opt, *geno, ds, *be); break;
      case Mode::Step2: run_step2(opt, *geno, ds, *be); break;
      default: fail("no analysis selected");
    }
    log_msg("Done in %.1fs", wall_seconds() - t0);
    close_log();
  } catch (const std::exception& e) {
    log_msg("Error: %s", e.what());
    close_log();
    return 2;
  }
  return 0;
}
