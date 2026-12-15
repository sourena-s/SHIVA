#include "perm.hpp"

#include <cmath>
#include <sstream>

#include "util.hpp"

namespace pg {

PermDesign load_perm_design(const Options& opt, const GenoSource& geno, const Dataset& ds) {
  PermDesign pd;
  if (!opt.eb_file.empty()) pd.eb = read_eb(opt.eb_file, geno.sample_iids(), ds.iid);
  pd.mode = (opt.eb_within && opt.eb_whole) ? EbMode::Both
            : opt.eb_whole ? EbMode::Whole : EbMode::Within;
  if (!pd.eb.empty() && pd.eb[0].size() > 1 && (opt.eb_within || opt.eb_whole))
    log_msg("Note: --within/--whole are ignored because the multi-column block file already "
            "defines how blocks are shuffled (as in PALM)");
  return pd;
}

PermPheno make_perm_pheno(const Options& opt, const PermDesign& pd, const Dataset& ds, size_t j,
                          Backend& be) {
  const size_t N = ds.N, p = ds.C.c;
  PermPheno pp;
  pp.mask = ds.pheno_mask(j);
  for (size_t i = 0; i < N; ++i)
    if (pp.mask[i]) pp.rows.push_back(static_cast<uint32_t>(i));
  pp.n = pp.rows.size();
  if (!pd.eb.empty()) {
    std::vector<std::vector<long long>> sub;
    sub.reserve(pp.n);
    for (size_t i : pp.rows) sub.push_back(pd.eb[i]);
    pp.tree = PermTree::build(sub, pd.mode);
  } else {
    pp.tree = PermTree::free(pp.n);
  }
  log_msg("Phenotype %s: exchangeability tree with %s", ds.pheno_names[j].c_str(),
          pp.tree.describe().c_str());
  if (pp.tree.log10_count() < 1e-9)
    fail("the exchangeability blocks allow no permutation other than the identity for phenotype " +
         ds.pheno_names[j] + ". In a multi-column file the last column must identify the "
         "observations and the column before it must be positive for them to be shuffled "
         "(e.g. \"-1 1 1 / -1 1 2 / -1 2 1 ...\" for within-block shuffling), as in PALM");
  if (pp.tree.log10_count() < std::log10(static_cast<double>(opt.perm_max)))
    log_msg("Warning: only %.0f distinct permutations exist, fewer than --perm-max; permutations "
            "are drawn at random and will repeat (the smallest attainable p-value is limited)",
            std::pow(10.0, pp.tree.log10_count()));
  Mat Ch(N, p);
  for (size_t i = 0; i < N; ++i)
    if (pp.mask[i])
      for (size_t c = 0; c < p; ++c) Ch(i, c) = ds.C(i, c);
  pp.Cm = DBuf(&be, N, p);
  be.upload(pp.Cm.m(), Ch.data());
  return pp;
}

std::mt19937_64 perm_rng(uint64_t seed, size_t pheno, long batch, long b) {
  std::seed_seq ss{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32),
                   static_cast<uint32_t>(pheno), static_cast<uint32_t>(batch),
                   static_cast<uint32_t>(b), 0x9e3779b9u};
  return std::mt19937_64(ss);
}

long perm_batch_size(const Options& opt, size_t N, int copies) {
  // Permuted residuals are held as N x B doubles; keep all copies together near 1 GB.
  long B = opt.perm_batch;
  const double per_perm = 8.0 * static_cast<double>(N) * copies;
  const long cap = std::max<long>(16, static_cast<long>(1.0e9 / per_perm));
  if (B > cap) {
    log_msg("Note: --perm-batch reduced from %ld to %ld to bound memory at this sample size", B, cap);
    B = cap;
  }
  return B;
}

void dump_permutations(const Options& opt, const Dataset& ds, const PermPheno& pp,
                       const std::string& pheno, size_t pheno_index) {
  if (opt.perm_dump <= 0) return;
  TsvWriter w(opt.out + ".perms.txt");
  std::ostringstream os;
  for (size_t t = 0; t < pp.n; ++t) os << (t ? " " : "") << ds.iid[pp.rows[t]];
  os << '\n';
  std::vector<uint32_t> perm;
  for (long b = 0; b < opt.perm_dump; ++b) {
    auto rng = perm_rng(opt.seed, pheno_index, 0, b);
    pp.tree.draw(rng, perm);
    for (size_t t = 0; t < pp.n; ++t) os << (t ? " " : "") << perm[t];
    os << '\n';
  }
  w.write(os.str());
  log_msg("Wrote %ld permutations of phenotype %s to %s.perms.txt", opt.perm_dump, pheno.c_str(),
          opt.out.c_str());
}

void permuted_residuals(Backend& be, const PermPheno& pp, const Vec& r, double rr,
                        const Mat& CtC_chol, uint64_t seed, size_t pheno, long batch, long B, Mat& PR, DMat Rv,
                        DBuf& Td, Vec& rrb) {
  const size_t N = r.size(), p = CtC_chol.r;
  if (PR.r != N || PR.c != static_cast<size_t>(B)) PR.resize(N, B);
#pragma omp parallel for schedule(static)
  for (long b = 0; b < B; ++b) std::fill(PR.col(b), PR.col(b) + N, 0.0);
#pragma omp parallel
  {
    std::vector<uint32_t> perm;
#pragma omp for schedule(dynamic, 4)
    for (long b = 0; b < B; ++b) {
      auto rng = perm_rng(seed, pheno, batch, b);
      pp.tree.draw(rng, perm);
      double* col = PR.col(b);
      for (size_t t = 0; t < pp.n; ++t) col[pp.rows[t]] = r[pp.rows[perm[t]]];
    }
  }
  // r* = H P r; ||P r||^2 = ||r||^2 within the mask.
  be.upload(Rv, PR.data());
  be.gemm(true, false, 1.0, pp.Cm.m(), Rv, 0.0, Td.m());
  Mat Th(p, B);
  be.download(Td.m(), Th.data());
  Mat Sh = Th;
  chol_solve(CtC_chol, Sh);
  rrb.assign(B, 0.0);
  for (long b = 0; b < B; ++b) rrb[b] = rr - dot(Th.col(b), Sh.col(b), p);
  be.upload(Td.m(), Sh.data());
  be.gemm(false, false, -1.0, pp.Cm.m(), Td.m(), 1.0, Rv);
}

}  // namespace pg
