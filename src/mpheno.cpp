// Joint multi-phenotype association (frequentist): multivariate linear
// regression of q quantitative traits on the expected genotype encoding,
// tested with Wilks' lambda (Bartlett's chi-square approximation).
// Samples must have all q phenotypes; missing genotypes are mean-imputed.
#include <array>
#include <cmath>
#include <limits>
#include <sstream>

#include "assoc.hpp"
#include "glm.hpp"
#include "stats.hpp"
#include "util.hpp"

namespace pg {

void run_mpheno(const Options& opt, GenoSource& geno, Dataset& ds, Backend& be) {
  const size_t N = ds.N, p = ds.C.c, q = ds.pheno_names.size();
  if (q < 2) fail("--mpheno-joint needs at least two phenotypes in --pheno-name");
  for (size_t j = 0; j < q; ++j)
    if (ds.is_bt[j]) fail("--mpheno-joint supports quantitative phenotypes only (use --qt to force)");
  if (opt.models.size() != 1) fail("--mpheno-joint takes a single --model");
  if (ds.interaction_col >= 0) fail("--mpheno-joint does not support --interaction");
  std::unordered_set<std::string> cond_ids;
  add_condition_covariates(opt, geno, ds, cond_ids);
  const auto extract = read_extract(opt.extract_file);

  std::vector<uint8_t> mask(N, 1);
  size_t n = 0;
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < q; ++j)
      if (!std::isfinite(ds.Y(i, j))) mask[i] = 0;
    n += mask[i];
  }
  log_msg("Joint test of %zu phenotypes on %zu complete samples", q, n);
  // Residualise phenotypes on covariates.
  Mat R(N, q);
  for (size_t j = 0; j < q; ++j) {
    Vec y(N, 0.0);
    for (size_t i = 0; i < N; ++i)
      if (mask[i]) y[i] = ds.Y(i, j);
    NullFit f = fit_linear_null(y, ds.C, mask);
    for (size_t i = 0; i < N; ++i) R(i, j) = mask[i] ? f.resid[i] : 0.0;
  }
  Mat E0 = matmul(R, R, true, false);  // q x q
  Mat CtC(p, p);
  for (size_t i = 0; i < N; ++i)
    if (mask[i])
      for (size_t a = 0; a < p; ++a)
        for (size_t b = 0; b < p; ++b) CtC(a, b) += ds.C(i, a) * ds.C(i, b);
  Mat Lc = CtC;
  if (!cholesky(Lc)) fail("singular covariates");
  Mat E0c = E0;
  if (!cholesky(E0c)) fail("phenotypes are collinear after covariate adjustment");
  const double logdetE0 = chol_logdet(E0c);

  // L = [m, R (q cols), m*C]
  const int a = 1 + static_cast<int>(q) + static_cast<int>(p);
  Mat Lh(N, a);
  for (size_t i = 0; i < N; ++i) {
    const double m = mask[i];
    Lh(i, 0) = m;
    for (size_t j = 0; j < q; ++j) Lh(i, 1 + j) = R(i, j);
    for (size_t c = 0; c < p; ++c) Lh(i, 1 + q + c) = m * ds.C(i, c);
  }
  DBuf Ld(&be, N, a);
  be.upload(Ld.m(), Lh.data());

  const GeneticModel gm = opt.models[0];
  MomentSpec spec = model_spec(gm);
  const int k = spec.k(), T = spec.tri(), nc = spec.ncol();
  const size_t chunk = auto_chunk(N, nc, opt.chunk);
  DBuf M(&be, N, chunk * nc);
  DBuf Gd(&be, a, chunk * nc);
  std::vector<double> Gh(static_cast<size_t>(a) * chunk * nc);
  std::vector<std::array<float, 3>> fill;

  const std::string path = opt.out + ".mpheno." + model_name(gm) + ".tsv";
  TsvWriter w(path);
  {
    std::ostringstream h;
    h << "CHROM\tPOS\tID\tRSID\tALLELE_A\tALLELE_B\tN\tEAF\tINFO";
    if (k == 1)
      for (const auto& pn : ds.pheno_names) h << "\tBETA_" << pn << "\tSE_" << pn;
    h << "\tWILKS_LAMBDA\tCHISQ\tDF\tP\tLOG10P\n";
    w.write(h.str());
  }
  log_msg("Writing %s", path.c_str());
  ProbBlock blk;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  while (geno.read_chunk(chunk, blk) > 0) {
    const size_t nv = blk.nvar;
    std::vector<VariantSummary> sum(nv);
    fill.assign(nv, {0, 0, 0});
    for (size_t v = 0; v < nv; ++v) {
      sum[v] = summarize_variant(blk.probs(v), blk.missing(v), N);
      const double f = std::isfinite(sum[v].eaf) ? sum[v].eaf : 0.0;
      fill[v] = {static_cast<float>((1 - f) * (1 - f)), static_cast<float>(2 * f * (1 - f)),
                 static_cast<float>(f * f)};
    }
    spec.fill = &fill;
    DMat Mv = dsub(M.m(), 0, N, 0, nv * nc);
    be.build_moments(blk, 0, nv, spec, Mv);
    DMat Gv = dsub(Gd.m(), 0, a, 0, nv * nc);
    be.gemm(true, false, 1.0, Ld.m(), Mv, 0.0, Gv);
    be.download(Gv, Gh.data());
    std::vector<std::string> rows(nv);
#pragma omp parallel for schedule(dynamic, 16)
    for (long v = 0; v < static_cast<long>(nv); ++v) try {
      const auto& inf = blk.info[v];
      if (!extract.empty() && !extract.count(inf.id) && !extract.count(inf.rsid)) continue;
      if (cond_ids.count(inf.id) || cond_ids.count(inf.rsid)) continue;
      if (!(sum[v].maf >= opt.min_maf) || (opt.min_info > 0 && !(sum[v].info >= opt.min_info))) continue;
      const double* G = Gh.data() + static_cast<size_t>(v) * nc * a;
      auto g = [&](int row, int col) { return G[row + static_cast<size_t>(col) * a]; };
      auto tri = [&](int x, int y) {
        if (x > y) std::swap(x, y);
        return x * k - x * (x - 1) / 2 + (y - x);
      };
      Mat XC(p, k), A(k, k), B(k, q);
      for (int i = 0; i < k; ++i) {
        for (size_t c = 0; c < p; ++c) XC(c, i) = g(1 + q + c, i);
        for (int j = 0; j < k; ++j) A(i, j) = g(0, k + T + tri(i, j));
        for (size_t t = 0; t < q; ++t) B(i, t) = g(1 + t, i);
      }
      Vec before(k);
      for (int i = 0; i < k; ++i) before[i] = A(i, i);
      Mat Y = XC;
      chol_solve(Lc, Y);
      for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j) A(i, j) -= dot(XC.col(i), Y.col(j), p);
      std::ostringstream os;
      os << inf.chrom << '\t' << inf.pos << '\t' << inf.id << '\t' << inf.rsid << '\t' << inf.a1
         << '\t' << inf.a2 << '\t' << n << '\t' << fmt_g(sum[v].eaf) << '\t' << fmt_g(sum[v].info);
      Mat La = A;
      double lambda = nan, chi2 = nan, pv = nan, lp = nan;
      bool ok = cholesky_full_rank(La, before) && sum[v].maf > 0;
      Mat beta;
      if (ok) {
        beta = B;
        chol_solve(La, beta);  // k x q
        Mat H = matmul(B, beta, true, false);  // q x q = B' A^-1 B
        Mat E1 = E0;
        for (size_t s = 0; s < q; ++s)
          for (size_t t = 0; t < q; ++t) E1(s, t) -= H(s, t);
        Mat E1c = E1;
        if (cholesky(E1c)) {
          const double logL = chol_logdet(E1c) - logdetE0;
          lambda = std::exp(logL);
          const double nu = static_cast<double>(n) - p - k;
          chi2 = -(nu - (static_cast<double>(q) - k + 1) / 2.0) * logL;
          pv = chi2_sf(chi2, static_cast<double>(q * k));
          lp = -chi2_log10_sf(chi2, static_cast<double>(q * k));
        } else {
          ok = false;
        }
      }
      if (k == 1) {
        Mat Ainv = A;
        const bool inv_ok = ok && spd_inverse(Ainv);
        for (size_t t = 0; t < q; ++t) {
          if (!inv_ok) {
            os << "\tNA\tNA";
            continue;
          }
          const double b = beta(0, t);
          const double rss = E0(t, t) - b * B(0, t);
          const double s2 = rss / (static_cast<double>(n) - p - 1);
          os << '\t' << fmt_g(b) << '\t' << fmt_g(std::sqrt(s2 * Ainv(0, 0)));
        }
      }
      os << '\t' << fmt_g(lambda) << '\t' << fmt_g(chi2) << '\t' << q * k << '\t' << fmt_g(pv)
         << '\t' << fmt_g(lp) << '\n';
      rows[v] = os.str();
    } catch (const std::exception&) {
      rows[v].clear();  // numerical failure: variant omitted
    }
    for (auto& r : rows) w.write(r);
  }
}

}  // namespace pg
