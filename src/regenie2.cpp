// REGENIE-style step 2: single-variant score tests on LOCO-adjusted phenotypes.
// QT: linear model on y - LOCO with covariates projected out.
// BT: logistic null model with the LOCO prediction as offset; score test, with
//     saddlepoint (SPA) or Firth correction when the score p-value < --pthresh.
#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>
#include <limits>
#include <sstream>

#include "assoc.hpp"
#include "regenie.hpp"
#include "stats.hpp"
#include "util.hpp"

namespace pg {

void run_genetests(const Options& opt, GenoSource& geno, Dataset& ds, Backend& be,
                   const std::map<std::string, LocoPred>& preds);

const Vec& LocoPred::get(const std::string& chr) const {
  // Keys are canonical labels, so "chr1", "01" and "1" all find the same row.
  const auto it = by_chr.find(norm_chr(chr));
  if (it == by_chr.end())
    fail("no LOCO prediction for chromosome " + chr + " (was it included in step 1?)");
  return it->second;
}

std::map<std::string, LocoPred> read_pred_list(const std::string& path, const Dataset& ds) {
  std::map<std::string, LocoPred> out;
  std::unordered_map<std::string, size_t> idx;
  for (size_t i = 0; i < ds.N; ++i) {
    idx[ds.fid[i] + "_" + ds.iid[i]] = i;
    idx[ds.iid[i] + "_" + ds.iid[i]] = i;
  }
  LineReader in(path);
  std::string line;
  while (in.next(line)) {
    auto f = split_ws(line);
    if (f.size() < 2) continue;
    LocoPred lp;
    LineReader lf(f[1]);
    std::string l2;
    if (!lf.next(l2)) fail("empty LOCO file " + f[1]);
    auto hdr = split_ws(l2);
    std::vector<long> col2sample(hdr.size(), -1);
    size_t matched = 0;
    for (size_t c = 1; c < hdr.size(); ++c) {
      auto it = idx.find(hdr[c]);
      if (it != idx.end()) {
        col2sample[c] = static_cast<long>(it->second);
        ++matched;
      }
    }
    if (matched < ds.N)
      fail("LOCO file " + f[1] + " lacks " + std::to_string(ds.N - matched) +
           " analysed samples; rerun step 1 on the same samples");
    while (lf.next(l2)) {
      auto v = split_ws(l2);
      if (v.empty()) continue;
      // NA (REGENIE writes it for samples whose phenotype is missing) is kept as NaN, so
      // that a sample with a phenotype but without a prediction is reported, not set to 0.
      Vec pred(ds.N, std::numeric_limits<double>::quiet_NaN());
      for (size_t c = 1; c < v.size() && c < hdr.size(); ++c)
        if (col2sample[c] >= 0) {
          double x;
          if (parse_double(v[c], x)) pred[col2sample[c]] = x;
        }
      lp.by_chr[norm_chr(v[0])] = std::move(pred);
    }
    out[f[0]] = std::move(lp);
  }
  return out;
}

Step2Null make_step2_null(const Dataset& ds, size_t j, const Vec& loco_in, Backend& be) {
  const size_t N = ds.N, p = ds.C.c;
  Step2Null s;
  s.bt = ds.is_bt[j];
  s.mask = ds.pheno_mask(j);
  Vec loco = loco_in;
  for (size_t i = 0; i < N; ++i)
    if (!std::isfinite(loco[i])) {
      if (s.mask[i])
        fail("sample " + ds.iid[i] + " has a value for phenotype " + ds.pheno_names[j] +
             " but no LOCO prediction (NA in the step-1 file); run step 1 with the same phenotype"
             " values, or remove such samples");
      loco[i] = 0.0;
    }
  s.y.assign(N, 0.0);
  for (size_t i = 0; i < N; ++i)
    if (s.mask[i]) s.y[i] = ds.Y(i, j);
  NullFit nf;
  if (s.bt) {
    s.offset = loco;
    nf = fit_logistic_null(s.y, ds.C, s.mask, &s.offset);
    s.mu = nf.mu;
  } else {
    // LOCO files hold predictions for the covariate-adjusted phenotype in units of
    // its scale ||residual|| / sqrt(n - p) (REGENIE's convention); convert them back.
    const NullFit n0 = fit_linear_null(s.y, ds.C, s.mask);
    double ss0 = 0;
    for (size_t i = 0; i < N; ++i) ss0 += n0.resid[i] * n0.resid[i];
    const double scale_y = std::sqrt(ss0 / std::max<double>(1.0, static_cast<double>(n0.n) - p));
    Vec y2(N, 0.0);
    for (size_t i = 0; i < N; ++i)
      if (s.mask[i]) y2[i] = s.y[i] - scale_y * loco[i];
    nf = fit_linear_null(y2, ds.C, s.mask);
  }
  s.n = nf.n;
  s.r = nf.resid;
  s.v = nf.w;
  double rss = 0;
  for (size_t i = 0; i < N; ++i) rss += s.r[i] * s.r[i];
  s.sigma2 = s.bt ? 1.0 : rss / std::max<double>(1.0, static_cast<double>(s.n) - p);
  s.CtVC_chol = nf.CtWC_chol;
  s.a = 3 + static_cast<int>(p);
  Mat Lh(N, s.a);
  for (size_t i = 0; i < N; ++i) {
    const double m = s.mask[i] ? 1.0 : 0.0;
    Lh(i, 0) = m;
    Lh(i, 1) = s.r[i] * m;
    Lh(i, 2) = s.v[i] * m;
    for (size_t c = 0; c < p; ++c) Lh(i, 3 + c) = s.v[i] * m * ds.C(i, c);
  }
  s.L = DBuf(&be, N, s.a);
  be.upload(s.L.m(), Lh.data());
  return s;
}

namespace {

// Two-sided saddlepoint p-value for the logistic score S = sum g_i (y_i - mu_i).
// Returns false (and sets nothing) when the saddlepoint equation has no usable
// root, e.g. when the observed score is the most extreme one possible.
bool spa_pvalue(const Vec& g, const Vec& mu, const std::vector<uint8_t>& mask, double S,
                double& pval, double& log10p) {
  std::vector<double> gg, eta, mm;
  for (size_t i = 0; i < g.size(); ++i) {
    if (!mask[i] || g[i] == 0.0) continue;
    gg.push_back(g[i]);
    const double m = std::min(std::max(mu[i], 1e-12), 1 - 1e-12);
    mm.push_back(m);
    eta.push_back(std::log(m / (1 - m)));
  }
  auto K = [&](double t) {
    double s = 0;
    for (size_t i = 0; i < gg.size(); ++i)
      s += log1pexp(eta[i] + t * gg[i]) - log1pexp(eta[i]) - t * gg[i] * mm[i];
    return s;
  };
  auto K1 = [&](double t) {
    double s = 0;
    for (size_t i = 0; i < gg.size(); ++i)
      s += gg[i] * (1.0 / (1.0 + std::exp(-(eta[i] + t * gg[i]))) - mm[i]);
    return s;
  };
  auto K2 = [&](double t) {
    double s = 0;
    for (size_t i = 0; i < gg.size(); ++i) {
      const double sg = 1.0 / (1.0 + std::exp(-(eta[i] + t * gg[i])));
      s += gg[i] * gg[i] * sg * (1 - sg);
    }
    return s;
  };
  // log of one tail probability at q (upper if q > 0, lower if q < 0).
  auto log_tail = [&](double q, bool& ok) -> double {
    ok = false;
    double lo = -1.0, hi = 1.0;
    int guard = 0;
    while (K1(lo) > q && guard++ < 200) lo *= 2;
    guard = 0;
    while (K1(hi) < q && guard++ < 200) hi *= 2;
    double t = 0.0;
    for (int it = 0; it < 200; ++it) {
      t = 0.5 * (lo + hi);
      if (K1(t) < q)
        lo = t;
      else
        hi = t;
      if (hi - lo < 1e-12 * std::max(1.0, std::fabs(t))) break;
    }
    const double w2 = 2.0 * (t * q - K(t));
    if (!(w2 > 0)) return 0.0;
    const double w = (t > 0 ? 1 : -1) * std::sqrt(w2);
    const double v = t * std::sqrt(K2(t));
    if (!(v / w > 0)) return 0.0;
    const double z = w + std::log(v / w) / w;
    ok = true;
    return (q > 0) ? log_norm_sf(z) : log_norm_sf(-z);
  };
  const double aq = std::fabs(S);
  bool ok1 = false, ok2 = false;
  const double l1 = log_tail(aq, ok1), l2 = log_tail(-aq, ok2);
  if (!ok1 || !ok2) return false;
  const double mx = std::max(l1, l2);
  const double lp = mx + std::log(std::exp(l1 - mx) + std::exp(l2 - mx));
  if (!std::isfinite(lp)) return false;
  log10p = std::min(0.0, lp / std::log(10.0));
  pval = std::min(1.0, std::exp(lp));
  return true;
}

}  // namespace

Step2Stat step2_finish(const Dataset& ds, const Step2Null& nul, double U, double Var,
                       const Vec* x_dense, const Options& opt) {
  Step2Stat st;
  if (!(Var > 1e-12)) {
    st.note = "TEST_FAIL";
    st.chi2 = st.beta = st.se = std::numeric_limits<double>::quiet_NaN();
    st.log10p = st.chi2;
    return st;
  }
  if (!nul.bt) {
    st.beta = U / Var;
    st.se = std::sqrt(nul.sigma2 / Var);
    st.chi2 = U * U / (nul.sigma2 * Var);
    st.log10p = -chi2_log10_sf(st.chi2, 1);
    return st;
  }
  st.beta = U / Var;
  st.se = 1.0 / std::sqrt(Var);
  st.chi2 = U * U / Var;
  const double p0 = chi2_sf(st.chi2, 1);
  st.log10p = -chi2_log10_sf(st.chi2, 1);
  if (p0 >= opt.pthresh || opt.bt_correction == BtCorrection::None || !x_dense) return st;

  const size_t N = ds.N, p = ds.C.c;
  bool spa_failed = false;
  if (opt.bt_correction == BtCorrection::SPA) {
    // Covariate-adjusted genotype g = x - C (C'VC)^-1 C'V x.
    Vec cvx(p, 0.0);
    for (size_t i = 0; i < N; ++i)
      if (nul.mask[i])
        for (size_t c = 0; c < p; ++c) cvx[c] += nul.v[i] * ds.C(i, c) * (*x_dense)[i];
    chol_solve(nul.CtVC_chol, cvx);
    Vec g(N, 0.0);
    for (size_t i = 0; i < N; ++i) {
      if (!nul.mask[i]) continue;
      double s = (*x_dense)[i];
      for (size_t c = 0; c < p; ++c) s -= ds.C(i, c) * cvx[c];
      g[i] = s;
    }
    double pv = 1.0, l10 = 0.0;
    if (spa_pvalue(g, nul.mu, nul.mask, U, pv, l10)) {
      st.log10p = -l10;
      st.chi2 = chi2_isf_logp(l10 * std::log(10.0), 1);
      if (st.chi2 > 0) st.se = std::fabs(st.beta) / std::sqrt(st.chi2);
      st.note = "SPA";
      return st;
    }
    spa_failed = true;  // fall through to the Firth test, which always has a solution
  }
  // Firth: penalised LRT for the genotype term, LOCO offset, covariates re-estimated.
  Mat Z(N, p + 1);
  for (size_t c = 0; c < p; ++c) std::copy(ds.C.col(c), ds.C.col(c) + N, Z.col(c));
  std::copy(x_dense->begin(), x_dense->end(), Z.col(p));
  FirthResult f0 = firth_logistic(nul.y, Z, nul.mask, &nul.offset, {static_cast<int>(p)});
  FirthResult f1 = firth_logistic(nul.y, Z, nul.mask, &nul.offset, {}, &f0.beta);
  if (!f0.converged || !f1.converged) {
    // No corrected result: do not report the uncorrected one as if it were.
    st.beta = st.se = st.chi2 = st.log10p = std::numeric_limits<double>::quiet_NaN();
    st.note = spa_failed ? "SPA_FAIL" : "FIRTH_FAIL";
    return st;
  }
  const double lrt = std::max(0.0, 2.0 * (f1.pen_loglik - f0.pen_loglik));
  st.beta = f1.beta[p];
  st.chi2 = lrt;
  st.log10p = -chi2_log10_sf(lrt, 1);
  st.se = lrt > 0 ? std::fabs(st.beta) / std::sqrt(lrt) : std::numeric_limits<double>::quiet_NaN();
  st.note = spa_failed ? "FIRTH(SPA_FAIL)" : "FIRTH";
  return st;
}

void step2_score_parts(const Dataset& ds, const Step2Null& nul, const Vec& x, double& U, double& Var) {
  const size_t N = ds.N, p = ds.C.c;
  double xvx = 0;
  U = 0;
  Vec cvx(p, 0.0);
  for (size_t i = 0; i < N; ++i) {
    if (!nul.mask[i]) continue;
    U += nul.r[i] * x[i];
    xvx += nul.v[i] * x[i] * x[i];
    for (size_t c = 0; c < p; ++c) cvx[c] += nul.v[i] * ds.C(i, c) * x[i];
  }
  Vec sol = cvx;
  chol_solve(nul.CtVC_chol, sol);
  Var = xvx - dot(cvx.data(), sol.data(), p);
}

Step2Stat step2_test_vector(const Dataset& ds, const Step2Null& nul, const Vec& x,
                            const Options& opt) {
  double U = 0, Var = 0;
  step2_score_parts(ds, nul, x, U, Var);
  return step2_finish(ds, nul, U, Var, &x, opt);
}

void run_step2(const Options& opt, GenoSource& geno, Dataset& ds, Backend& be) {
  const size_t N = ds.N, p = ds.C.c, q = ds.pheno_names.size();
  auto preds = read_pred_list(opt.pred_list, ds);
  for (const auto& pn : ds.pheno_names)
    if (!preds.count(pn)) fail("phenotype " + pn + " is not in " + opt.pred_list);
  if (opt.gene_based()) {
    run_genetests(opt, geno, ds, be, preds);
    return;
  }
  const auto extract = read_extract(opt.extract_file);
  std::vector<std::unique_ptr<TsvWriter>> outs(q);
  for (size_t j = 0; j < q; ++j) {
    const std::string path = opt.out + "_" + ds.pheno_names[j] + ".regenie";
    outs[j] = std::make_unique<TsvWriter>(path);
    outs[j]->write("CHROM GENPOS ID ALLELE0 ALLELE1 A1FREQ INFO N TEST BETA SE CHISQ LOG10P EXTRA\n");
    log_msg("Writing %s", path.c_str());
  }
  MomentSpec spec = model_spec(GeneticModel::Additive);
  const int nc = spec.ncol();
  const size_t chunk = auto_chunk(N, nc, opt.chunk);
  DBuf M(&be, N, chunk * nc);
  const int amax = 3 + static_cast<int>(p);
  DBuf Gd(&be, amax, chunk * nc);
  std::vector<double> Gh(static_cast<size_t>(amax) * chunk * nc);
  std::vector<std::unique_ptr<Step2Null>> nulls(q);
  std::vector<std::string> null_chr(q);
  std::vector<std::array<float, 3>> fill;
  ProbBlock blk;
  size_t tested = 0, corrected = 0;
  const double t0 = wall_seconds();

  while (geno.read_chunk(chunk, blk) > 0) {
    const size_t nv = blk.nvar;
    std::vector<VariantSummary> sum(nv);
    std::vector<uint8_t> keep(nv, 1);
    fill.assign(nv, {0, 0, 0});
#pragma omp parallel for schedule(static)
    for (long v = 0; v < static_cast<long>(nv); ++v) {
      sum[v] = summarize_variant(blk.probs(v), blk.missing(v), N);
      const double f = std::isfinite(sum[v].eaf) ? sum[v].eaf : 0.0;
      fill[v] = {static_cast<float>((1 - f) * (1 - f)), static_cast<float>(2 * f * (1 - f)),
                 static_cast<float>(f * f)};
      const double mac = 2.0 * sum[v].n_called * sum[v].maf;
      if (!(mac >= opt.min_mac) || !(sum[v].maf >= opt.min_maf) || (opt.min_info > 0 && !(sum[v].info >= opt.min_info)))
        keep[v] = 0;
      const auto& inf = blk.info[v];
      if (!extract.empty() && !extract.count(inf.id) && !extract.count(inf.rsid)) keep[v] = 0;
    }
    spec.fill = &fill;
    DMat Mv = dsub(M.m(), 0, N, 0, nv * nc);
    be.build_moments(blk, 0, nv, spec, Mv);

    // Process runs of variants on the same chromosome.
    size_t v0 = 0;
    while (v0 < nv) {
      size_t v1 = v0;
      while (v1 < nv && blk.info[v1].chrom == blk.info[v0].chrom) ++v1;
      const std::string& chr = blk.info[v0].chrom;
      for (size_t j = 0; j < q; ++j) {
        if (!nulls[j] || null_chr[j] != chr) {
          nulls[j] = std::make_unique<Step2Null>(make_step2_null(ds, j, preds[ds.pheno_names[j]].get(chr), be));
          null_chr[j] = chr;
        }
        Step2Null& nul = *nulls[j];
        const int a = nul.a;
        DMat Ms = dsub(M.m(), 0, N, v0 * nc, (v1 - v0) * nc);
        DMat Gv = dsub(Gd.m(), 0, a, 0, (v1 - v0) * nc);
        be.gemm(true, false, 1.0, nul.L.m(), Ms, 0.0, Gv);
        be.download(Gv, Gh.data());
        std::vector<std::string> rows(v1 - v0);
        size_t ncorr = 0;
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : ncorr)
        for (long vv = 0; vv < static_cast<long>(v1 - v0); ++vv) {
          const size_t v = v0 + vv;
          if (!keep[v]) continue;
          const double* G = Gh.data() + static_cast<size_t>(vv) * nc * a;
          auto g = [&](int row, int col) { return G[row + static_cast<size_t>(col) * a]; };
          const double U = g(1, 0);
          const double xvx = g(2, 2);  // sum v * E[x]^2 (MM column)
          Vec cvx(p);
          for (size_t c = 0; c < p; ++c) cvx[c] = g(3 + c, 0);
          Vec sol = cvx;
          chol_solve(nul.CtVC_chol, sol);  // factor of the null model; cannot fail here
          const double Var = xvx - dot(cvx.data(), sol.data(), p);
          Vec xd;
          const Vec* xp = nullptr;
          if (nul.bt && opt.bt_correction != BtCorrection::None && Var > 0 &&
              chi2_sf(U * U / Var, 1) < opt.pthresh) {
            xd.resize(N);
            const float* pr = blk.probs(v);
            const uint8_t* ms = blk.missing(v);
            for (size_t i = 0; i < N; ++i)
              xd[i] = ms[i] ? 2 * sum[v].eaf : pr[N + i] + 2.0 * pr[2 * N + i];
            xp = &xd;
            ++ncorr;
          }
          Step2Stat st;
          try {
            st = step2_finish(ds, nul, U, Var, xp, opt);
          } catch (const std::exception&) {
            st.beta = st.se = st.chi2 = st.log10p = std::numeric_limits<double>::quiet_NaN();
            st.note = "TEST_FAIL";
          }
          size_t nused = 0;
          for (size_t i = 0; i < N; ++i) nused += nul.mask[i];
          const auto& inf = blk.info[v];
          std::ostringstream os;
          os << inf.chrom << ' ' << inf.pos << ' ' << inf.name() << ' ' << inf.a1 << ' ' << inf.a2
             << ' ' << fmt_g(sum[v].eaf) << ' ' << fmt_g(sum[v].info) << ' ' << nused << " ADD "
             << fmt_g(st.beta) << ' ' << fmt_g(st.se) << ' ' << fmt_g(st.chi2) << ' '
             << fmt_g(st.log10p) << ' ' << (st.note.empty() ? "NA" : st.note) << '\n';
          rows[vv] = os.str();
        }
        corrected += ncorr;
        for (auto& r : rows) outs[j]->write(r);
      }
      v0 = v1;
    }
    for (size_t v = 0; v < nv; ++v) tested += keep[v];
  }
  log_msg("Step 2: tested %zu variants x %zu phenotype(s); %zu BT tests corrected (%.1fs)", tested,
          q, corrected, wall_seconds() - t0);
}

}  // namespace pg
