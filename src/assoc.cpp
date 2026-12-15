// SNPTEST-style single-variant association on genotype probabilities.
//
// Methods:
//   threshold  hard calls (max probability >= --call-threshold), ordinary GLM
//   expected   expected genotype encodings (dosage), ordinary GLM
//   score      score test of the missing-data likelihood (genotype uncertainty)
//   ml         maximum likelihood of the missing-data likelihood (Newton-Raphson)
//   em         maximum likelihood of the missing-data likelihood (EM)
//   newml      ML for case/control additive tests with line search from the score step
//
// Fast path (GPU or BLAS): genotype moments are built for a chunk of variants and
// reduced against per-phenotype sample weights in one GEMM. This gives exact
// linear regression for expected/threshold (with per-variant missingness handled by
// downdating) and exact score tests (linear and logistic) for variants without
// missing genotypes. Everything else runs through the per-variant engine (mixglm).
#include "assoc.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

#include "glm.hpp"
#include "mixglm.hpp"
#include "stats.hpp"
#include "util.hpp"

namespace pg {

static const double kNaN = std::numeric_limits<double>::quiet_NaN();

MomentSpec model_spec(GeneticModel m) {
  MomentSpec s;
  s.k0 = 1;
  auto set1 = [&](double a, double b, double c) {
    s.enc[0][0] = a;
    s.enc[1][0] = b;
    s.enc[2][0] = c;
  };
  switch (m) {
    case GeneticModel::Additive: set1(0, 1, 2); break;
    case GeneticModel::Dominant: set1(0, 1, 1); break;
    case GeneticModel::Recessive: set1(0, 0, 1); break;
    case GeneticModel::Heterozygote: set1(0, 1, 0); break;
    case GeneticModel::General:
      s.k0 = 2;
      s.enc[0][0] = 0; s.enc[0][1] = 0;
      s.enc[1][0] = 1; s.enc[1][1] = 0;
      s.enc[2][0] = 0; s.enc[2][1] = 1;
      break;
  }
  return s;
}

std::vector<std::string> model_param_names(GeneticModel m) {
  switch (m) {
    case GeneticModel::Additive: return {"ADD"};
    case GeneticModel::Dominant: return {"DOM"};
    case GeneticModel::Recessive: return {"REC"};
    case GeneticModel::Heterozygote: return {"HET"};
    case GeneticModel::General: return {"AB", "BB"};
  }
  return {};
}

VariantSummary summarize_variant(const float* p, const uint8_t* miss, size_t N) {
  VariantSummary s;
  double sum = 0.0, var = 0.0;
  for (size_t i = 0; i < N; ++i) {
    if (miss[i]) continue;
    const double p1 = p[N + i], p2 = p[2 * N + i];
    const double e = p1 + 2 * p2, e2 = p1 + 4 * p2;
    sum += e;
    var += e2 - e * e;
    ++s.n_called;
  }
  if (s.n_called == 0) {
    s.eaf = s.maf = kNaN;
    s.info = kNaN;
    return s;
  }
  s.eaf = sum / (2.0 * s.n_called);
  s.maf = std::min(s.eaf, 1 - s.eaf);
  const double denom = 2.0 * s.n_called * s.eaf * (1 - s.eaf);
  s.info = denom > 1e-12 ? 1.0 - var / denom : 1.0;
  return s;
}

std::unordered_set<std::string> read_extract(const std::string& path) {
  std::unordered_set<std::string> s;
  if (path.empty()) return s;
  LineReader in(path);
  std::string line;
  while (in.next(line)) {
    auto f = split_ws(line);
    if (!f.empty()) s.insert(f[0]);
  }
  return s;
}

size_t auto_chunk(size_t N, int ncol, size_t requested) {
  if (requested) return requested;
  const double budget = 768.0 * 1024 * 1024;  // bytes for the moment matrix
  size_t c = static_cast<size_t>(budget / (static_cast<double>(N) * ncol * 8.0));
  return std::max<size_t>(8, std::min<size_t>(c, 2048));
}

void add_condition_covariates(const Options& opt, GenoSource& geno, Dataset& ds,
                              std::unordered_set<std::string>& cond_ids) {
  for (const auto& id : opt.condition_ids)
    if (!id.empty()) cond_ids.insert(id);
  if (!opt.condition_list.empty()) {
    auto s = read_extract(opt.condition_list);
    cond_ids.insert(s.begin(), s.end());
  }
  if (cond_ids.empty()) return;
  std::unordered_set<std::string> found;
  ProbBlock blk;
  std::vector<std::vector<double>> cols;
  std::vector<std::string> names;
  while (geno.read_chunk(256, blk) > 0) {
    for (size_t v = 0; v < blk.nvar; ++v) {
      const auto& info = blk.info[v];
      std::string hit;
      if (cond_ids.count(info.id)) hit = info.id;
      else if (cond_ids.count(info.rsid)) hit = info.rsid;
      if (hit.empty() || found.count(hit)) continue;
      found.insert(hit);
      const float* p = blk.probs(v);
      const uint8_t* ms = blk.missing(v);
      const size_t N = blk.N;
      VariantSummary s = summarize_variant(p, ms, N);
      std::vector<double> d(N);
      for (size_t i = 0; i < N; ++i) d[i] = ms[i] ? 2 * s.eaf : p[N + i] + 2.0 * p[2 * N + i];
      cols.push_back(std::move(d));
      names.push_back("cond:" + hit);
    }
  }
  geno.rewind();
  for (const auto& id : cond_ids)
    if (!found.count(id)) log_msg("Warning: conditioning variant %s not found", id.c_str());
  if (cols.empty()) return;
  Mat C2(ds.N, ds.C.c + cols.size());
  for (size_t j = 0; j < ds.C.c; ++j) std::copy(ds.C.col(j), ds.C.col(j) + ds.N, C2.col(j));
  for (size_t j = 0; j < cols.size(); ++j)
    std::copy(cols[j].begin(), cols[j].end(), C2.col(ds.C.c + j));
  ds.C = std::move(C2);
  for (auto& n : names) ds.covar_names.push_back(n);
  const std::string inter = ds.interaction_col >= 0 ? ds.covar_names[ds.interaction_col] : "";
  drop_collinear(ds.C, ds.covar_names, nullptr);
  if (!inter.empty())
    for (size_t j = 0; j < ds.covar_names.size(); ++j)
      if (ds.covar_names[j] == inter) ds.interaction_col = static_cast<int>(j);
  log_msg("Conditioning on %zu variant(s)", cols.size());
}

namespace {

struct Result {
  std::string test = "NA";
  Vec beta, se;
  double chi2 = kNaN, p = kNaN, log10p = kNaN;
  int df = 0;
  double chi2_int = kNaN, p_int = kNaN;
  int df_int = 0;
  Vec cov_beta, cov_se;
  std::string note;
};

void set_p(Result& r) {
  if (std::isfinite(r.chi2) && r.df > 0) {
    r.p = chi2_sf(r.chi2, r.df);
    r.log10p = -chi2_log10_sf(r.chi2, r.df);
  }
  if (std::isfinite(r.chi2_int) && r.df_int > 0) r.p_int = chi2_sf(r.chi2_int, r.df_int);
}

// Per-phenotype state for the association run.
struct PhenoCtx {
  size_t j = 0;
  bool bt = false;
  std::vector<uint8_t> mask;
  size_t n_mask = 0;
  NullFit nf;
  Vec y;            // masked phenotype (0 outside mask)
  Mat CtC;          // C' C over mask
  Vec Cty;
  double yty = 0;
  Mat Igg_chol;     // C' W C over mask (W = 1 linear, mu(1-mu) logistic), Cholesky
  DBuf L;           // N x a weights on the backend
  int a = 0;
};

// Builds the per-individual engine data for one variant.
bool make_mixdata(const ProbBlock& blk, size_t v, const PhenoCtx& pc, const Dataset& ds,
                  const MomentSpec& spec, Method method, double thr, MixData& d) {
  const size_t N = blk.N;
  const float* p = blk.probs(v);
  const uint8_t* ms = blk.missing(v);
  const int k0 = spec.k0, k = spec.k(), pp = static_cast<int>(ds.C.c);
  const bool mix = (method == Method::Score || method == Method::ML || method == Method::EM ||
                    method == Method::NewML);
  std::vector<size_t> rows;
  rows.reserve(N);
  for (size_t i = 0; i < N; ++i)
    if (pc.mask[i] && !ms[i]) rows.push_back(i);
  d = MixData{};
  d.n = rows.size();
  d.p = pp;
  d.k = k;
  d.S = mix ? 3 : 1;
  d.binary = pc.bt;
  if (d.n < static_cast<size_t>(pp + k + 10)) return false;
  if (pc.bt) {
    size_t ncase = 0;
    for (size_t i : rows) ncase += ds.Y(i, pc.j) == 1.0;
    if (ncase < 2 || ncase + 2 > d.n) return false;
  }
  d.y.resize(d.n);
  d.C.resize(d.n, pp);
  d.P.assign(d.n * d.S, 0.0);
  d.X.assign(d.n * d.S * k, 0.0);
  for (size_t r = 0; r < d.n; ++r) {
    const size_t i = rows[r];
    d.y[r] = ds.Y(i, pc.j);
    for (int c = 0; c < pp; ++c) d.C(r, c) = ds.C(i, c);
    const double e = spec.E ? spec.E[i] : 0.0;
    const double ps[3] = {p[i], p[N + i], p[2 * N + i]};
    auto enc = [&](int s, double* x) {
      for (int a = 0; a < k0; ++a) {
        x[a] = spec.enc[s][a];
        if (spec.E) x[k0 + a] = spec.enc[s][a] * e;
      }
    };
    if (mix) {
      for (int s = 0; s < 3; ++s) {
        d.P[r * 3 + s] = ps[s];
        enc(s, &d.X[(r * 3 + s) * k]);
      }
    } else {
      d.P[r] = 1.0;
      double* x = &d.X[r * k];
      // threshold probabilities were already converted to one-hot, so the
      // expectation equals the called genotype's encoding.
      for (int s = 0; s < 3; ++s) {
        double xs[4];
        enc(s, xs);
        for (int a = 0; a < k; ++a) x[a] += ps[s] * xs[a];
      }
      (void)thr;
    }
  }
  return true;
}

void fill_wald(const MixFit& f, const MixData& d, const std::vector<uint8_t>& free, Result& r,
               bool small_sample_correction) {
  const int D = d.dim();
  std::vector<int> fr;
  for (int j = 0; j < D; ++j)
    if (free[j]) fr.push_back(j);
  Mat I(fr.size(), fr.size());
  for (size_t a = 0; a < fr.size(); ++a)
    for (size_t b = 0; b < fr.size(); ++b) I(a, b) = f.info(fr[a], fr[b]);
  r.beta.assign(d.k, kNaN);
  r.se.assign(d.k, kNaN);
  for (int a = 0; a < d.k; ++a) r.beta[a] = f.th[d.p + a];
  if (!spd_inverse(I)) return;
  double scale = 1.0;
  if (small_sample_correction && !d.binary) {
    const double dfreg = d.p + d.k;
    if (d.n > dfreg) scale = static_cast<double>(d.n) / (d.n - dfreg);
  }
  for (size_t a = 0; a < fr.size(); ++a) {
    const int j = fr[a];
    if (j >= d.p && j < d.p + d.k) r.se[j - d.p] = std::sqrt(I(a, a) * scale);
  }
  r.cov_beta.assign(d.p, kNaN);
  r.cov_se.assign(d.p, kNaN);
  for (size_t a = 0; a < fr.size(); ++a) {
    const int j = fr[a];
    if (j < d.p) {
      r.cov_beta[j] = f.th[j];
      r.cov_se[j] = std::sqrt(I(a, a) * scale);
    }
  }
}

double wald_chi2(const MixFit& f, const MixData& d, const std::vector<uint8_t>& free,
                 const std::vector<int>& tested, bool ssc) {
  const int D = d.dim();
  std::vector<int> fr;
  for (int j = 0; j < D; ++j)
    if (free[j]) fr.push_back(j);
  Mat I(fr.size(), fr.size());
  for (size_t a = 0; a < fr.size(); ++a)
    for (size_t b = 0; b < fr.size(); ++b) I(a, b) = f.info(fr[a], fr[b]);
  if (!spd_inverse(I)) return kNaN;
  std::vector<int> pos;
  for (int t : tested)
    for (size_t a = 0; a < fr.size(); ++a)
      if (fr[a] == t) pos.push_back(static_cast<int>(a));
  Mat V(pos.size(), pos.size());
  Vec b(pos.size());
  double scale = 1.0;
  if (ssc && !d.binary && d.n > static_cast<size_t>(d.p + d.k))
    scale = static_cast<double>(d.n) / (d.n - d.p - d.k);
  for (size_t a = 0; a < pos.size(); ++a) {
    b[a] = f.th[fr[pos[a]]];
    for (size_t c = 0; c < pos.size(); ++c) V(a, c) = I(pos[a], pos[c]) * scale;
  }
  if (!cholesky(V)) return kNaN;
  Vec x = b;
  chol_solve(V, x);
  return dot(b.data(), x.data(), b.size());
}

// The tested effects cannot be estimated: no statistic rather than an arbitrary one.
void set_singular(Result& r, int k) {
  r = Result{};
  r.note = "singular";
  r.beta.assign(k, kNaN);
  r.se.assign(k, kNaN);
  r.test = "NA";
}

// Per-variant engine analysis.
Result engine_test(const MixData& d, Method method, int k0, bool interaction, const Options& opt) {
  Result r;
  const int D = d.dim(), k = d.k, p = d.p;
  std::vector<uint8_t> all(D, 1);
  std::vector<int> tested_joint, tested_int;
  for (int a = 0; a < k; ++a) tested_joint.push_back(p + a);
  for (int a = k0; a < k; ++a) tested_int.push_back(p + a);
  std::vector<uint8_t> main_only = all;
  for (int t : tested_int) main_only[t] = 0;
  std::vector<uint8_t> null_free = all;
  for (int t : tested_joint) null_free[t] = 0;

  Vec th0 = mix_null_start(d);
  const double ll0 = mix_loglik(d, th0);
  const int maxit = opt.max_iter;
  const double tol = opt.tol;

  auto fit = [&](const std::vector<uint8_t>& fr, const Vec& start, bool em) {
    return em ? mix_fit_em(d, fr, start, maxit * 40, tol) : mix_fit_ml(d, fr, start, maxit, tol);
  };

  const MixScore s = mix_score(d, th0, tested_joint, all);
  if (s.collinear) {
    // e.g. the 2-df model when nobody carries one of the homozygous genotypes
    set_singular(r, k);
    return r;
  }
  if (method == Method::Score) {
    if (s.ok && s.info_ratio >= kMinScoreInfo) {
      r.test = "SCORE";
      r.chi2 = s.chi2;
      r.df = k;
      Mat Iinv = s.Istar;
      r.beta.assign(k, kNaN);
      r.se.assign(k, kNaN);
      if (spd_inverse(Iinv)) {
        Vec b = matvec(Iinv, s.U);
        for (int a = 0; a < k; ++a) {
          r.beta[a] = b[a];
          r.se[a] = std::sqrt(Iinv(a, a));
        }
      }
      if (interaction) {
        MixFit fm = fit(main_only, th0, false);
        MixScore si = mix_score(d, fm.th, tested_int, all);
        if (si.ok) {
          r.chi2_int = si.chi2;
          r.df_int = k - k0;
        }
      }
      set_p(r);
      return r;
    }
    r.note = "score_failed_em_lrt";
    // fall through to EM LRT as SNPTEST does
    method = Method::EM;
  }

  const bool em = (method == Method::EM);
  Vec start = th0;
  if (method == Method::NewML) {
    // Start from the one-step score estimate.
    if (s.ok) {
      Mat Iinv = s.Istar;
      if (spd_inverse(Iinv)) {
        Vec b = matvec(Iinv, s.U);
        for (int a = 0; a < k; ++a) start[p + a] = std::max(-10.0, std::min(10.0, b[a]));
      }
    }
  }
  MixFit full = fit(all, start, em);
  if (!full.converged && !em) {
    // Newton trouble: polish with EM.
    MixFit f2 = mix_fit_em(d, all, full.th, maxit * 40, tol);
    if (f2.ll > full.ll) full = f2;
    if (r.note.empty()) r.note = "ml_em_polish";
  }
  fill_wald(full, d, all, r, d.S == 1);
  {
    bool singular = false, separated = false;
    for (int a = 0; a < k; ++a) {
      if (!std::isfinite(r.se[a])) singular = true;
      else if (d.binary && std::fabs(r.beta[a]) > 10 && r.se[a] > 100) separated = true;
    }
    if (singular) r.note = "singular";
    else if (separated) r.note = "separation";
  }
  const bool single = (d.S == 1);
  if (single && (method == Method::Expected || method == Method::Threshold)) {
    r.test = "WALD";
    r.chi2 = wald_chi2(full, d, all, tested_joint, true);
  } else {
    r.test = "LRT";
    r.chi2 = std::max(0.0, 2.0 * (full.ll - ll0));
  }
  r.df = k;
  if (!full.converged && r.note.empty()) r.note = "not_converged";
  if (interaction) {
    if (single && (method == Method::Expected || method == Method::Threshold)) {
      r.chi2_int = wald_chi2(full, d, all, tested_int, true);
    } else {
      Vec st = full.th;
      for (int t : tested_int) st[t] = 0.0;
      MixFit fm = fit(main_only, st, em);
      r.chi2_int = std::max(0.0, 2.0 * (full.ll - fm.ll));
    }
    r.df_int = k - k0;
  }
  set_p(r);
  return r;
}

// Fast batched statistics from the reduced moment matrix G (a x ncol) for one variant.
// Returns false if the variant must go through the engine instead.
bool batched_test(const double* G, int a, const MomentSpec& spec, const PhenoCtx& pc,
                  Method method, const std::vector<int>& miss_rows, const Dataset& ds,
                  Result& r) {
  const int k = spec.k(), T = spec.tri(), p = static_cast<int>(ds.C.c);
  auto g = [&](int row, int col) { return G[row + static_cast<size_t>(col) * a]; };
  auto tri = [&](int x, int y) {
    if (x > y) std::swap(x, y);
    return x * k - x * (x - 1) / 2 + (y - x);
  };
  const int cMean = 0, cS2 = k, cMM = k + T;
  const int rM = 0, rY = 1, rR = 2, rR2 = 3, rV = 4, rMC = 5, rVC = 5 + p;

  if (method == Method::Expected || method == Method::Threshold) {
    if (pc.bt) return false;
    // Exact OLS of y on [C, x] over mask minus missing genotypes (downdated).
    Mat Cc = pc.CtC;
    Vec Cy = pc.Cty;
    double yy = pc.yty;
    double n = static_cast<double>(pc.n_mask);
    for (int i : miss_rows) {
      const double yi = pc.y[i];
      for (int c1 = 0; c1 < p; ++c1) {
        const double ci = ds.C(i, c1);
        Cy[c1] -= ci * yi;
        for (int c2 = 0; c2 < p; ++c2) Cc(c1, c2) -= ci * ds.C(i, c2);
      }
      yy -= yi * yi;
      n -= 1;
    }
    if (n < p + k + 2) {
      r.note = "too_few_samples";
      return true;
    }
    Mat L = Cc;
    if (!cholesky(L)) return false;
    Mat XC(p, k);
    Mat XX(k, k);
    Vec Xy(k);
    for (int i = 0; i < k; ++i) {
      Xy[i] = g(rY, cMean + i);
      for (int c = 0; c < p; ++c) XC(c, i) = g(rMC + c, cMean + i);
      for (int j = 0; j < k; ++j) XX(i, j) = g(rM, cMM + tri(i, j));
    }
    Mat CiXC = XC;
    chol_solve(L, CiXC);
    Vec CiCy = Cy;
    chol_solve(L, CiCy);
    Mat A = XX;
    Vec b = Xy;
    for (int i = 0; i < k; ++i) {
      for (int j = 0; j < k; ++j) A(i, j) -= dot(XC.col(i), CiXC.col(j), p);
      b[i] -= dot(XC.col(i), CiCy.data(), p);
    }
    const double rss0 = yy - dot(Cy.data(), CiCy.data(), p);
    Mat La = A;
    // Monomorphic variants, and genotype terms collinear with each other or the covariates.
    double amax = 0;
    Vec before(k);
    for (int i = 0; i < k; ++i) {
      amax = std::max(amax, A(i, i));
      before[i] = XX(i, i);
    }
    if (!(amax > 1e-10 * std::max(1.0, n)) || !cholesky_full_rank(La, before)) {
      set_singular(r, k);
      return true;
    }
    Vec beta = b;
    chol_solve(La, beta);
    const double expl = dot(b.data(), beta.data(), k);
    const double rss1 = rss0 - expl;
    const double s2 = rss1 / (n - p - k);
    Mat Ainv = A;
    spd_inverse(Ainv);
    r.test = "WALD";
    r.beta = beta;
    r.se.assign(k, kNaN);
    for (int i = 0; i < k; ++i) r.se[i] = std::sqrt(s2 * Ainv(i, i));
    r.chi2 = expl / s2;
    r.df = k;
    set_p(r);
    return true;
  }

  if (method == Method::Score) {
    if (!miss_rows.empty()) return false;
    const double s2 = pc.bt ? 1.0 : pc.nf.sigma2;
    Vec U(k);
    Mat Ibb(k, k), Ibg(k, p), Ic(k, k);  // Ic: complete-data information
    for (int i = 0; i < k; ++i) {
      U[i] = g(rR, cMean + i) / s2;
      for (int j = 0; j < k; ++j) {
        const int t = tri(i, j);
        const double s2v = g(rV, cS2 + t);
        const double miss_info = g(rR2, cS2 + t) - g(rR2, cMM + t);
        Ic(i, j) = s2v / s2;
        Ibb(i, j) = pc.bt ? s2v - miss_info : s2v / s2 - miss_info / (s2 * s2);
      }
      for (int c = 0; c < p; ++c) Ibg(i, c) = (pc.bt ? g(rVC + c, cMean + i) : g(rMC + c, cMean + i) / s2);
    }
    // Efficient information: Ibb - Ibg Igg^{-1} Igb, with Igg = C'WC (/s2 for linear).
    Mat X(p, k);
    for (int i = 0; i < k; ++i)
      for (int c = 0; c < p; ++c) X(c, i) = Ibg(i, c) * (pc.bt ? 1.0 : s2);
    chol_solve(pc.Igg_chol, X);  // (C'WC)^{-1} Igb * s2  -> times Ibg gives Ibg Igg^-1 Igb
    Mat Is = Ibb;
    Vec before(k);
    for (int i = 0; i < k; ++i) before[i] = Ic(i, i);
    for (int i = 0; i < k; ++i)
      for (int j = 0; j < k; ++j) {
        double sacc = 0;
        for (int c = 0; c < p; ++c) sacc += Ibg(i, c) * X(c, j);
        Is(i, j) -= sacc;
        Ic(i, j) -= sacc;
      }
    if (!cholesky_full_rank(Ic, before)) {
      set_singular(r, k);
      return true;
    }
    Mat Li = Is;
    // Too little information for the score approximation: engine (EM LRT), as SNPTEST does.
    if (!cholesky(Li) || std::exp(chol_logdet(Li) - chol_logdet(Ic)) < kMinScoreInfo) return false;
    Vec u = U;
    chol_solve(Li, u);
    r.test = "SCORE";
    r.chi2 = dot(U.data(), u.data(), k);
    r.df = k;
    Mat Iinv = Is;
    spd_inverse(Iinv);
    r.beta = matvec(Iinv, U);
    r.se.assign(k, kNaN);
    for (int i = 0; i < k; ++i) r.se[i] = std::sqrt(Iinv(i, i));
    set_p(r);
    (void)rM;
    return true;
  }
  return false;
}

}  // namespace

void run_assoc(const Options& opt, GenoSource& geno, Dataset& ds, Backend& be) {
  std::unordered_set<std::string> cond_ids;
  add_condition_covariates(opt, geno, ds, cond_ids);
  const auto extract = read_extract(opt.extract_file);
  const bool interaction = ds.interaction_col >= 0;
  const size_t N = ds.N, p = ds.C.c;
  const size_t q = ds.pheno_names.size();
  Vec Evec;
  if (interaction) Evec.assign(ds.C.col(ds.interaction_col), ds.C.col(ds.interaction_col) + N);

  if (opt.method == Method::NewML)
    for (size_t j = 0; j < q; ++j)
      if (!ds.is_bt[j]) fail("--method newml is for case/control phenotypes (as in SNPTEST)");

  // ---- per-phenotype contexts
  std::vector<PhenoCtx> pcs(q);
  const int a = 5 + 2 * static_cast<int>(p);
  for (size_t j = 0; j < q; ++j) {
    PhenoCtx& pc = pcs[j];
    pc.j = j;
    pc.bt = ds.is_bt[j];
    pc.mask = ds.pheno_mask(j);
    pc.y.assign(N, 0.0);
    for (size_t i = 0; i < N; ++i)
      if (pc.mask[i]) {
        pc.y[i] = ds.Y(i, j);
        ++pc.n_mask;
      }
    pc.nf = pc.bt ? fit_logistic_null(pc.y, ds.C, pc.mask) : fit_linear_null(pc.y, ds.C, pc.mask);
    pc.CtC.resize(p, p);
    pc.Cty.assign(p, 0.0);
    for (size_t i = 0; i < N; ++i) {
      if (!pc.mask[i]) continue;
      pc.yty += pc.y[i] * pc.y[i];
      for (size_t c1 = 0; c1 < p; ++c1) {
        pc.Cty[c1] += ds.C(i, c1) * pc.y[i];
        for (size_t c2 = 0; c2 < p; ++c2) pc.CtC(c1, c2) += ds.C(i, c1) * ds.C(i, c2);
      }
    }
    pc.Igg_chol = pc.nf.CtWC_chol;
    // Weight matrix L: [m, y, r, r^2, v, m*C, v*C]
    Mat Lh(N, a);
    for (size_t i = 0; i < N; ++i) {
      const double m = pc.mask[i] ? 1.0 : 0.0;
      const double r = pc.nf.resid[i] * m;
      const double v = pc.nf.w[i] * m;
      Lh(i, 0) = m;
      Lh(i, 1) = pc.y[i];
      Lh(i, 2) = r;
      Lh(i, 3) = r * r;
      Lh(i, 4) = v;
      for (size_t c = 0; c < p; ++c) {
        Lh(i, 5 + c) = m * ds.C(i, c);
        Lh(i, 5 + p + c) = v * ds.C(i, c);
      }
    }
    pc.a = a;
    pc.L = DBuf(&be, N, a);
    be.upload(pc.L.m(), Lh.data());
  }

  // ---- output files: one per phenotype x model
  struct Out {
    std::unique_ptr<TsvWriter> w;
  };
  std::vector<std::vector<Out>> outs(q);
  for (auto& o : outs) o.resize(opt.models.size());
  for (size_t j = 0; j < q; ++j)
    for (size_t mi = 0; mi < opt.models.size(); ++mi) {
      const std::string path = opt.out + "." + ds.pheno_names[j] + "." +
                               model_name(opt.models[mi]) + "." + method_name(opt.method) + ".tsv";
      outs[j][mi].w = std::make_unique<TsvWriter>(path);
      std::ostringstream h;
      h << "CHROM\tPOS\tID\tRSID\tALLELE_A\tALLELE_B\tN\tEAF\tINFO";
      for (const auto& nm : model_param_names(opt.models[mi])) h << "\tBETA_" << nm << "\tSE_" << nm;
      if (interaction)
        for (const auto& nm : model_param_names(opt.models[mi]))
          h << "\tBETA_" << nm << "x" << ds.covar_names[ds.interaction_col] << "\tSE_" << nm << "x"
            << ds.covar_names[ds.interaction_col];
      h << "\tTEST\tCHISQ\tDF\tP\tLOG10P";
      if (interaction) h << "\tCHISQ_INT\tDF_INT\tP_INT";
      if (opt.full_output)
        for (const auto& cn : ds.covar_names) h << "\tBETA_" << cn << "\tSE_" << cn;
      h << "\tNOTE\n";
      outs[j][mi].w->write(h.str());
      log_msg("Writing %s", path.c_str());
    }

  int max_nc = 0;
  for (auto m : opt.models) {
    MomentSpec s = model_spec(m);
    if (interaction) s.E = Evec.data();
    max_nc = std::max(max_nc, s.ncol());
  }
  const size_t chunk = auto_chunk(N, max_nc, opt.chunk);
  DBuf M(&be, N, chunk * max_nc);
  DBuf Gd(&be, a, chunk * max_nc);
  std::vector<double> Gh(static_cast<size_t>(a) * chunk * max_nc);

  ProbBlock blk;
  size_t total = 0, tested = 0, n_engine = 0;
  const double t0 = wall_seconds();
  while (geno.read_chunk(chunk, blk) > 0) {
    const size_t nv = blk.nvar;
    total += nv;
    // Summaries, filters, and hard-call conversion for --method threshold.
    std::vector<VariantSummary> sum(nv);
    std::vector<uint8_t> keep(nv, 1);
#pragma omp parallel for schedule(static)
    for (long v = 0; v < static_cast<long>(nv); ++v) {
      if (opt.method == Method::Threshold) {
        float* pr = blk.probs(v);
        uint8_t* ms = blk.missing(v);
        int nm = 0;
        for (size_t i = 0; i < N; ++i) {
          if (!ms[i]) {
            const float a0 = pr[i], a1 = pr[N + i], a2 = pr[2 * N + i];
            const int best = (a0 >= a1 && a0 >= a2) ? 0 : (a1 >= a2 ? 1 : 2);
            const float pb = best == 0 ? a0 : (best == 1 ? a1 : a2);
            if (pb < opt.call_threshold) {
              ms[i] = 1;
              pr[i] = pr[N + i] = pr[2 * N + i] = 0;
            } else {
              pr[i] = best == 0;
              pr[N + i] = best == 1;
              pr[2 * N + i] = best == 2;
            }
          }
          nm += ms[i];
        }
        blk.nmiss[v] = nm;
      }
      sum[v] = summarize_variant(blk.probs(v), blk.missing(v), N);
      const auto& inf = blk.info[v];
      if (!extract.empty() && !extract.count(inf.id) && !extract.count(inf.rsid)) keep[v] = 0;
      if (cond_ids.count(inf.id) || cond_ids.count(inf.rsid)) keep[v] = 0;
      if (!(sum[v].maf >= opt.min_maf) || (opt.min_info > 0 && !(sum[v].info >= opt.min_info))) keep[v] = 0;
    }

    for (size_t mi = 0; mi < opt.models.size(); ++mi) {
      MomentSpec spec = model_spec(opt.models[mi]);
      if (interaction) spec.E = Evec.data();
      const int nc = spec.ncol(), k = spec.k();
      const bool use_batch = !interaction && (opt.method == Method::Score ||
                                              opt.method == Method::Expected ||
                                              opt.method == Method::Threshold);
      if (use_batch) {
        DMat Mv = dsub(M.m(), 0, N, 0, nv * nc);
        be.build_moments(blk, 0, nv, spec, Mv);
      }
      for (size_t j = 0; j < q; ++j) {
        PhenoCtx& pc = pcs[j];
        const bool batch_here = use_batch && !(pc.bt && opt.method != Method::Score);
        if (batch_here) {
          DMat Mv = dsub(M.m(), 0, N, 0, nv * nc);
          DMat Gv = dsub(Gd.m(), 0, a, 0, nv * nc);
          be.gemm(true, false, 1.0, pc.L.m(), Mv, 0.0, Gv);
          be.download(Gv, Gh.data());
        }
        std::vector<Result> res(nv);
        std::vector<uint8_t> done(nv, 0);
        if (batch_here) {
#pragma omp parallel for schedule(dynamic, 16)
          for (long v = 0; v < static_cast<long>(nv); ++v) {
            if (!keep[v]) continue;
            std::vector<int> miss_rows;
            if (blk.nmiss[v]) {
              const uint8_t* ms = blk.missing(v);
              for (size_t i = 0; i < N; ++i)
                if (ms[i] && pc.mask[i]) miss_rows.push_back(static_cast<int>(i));
            }
            try {
              done[v] = batched_test(Gh.data() + static_cast<size_t>(v) * nc * a, a, spec, pc,
                                     opt.method, miss_rows, ds, res[v]);
            } catch (const std::exception&) {
              done[v] = 0;  // retry in the per-variant engine
            }
          }
        }
        std::vector<long> todo;
        for (size_t v = 0; v < nv; ++v)
          if (keep[v] && !done[v]) todo.push_back(static_cast<long>(v));
        n_engine += todo.size();
#pragma omp parallel for schedule(dynamic, 1)
        for (long t = 0; t < static_cast<long>(todo.size()); ++t) {
          const long v = todo[t];
          if (sum[v].maf <= 0) {
            res[v].note = "monomorphic";
            continue;
          }
          try {
            MixData d;
            if (!make_mixdata(blk, v, pc, ds, spec, opt.method, opt.call_threshold, d)) {
              res[v].note = "too_few_samples";
              continue;
            }
            res[v] = engine_test(d, opt.method, spec.k0, interaction, opt);
          } catch (const std::exception&) {
            res[v] = Result{};
            res[v].note = "fit_failed";
          }
        }
        // Write rows.
        std::ostringstream os;
        for (size_t v = 0; v < nv; ++v) {
          if (!keep[v]) continue;
          const auto& inf = blk.info[v];
          const Result& r = res[v];
          size_t nused = 0;
          {
            const uint8_t* ms = blk.missing(v);
            for (size_t i = 0; i < N; ++i) nused += (pc.mask[i] && !ms[i]);
          }
          os << inf.chrom << '\t' << inf.pos << '\t' << inf.id << '\t' << inf.rsid << '\t' << inf.a1
             << '\t' << inf.a2 << '\t' << nused << '\t' << fmt_g(sum[v].eaf) << '\t'
             << fmt_g(sum[v].info);
          for (int x = 0; x < k; ++x) {
            os << '\t' << fmt_g(x < static_cast<int>(r.beta.size()) ? r.beta[x] : kNaN) << '\t'
               << fmt_g(x < static_cast<int>(r.se.size()) ? r.se[x] : kNaN);
          }
          os << '\t' << r.test << '\t' << fmt_g(r.chi2) << '\t' << r.df << '\t' << fmt_g(r.p)
             << '\t' << fmt_g(r.log10p);
          if (interaction)
            os << '\t' << fmt_g(r.chi2_int) << '\t' << r.df_int << '\t' << fmt_g(r.p_int);
          if (opt.full_output)
            for (size_t c = 0; c < p; ++c)
              os << '\t' << fmt_g(c < r.cov_beta.size() ? r.cov_beta[c] : kNaN) << '\t'
                 << fmt_g(c < r.cov_se.size() ? r.cov_se[c] : kNaN);
          os << '\t' << (r.note.empty() ? "." : r.note) << '\n';
        }
        outs[j][mi].w->write(os.str());
      }
    }
    for (size_t v = 0; v < nv; ++v) tested += keep[v];
  }
  if (geno.skipped_multiallelic())
    log_msg("Skipped %zu multi-allelic variant(s)", geno.skipped_multiallelic());
  log_msg("Read %zu variants, tested %zu (%zu variant-phenotype-model tests used the per-variant engine) in %.1fs",
          total, tested, n_engine, wall_seconds() - t0);
}

}  // namespace pg
