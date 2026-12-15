// REGENIE-style step 1: whole-genome ridge regression in two levels with
// K-fold cross-validation, producing leave-one-chromosome-out (LOCO) polygenic
// predictions for step 2 (Mbatchou et al., Nat Genet 2021).
//
// Level 0: for each block of consecutive variants (within a chromosome), ridge
// regressions over a grid of shrinkage values give out-of-fold predictions.
// Level 1: ridge (QT) or ridge-logistic (BT) regression across all level-0
// predictors, with the shrinkage chosen by cross-validation. LOCO predictions
// drop the level-1 predictors that come from the left-out chromosome.
//
// The heavy dense products (X'X per fold, predictions, W'W, W'VW) run through
// the backend, i.e. cuBLAS on a GPU.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <numeric>
#include <random>
#include <sstream>

#include "assoc.hpp"
#include "regenie.hpp"
#include "util.hpp"

namespace pg {

namespace {

struct Folds {
  int K = 5;
  std::vector<size_t> perm;   // perm[pos] = analysis sample index
  std::vector<size_t> start;  // fold k rows: [start[k], start[k+1])
  size_t size(int k) const { return start[k + 1] - start[k]; }
};

Folds make_folds(size_t N, int K, uint64_t seed) {
  Folds f;
  f.K = K;
  std::vector<size_t> idx(N);
  std::iota(idx.begin(), idx.end(), 0);
  std::mt19937_64 rng(seed);
  std::shuffle(idx.begin(), idx.end(), rng);
  std::vector<int> fold(N);
  for (size_t t = 0; t < N; ++t) fold[idx[t]] = static_cast<int>(t % K);
  f.start.assign(K + 1, 0);
  for (int k = 0; k < K; ++k) {
    f.start[k] = f.perm.size();
    for (size_t i = 0; i < N; ++i)
      if (fold[i] == k) f.perm.push_back(i);
  }
  f.start[K] = N;
  return f;
}

// Solves (A + lambda I) X = B for symmetric positive semi-definite A.
bool ridge_solve(const Mat& A, double lambda, const Mat& B, Mat& X) {
  Mat L = A;
  for (size_t i = 0; i < L.r; ++i) L(i, i) += lambda;
  if (!cholesky(L)) return false;
  X = B;
  chol_solve(L, X);
  return true;
}

}  // namespace

void run_step1(const Options& opt, GenoSource& geno, Dataset& ds, Backend& be) {
  const size_t N = ds.N, p = ds.C.c, q = ds.pheno_names.size();
  const int K = opt.cv_folds, R = static_cast<int>(opt.h2_grid.size());
  if (K < 2) fail("--cv must be at least 2");
  if (static_cast<size_t>(K) * 2 > N)
    fail("--cv " + std::to_string(K) + " leaves fewer than two samples per fold (" +
         std::to_string(N) + " samples)");
  const Folds F = make_folds(N, K, opt.seed);
  const auto extract = read_extract(opt.extract_file);

  // ---- level-0 responses (standardised covariate residuals), permuted order
  Mat Y0(N, q);
  std::vector<std::vector<uint8_t>> masks(q);
  std::vector<double> ysd(q, 1.0);
  std::vector<Vec> eta0(q);  // BT: covariate-only linear predictor (level-1 offset)
  for (size_t j = 0; j < q; ++j) {
    masks[j] = ds.pheno_mask(j);
    Vec y(N, 0.0);
    for (size_t i = 0; i < N; ++i)
      if (masks[j][i]) y[i] = ds.Y(i, j);
    NullFit nf = ds.is_bt[j] ? fit_logistic_null(y, ds.C, masks[j]) : fit_linear_null(y, ds.C, masks[j]);
    double ss = 0;
    for (size_t i = 0; i < N; ++i) ss += nf.resid[i] * nf.resid[i];
    // Scale of the covariate-adjusted phenotype, defined as in REGENIE
    // (||residual|| / sqrt(n - number of covariates)): quantitative-trait
    // predictions are written in units of this scale.
    ysd[j] = std::sqrt(ss / std::max<double>(1.0, static_cast<double>(nf.n) - static_cast<double>(p)));
    if (!(ysd[j] > 0)) fail("phenotype " + ds.pheno_names[j] + " has zero variance after covariates");
    for (size_t t = 0; t < N; ++t) {
      const size_t i = F.perm[t];
      Y0(t, j) = masks[j][i] ? nf.resid[i] / ysd[j] : 0.0;
    }
    if (ds.is_bt[j]) {
      eta0[j].assign(N, 0.0);
      for (size_t i = 0; i < N; ++i) {
        double e = 0;
        for (size_t c = 0; c < p; ++c) e += ds.C(i, c) * nf.gamma[c];
        eta0[j][i] = e;
      }
    }
  }
  Mat Cp(N, p);
  for (size_t t = 0; t < N; ++t)
    for (size_t c = 0; c < p; ++c) Cp(t, c) = ds.C(F.perm[t], c);
  Mat CtC = matmul(Cp, Cp, true, false);
  Mat CtC_chol = CtC;
  if (!cholesky(CtC_chol)) fail("singular covariate matrix");
  DBuf Cd(&be, N, p), Yd(&be, N, q);
  be.upload(Cd.m(), Cp.data());
  be.upload(Yd.m(), Y0.data());

  // ---- number of variants for the shrinkage grid
  size_t M = geno.num_variants();
  if (M == 0) {
    ProbBlock tmp;
    while (geno.read_chunk(4096, tmp) > 0) M += tmp.nvar;
    geno.rewind();
  }
  // The level-0 shrinkage is M (1 - h2) / h2 with M the number of variants used,
  // so do not count variants that --extract leaves out.
  if (!extract.empty()) M = std::min(M, extract.size());
  log_msg("Step 1: ridge shrinkage based on M = %zu variants", M);
  std::vector<double> lam0(R);
  for (int r = 0; r < R; ++r) lam0[r] = M * (1.0 - opt.h2_grid[r]) / opt.h2_grid[r];

  // ---- level 0
  std::vector<std::string> chroms;  // chromosome labels in file order
  std::map<std::string, int> chr_index;
  std::vector<int> wchr;                 // chromosome index of each level-0 column
  std::vector<std::vector<double>> W(q);  // per phenotype: N x P1 column-major (permuted rows)
  size_t used = 0, nblocks = 0;
  const double t0 = wall_seconds();

  auto process_block = [&](const Mat& X, int chr) {
    const size_t B = X.c;
    if (B == 0) return;
    DBuf Xd(&be, N, B);
    be.upload(Xd.m(), X.data());
    // Residualise on covariates: X <- X - C (C'C)^-1 C'X
    DBuf T(&be, p, B);
    be.gemm(true, false, 1.0, Cd.m(), Xd.m(), 0.0, T.m());
    Mat Th(p, B);
    be.download(T.m(), Th.data());
    chol_solve(CtC_chol, Th);
    be.upload(T.m(), Th.data());
    be.gemm(false, false, -1.0, Cd.m(), T.m(), 1.0, Xd.m());
    // Fold cross-products.
    std::vector<Mat> Gk(K, Mat(B, B)), gk(K, Mat(B, q));
    Mat G(B, B), g(B, q);
    DBuf Gd(&be, B, B), gd(&be, B, q);
    for (int k = 0; k < K; ++k) {
      DMat Xk = dsub(Xd.m(), F.start[k], F.size(k), 0, B);
      DMat Yk = dsub(Yd.m(), F.start[k], F.size(k), 0, q);
      be.gemm(true, false, 1.0, Xk, Xk, 0.0, Gd.m());
      be.gemm(true, false, 1.0, Xk, Yk, 0.0, gd.m());
      be.download(Gd.m(), Gk[k].data());
      be.download(gd.m(), gk[k].data());
      for (size_t t = 0; t < B * B; ++t) G.v[t] += Gk[k].v[t];
      for (size_t t = 0; t < B * q; ++t) g.v[t] += gk[k].v[t];
    }
    // Ridge fits per fold and shrinkage, then out-of-fold predictions.
    const size_t col0 = wchr.size();
    for (int r = 0; r < R; ++r)
      for (size_t j = 0; j < q; ++j) W[j].resize(W[j].size() + N, 0.0);
    for (int r = 0; r < R; ++r) wchr.push_back(chr);
    for (int k = 0; k < K; ++k) {
      Mat A = G, b = g;
      for (size_t t = 0; t < B * B; ++t) A.v[t] -= Gk[k].v[t];
      for (size_t t = 0; t < B * q; ++t) b.v[t] -= gk[k].v[t];
      Mat Bk(B, R * q);
      for (int r = 0; r < R; ++r) {
        Mat beta;
        if (!ridge_solve(A, lam0[r], b, beta)) fail("level-0 ridge system is singular");
        for (size_t j = 0; j < q; ++j)
          std::copy(beta.col(j), beta.col(j) + B, Bk.col(r * q + j));
      }
      DBuf Bd(&be, B, R * q), Pd(&be, F.size(k), R * q);
      be.upload(Bd.m(), Bk.data());
      DMat Xk = dsub(Xd.m(), F.start[k], F.size(k), 0, B);
      be.gemm(false, false, 1.0, Xk, Bd.m(), 0.0, Pd.m());
      Mat P(F.size(k), R * q);
      be.download(Pd.m(), P.data());
      for (int r = 0; r < R; ++r)
        for (size_t j = 0; j < q; ++j) {
          double* dst = W[j].data() + (col0 + r) * N + F.start[k];
          const double* src = P.col(r * q + j);
          std::copy(src, src + F.size(k), dst);
        }
    }
    used += B;
    ++nblocks;
  };

  ProbBlock blk;
  std::vector<double> colbuf;
  Mat X;
  std::vector<std::vector<double>> pending;
  int pending_chr = -1;
  auto flush = [&]() {
    if (pending.empty()) return;
    X.resize(N, pending.size());
    for (size_t c = 0; c < pending.size(); ++c) std::copy(pending[c].begin(), pending[c].end(), X.col(c));
    process_block(X, pending_chr);
    pending.clear();
  };
  while (geno.read_chunk(std::max(64, opt.bsize), blk) > 0) {
    for (size_t v = 0; v < blk.nvar; ++v) {
      const auto& inf = blk.info[v];
      if (!extract.empty() && !extract.count(inf.id) && !extract.count(inf.rsid)) continue;
      VariantSummary s = summarize_variant(blk.probs(v), blk.missing(v), N);
      if (!(s.maf > 0) || s.maf < opt.min_maf) continue;
      const std::string canon = norm_chr(inf.chrom);
      auto it = chr_index.find(canon);
      int c;
      if (it == chr_index.end()) {
        c = static_cast<int>(chroms.size());
        chr_index[canon] = c;
        chroms.push_back(canon);
      } else {
        c = it->second;
      }
      if (c != pending_chr || static_cast<int>(pending.size()) >= opt.bsize) {
        flush();
        pending_chr = c;
      }
      // standardised dosage, mean-imputed, permuted rows
      const float* pr = blk.probs(v);
      const uint8_t* ms = blk.missing(v);
      const double mean = 2 * s.eaf;
      double ss = 0;
      std::vector<double> col(N);
      for (size_t t = 0; t < N; ++t) {
        const size_t i = F.perm[t];
        const double d = ms[i] ? mean : pr[N + i] + 2.0 * pr[2 * N + i];
        col[t] = d - mean;
        ss += col[t] * col[t];
      }
      const double sd = std::sqrt(ss / (N - 1));
      if (!(sd > 0)) continue;
      for (auto& x : col) x /= sd;
      pending.push_back(std::move(col));
    }
  }
  flush();
  geno.rewind();
  const size_t P1 = wchr.size();
  log_msg("Level 0: %zu variants in %zu blocks, %zu predictors per phenotype (%.1fs)", used, nblocks,
          P1, wall_seconds() - t0);
  if (P1 == 0) fail("no variants passed filters for step 1");
  const size_t nchr = chroms.size();

  // ---- level 1 per phenotype
  std::vector<double> lam1(R);
  for (int r = 0; r < R; ++r) lam1[r] = P1 * (1.0 - opt.h2_grid[r]) / opt.h2_grid[r];

  std::vector<std::string> loco_paths;
  for (size_t j = 0; j < q; ++j) {
    std::vector<double>& Wj = W[j];
    // Standardise predictors.
    for (size_t c = 0; c < P1; ++c) {
      double* col = Wj.data() + c * N;
      double m = 0, ss = 0;
      for (size_t t = 0; t < N; ++t) m += col[t];
      m /= N;
      for (size_t t = 0; t < N; ++t) ss += (col[t] - m) * (col[t] - m);
      const double sd = std::sqrt(ss / (N - 1));
      for (size_t t = 0; t < N; ++t) col[t] = sd > 0 ? (col[t] - m) / sd : 0.0;
    }
    DBuf Wd(&be, N, P1);
    be.upload(Wd.m(), Wj.data());
    std::vector<uint8_t> mperm(N);
    for (size_t t = 0; t < N; ++t) mperm[t] = masks[j][F.perm[t]];
    std::vector<double> cv_loss(R, 0.0);
    std::vector<std::vector<Vec>> gam(K, std::vector<Vec>(R));

    if (!ds.is_bt[j]) {
      std::vector<Mat> Hk(K, Mat(P1, P1)), hk(K, Mat(P1, 1));
      Mat H(P1, P1), h(P1, 1);
      DBuf Hd(&be, P1, P1), hd(&be, P1, 1);
      for (int k = 0; k < K; ++k) {
        DMat Wk = dsub(Wd.m(), F.start[k], F.size(k), 0, P1);
        DMat yk = dsub(Yd.m(), F.start[k], F.size(k), j, 1);
        be.gemm(true, false, 1.0, Wk, Wk, 0.0, Hd.m());
        be.gemm(true, false, 1.0, Wk, yk, 0.0, hd.m());
        be.download(Hd.m(), Hk[k].data());
        be.download(hd.m(), hk[k].data());
        for (size_t t = 0; t < P1 * P1; ++t) H.v[t] += Hk[k].v[t];
        for (size_t t = 0; t < P1; ++t) h.v[t] += hk[k].v[t];
      }
      for (int k = 0; k < K; ++k) {
        Mat A = H, b = h;
        for (size_t t = 0; t < P1 * P1; ++t) A.v[t] -= Hk[k].v[t];
        for (size_t t = 0; t < P1; ++t) b.v[t] -= hk[k].v[t];
        for (int r = 0; r < R; ++r) {
          Mat sol;
          if (!ridge_solve(A, lam1[r], b, sol)) fail("level-1 ridge system is singular");
          gam[k][r] = sol.v;
          for (size_t t = F.start[k]; t < F.start[k + 1]; ++t) {
            if (!mperm[t]) continue;
            double pr = 0;
            for (size_t c = 0; c < P1; ++c) pr += Wj[c * N + t] * sol.v[c];
            const double e = Y0(t, j) - pr;
            cv_loss[r] += e * e;
          }
        }
      }
    } else {
      // Ridge logistic regression with the covariate predictor as offset.
      Vec yp(N), offp(N);
      for (size_t t = 0; t < N; ++t) {
        const size_t i = F.perm[t];
        yp[t] = masks[j][i] ? ds.Y(i, j) : 0.0;
        offp[t] = eta0[j][i];
      }
      DBuf VW(&be, N, P1), Hd(&be, P1, P1), gd(&be, N, 1), etad(&be, N, 1), grd(&be, P1, 1);
      for (int k = 0; k < K; ++k) {
        for (int r = 0; r < R; ++r) {
          Vec gm(P1, 0.0);
          if (r > 0) gm = gam[k][r - 1];  // warm start along the grid
          for (int it = 0; it < 30; ++it) {
            // eta = off + W gamma (all rows)
            be.upload(grd.m(), gm.data());
            be.gemm(false, false, 1.0, Wd.m(), grd.m(), 0.0, etad.m());
            Vec eta(N);
            be.download(etad.m(), eta.data());
            Vec wv(N, 0.0), resid(N, 0.0);
            for (size_t t = 0; t < N; ++t) {
              const bool train = (t < F.start[k] || t >= F.start[k + 1]) && mperm[t];
              if (!train) continue;
              const double mu = 1.0 / (1.0 + std::exp(-(offp[t] + eta[t])));
              wv[t] = mu * (1 - mu);
              resid[t] = yp[t] - mu;
            }
            be.row_scale(Wd.m(), wv.data(), VW.m());
            be.gemm(true, false, 1.0, Wd.m(), VW.m(), 0.0, Hd.m());
            be.upload(gd.m(), resid.data());
            be.gemm(true, false, 1.0, Wd.m(), gd.m(), 0.0, grd.m());
            Mat Hh(P1, P1);
            Vec grad(P1);
            be.download(Hd.m(), Hh.data());
            be.download(grd.m(), grad.data());
            for (size_t c = 0; c < P1; ++c) {
              grad[c] -= lam1[r] * gm[c];
              Hh(c, c) += lam1[r];
            }
            if (!cholesky(Hh)) fail("level-1 ridge logistic system is singular");
            chol_solve(Hh, grad);
            double dmax = 0;
            for (size_t c = 0; c < P1; ++c) {
              gm[c] += grad[c];
              dmax = std::max(dmax, std::fabs(grad[c]));
            }
            if (dmax < 1e-6) break;
          }
          gam[k][r] = gm;
          for (size_t t = F.start[k]; t < F.start[k + 1]; ++t) {
            if (!mperm[t]) continue;
            double e = offp[t];
            for (size_t c = 0; c < P1; ++c) e += Wj[c * N + t] * gm[c];
            const double mu = std::min(std::max(1.0 / (1.0 + std::exp(-e)), 1e-12), 1 - 1e-12);
            cv_loss[r] += -2.0 * (yp[t] * std::log(mu) + (1 - yp[t]) * std::log(1 - mu));
          }
        }
      }
    }
    int rbest = 0;
    for (int r = 1; r < R; ++r)
      if (cv_loss[r] < cv_loss[rbest]) rbest = r;
    log_msg("Phenotype %s: level-1 shrinkage chosen at h2=%.3g (CV %s = %.6g)",
            ds.pheno_names[j].c_str(), opt.h2_grid[rbest], ds.is_bt[j] ? "deviance" : "SSE",
            cv_loss[rbest]);
    // LOCO predictions: fold-specific coefficients, left-out chromosome zeroed.
    // The extra last column keeps every predictor (for chromosomes absent from step 1).
    Mat loco_all(N, nchr + 1);
    for (int k = 0; k < K; ++k) {
      Mat Gam(P1, nchr + 1);
      for (size_t c = 0; c <= nchr; ++c)
        for (size_t col = 0; col < P1; ++col)
          Gam(col, c) = (c < nchr && wchr[col] == static_cast<int>(c)) ? 0.0 : gam[k][rbest][col];
      DBuf Gd(&be, P1, nchr + 1), Pd(&be, F.size(k), nchr + 1);
      be.upload(Gd.m(), Gam.data());
      DMat Wk = dsub(Wd.m(), F.start[k], F.size(k), 0, P1);
      be.gemm(false, false, 1.0, Wk, Gd.m(), 0.0, Pd.m());
      Mat P(F.size(k), nchr + 1);
      be.download(Pd.m(), P.data());
      for (size_t c = 0; c <= nchr; ++c)
        for (size_t t = 0; t < F.size(k); ++t) loco_all(F.start[k] + t, c) = P(t, c);
    }
    // Write in REGENIE's format and units, so that the files can be exchanged with
    // REGENIE in both directions:
    //  * header "FID_IID id id ..."; one row per chromosome, first field the number;
    //  * REGENIE finds chromosome c on line c + 1, so rows 1..23 (23 = X) are always
    //    written, in order; a chromosome without step-1 variants gets the full prediction;
    //  * quantitative traits: predictions for the covariate-adjusted phenotype divided
    //    by its scale (see ysd above); binary traits: logit scale;
    //  * NA for samples whose phenotype is missing.
    const std::string path = opt.out + "_" + std::to_string(j + 1) + ".loco";
    TsvWriter w(path);
    std::ostringstream os;
    os << "FID_IID";
    for (size_t i = 0; i < N; ++i) os << ' ' << ds.fid[i] << '_' << ds.iid[i];
    os << '\n';
    Vec orig(N);
    auto write_row = [&](const std::string& label, size_t col) {
      for (size_t t = 0; t < N; ++t) orig[F.perm[t]] = loco_all(t, col);
      os << label;
      for (size_t i = 0; i < N; ++i) {
        if (masks[j][i]) os << ' ' << fmt_g(orig[i], 8);
        else os << " NA";
      }
      os << '\n';
    };
    std::vector<long> col_of(24, -1);
    std::vector<size_t> extra;
    for (size_t c = 0; c < nchr; ++c) {
      const std::string& lab = chroms[c];
      long num = 0;
      if (lab == "X") num = 23;
      else if (!lab.empty() && lab.size() <= 2 && std::all_of(lab.begin(), lab.end(), ::isdigit)) num = std::stol(lab);
      if (num >= 1 && num <= 23) col_of[num] = static_cast<long>(c);
      else extra.push_back(c);
    }
    for (long num = 1; num <= 23; ++num)
      write_row(std::to_string(num), col_of[num] >= 0 ? static_cast<size_t>(col_of[num]) : nchr);
    for (size_t c : extra) write_row(chroms[c], c);  // other labels (Y, MT, ...): read by this tool only
    w.write(os.str());
    loco_paths.push_back(path);
    std::vector<double>().swap(Wj);
  }
  TsvWriter pl(opt.out + "_pred.list");
  for (size_t j = 0; j < q; ++j) pl.write(ds.pheno_names[j] + " " + loco_paths[j] + "\n");
  log_msg("Wrote %s_pred.list and %zu .loco file(s) (%.1fs)", opt.out.c_str(), q, wall_seconds() - t0);
}

}  // namespace pg
