#include "glm.hpp"

#include <algorithm>
#include <cmath>

#include "util.hpp"

namespace pg {

double log1pexp(double x) { return x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }

static Mat weighted_crossprod(const Mat& C, const Vec& w) {
  const size_t N = C.r, p = C.c;
  Mat WC(N, p);
  for (size_t j = 0; j < p; ++j)
    for (size_t i = 0; i < N; ++i) WC(i, j) = w[i] * C(i, j);
  return matmul(C, WC, true, false);
}

NullFit fit_linear_null(const Vec& y, const Mat& C, const std::vector<uint8_t>& mask,
                        const Vec* offset) {
  const size_t N = C.r, p = C.c;
  NullFit f;
  f.w.assign(N, 0.0);
  for (size_t i = 0; i < N; ++i)
    if (mask[i]) {
      f.w[i] = 1.0;
      ++f.n;
    }
  Mat L = weighted_crossprod(C, f.w);
  Vec rhs(p, 0.0);
  for (size_t j = 0; j < p; ++j)
    for (size_t i = 0; i < N; ++i)
      if (mask[i]) rhs[j] += C(i, j) * (y[i] - (offset ? (*offset)[i] : 0.0));
  if (!cholesky(L)) fail("covariate matrix is singular for this phenotype");
  chol_solve(L, rhs);
  f.gamma = rhs;
  f.mu.assign(N, 0.0);
  f.resid.assign(N, 0.0);
  double rss = 0.0;
  for (size_t i = 0; i < N; ++i) {
    if (!mask[i]) continue;
    double eta = offset ? (*offset)[i] : 0.0;
    for (size_t j = 0; j < p; ++j) eta += C(i, j) * f.gamma[j];
    f.mu[i] = eta;
    f.resid[i] = y[i] - eta;
    rss += f.resid[i] * f.resid[i];
  }
  f.sigma2 = rss / f.n;
  f.loglik = -0.5 * f.n * (std::log(2 * M_PI * f.sigma2) + 1.0);
  f.CtWC_chol = L;
  return f;
}

NullFit fit_logistic_null(const Vec& y, const Mat& C, const std::vector<uint8_t>& mask,
                          const Vec* offset, int max_iter, bool warn) {
  const size_t N = C.r, p = C.c;
  NullFit f;
  f.gamma.assign(p, 0.0);
  f.mu.assign(N, 0.0);
  f.resid.assign(N, 0.0);
  f.w.assign(N, 0.0);
  for (size_t i = 0; i < N; ++i) f.n += mask[i] ? 1 : 0;
  // Start from the intercept-only solution when column 0 is the intercept.
  double ybar = 0.0;
  for (size_t i = 0; i < N; ++i)
    if (mask[i]) ybar += y[i];
  ybar = std::min(std::max(ybar / f.n, 1e-6), 1 - 1e-6);
  if (!offset) f.gamma[0] = std::log(ybar / (1 - ybar));

  auto loglik = [&](const Vec& g) {
    double ll = 0.0;
    for (size_t i = 0; i < N; ++i) {
      if (!mask[i]) continue;
      double eta = offset ? (*offset)[i] : 0.0;
      for (size_t j = 0; j < p; ++j) eta += C(i, j) * g[j];
      ll += y[i] * eta - log1pexp(eta);
    }
    return ll;
  };
  double ll = loglik(f.gamma);
  f.converged = false;
  Mat L;
  for (int it = 0; it < max_iter; ++it) {
    Vec grad(p, 0.0);
    for (size_t i = 0; i < N; ++i) {
      if (!mask[i]) {
        f.w[i] = 0;
        continue;
      }
      double eta = offset ? (*offset)[i] : 0.0;
      for (size_t j = 0; j < p; ++j) eta += C(i, j) * f.gamma[j];
      const double mu = 1.0 / (1.0 + std::exp(-eta));
      f.w[i] = std::max(mu * (1 - mu), 1e-12);
      for (size_t j = 0; j < p; ++j) grad[j] += C(i, j) * (y[i] - mu);
    }
    L = weighted_crossprod(C, f.w);
    if (!cholesky(L)) fail("logistic null model: singular information matrix");
    Vec step = grad;
    chol_solve(L, step);
    double t = 1.0, ll_new = 0.0;
    Vec g2(p);
    for (int h = 0; h < 30; ++h) {
      for (size_t j = 0; j < p; ++j) g2[j] = f.gamma[j] + t * step[j];
      ll_new = loglik(g2);
      if (ll_new >= ll - 1e-12 * (1.0 + std::fabs(ll))) break;
      t *= 0.5;
    }
    f.gamma = g2;
    const double d = ll_new - ll;
    ll = ll_new;
    double smax = 0.0;
    for (double s : step) smax = std::max(smax, std::fabs(s * t));
    if (std::fabs(d) < 1e-10 && smax < 1e-7) {
      f.converged = true;
      break;
    }
  }
  for (size_t i = 0; i < N; ++i) {
    if (!mask[i]) {
      f.w[i] = 0;
      continue;
    }
    double eta = offset ? (*offset)[i] : 0.0;
    for (size_t j = 0; j < p; ++j) eta += C(i, j) * f.gamma[j];
    f.mu[i] = 1.0 / (1.0 + std::exp(-eta));
    f.resid[i] = y[i] - f.mu[i];
    f.w[i] = f.mu[i] * (1 - f.mu[i]);
  }
  f.CtWC_chol = weighted_crossprod(C, f.w);
  if (!cholesky(f.CtWC_chol)) fail("logistic null model: singular information matrix");
  f.loglik = ll;
  if (!f.converged && warn) log_msg("Warning: logistic null model did not fully converge");
  return f;
}

FirthResult firth_logistic(const Vec& y, const Mat& Z, const std::vector<uint8_t>& mask,
                           const Vec* offset, const std::vector<int>& fixed_zero,
                           const Vec* start, int max_iter) {
  const size_t N = Z.r, d = Z.c;
  std::vector<uint8_t> is_free(d, 1);
  for (int j : fixed_zero) is_free[j] = 0;
  std::vector<size_t> fr;
  for (size_t j = 0; j < d; ++j)
    if (is_free[j]) fr.push_back(j);

  FirthResult res;
  res.beta = start ? *start : Vec(d, 0.0);
  for (int j : fixed_zero) res.beta[j] = 0.0;

  // Penalised log-likelihood with the full-model information (Heinze & Schemper).
  auto eval = [&](const Vec& b, Vec* grad, Mat* info_free, double& pll) -> bool {
    Vec mu(N, 0.0), w(N, 0.0);
    double ll = 0.0;
    for (size_t i = 0; i < N; ++i) {
      if (!mask[i]) continue;
      double eta = offset ? (*offset)[i] : 0.0;
      for (size_t j = 0; j < d; ++j) eta += Z(i, j) * b[j];
      mu[i] = 1.0 / (1.0 + std::exp(-eta));
      w[i] = std::max(mu[i] * (1 - mu[i]), 1e-12);
      ll += y[i] * eta - log1pexp(eta);
    }
    Mat I = weighted_crossprod(Z, w);
    Mat Lc = I;
    if (!cholesky(Lc)) return false;
    pll = ll + 0.5 * chol_logdet(Lc);
    if (!grad) return true;
    // Leverages h_i = w_i z_i' I^{-1} z_i.
    Mat Iinv = I;
    if (!spd_inverse(Iinv)) return false;
    Mat ZI = matmul(Z, Iinv);
    grad->assign(d, 0.0);
    for (size_t i = 0; i < N; ++i) {
      if (!mask[i]) continue;
      double h = 0.0;
      for (size_t j = 0; j < d; ++j) h += ZI(i, j) * Z(i, j);
      h *= w[i];
      const double a = y[i] - mu[i] + h * (0.5 - mu[i]);
      for (size_t j = 0; j < d; ++j) (*grad)[j] += Z(i, j) * a;
    }
    info_free->resize(fr.size(), fr.size());
    for (size_t a = 0; a < fr.size(); ++a)
      for (size_t c = 0; c < fr.size(); ++c) (*info_free)(a, c) = I(fr[a], fr[c]);
    return true;
  };

  double pll = 0.0;
  Vec grad;
  Mat If;
  if (!eval(res.beta, &grad, &If, pll)) return res;
  for (int it = 0; it < max_iter; ++it) {
    Vec gf(fr.size());
    for (size_t a = 0; a < fr.size(); ++a) gf[a] = grad[fr[a]];
    Mat L = If;
    if (!cholesky(L)) return res;
    Vec step = gf;
    chol_solve(L, step);
    // Cap the step as in logistf (maxstep = 5).
    double smax = 0.0;
    for (double s : step) smax = std::max(smax, std::fabs(s));
    if (smax > 5.0)
      for (auto& s : step) s *= 5.0 / smax;
    double t = 1.0, pll_new = pll;
    Vec b2 = res.beta;
    bool improved = false;
    for (int h = 0; h < 25; ++h) {
      for (size_t a = 0; a < fr.size(); ++a) b2[fr[a]] = res.beta[fr[a]] + t * step[a];
      if (eval(b2, nullptr, nullptr, pll_new) &&
          pll_new >= pll - 1e-12 * (1.0 + std::fabs(pll))) {
        improved = true;
        break;
      }
      t *= 0.5;
    }
    if (!improved) {
      // No ascent direction left: this is the maximum if the proposed step was tiny.
      if (smax < 1e-5) res.converged = true;
      break;
    }
    res.beta = b2;
    const double dl = pll_new - pll;
    if (!eval(res.beta, &grad, &If, pll)) return res;
    double gmax = 0.0;
    for (size_t a : fr) gmax = std::max(gmax, std::fabs(grad[a]));
    if ((std::fabs(dl) < 1e-10 && smax * t < 1e-6) || gmax < 1e-8) {
      res.converged = true;
      break;
    }
  }
  res.pen_loglik = pll;
  return res;
}

}  // namespace pg
