#include "mixglm.hpp"

#include <algorithm>
#include <cmath>

#include "glm.hpp"
#include "util.hpp"

namespace pg {

namespace {
constexpr double kLog2Pi = 1.8378770664093453;
}

bool mix_eval(const MixData& d, const Vec& th, bool complete, MixEval& out) {
  const size_t n = d.n;
  const int p = d.p, k = d.k, S = d.S, D = d.dim();
  const bool lin = !d.binary;
  const double tau = lin ? th[p + k] : 0.0;
  const double s2 = lin ? std::exp(tau) : 1.0;
  out.ll = 0.0;
  out.grad.assign(D, 0.0);
  out.info.resize(D, D);
  Mat& I = out.info;
  const int it = p + k;  // tau index

  double ell[3], g[3], h[3], e[3], t[3], w[3];
  for (size_t i = 0; i < n; ++i) {
    const double* c = &d.C.v[i];  // stride n
    double ceta = d.off.empty() ? 0.0 : d.off[i];
    for (int j = 0; j < p; ++j) ceta += c[j * n] * th[j];
    double lmax = -1e300;
    for (int s = 0; s < S; ++s) {
      const double ps = d.P[i * S + s];
      const double* x = &d.X[(i * S + s) * k];
      double et = ceta;
      for (int a = 0; a < k; ++a) et += x[a] * th[p + a];
      if (lin) {
        e[s] = d.y[i] - et;
        ell[s] = -0.5 * (kLog2Pi + tau) - e[s] * e[s] / (2 * s2);
        g[s] = e[s] / s2;
        h[s] = 1.0 / s2;
        t[s] = -0.5 + e[s] * e[s] / (2 * s2);
      } else {
        const double mu = 1.0 / (1.0 + std::exp(-et));
        ell[s] = d.y[i] * et - log1pexp(et);
        g[s] = d.y[i] - mu;
        h[s] = mu * (1 - mu);
      }
      w[s] = ps > 0 ? std::log(ps) + ell[s] : -1e300;
      lmax = std::max(lmax, w[s]);
    }
    double se = 0.0;
    for (int s = 0; s < S; ++s) {
      w[s] = (w[s] <= -1e299) ? 0.0 : std::exp(w[s] - lmax);
      se += w[s];
    }
    if (!(se > 0)) return false;
    out.ll += lmax + std::log(se);
    for (int s = 0; s < S; ++s) w[s] /= se;

    // Per-individual summaries.
    double G = 0, T = 0, a_cc = 0, ctau = 0, tt = 0;
    double Gx[4] = {0, 0, 0, 0}, Bv[4] = {0, 0, 0, 0}, xt[4] = {0, 0, 0, 0}, XX[16] = {0};
    for (int s = 0; s < S; ++s) {
      const double* x = &d.X[(i * S + s) * k];
      const double q = complete ? w[s] * h[s] : w[s] * (h[s] - g[s] * g[s]);
      G += w[s] * g[s];
      a_cc += q;
      for (int a = 0; a < k; ++a) {
        Gx[a] += w[s] * g[s] * x[a];
        Bv[a] += q * x[a];
        for (int b = a; b < k; ++b) XX[a * 4 + b] += q * x[a] * x[b];
      }
      if (lin) {
        T += w[s] * t[s];
        if (complete) {
          // Complete-data info: d2/deta dtau = -g, so info(z,tau) = g z; info(tau,tau)= e^2/(2 s2).
          ctau += w[s] * g[s];
          for (int a = 0; a < k; ++a) xt[a] += w[s] * g[s] * x[a];
          tt += w[s] * e[s] * e[s] / (2 * s2);
        } else {
          ctau += w[s] * g[s] * (1 - t[s]);
          for (int a = 0; a < k; ++a) xt[a] += w[s] * g[s] * (1 - t[s]) * x[a];
          tt += w[s] * (e[s] * e[s] / (2 * s2) - t[s] * t[s]);
        }
      }
    }
    if (!complete) {
      a_cc += G * G;
      for (int a = 0; a < k; ++a) {
        Bv[a] += G * Gx[a];
        for (int b = a; b < k; ++b) XX[a * 4 + b] += Gx[a] * Gx[b];
      }
      if (lin) {
        ctau += G * T;
        for (int a = 0; a < k; ++a) xt[a] += Gx[a] * T;
        tt += T * T;
      }
    }
    // Accumulate gradient and information.
    for (int j = 0; j < p; ++j) {
      const double cj = c[j * n];
      out.grad[j] += G * cj;
      const double acj = a_cc * cj;
      for (int l = 0; l <= j; ++l) I(j, l) += acj * c[l * n];
      for (int a = 0; a < k; ++a) I(p + a, j) += Bv[a] * cj;
      if (lin) I(it, j) += ctau * cj;
    }
    for (int a = 0; a < k; ++a) {
      out.grad[p + a] += Gx[a];
      for (int b = a; b < k; ++b) I(p + b, p + a) += XX[a * 4 + b];
      if (lin) I(it, p + a) += xt[a];
    }
    if (lin) {
      out.grad[it] += T;
      I(it, it) += tt;
    }
  }
  symmetrize_from_lower(I);
  return std::isfinite(out.ll);
}

double mix_loglik(const MixData& d, const Vec& th) {
  MixEval ev;
  // Cheap enough; reuse the full evaluation for consistency.
  if (!mix_eval(d, th, true, ev)) return -1e300;
  return ev.ll;
}

static bool solve_free(const Mat& I, const Vec& grad, const std::vector<uint8_t>& free, Vec& step) {
  std::vector<int> fr;
  for (size_t j = 0; j < free.size(); ++j)
    if (free[j]) fr.push_back(static_cast<int>(j));
  Mat A(fr.size(), fr.size());
  Vec b(fr.size());
  for (size_t a = 0; a < fr.size(); ++a) {
    b[a] = grad[fr[a]];
    for (size_t c = 0; c < fr.size(); ++c) A(a, c) = I(fr[a], fr[c]);
  }
  if (!cholesky(A)) return false;
  chol_solve(A, b);
  step.assign(free.size(), 0.0);
  for (size_t a = 0; a < fr.size(); ++a) step[fr[a]] = b[a];
  return true;
}

Vec mix_null_start(const MixData& d) {
  // Covariate-only GLM ignoring genotype.
  std::vector<uint8_t> mask(d.n, 1);
  Vec th(d.dim(), 0.0);
  const Vec* off = d.off.empty() ? nullptr : &d.off;
  if (d.binary) {
    NullFit f = fit_logistic_null(d.y, d.C, mask, off, 100, false);
    for (int j = 0; j < d.p; ++j) th[j] = f.gamma[j];
  } else {
    NullFit f = fit_linear_null(d.y, d.C, mask, off);
    for (int j = 0; j < d.p; ++j) th[j] = f.gamma[j];
    th[d.p + d.k] = std::log(std::max(f.sigma2, 1e-300));
  }
  return th;
}

static void em_step(const MixData& d, const std::vector<uint8_t>& free, Vec& th, double& ll) {
  MixEval ev;
  if (!mix_eval(d, th, true, ev)) return;
  ll = ev.ll;
  // Newton step on the complete-data log-likelihood for the regression parameters.
  std::vector<uint8_t> fz = free;
  if (!d.binary) fz[d.p + d.k] = 0;
  Vec step;
  if (!solve_free(ev.info, ev.grad, fz, step)) return;
  for (double scale = 1.0; scale > 1e-4; scale *= 0.5) {
    Vec th2 = th;
    for (size_t j = 0; j < th.size(); ++j) th2[j] += scale * step[j];
    if (!d.binary && free[d.p + d.k]) {
      // Closed-form variance update given the new regression parameters and E-step weights.
      // weights from the current th; recompute residuals under th2 using the same weights:
      // E[sum w e^2] with w fixed equals sum over states; evaluate directly.
      double num = 0.0;
      const int p = d.p, k = d.k, S = d.S;
      const double tau = th[p + k], s2 = std::exp(tau);
      for (size_t i = 0; i < d.n; ++i) {
        double ceta = d.off.empty() ? 0.0 : d.off[i], ceta2 = ceta;
        for (int j = 0; j < p; ++j) {
          ceta += d.C(i, j) * th[j];
          ceta2 += d.C(i, j) * th2[j];
        }
        double lw[3], lmax = -1e300, e2v[3];
        for (int s = 0; s < S; ++s) {
          const double* x = &d.X[(i * S + s) * k];
          double et = ceta, et2 = ceta2;
          for (int a = 0; a < k; ++a) {
            et += x[a] * th[p + a];
            et2 += x[a] * th2[p + a];
          }
          const double e = d.y[i] - et;
          e2v[s] = (d.y[i] - et2) * (d.y[i] - et2);
          const double ps = d.P[i * S + s];
          lw[s] = ps > 0 ? std::log(ps) - e * e / (2 * s2) : -1e300;
          lmax = std::max(lmax, lw[s]);
        }
        double sw = 0.0, acc = 0.0;
        for (int s = 0; s < S; ++s) {
          const double ws = lw[s] <= -1e299 ? 0.0 : std::exp(lw[s] - lmax);
          sw += ws;
          acc += ws * e2v[s];
        }
        num += acc / sw;
      }
      th2[p + k] = std::log(std::max(num / d.n, 1e-300));
    }
    const double ll2 = mix_loglik(d, th2);
    if (ll2 >= ll - 1e-12 * (1.0 + std::fabs(ll))) {
      th = th2;
      ll = ll2;
      return;
    }
  }
}

MixFit mix_fit_em(const MixData& d, const std::vector<uint8_t>& free, Vec th0, int max_iter,
                  double tol) {
  MixFit f;
  f.th = std::move(th0);
  double ll = mix_loglik(d, f.th);
  for (f.iters = 0; f.iters < max_iter; ++f.iters) {
    const double prev = ll;
    em_step(d, free, f.th, ll);
    if (std::fabs(ll - prev) < tol) {
      f.converged = true;
      break;
    }
  }
  MixEval ev;
  mix_eval(d, f.th, false, ev);
  f.ll = ev.ll;
  f.info = ev.info;
  return f;
}

MixFit mix_fit_ml(const MixData& d, const std::vector<uint8_t>& free, Vec th0, int max_iter,
                  double tol) {
  MixFit f;
  f.th = std::move(th0);
  MixEval ev;
  if (!mix_eval(d, f.th, false, ev)) return f;
  double ll = ev.ll;
  for (f.iters = 0; f.iters < max_iter; ++f.iters) {
    Vec step;
    bool newton = solve_free(ev.info, ev.grad, free, step);
    bool moved = false;
    double ll_new = ll;
    if (newton) {
      double t = 1.0;
      for (int h = 0; h < 30; ++h) {
        Vec th2 = f.th;
        for (size_t j = 0; j < th2.size(); ++j) th2[j] += t * step[j];
        ll_new = mix_loglik(d, th2);
        if (ll_new >= ll - 1e-12) {
          f.th = th2;
          moved = true;
          break;
        }
        t *= 0.5;
      }
    }
    if (!moved) {
      // Observed information not positive definite here: take an EM step instead.
      em_step(d, free, f.th, ll_new);
      ll_new = mix_loglik(d, f.th);
    }
    const double dl = ll_new - ll;
    ll = ll_new;
    if (!mix_eval(d, f.th, false, ev)) return f;
    double gmax = 0.0;
    for (size_t j = 0; j < free.size(); ++j)
      if (free[j]) gmax = std::max(gmax, std::fabs(ev.grad[j]));
    if (std::fabs(dl) < tol && gmax < 1e-4 * std::max(1.0, std::sqrt(static_cast<double>(d.n)))) {
      f.converged = true;
      break;
    }
  }
  f.ll = ev.ll;
  f.info = ev.info;
  return f;
}

MixScore mix_score(const MixData& d, const Vec& th0, const std::vector<int>& tested,
                   const std::vector<uint8_t>& free) {
  MixScore r;
  MixEval ev, evc;
  if (!mix_eval(d, th0, false, ev) || !mix_eval(d, th0, true, evc)) return r;
  Mat I = ev.info, Ic = evc.info;
  if (!d.binary) {
    // Expected-information convention for the variance parameter (cross terms are
    // zero in expectation), giving the usual score statistic for Gaussian traits.
    const int it = d.p + d.k;
    for (int j = 0; j < d.dim(); ++j)
      if (j != it) I(it, j) = I(j, it) = Ic(it, j) = Ic(j, it) = 0.0;
  }
  std::vector<int> nuis;
  for (int j = 0; j < d.dim(); ++j)
    if (free[j] && std::find(tested.begin(), tested.end(), j) == tested.end()) nuis.push_back(j);
  const size_t t = tested.size(), m = nuis.size();
  r.U.assign(t, 0.0);
  for (size_t a = 0; a < t; ++a) r.U[a] = ev.grad[tested[a]];
  // Efficient information for the tested parameters: Itt - Itn Inn^-1 Int.
  auto efficient = [&](const Mat& J, Mat& out) {
    Mat Itn(t, m), Xt(m, t), Inn(m, m);
    out = Mat(t, t);
    for (size_t a = 0; a < t; ++a) {
      for (size_t b = 0; b < t; ++b) out(a, b) = J(tested[a], tested[b]);
      for (size_t b = 0; b < m; ++b) Itn(a, b) = Xt(b, a) = J(tested[a], nuis[b]);
    }
    for (size_t a = 0; a < m; ++a)
      for (size_t b = 0; b < m; ++b) Inn(a, b) = J(nuis[a], nuis[b]);
    if (!cholesky(Inn)) return false;
    chol_solve(Inn, Xt);
    Mat corr = matmul(Itn, Xt);
    for (size_t a = 0; a < t; ++a)
      for (size_t b = 0; b < t; ++b) out(a, b) -= corr(a, b);
    return true;
  };
  Mat Lc;
  Vec before(t);
  for (size_t a = 0; a < t; ++a) before[a] = Ic(tested[a], tested[a]);
  if (!efficient(Ic, Lc)) return r;
  if (!cholesky_full_rank(Lc, before)) {
    r.collinear = true;
    return r;
  }
  if (!efficient(I, r.Istar)) return r;
  Mat L = r.Istar;
  if (!cholesky(L)) return r;
  r.info_ratio = std::exp(chol_logdet(L) - chol_logdet(Lc));
  Vec u = r.U;
  chol_solve(L, u);
  r.chi2 = dot(r.U.data(), u.data(), t);
  r.ok = std::isfinite(r.chi2) && r.chi2 >= 0;
  return r;
}

}  // namespace pg
