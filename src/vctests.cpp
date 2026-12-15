#include "vctests.hpp"

#include <algorithm>
#include <cmath>

#include "stats.hpp"

namespace pg {

double skat_pvalue(const Vec& Us, const Mat& Phi) {
  double Q = 0;
  for (double u : Us) Q += u * u;
  Vec lam = sym_eigvals(Phi);
  return mixchisq_sf(Q, lam);
}

double AdjChi::sf(double q) const {
  if (!(var > 0)) return 1.0;
  const double x = (q - mu) / std::sqrt(var) * std::sqrt(2 * df) + df;
  return x > 0 ? chi2_sf(x, df) : 1.0;
}

double AdjChi::isf(double p) const {
  return mu + (chi2_isf(p, df) - df) / std::sqrt(2 * df) * std::sqrt(var);
}

AdjChi adj_chi(double mean, const std::vector<double>& qsim) {
  AdjChi a;
  a.mu = mean;
  const double B = static_cast<double>(qsim.size());
  double m1 = 0;
  for (double q : qsim) m1 += q;
  m1 /= B;
  double m2 = 0, m4 = 0;
  for (double q : qsim) {
    const double d = (q - m1) * (q - m1);
    m2 += d;
    m4 += d * d;
  }
  m2 /= B;
  m4 /= B;
  a.var = m2 * B / std::max(1.0, B - 1);
  const double kurt = m2 > 0 ? m4 / (m2 * m2) - 3.0 : 0.0;
  // chi2_df has excess kurtosis 12/df; as in the SKAT package, a non-positive estimate
  // means "normal" (very large df).
  a.df = kurt > 1.2e-4 ? std::max(0.01, 12.0 / kurt) : 1e5;
  return a;
}

double skat_pvalue_adj(const Vec& Us, const Mat& Phi, const Mat& Usim) {
  const size_t m = Us.size(), B = Usim.c;
  double Q = 0, mean = 0;
  for (double u : Us) Q += u * u;
  for (size_t i = 0; i < m; ++i) mean += Phi(i, i);
  std::vector<double> qs(B, 0.0);
  for (size_t b = 0; b < B; ++b)
    for (size_t i = 0; i < m; ++i) qs[b] += Usim(i, b) * Usim(i, b);
  return adj_chi(mean, qs).sf(Q);
}

double burden_pvalue(const Vec& Us, const Mat& Phi) {
  double s = 0, v = 0;
  for (double u : Us) s += u;
  for (double x : Phi.v) v += x;
  if (!(v > 0)) return 1.0;
  return chi2_sf(s * s / v, 1);
}

namespace {

// Eigenvalues of R^{1/2} Phi R^{1/2} with R = (1-rho) I + rho 11'.
Vec rho_eigvals(const Mat& Phi, double rho) {
  const size_t m = Phi.r;
  const double a = std::sqrt(1 - rho);
  const double b = (std::sqrt(1 - rho + m * rho) - a) / m;  // R^{1/2} = a I + b 11'
  // S = (aI + b11') Phi (aI + b11')
  Vec rs(m, 0.0);
  double tot = 0;
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < m; ++j) rs[i] += Phi(i, j);
    tot += rs[i];
  }
  Mat S(m, m);
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < m; ++j)
      S(i, j) = a * a * Phi(i, j) + a * b * (rs[i] + rs[j]) + b * b * tot;
  return sym_eigvals(S);
}

std::vector<double> clean(const Vec& lam) {
  double s = 0;
  int n = 0;
  for (double l : lam)
    if (l > 0) {
      s += l;
      ++n;
    }
  std::vector<double> out;
  if (n == 0) return out;
  for (double l : lam)
    if (l > s / n / 1e5) out.push_back(l);
  return out;
}

}  // namespace

const std::vector<double>& skato_rho_grid() {
  static const std::vector<double> grid{0.0, 0.01, 0.04, 0.09, 0.16, 0.25, 0.5, 1.0};
  return grid;
}

Mom3 mom3(const Vec& lambda) {
  Mom3 m;
  for (double l : lambda) {
    if (!(l > 0)) continue;
    m.c1 += l;
    m.c2 += l * l;
    m.c3 += l * l * l;
  }
  return m;
}

double Mom3::sf(double q) const {
  if (!(c2 > 0) || !(c3 > 0)) return 1.0;
  const double df = c2 * c2 * c2 / (c3 * c3);
  const double x = df + (q - c1) * std::sqrt(df / c2);
  return x > 0 ? chi2_sf(x, df) : 1.0;
}

std::vector<Mom3> skato_rho_moments(const Mat& Phi) {
  std::vector<Mom3> out;
  for (double rho : skato_rho_grid()) out.push_back(mom3(rho_eigvals(Phi, std::min(rho, 0.999999))));
  return out;
}

SkatoResult skato(const Vec& Us, const Mat& Phi, const Mat* Usim) {
  SkatoResult res;
  const size_t m = Us.size();
  res.rho = skato_rho_grid();
  const size_t nr = res.rho.size();
  double Qs = 0, sU = 0;
  for (double u : Us) {
    Qs += u * u;
    sU += u;
  }
  const double Qb = sU * sU;
  if (m == 1) {
    res.p_skato = Usim ? skat_pvalue_adj(Us, Phi, *Usim) : skat_pvalue(Us, Phi);
    res.p_rho.assign(nr, res.p_skato);
    return res;
  }
  std::vector<std::vector<double>> lam_rho(nr);
  std::vector<double> Qr(nr);
  std::vector<AdjChi> adj(nr);
  res.p_rho.resize(nr);
  std::vector<double> qss, qbs;
  if (Usim) {
    const size_t B = Usim->c;
    qss.assign(B, 0.0);
    qbs.assign(B, 0.0);
    for (size_t b = 0; b < B; ++b) {
      double s1 = 0;
      for (size_t i = 0; i < m; ++i) {
        const double u = (*Usim)(i, b);
        qss[b] += u * u;
        s1 += u;
      }
      qbs[b] = s1 * s1;
    }
  }
  for (size_t r = 0; r < nr; ++r) {
    const double rho = res.rho[r];
    Qr[r] = (1 - rho) * Qs + rho * Qb;
    lam_rho[r] = clean(rho_eigvals(Phi, std::min(rho, 0.999999)));
    if (Usim) {
      double mean = 0;
      for (double l : lam_rho[r]) mean += l;
      std::vector<double> qr(qss.size());
      for (size_t b = 0; b < qss.size(); ++b) qr[b] = (1 - rho) * qss[b] + rho * qbs[b];
      adj[r] = adj_chi(mean, qr);
      res.p_rho[r] = adj[r].sf(Qr[r]);
    } else {
      res.p_rho[r] = mixchisq_sf(Qr[r], lam_rho[r]);
    }
  }
  double pmin = *std::min_element(res.p_rho.begin(), res.p_rho.end());
  if (Usim) {
    // Adjusted SKAT-O: the null distribution of T = min_rho p_rho is taken from the same
    // draws, so no normal model is assumed for the burden direction. A draw has T <= t
    // when some Q*_rho reaches the rho-quantile at level t. When fewer than 50 draws
    // reach pmin, the ratio P(T <= t)/t (the effective number of rho values) is taken at
    // the level t0 that 50 draws reach, and p = pmin * ratio.
    const size_t B = qss.size();
    auto frac = [&](double t) {
      std::vector<double> q(nr);
      for (size_t r = 0; r < nr; ++r) q[r] = adj[r].isf(t);
      size_t c = 0;
      for (size_t b = 0; b < B; ++b)
        for (size_t r = 0; r < nr; ++r) {
          const double rho = res.rho[r];
          if ((1 - rho) * qss[b] + rho * qbs[b] >= q[r]) {
            ++c;
            break;
          }
        }
      return static_cast<double>(c) / static_cast<double>(B);
    };
    const double need = 50.0 / static_cast<double>(B);
    double pv = frac(pmin);
    if (pv < need) {
      double lo = std::log(pmin), hi = 0.0;  // frac(exp(lo)) < need <= frac(exp(hi))
      for (int it = 0; it < 40 && hi - lo > 1e-3; ++it) {
        const double mid = 0.5 * (lo + hi);
        (frac(std::exp(mid)) < need ? lo : hi) = mid;
      }
      const double t0 = std::exp(hi);
      pv = pmin * frac(t0) / t0;
    }
    res.p_skato = std::max(pmin, std::min(pv, std::min(1.0, pmin * static_cast<double>(nr))));
    return res;
  }

  // Mixture parameters (port of SKAT_Optimal_Param, expressed through Phi = Z1'Z1).
  Vec rs(m, 0.0);
  double tot = 0;
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < m; ++j) rs[i] += Phi(i, j);
    tot += rs[i];
  }
  const double zz = tot / (static_cast<double>(m) * m);  // ||zbar||^2
  if (!(zz > 0)) {
    res.p_skato = std::min(1.0, pmin * 3);
    return res;
  }
  Vec cof(m);
  double scof2 = 0;
  for (size_t i = 0; i < m; ++i) {
    cof[i] = (rs[i] / m) / zz;
    scof2 += cof[i] * cof[i];
  }
  Mat Z2(m, m);  // Z2'Z2 = Phi - zz cof cof'
  double w33 = 0;
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < m; ++j) {
      Z2(i, j) = Phi(i, j) - zz * cof[i] * cof[j];
      w33 += zz * cof[i] * cof[j] * Z2(i, j);
    }
  w33 *= 4;
  std::vector<double> lam = clean(sym_eigvals(Z2));
  double muQ = 0, varQ = 0;
  for (double l : lam) {
    muQ += l;
    varQ += 2 * l * l;
  }
  varQ += w33;
  const double varRemain = w33;
  std::vector<double> tau(nr);
  for (size_t r = 0; r < nr; ++r) {
    const double rc = res.rho[r];
    tau[r] = (static_cast<double>(m) * m * rc + scof2 * (1 - rc)) * zz;
  }
  // Per-rho quantiles at pmin. The SKAT package uses Liu's moment approximation
  // here; we invert the same exact distribution that produced p_rho, so that
  // P(Q_rho > q_rho) = pmin holds exactly (Liu starts the search).
  std::vector<double> qr(nr);
  const double lpmin = std::log(pmin);
  for (size_t r = 0; r < nr; ++r) {
    if (lam_rho[r].empty()) {
      qr[r] = 1e300;
      continue;
    }
    LiuParams P = liu_params_mod(lam_rho[r]);
    const double q0 = (chi2_isf(pmin, P.l) - P.muX) / P.sigmaX * P.sigmaQ + P.muQ;
    // Root of log sf(x) = log pmin by bracketed secant (Illinois) from the Liu start.
    auto g = [&](double x) {
      return std::log(std::max(1e-320, mixchisq_sf(x, lam_rho[r]))) - lpmin;
    };
    double a = std::max(1e-12, 0.8 * q0), b = std::max(2e-12, 1.25 * q0);
    double ga = g(a), gb = g(b);
    for (int it = 0; it < 60 && ga < 0; ++it) { b = a; gb = ga; a *= 0.5; ga = g(a); }
    for (int it = 0; it < 60 && gb > 0; ++it) { a = b; ga = gb; b *= 2.0; gb = g(b); }
    double x = b;
    int side = 0;
    for (int it = 0; it < 100; ++it) {
      x = (a * gb - b * ga) / (gb - ga);
      const double gx = g(x);
      if (std::fabs(gx) < 1e-8 || std::fabs(b - a) < 1e-12 * b) break;
      if (gx > 0) {
        a = x; ga = gx;
        if (side == -1) gb *= 0.5;
        side = -1;
      } else {
        b = x; gb = gx;
        if (side == 1) ga *= 0.5;
        side = 1;
      }
    }
    qr[r] = x;
  }
  double lsum = 0;
  for (double l : lam) lsum += l;
  if (lsum <= 0) lsum = 1e-300;
  const double sd1 = std::sqrt(std::max(0.0, varQ - varRemain)) / std::sqrt(varQ);
  // p = int_0^inf S_kappa(m(x)) dchisq_1(x) dx, m(x) = min_rho (q_rho - tau_rho x)/(1 - rho),
  // with x = u^2 (removes the density singularity) over [0, 40] plus the chi2_1 tail.
  // S_kappa is evaluated on a grid and interpolated in log space.
  // Upper limit: SKAT integrates x over [0, 40]; extend it so the neglected chi2_1
  // tail stays far below pmin (needed for very significant genes).
  const int nint = 2000;
  const double xmax = std::max(40.0, chi2_isf(std::max(1e-300, 1e-4 * pmin), 1));
  const double Umax = std::sqrt(xmax), h = Umax / nint;
  std::vector<double> stv(nint + 1);
  double st_lo = 1e300, st_hi = -1e300;
  for (int i = 0; i <= nint; ++i) {
    const double x = (i * h) * (i * h);
    double mn = 1e300;
    for (size_t r = 0; r < nr; ++r) {
      const double rc = std::min(res.rho[r], 0.999);
      mn = std::min(mn, (qr[r] - tau[r] * x) / (1 - rc));
    }
    stv[i] = (mn > lsum * 1e4) ? -1e300 : (mn - muQ) * sd1 + muQ;  // -1e300 marks "S = 0"
    if (stv[i] > 0) {  // S = 1 for st <= 0, so the grid only needs st > 0
      st_lo = std::min(st_lo, stv[i]);
      st_hi = std::max(st_hi, stv[i]);
    }
  }
  const int ng = 64;
  std::vector<double> gx(ng), glog(ng);
  if (st_hi >= st_lo && !lam.empty()) {
    for (int g = 0; g < ng; ++g) {
      gx[g] = st_lo + (st_hi - st_lo) * g / (ng - 1.0);
      const double sf = gx[g] <= 0 ? 1.0 : mixchisq_sf(gx[g], lam);
      glog[g] = std::log(std::max(sf, 1e-300));
    }
  }
  auto S_at = [&](double st) {
    if (st < -1e299) return 0.0;
    if (lam.empty() || st <= 0) return 1.0;
    if (st_hi <= st_lo) return std::exp(glog[0]);
    const double t = (st - st_lo) / (st_hi - st_lo) * (ng - 1);
    int i = static_cast<int>(std::floor(t));
    i = std::max(0, std::min(ng - 2, i));
    const double f = t - i;
    // Catmull-Rom cubic in log S
    const double p0 = glog[std::max(0, i - 1)], p1 = glog[i], p2 = glog[i + 1],
                 p3 = glog[std::min(ng - 1, i + 2)];
    const double v = p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)));
    return std::min(1.0, std::exp(v));
  };
  double s = 0.0;
  for (int i = 0; i <= nint; ++i) {
    const double wgt = (i == 0 || i == nint) ? 1.0 : (i % 2 ? 4.0 : 2.0);
    s += wgt * S_at(stv[i]) * 2.0 * dnorm(i * h);
  }
  double pv = s * h / 3.0;
  const double multi = nr < 3 ? 2.0 : 3.0;
  if (!(pv > 0)) pv = pmin * multi;  // as in SKAT
  // The SKAT-O p-value always lies in [pmin, n_rho * pmin].
  pv = std::max(pv, pmin);
  pv = std::min(pv, std::min(1.0, pmin * static_cast<double>(nr)));
  res.p_skato = pv;
  return res;
}

double acatv(const Vec& U, const Mat& K, const std::vector<double>& maf, double a, double b) {
  std::vector<double> ps, ws;
  for (size_t j = 0; j < U.size(); ++j) {
    if (!(K(j, j) > 0)) continue;
    const double wbeta = beta_pdf(maf[j], a, b);
    ps.push_back(chi2_sf(U[j] * U[j] / K(j, j), 1));
    ws.push_back(wbeta * wbeta * maf[j] * (1 - maf[j]));
  }
  if (ps.empty()) return 1.0;
  return acat(ps, ws);
}

}  // namespace pg
