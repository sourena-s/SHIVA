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

SkatoResult skato(const Vec& Us, const Mat& Phi) {
  SkatoResult res;
  const size_t m = Us.size();
  res.rho = {0.0, 0.01, 0.04, 0.09, 0.16, 0.25, 0.5, 1.0};
  const size_t nr = res.rho.size();
  double Qs = 0, sU = 0;
  for (double u : Us) {
    Qs += u * u;
    sU += u;
  }
  const double Qb = sU * sU;
  if (m == 1) {
    res.p_skato = skat_pvalue(Us, Phi);
    res.p_rho.assign(nr, res.p_skato);
    return res;
  }
  std::vector<std::vector<double>> lam_rho(nr);
  std::vector<double> Qr(nr);
  res.p_rho.resize(nr);
  for (size_t r = 0; r < nr; ++r) {
    const double rho = res.rho[r];
    Qr[r] = (1 - rho) * Qs + rho * Qb;
    lam_rho[r] = clean(rho_eigvals(Phi, std::min(rho, 0.999999)));
    res.p_rho[r] = mixchisq_sf(Qr[r], lam_rho[r]);
  }
  double pmin = *std::min_element(res.p_rho.begin(), res.p_rho.end());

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
  // Per-rho quantiles at pmin (Liu moment matching, as in SKAT_Optimal_Each_Q).
  std::vector<double> qr(nr);
  for (size_t r = 0; r < nr; ++r) {
    if (lam_rho[r].empty()) {
      qr[r] = 1e300;
      continue;
    }
    LiuParams P = liu_params_mod(lam_rho[r]);
    const double qorg = chi2_isf(pmin, P.l);
    qr[r] = (qorg - P.muX) / P.sigmaX * P.sigmaQ + P.muQ;
  }
  double lsum = 0;
  for (double l : lam) lsum += l;
  const double sd1 = std::sqrt(std::max(0.0, varQ - varRemain)) / std::sqrt(varQ);
  // Integrate over x ~ chi2_1 using x = u^2 (removes the density singularity):
  //   p = 1 - int_0^{sqrt(40)} F_kappa(min_rho (q_rho - tau_rho u^2)/(1-rho)) 2 phi(u) du
  auto integrand = [&](double u) {
    const double x = u * u;
    double mn = 1e300;
    for (size_t r = 0; r < nr; ++r) {
      const double rc = std::min(res.rho[r], 0.999);
      mn = std::min(mn, (qr[r] - tau[r] * x) / (1 - rc));
    }
    double cdf;
    if (mn > lsum * 1e4) {
      cdf = 1.0;
    } else {
      const double st = (mn - muQ) * sd1 + muQ;
      cdf = lam.empty() ? 1.0 : 1.0 - mixchisq_sf(st, lam);
    }
    cdf = std::min(1.0, std::max(0.0, cdf));
    return cdf * 2.0 * dnorm(u);
  };
  const int nint = 2000;
  const double U = std::sqrt(40.0), h = U / nint;
  double s = integrand(0.0) + integrand(U);
  for (int i = 1; i < nint; ++i) s += (i % 2 ? 4.0 : 2.0) * integrand(i * h);
  const double integral = s * h / 3.0;
  double pv = 1.0 - integral;
  const double multi = nr < 3 ? 2.0 : 3.0;
  if (!(pv > 0)) pv = pmin * multi;
  // As in SKAT: the integral loses precision far in the tail.
  if (pv > 1) pv = 1;
  res.p_skato = pv;
  return res;
}

double acatv(const Vec& U, const Mat& K, const std::vector<double>& maf,
             const std::vector<double>& mac, double a, double b, double ultra_rare_mac) {
  const size_t m = U.size();
  std::vector<double> ps, ws;
  // Ultra-rare variants: weighted burden.
  double ub = 0, wsum = 0;
  int nur = 0;
  std::vector<double> wb(m, 0.0);
  for (size_t j = 0; j < m; ++j) {
    const double wbeta = beta_pdf(maf[j], a, b);
    const double wacat = wbeta * wbeta * maf[j] * (1 - maf[j]);
    if (mac[j] <= ultra_rare_mac) {
      wb[j] = wbeta;
      ub += wbeta * U[j];
      wsum += wacat;
      ++nur;
    } else if (K(j, j) > 0) {
      ps.push_back(chi2_sf(U[j] * U[j] / K(j, j), 1));
      ws.push_back(wacat);
    }
  }
  if (nur > 0) {
    double vb = 0;
    for (size_t i = 0; i < m; ++i)
      for (size_t j = 0; j < m; ++j) vb += wb[i] * K(i, j) * wb[j];
    if (vb > 0) {
      ps.push_back(chi2_sf(ub * ub / vb, 1));
      ws.push_back(wsum / nur);
    }
  }
  if (ps.empty()) return 1.0;
  return acat(ps, ws);
}

}  // namespace pg
