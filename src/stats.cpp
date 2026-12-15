#include "stats.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace pg {

static constexpr double kPi = 3.14159265358979323846;

double norm_cdf(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.0)); }
double norm_sf(double z) { return 0.5 * std::erfc(z / std::sqrt(2.0)); }
double dnorm(double z) { return std::exp(-0.5 * z * z) / std::sqrt(2.0 * kPi); }

double log_norm_sf(double z) {
  if (z < 30.0) return std::log(norm_sf(z));
  // Asymptotic expansion of the Mills ratio.
  const double z2 = z * z;
  const double series = 1.0 - 1.0 / z2 + 3.0 / (z2 * z2) - 15.0 / (z2 * z2 * z2);
  return -0.5 * z2 - std::log(z) - 0.5 * std::log(2.0 * kPi) + std::log(series);
}

double log_gamma_q(double a, double x) {
  if (x <= 0.0) return 0.0;
  const double lg = std::lgamma(a);
  if (x < a + 1.0) {
    // Series for P, then Q = 1 - P.
    double ap = a, sum = 1.0 / a, del = sum;
    for (int n = 0; n < 10000; ++n) {
      ap += 1.0;
      del *= x / ap;
      sum += del;
      if (std::fabs(del) < std::fabs(sum) * 1e-16) break;
    }
    const double logP = -x + a * std::log(x) - lg + std::log(sum);
    const double P = std::exp(logP);
    if (P > 0.5) return std::log1p(-std::min(P, 1.0 - 1e-300));
    return std::log1p(-P);
  }
  // Continued fraction for Q (modified Lentz).
  const double tiny = 1e-300;
  double b = x + 1.0 - a, c = 1.0 / tiny, d = 1.0 / b, h = d;
  for (int i = 1; i < 10000; ++i) {
    const double an = -i * (i - a);
    b += 2.0;
    d = an * d + b;
    if (std::fabs(d) < tiny) d = tiny;
    c = b + an / c;
    if (std::fabs(c) < tiny) c = tiny;
    d = 1.0 / d;
    const double del = d * c;
    h *= del;
    if (std::fabs(del - 1.0) < 1e-16) break;
  }
  return -x + a * std::log(x) - lg + std::log(h);
}

double chi2_sf(double x, double df) {
  if (!(x > 0.0)) return 1.0;
  if (df == 1.0) return std::erfc(std::sqrt(x / 2.0));
  return std::exp(log_gamma_q(df / 2.0, x / 2.0));
}

double chi2_log10_sf(double x, double df) {
  if (!(x > 0.0)) return 0.0;
  if (df == 1.0) {
    const double z = std::sqrt(x);
    return (std::log(2.0) + log_norm_sf(z)) / std::log(10.0);
  }
  return log_gamma_q(df / 2.0, x / 2.0) / std::log(10.0);
}

double chi2_pdf(double x, double df) {
  if (x <= 0.0) return 0.0;
  const double k = df / 2.0;
  return std::exp((k - 1.0) * std::log(x) - x / 2.0 - k * std::log(2.0) - std::lgamma(k));
}

double chi2_isf_logp(double lp, double df) {
  if (!(lp < 0.0)) return 0.0;
  double lo = 0.0, hi = std::max(1.0, df);
  while (log_gamma_q(df / 2.0, hi / 2.0) > lp) {
    lo = hi;
    hi *= 2.0;
    if (hi > 1e12) break;
  }
  for (int it = 0; it < 200; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (log_gamma_q(df / 2.0, mid / 2.0) > lp)
      lo = mid;
    else
      hi = mid;
    if (hi - lo < 1e-12 * std::max(1.0, hi)) break;
  }
  return 0.5 * (lo + hi);
}

double chi2_isf(double p, double df) {
  if (p >= 1.0) return 0.0;
  if (p <= 0.0) return std::numeric_limits<double>::infinity();
  return chi2_isf_logp(std::log(p), df);
}

double beta_pdf(double x, double a, double b) {
  if (x <= 0.0 || x >= 1.0) {
    if (x == 0.0 && a == 1.0) return std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b));
    return 0.0;
  }
  return std::exp((a - 1.0) * std::log(x) + (b - 1.0) * std::log1p(-x) + std::lgamma(a + b) -
                  std::lgamma(a) - std::lgamma(b));
}

double acat(const double* p, const double* w, size_t n) {
  double num = 0.0, den = 0.0;
  bool any = false;
  for (size_t i = 0; i < n; ++i) {
    double pi = p[i];
    if (!std::isfinite(pi)) continue;
    const double wi = w ? w[i] : 1.0;
    if (wi <= 0.0) continue;
    if (pi <= 0.0) return 0.0;
    pi = std::min(pi, 1.0 - 1e-12);
    any = true;
    if (pi < 1e-15)
      num += wi / (pi * kPi);
    else
      num += wi * std::tan((0.5 - pi) * kPi);
    den += wi;
  }
  if (!any || den <= 0.0) return std::numeric_limits<double>::quiet_NaN();
  const double T = num / den;
  if (T > 1e15) return 1.0 / (T * kPi);
  return 0.5 - std::atan(T) / kPi;
}

double acat(const std::vector<double>& p, const std::vector<double>& w) {
  return acat(p.data(), w.empty() ? nullptr : w.data(), p.size());
}

// ----- mixtures of chi-squares -------------------------------------------

static std::vector<double> clean_lambda(const std::vector<double>& lambda) {
  // Same rule as the SKAT package: keep eigenvalues above mean(positive)/1e5.
  double s = 0.0;
  int n = 0;
  for (double l : lambda)
    if (l > 0) {
      s += l;
      ++n;
    }
  std::vector<double> out;
  if (n == 0) return out;
  const double thr = (s / n) / 1e5;
  for (double l : lambda)
    if (l > thr) out.push_back(l);
  return out;
}

LiuParams liu_params_mod(const std::vector<double>& lambda) {
  double c[4] = {0, 0, 0, 0};
  for (double l : lambda) {
    double t = l;
    for (int i = 0; i < 4; ++i) {
      c[i] += t;
      t *= l;
    }
  }
  LiuParams P{};
  P.muQ = c[0];
  P.sigmaQ = std::sqrt(2.0 * c[1]);
  const double s1 = c[2] / std::pow(c[1], 1.5);
  const double s2 = c[3] / (c[1] * c[1]);
  double a, d, l;
  if (s1 * s1 > s2) {
    a = 1.0 / (s1 - std::sqrt(s1 * s1 - s2));
    d = s1 * a * a * a - a * a;
    l = a * a - 2.0 * d;
  } else {
    l = 1.0 / s2;
    a = std::sqrt(l);
    d = 0.0;
  }
  P.l = l;
  P.d = d;
  P.muX = l + d;
  P.sigmaX = std::sqrt(2.0) * a;
  return P;
}

double mixchisq_sf_liu(double q, const std::vector<double>& lambda_in) {
  // Central chi-square matched on mean, variance and skewness (Pearson / Imhof
  // three-moment approximation). Used only as a fallback near the mean, where the
  // saddlepoint formula is numerically unstable.
  const auto lambda = clean_lambda(lambda_in);
  if (lambda.empty()) return 1.0;
  double c1 = 0, c2 = 0, c3 = 0;
  for (double l : lambda) {
    c1 += l;
    c2 += l * l;
    c3 += l * l * l;
  }
  const double df = c2 * c2 * c2 / (c3 * c3);
  const double x = df + (q - c1) * std::sqrt(df / c2);
  return x > 0 ? chi2_sf(x, df) : 1.0;
}

double mixchisq_sf_spa(double q, const std::vector<double>& lambda_in) {
  auto lambda = clean_lambda(lambda_in);
  if (lambda.empty()) return 1.0;
  const double lmax = *std::max_element(lambda.begin(), lambda.end());
  for (auto& l : lambda) l /= lmax;
  q /= lmax;
  if (q <= 0.0) return 1.0;
  auto K = [&](double t) {
    double s = 0;
    for (double l : lambda) s += -0.5 * std::log1p(-2.0 * l * t);
    return s;
  };
  auto K1 = [&](double t) {
    double s = 0;
    for (double l : lambda) s += l / (1.0 - 2.0 * l * t);
    return s;
  };
  auto K2 = [&](double t) {
    double s = 0;
    for (double l : lambda) {
      const double u = 1.0 - 2.0 * l * t;
      s += 2.0 * l * l / (u * u);
    }
    return s;
  };
  // Solve K1(t) = q on (-inf, 0.5).
  double hi = 0.5 * (1.0 - 1e-12), lo = -1.0;
  while (K1(lo) > q) lo *= 2.0;
  double t = 0.0;
  for (int it = 0; it < 300; ++it) {
    t = 0.5 * (lo + hi);
    if (K1(t) > q)
      hi = t;
    else
      lo = t;
    if (hi - lo < 1e-15 * std::max(1.0, std::fabs(t))) break;
  }
  const double mean = K1(0.0);
  const double wsq = 2.0 * (t * q - K(t));
  if (wsq <= 0 || std::fabs(q - mean) < 1e-6 * mean) return mixchisq_sf_liu(q * lmax, lambda_in);
  const double w = (t > 0 ? 1.0 : -1.0) * std::sqrt(wsq);
  const double v = t * std::sqrt(K2(t));
  if (std::fabs(w) < 1e-3 || v / w <= 0) return mixchisq_sf_liu(q * lmax, lambda_in);
  const double z = w + std::log(v / w) / w;
  return std::exp(log_norm_sf(z));
}

double mixchisq_sf_imhof(double q, const std::vector<double>& lambda_in, bool* ok) {
  if (ok) *ok = true;
  auto lambda = clean_lambda(lambda_in);
  if (lambda.empty()) return 1.0;
  const double lmax = *std::max_element(lambda.begin(), lambda.end());
  for (auto& l : lambda) l /= lmax;
  q /= lmax;
  if (q <= 0.0) return 1.0;
  if (lambda.size() == 1) return chi2_sf(q / lambda[0], 1.0);

  const double eps = 1e-10;
  double lsum = 0.0;
  for (double l : lambda) lsum += l;
  if (q < 1e-10 * lsum) return 1.0;
  // Truncation point U: the smallest power of two where either Imhof's bound
  // (using only factors with lambda*u >= 1) or the integration-by-parts bound
  // 2 / (pi |theta'(U)| U rho(U)) falls below eps.
  auto tail_bound = [&](double U) {
    double logprod = 0.0, kJ = 0.0, lrho = 0.0, dth = -0.5 * q;
    for (double l : lambda) {
      const double lu = l * U;
      lrho += 0.25 * std::log1p(lu * lu);
      dth += 0.5 * l / (1.0 + lu * lu);
      if (lu >= 1.0) {
        logprod += 0.5 * std::log(l);
        kJ += 0.5;
      }
    }
    double b = 1e300;
    if (kJ > 0) b = std::exp(-std::log(kPi * kJ) - kJ * std::log(U) - logprod);
    if (std::fabs(dth) >= 0.25 * q)
      b = std::min(b, 2.0 / (kPi * std::fabs(dth) * U * std::exp(lrho)));
    return b;
  };
  double U = 1.0;
  while (tail_bound(U) > eps) {
    U *= 2.0;
    if (U > 4e6) {
      if (ok) *ok = false;
      return mixchisq_sf_spa(q * lmax, lambda_in);
    }
  }

  auto f = [&](double u) {
    if (u == 0.0) {
      double s = 0;
      for (double l : lambda) s += l;
      return 0.5 * (s - q);
    }
    double th = -0.5 * q * u, lr = 0.0;
    for (double l : lambda) {
      const double lu = l * u;
      th += 0.5 * std::atan(lu);
      lr += 0.25 * std::log1p(lu * lu);
    }
    return std::sin(th) / (u * std::exp(lr));
  };

  // Midpoint rule on the inversion integral (as in Davies' algorithm). With step
  // d the discretisation equals the exact answer for a distribution wrapped with
  // period 4*pi/d, so choosing 4*pi/d = L with P(Q > q + L) negligible (and
  // q - L < 0) makes the aliasing error vanish; the rule is otherwise spectrally
  // accurate for this smooth integrand.
  const double L = q + 2.0 * lsum + 60.0;  // lambda scaled so that max = 1
  const double d = 4.0 * kPi / L;
  const double nterm = std::ceil(U / d);
  if (nterm > 2e7) {
    if (ok) *ok = false;
    return mixchisq_sf_spa(q * lmax, lambda_in);
  }
  double total = 0.0;
  const long n = static_cast<long>(nterm);
  for (long i = 0; i < n; ++i) total += f((i + 0.5) * d);
  total *= d;
  const double p = 0.5 + total / kPi;
  if (!(p >= -1e-9) || p > 1.0 + 1e-8) {
    if (ok) *ok = false;
    return mixchisq_sf_spa(q * lmax, lambda_in);
  }
  return std::min(1.0, std::max(0.0, p));
}

double mixchisq_sf(double q, const std::vector<double>& lambda) {
  bool ok = true;
  const double p = mixchisq_sf_imhof(q, lambda, &ok);
  if (!ok) return p;
  if (p < 1e-6) {
    const double ps = mixchisq_sf_spa(q, lambda);
    if (std::isfinite(ps) && ps > 0) return ps;
  }
  return p;
}

}  // namespace pg
