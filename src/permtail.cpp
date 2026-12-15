#include "permtail.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <random>

namespace pg {

void TailRec::add(double x) {
  ++nrec;
  if (!std::isfinite(x)) x = std::numeric_limits<double>::max();
  if (heap.size() < kTailKeep) {
    heap.push_back(x);
    std::push_heap(heap.begin(), heap.end(), std::greater<double>());
  } else if (x > heap.front()) {
    std::pop_heap(heap.begin(), heap.end(), std::greater<double>());
    heap.back() = x;
    std::push_heap(heap.begin(), heap.end(), std::greater<double>());
  }
}

double gpd_sf(double y, double xi, double sigma) {
  if (y <= 0) return 1.0;
  if (std::fabs(xi) < 1e-10) return std::exp(-y / sigma);
  const double t = 1.0 + xi * y / sigma;
  if (t <= 0) return 0.0;
  return std::exp(-std::log(t) / xi);
}

void gpd_fit(const std::vector<double>& yin, double& xi, double& sigma) {
  std::vector<double> y = yin;
  std::sort(y.begin(), y.end());
  const size_t n = y.size();
  const size_t m = 20 + static_cast<size_t>(std::sqrt(static_cast<double>(n)));
  const long q1 = static_cast<long>(std::floor(n / 4.0 + 0.5)) - 1;  // first quartile
  const double xstar = y[static_cast<size_t>(std::max(0L, q1))];
  std::vector<double> th(m), lik(m);
  for (size_t k = 0; k < m; ++k) {
    th[k] = 1.0 / y[n - 1] + (1.0 - std::sqrt(static_cast<double>(m) / (k + 0.5))) / (3.0 * xstar);
    double kk = 0;
    for (double v : y) kk += std::log1p(-th[k] * v);
    kk /= static_cast<double>(n);  // = xi for this theta
    lik[k] = static_cast<double>(n) * (std::log(-th[k] / kk) - kk - 1.0);
    if (!std::isfinite(lik[k])) lik[k] = -std::numeric_limits<double>::infinity();
  }
  double thp = 0, wsum = 0;
  for (size_t k = 0; k < m; ++k) {
    double s = 0;
    for (size_t l = 0; l < m; ++l) s += std::exp(lik[l] - lik[k]);
    const double w = (std::isfinite(s) && s > 0) ? 1.0 / s : 0.0;
    thp += w * th[k];
    wsum += w;
  }
  thp /= wsum;
  double kk = 0;
  for (double v : y) kk += std::log1p(-thp * v);
  xi = kk / static_cast<double>(n);
  sigma = -xi / thp;
  if (!(sigma > 0) || !std::isfinite(xi)) {  // theta ~ 0: exponential tail
    double mean = 0;
    for (double v : y) mean += v;
    xi = 0;
    sigma = mean / static_cast<double>(n);
  }
}

namespace {

double ad_stat(std::vector<double> y, double xi, double sigma) {
  std::sort(y.begin(), y.end());
  const size_t n = y.size();
  const double eps = 1e-300;
  double s = 0;
  for (size_t i = 0; i < n; ++i) {
    const double zi = 1.0 - gpd_sf(y[i], xi, sigma);
    const double zr = 1.0 - gpd_sf(y[n - 1 - i], xi, sigma);
    s += (2.0 * i + 1.0) * (std::log(std::max(zi, eps)) + std::log(std::max(1.0 - zr, eps)));
  }
  return -static_cast<double>(n) - s / static_cast<double>(n);
}

}  // namespace

TailFit gpd_tail_pvalue(const TailRec& rec, double xobs, uint64_t seed) {
  TailFit f;
  std::vector<double> x = rec.heap;
  std::sort(x.begin(), x.end(), std::greater<double>());
  if (x.size() < 21 || rec.nrec < static_cast<long>(x.size())) return f;
  std::mt19937_64 rng(seed ^ 0x2545F4914F6CDD1DULL);
  std::uniform_real_distribution<double> unif(0.0, 1.0);
  const int nboot = 200;
  for (int ne = static_cast<int>(std::min<size_t>(250, x.size() - 1)); ne >= 10; ne -= 10) {
    const double u = 0.5 * (x[ne - 1] + x[ne]);
    if (!(xobs > u)) return f;  // not in the tail
    std::vector<double> y(ne);
    for (int i = 0; i < ne; ++i) y[i] = x[i] - u;
    if (y[ne - 1] <= 0) continue;  // ties at the threshold
    double xi, sg;
    gpd_fit(y, xi, sg);
    if (xi < 0) {
      // Permutation statistics here (chi-square-type scores, mixtures of chi-squares, -log p)
      // have exponential-type tails (xi = 0). A negative estimate implies a finite end point
      // and can make extrapolated p-values orders of magnitude too small; use the
      // exponential tail (maximum likelihood scale = mean exceedance) instead.
      xi = 0;
      sg = 0;
      for (double v : y) sg += v;
      sg /= ne;
    }
    const double a0 = ad_stat(y, xi, sg);
    int ge = 0;
    std::vector<double> yb(ne);
    for (int b = 0; b < nboot; ++b) {
      for (int i = 0; i < ne; ++i) {
        const double v = unif(rng);
        yb[i] = std::fabs(xi) < 1e-10 ? -sg * std::log1p(-v) : sg * (std::pow(1.0 - v, -xi) - 1.0) / xi;
      }
      double xb, sb;
      gpd_fit(yb, xb, sb);
      if (xb < 0) {
        xb = 0;
        sb = 0;
        for (double v : yb) sb += v;
        sb /= ne;
      }
      if (ad_stat(yb, xb, sb) >= a0) ++ge;
    }
    const double gp = (ge + 1.0) / (nboot + 1.0);
    if (gp < 0.05) continue;
    const double s = gpd_sf(xobs - u, xi, sg);
    if (!(s > 0)) return f;  // beyond the fitted end point
    f.ok = true;
    f.p = static_cast<double>(ne) / static_cast<double>(rec.nrec) * s;
    f.nexc = ne;
    f.xi = xi;
    f.sigma = sg;
    f.gof_p = gp;
    return f;
  }
  return f;
}

}  // namespace pg
