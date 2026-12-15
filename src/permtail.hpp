// Tail approximation of permutation p-values (Knijnenburg et al. 2009, Bioinformatics 25:i161;
// Winkler et al. 2016, NeuroImage 141:502): when a test reaches the permutation cap with fewer
// than --perm-hits exceedances, a generalised Pareto distribution (GPD) is fitted to the largest
// permuted statistics and the p-value is read from the fitted tail.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pg {

// Largest values of a stream of permuted statistics (min-heap of fixed capacity).
struct TailRec {
  std::vector<double> heap;
  long nrec = 0;  // statistics seen since recording started
  void add(double x);
};

constexpr size_t kTailKeep = 251;  // 250 exceedances at most, plus the next value for the threshold

struct TailFit {
  bool ok = false;
  double p = 0;      // tail p-value
  int nexc = 0;      // exceedances in the accepted fit
  double xi = 0, sigma = 0;
  double gof_p = 0;  // Anderson-Darling goodness of fit (parametric bootstrap)
};

// x: statistic oriented so that larger is more extreme. Exceedances are reduced from 250 in
// steps of 10 until the Anderson-Darling test accepts the fit (p >= 0.05), as in Knijnenburg et
// al.; no accepted fit, an observed value outside the tail, or one beyond the fitted upper
// end point give ok = false.
TailFit gpd_tail_pvalue(const TailRec& rec, double xobs, uint64_t seed);

// GPD fit by the method of Zhang & Stephens (2009, Technometrics 51:316); y > 0.
void gpd_fit(const std::vector<double>& y, double& xi, double& sigma);
double gpd_sf(double y, double xi, double sigma);

}  // namespace pg
