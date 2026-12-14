// Adaptive permutation p-values for --assoc (methods expected and score) with
// FSL PALM-style exchangeability blocks.
//
// Permutation scheme: Freedman-Lane. The covariate-only residuals r = Hy are
// permuted with a permutation P allowed by the exchangeability tree and
// re-residualised, r* = H P r; the same test statistic as the observed one is
// computed for each variant. As in PALM, the permutation model is the linear
// model, also for binary phenotypes.
//
// Adaptive scheme (Besag & Clifford 1991): permutations are run in batches; a
// variant stops once it has accumulated --perm-hits statistics >= its observed
// statistic (p = hits / nperm), or after --perm-max permutations
// (p = (hits + 1) / (nperm + 1)). The same permutations are used for every
// variant. Each batch is one GEMM of the permuted residuals against the
// genotype moments, so it runs on the GPU when available.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <sstream>

#include "assoc.hpp"
#include "glm.hpp"
#include "permtree.hpp"
#include "stats.hpp"
#include "util.hpp"

namespace pg {

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();

struct PermPheno {
  size_t j = 0;
  std::vector<uint8_t> mask;
  std::vector<uint32_t> rows;  // analysis indices of non-missing phenotype
  size_t n = 0;
  Vec r;        // covariate residuals (0 outside mask)
  double rr = 0;
  Mat CtC_chol;
  PermTree tree;
  DBuf Ls;      // N x (1+p): [m, m*C]
  DBuf Cm;      // N x p: m*C
};

// Per-variant quantities that do not change across permutations.
struct VarStatic {
  bool ok = false;
  Mat Ainv;  // expected: (X~'X~)^-1
  Mat Bs;    // score: sum E[xx'] - projection (k x k)
  double tobs = kNaN;
  long hits = 0, nperm = 0;
  bool done = false;
};

ProbBlock subset_block(const ProbBlock& blk, const std::vector<size_t>& idx,
                       const std::vector<std::array<float, 3>>& fill_all,
                       std::vector<std::array<float, 3>>& fill_sub) {
  ProbBlock s;
  const size_t N = blk.N;
  s.reserve(N, std::max<size_t>(1, idx.size()));
  s.nvar = idx.size();
  fill_sub.resize(idx.size());
  for (size_t t = 0; t < idx.size(); ++t) {
    std::copy(blk.probs(idx[t]), blk.probs(idx[t]) + 3 * N, s.probs(t));
    std::copy(blk.missing(idx[t]), blk.missing(idx[t]) + N, s.missing(t));
    s.nmiss[t] = blk.nmiss[idx[t]];
    fill_sub[t] = fill_all[idx[t]];
  }
  return s;
}

}  // namespace

void run_assoc_perm(const Options& opt, GenoSource& geno, Dataset& ds, Backend& be) {
  if (ds.interaction_col >= 0) fail("--perm does not support --interaction");
  std::unordered_set<std::string> cond_ids;
  add_condition_covariates(opt, geno, ds, cond_ids);
  const auto extract = read_extract(opt.extract_file);
  const size_t N = ds.N, p = ds.C.c, q = ds.pheno_names.size();
  const bool score = (opt.method == Method::Score);

  std::vector<std::vector<long long>> eb;
  if (!opt.eb_file.empty()) eb = read_eb(opt.eb_file, geno.sample_iids(), ds.iid);
  const EbMode eb_mode = (opt.eb_within && opt.eb_whole) ? EbMode::Both
                         : opt.eb_whole ? EbMode::Whole : EbMode::Within;
  if (!eb.empty() && eb[0].size() > 1 && (opt.eb_within || opt.eb_whole))
    log_msg("Note: --within/--whole are ignored because the multi-column block file already "
            "defines how blocks are shuffled (as in PALM)");

  std::vector<PermPheno> pps(q);
  for (size_t j = 0; j < q; ++j) {
    PermPheno& pp = pps[j];
    pp.j = j;
    pp.mask = ds.pheno_mask(j);
    for (size_t i = 0; i < N; ++i)
      if (pp.mask[i]) pp.rows.push_back(static_cast<uint32_t>(i));
    pp.n = pp.rows.size();
    if (ds.is_bt[j])
      log_msg("Note: permutation for binary phenotype %s uses the linear model (as PALM does)",
              ds.pheno_names[j].c_str());
    Vec y(N, 0.0);
    for (size_t i : pp.rows) y[i] = ds.Y(i, j);
    NullFit nf = fit_linear_null(y, ds.C, pp.mask);
    pp.r = nf.resid;
    for (double v : pp.r) pp.rr += v * v;
    pp.CtC_chol = nf.CtWC_chol;
    if (!eb.empty()) {
      std::vector<std::vector<long long>> sub;
      sub.reserve(pp.n);
      for (size_t i : pp.rows) sub.push_back(eb[i]);
      pp.tree = PermTree::build(sub, eb_mode);
    } else {
      pp.tree = PermTree::free(pp.n);
    }
    log_msg("Phenotype %s: exchangeability tree with %s", ds.pheno_names[j].c_str(),
            pp.tree.describe().c_str());
    if (pp.tree.log10_count() < 1e-9)
      fail("the exchangeability blocks allow no permutation other than the identity for phenotype " +
           ds.pheno_names[j] + ". In a multi-column file the last column must identify the "
           "observations and the column before it must be positive for them to be shuffled "
           "(e.g. \"-1 1 1 / -1 1 2 / -1 2 1 ...\" for within-block shuffling), as in PALM");
    if (pp.tree.log10_count() < std::log10(static_cast<double>(opt.perm_max)))
      log_msg("Warning: only %.0f distinct permutations exist, fewer than --perm-max; permutations "
              "are drawn at random and will repeat (the smallest attainable p-value is limited)",
              std::pow(10.0, pp.tree.log10_count()));
    Mat Lh(N, 1 + p), Ch(N, p);
    for (size_t i = 0; i < N; ++i) {
      const double m = pp.mask[i];
      Lh(i, 0) = m;
      for (size_t c = 0; c < p; ++c) Lh(i, 1 + c) = Ch(i, c) = m * ds.C(i, c);
    }
    pp.Ls = DBuf(&be, N, 1 + p);
    be.upload(pp.Ls.m(), Lh.data());
    pp.Cm = DBuf(&be, N, p);
    be.upload(pp.Cm.m(), Ch.data());
  }

  auto batch_rng = [&](size_t j, long batch) {
    const uint64_t sd = static_cast<uint64_t>(opt.seed);
    std::seed_seq ss{static_cast<uint32_t>(sd), static_cast<uint32_t>(sd >> 32),
                     static_cast<uint32_t>(j), static_cast<uint32_t>(batch), 0x9e3779b9u};
    return std::mt19937_64(ss);
  };

  if (opt.perm_dump > 0) {
    const PermPheno& pp = pps[0];
    TsvWriter w(opt.out + ".perms.txt");
    std::ostringstream os;
    for (size_t t = 0; t < pp.n; ++t) os << (t ? " " : "") << ds.iid[pp.rows[t]];
    os << '\n';
    auto rng = batch_rng(0, 0);
    std::vector<uint32_t> perm;
    for (long b = 0; b < opt.perm_dump; ++b) {
      pp.tree.draw(rng, perm);
      for (size_t t = 0; t < pp.n; ++t) os << (t ? " " : "") << perm[t];
      os << '\n';
    }
    w.write(os.str());
    log_msg("Wrote %ld permutations of phenotype %s to %s.perms.txt", opt.perm_dump,
            ds.pheno_names[0].c_str(), opt.out.c_str());
  }

  // Output files.
  std::vector<std::vector<std::unique_ptr<TsvWriter>>> outs(q);
  for (size_t j = 0; j < q; ++j)
    for (auto m : opt.models) {
      const std::string path = opt.out + "." + ds.pheno_names[j] + "." + model_name(m) + "." +
                               method_name(opt.method) + ".perm.tsv";
      outs[j].push_back(std::make_unique<TsvWriter>(path));
      outs[j].back()->write("CHROM\tPOS\tID\tRSID\tALLELE_A\tALLELE_B\tN\tEAF\tCHISQ\tDF\tP\tEMP_P\tNPERM\tHITS\n");
      log_msg("Writing %s", path.c_str());
    }

  int max_nc = 0;
  for (auto m : opt.models) max_nc = std::max(max_nc, model_spec(m).ncol());
  const size_t chunk = auto_chunk(N, max_nc, opt.chunk);
  // Permuted residuals are held as N x B (x2 for the score method) doubles on the
  // host and on the device; cap the batch so that this stays near 1 GB.
  long B = opt.perm_batch;
  {
    const double per_perm = 8.0 * static_cast<double>(N) * (score ? 2 : 1);
    const long cap = std::max<long>(16, static_cast<long>(1.0e9 / per_perm));
    if (B > cap) {
      log_msg("Note: --perm-batch reduced from %ld to %ld to bound memory at this sample size", B, cap);
      B = cap;
    }
  }
  const int rows_perm = score ? 2 * static_cast<int>(B) : static_cast<int>(B);
  DBuf M(&be, N, chunk * max_nc);
  DBuf Gd(&be, std::max<size_t>(rows_perm, 1 + p), chunk * max_nc);
  DBuf Rd(&be, N, rows_perm), Td(&be, p, B), Ro(&be, N, 2);
  std::vector<double> Gh(static_cast<size_t>(std::max<size_t>(rows_perm, 1 + p)) * chunk * max_nc);
  std::vector<std::array<float, 3>> fill, fill_sub;
  ProbBlock blk;
  size_t total_perm = 0, nvar_total = 0;
  const double t0 = wall_seconds();

  while (geno.read_chunk(chunk, blk) > 0) {
    const size_t nv = blk.nvar;
    std::vector<VariantSummary> sum(nv);
    std::vector<uint8_t> keep(nv, 1);
    fill.assign(nv, {0, 0, 0});
    for (size_t v = 0; v < nv; ++v) {
      sum[v] = summarize_variant(blk.probs(v), blk.missing(v), N);
      const double f = std::isfinite(sum[v].eaf) ? sum[v].eaf : 0.0;
      fill[v] = {static_cast<float>((1 - f) * (1 - f)), static_cast<float>(2 * f * (1 - f)),
                 static_cast<float>(f * f)};
      const auto& inf = blk.info[v];
      if (!extract.empty() && !extract.count(inf.id) && !extract.count(inf.rsid)) keep[v] = 0;
      if (cond_ids.count(inf.id) || cond_ids.count(inf.rsid)) keep[v] = 0;
      if (!(sum[v].maf > 0) || !(sum[v].maf >= opt.min_maf) ||
          (opt.min_info > 0 && !(sum[v].info >= opt.min_info)))
        keep[v] = 0;
    }
    for (size_t v = 0; v < nv; ++v) nvar_total += keep[v];

    for (size_t mi = 0; mi < opt.models.size(); ++mi) {
      MomentSpec spec = model_spec(opt.models[mi]);
      const int nc = spec.ncol(), k = spec.k(), T = spec.tri();
      auto tri = [&](int x, int y) {
        if (x > y) std::swap(x, y);
        return x * k - x * (x - 1) / 2 + (y - x);
      };
      for (size_t j = 0; j < q; ++j) {
        PermPheno& pp = pps[j];
        const double n = static_cast<double>(pp.n);
        std::vector<size_t> act;
        for (size_t v = 0; v < nv; ++v)
          if (keep[v]) act.push_back(v);
        std::vector<VarStatic> vs(nv);

        // Statistic from U (k), Q (k x k, score only) and residual sum of squares.
        auto stat = [&](const VarStatic& s, const double* U, const double* Q, double rrb) {
          if (!score) {
            double qf = 0;
            for (int a = 0; a < k; ++a)
              for (int b = 0; b < k; ++b) qf += U[a] * s.Ainv(a, b) * U[b];
            const double s2 = (rrb - qf) / (n - p - k);
            return s2 > 0 ? qf / s2 : kNaN;
          }
          const double s2 = rrb / n;
          // k <= 2: closed-form quadratic form u' I^-1 u
          double u[2], I[2][2];
          for (int a = 0; a < k; ++a) {
            u[a] = U[a] / s2;
            for (int b = 0; b < k; ++b) I[a][b] = s.Bs(a, b) / s2 - Q[a * k + b] / (s2 * s2);
          }
          if (k == 1) return I[0][0] > 0 ? u[0] * u[0] / I[0][0] : kNaN;
          const double det = I[0][0] * I[1][1] - I[0][1] * I[1][0];
          if (!(I[0][0] > 0) || !(det > 0)) return kNaN;
          return (u[0] * u[0] * I[1][1] - 2 * u[0] * u[1] * I[0][1] + u[1] * u[1] * I[0][0]) / det;
        };

        // ---- static parts and observed statistics
        if (!act.empty()) {
          ProbBlock sb = subset_block(blk, act, fill, fill_sub);
          spec.fill = &fill_sub;
          const size_t na = act.size();
          DMat Mv = dsub(M.m(), 0, N, 0, na * nc);
          be.build_moments(sb, 0, na, spec, Mv);
          DMat G0 = dsub(Gd.m(), 0, 1 + p, 0, na * nc);
          be.gemm(true, false, 1.0, pp.Ls.m(), Mv, 0.0, G0);
          be.download(G0, Gh.data());
          std::vector<double> Ghs(Gh.begin(), Gh.begin() + (1 + p) * na * nc);
          Mat Robs(N, 2);
          for (size_t i = 0; i < N; ++i) {
            Robs(i, 0) = pp.r[i];
            Robs(i, 1) = pp.r[i] * pp.r[i];
          }
          be.upload(Ro.m(), Robs.data());
          DMat Go = dsub(Gd.m(), 0, 2, 0, na * nc);
          be.gemm(true, false, 1.0, Ro.m(), Mv, 0.0, Go);
          std::vector<double> Goh(2 * na * nc);
          be.download(Go, Goh.data());
          const int a0 = 1 + static_cast<int>(p);
#pragma omp parallel for schedule(static)
          for (long t = 0; t < static_cast<long>(na); ++t) {
            VarStatic& s = vs[act[t]];
            const double* G = Ghs.data() + static_cast<size_t>(t) * nc * a0;
            auto g = [&](int row, int col) { return G[row + static_cast<size_t>(col) * a0]; };
            Mat XC(p, k), XX(k, k), S2(k, k);
            for (int a = 0; a < k; ++a) {
              for (size_t c = 0; c < p; ++c) XC(c, a) = g(1 + c, a);
              for (int b = 0; b < k; ++b) {
                XX(a, b) = g(0, k + T + tri(a, b));
                S2(a, b) = g(0, k + tri(a, b));
              }
            }
            Mat Y = XC;
            chol_solve(pp.CtC_chol, Y);
            Mat proj = matmul(XC, Y, true, false);
            Mat A = XX;
            s.Bs = S2;
            for (size_t e = 0; e < A.v.size(); ++e) {
              A.v[e] -= proj.v[e];
              s.Bs.v[e] -= proj.v[e];
            }
            s.Ainv = A;
            double amax = 0;
            for (int a = 0; a < k; ++a) amax = std::max(amax, A(a, a));
            if (!(amax > 1e-10 * n) || !spd_inverse(s.Ainv)) continue;
            const double* Gob = Goh.data() + static_cast<size_t>(t) * nc * 2;
            double U[4], Q[16];
            for (int a = 0; a < k; ++a) {
              U[a] = Gob[0 + 2 * a];
              for (int b = 0; b < k; ++b)
                Q[a * k + b] = Gob[1 + 2 * (k + tri(a, b))] - Gob[1 + 2 * (k + T + tri(a, b))];
            }
            s.tobs = stat(s, U, Q, pp.rr);
            s.ok = std::isfinite(s.tobs);
          }
        }
        act.erase(std::remove_if(act.begin(), act.end(), [&](size_t v) { return !vs[v].ok; }),
                  act.end());

        // ---- adaptive permutation batches
        // `built` lists the variants whose moment columns are currently in M. The
        // matrix is rebuilt (compacted) only when at least half of them have finished,
        // so genotypes are not shipped to the device again for every batch.
        std::vector<size_t> built;
        for (size_t v = 0; v < nv; ++v)
          if (keep[v]) built.push_back(v);
        std::vector<uint32_t> perm;
        Mat PR(N, B);
        for (long batch = 0; !act.empty() && batch * B < opt.perm_max; ++batch) {
          const long Bcur = std::min<long>(B, opt.perm_max - batch * B);
          auto rng = batch_rng(j, batch);
          std::fill(PR.v.begin(), PR.v.end(), 0.0);
          for (long b = 0; b < B; ++b) {
            pp.tree.draw(rng, perm);
            double* col = PR.col(b);
            for (size_t t = 0; t < pp.n; ++t) col[pp.rows[t]] = pp.r[pp.rows[perm[t]]];
          }
          // r* = H P r and its sum of squares (||P r||^2 = ||r||^2 within the mask).
          DMat Rv = dsub(Rd.m(), 0, N, 0, B);
          be.upload(Rv, PR.data());
          be.gemm(true, false, 1.0, pp.Cm.m(), Rv, 0.0, Td.m());
          Mat Th(p, B);
          be.download(Td.m(), Th.data());
          Mat Sh = Th;
          chol_solve(pp.CtC_chol, Sh);
          Vec rrb(B);
          for (long b = 0; b < B; ++b) rrb[b] = pp.rr - dot(Th.col(b), Sh.col(b), p);
          be.upload(Td.m(), Sh.data());
          be.gemm(false, false, -1.0, pp.Cm.m(), Td.m(), 1.0, Rv);
          if (score) {
            DMat R2 = dsub(Rd.m(), 0, N, B, B);
            be.square(Rv, R2);
          }
          if (act.size() * 2 <= built.size()) {
            ProbBlock sb = subset_block(blk, act, fill, fill_sub);
            spec.fill = &fill_sub;
            DMat Mb = dsub(M.m(), 0, N, 0, act.size() * nc);
            be.build_moments(sb, 0, act.size(), spec, Mb);
            built = act;
          }
          const size_t nb = built.size();
          DMat Mv = dsub(M.m(), 0, N, 0, nb * nc);
          DMat Gp = dsub(Gd.m(), 0, rows_perm, 0, nb * nc);
          be.gemm(true, false, 1.0, Rd.m(), Mv, 0.0, Gp);
          be.download(Gp, Gh.data());
          const int R = rows_perm;
          size_t nactive = 0;
#pragma omp parallel for schedule(static) reduction(+ : nactive)
          for (long t = 0; t < static_cast<long>(nb); ++t) {
            VarStatic& s = vs[built[t]];
            if (!s.ok || s.done) continue;
            ++nactive;
            const double* G = Gh.data() + static_cast<size_t>(t) * nc * R;
            const double tol = s.tobs * (1.0 - 1e-10);
            long used = Bcur;
            for (long b = 0; b < Bcur; ++b) {
              double U[4], Q[16];
              for (int a = 0; a < k; ++a) {
                U[a] = G[b + static_cast<size_t>(a) * R];
                if (score)
                  for (int c = 0; c < k; ++c)
                    Q[a * k + c] = G[B + b + static_cast<size_t>(k + tri(a, c)) * R] -
                                   G[B + b + static_cast<size_t>(k + T + tri(a, c)) * R];
              }
              const double tb = stat(s, U, Q, rrb[b]);
              // A permuted statistic that cannot be computed counts against the variant.
              if (!(tb < tol) && ++s.hits >= opt.perm_hits) {
                // Besag & Clifford: stop at the permutation that brings the h-th exceedance.
                s.done = true;
                used = b + 1;
                break;
              }
            }
            s.nperm += used;
          }
          total_perm += static_cast<size_t>(Bcur) * nactive;
          act.erase(std::remove_if(act.begin(), act.end(), [&](size_t v) { return vs[v].done; }),
                    act.end());
        }

        // ---- write
        std::ostringstream os;
        for (size_t v = 0; v < nv; ++v) {
          if (!keep[v]) continue;
          const auto& inf = blk.info[v];
          const VarStatic& s = vs[v];
          double emp = kNaN;
          if (s.ok && s.nperm > 0)
            emp = s.done ? static_cast<double>(s.hits) / s.nperm
                         : (s.hits + 1.0) / (s.nperm + 1.0);
          os << inf.chrom << '\t' << inf.pos << '\t' << inf.id << '\t' << inf.rsid << '\t' << inf.a1
             << '\t' << inf.a2 << '\t' << pp.n << '\t' << fmt_g(sum[v].eaf) << '\t'
             << fmt_g(s.tobs) << '\t' << k << '\t'
             << fmt_g(s.ok ? chi2_sf(s.tobs, k) : kNaN) << '\t' << fmt_g(emp) << '\t' << s.nperm
             << '\t' << s.hits << '\n';
        }
        outs[j][mi]->write(os.str());
      }
    }
  }
  log_msg("Permutation: %zu variants, %zu variant-permutations evaluated (%.1fs)", nvar_total,
          total_perm, wall_seconds() - t0);
}

}  // namespace pg
