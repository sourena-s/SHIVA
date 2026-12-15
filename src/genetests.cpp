// Gene-based tests in REGENIE step 2 style: masks built from variant
// annotations, burden tests (max / sum / comphet), and variance-component
// tests (SKAT, SKAT-O, SKATO-ACAT, ACAT-V, ACAT-O), all on LOCO-adjusted nulls.
//
// Input files (REGENIE formats):
//   --anno-file : variant_id set_name annotation
//   --set-list  : set_name chrom pos variant1,variant2,...
//   --mask-def  : mask_name annotation1,annotation2,...
// Rare-variant genotypes are stored sparsely (non-zero ALT dosages only).
//
// With --perm (quantitative traits) every test row also gets an adaptive
// permutation p-value: the LOCO- and covariate-adjusted residuals are permuted
// within the exchangeability blocks and re-residualised (Freedman-Lane), and the
// statistic of each row is recomputed from the permuted residuals.
#include <algorithm>
#include <limits>
#include <functional>
#include <random>
#include <cmath>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <unordered_map>

#include "assoc.hpp"
#include "perm.hpp"
#include "permtail.hpp"
#include "regenie.hpp"
#include "stats.hpp"
#include "util.hpp"
#include "vctests.hpp"

namespace pg {

namespace {

struct SparseVar {
  std::vector<uint32_t> idx;
  std::vector<float> val;
  double aaf = 0, maf = 0, mac = 0;
  VariantInfo info;
};

struct GeneSet {
  std::string name, chrom;
  uint32_t pos = 0;
  std::vector<std::string> vars;
};

struct MaskDef {
  std::string name;
  std::set<std::string> annos;
};

std::string bin_label(double b) {
  if (b >= 1.0) return "all";
  std::ostringstream os;
  os << b;
  return os.str();
}

// ---------------------------------------------------------------- permutation
// One output row and the state of its adaptive permutation test.
struct PermRow {
  std::string text;      // output line without the permutation columns
  bool valid = false;    // an observed statistic exists
  bool larger = true;    // larger statistic = more extreme (otherwise smaller)
  double tobs = 0;
  long hits = 0, nperm = 0;
  bool done = false;
  bool want_tail = false;  // --perm-tail: keep the largest permuted statistics
  TailRec tail;
};

// Statistic oriented so that larger is more extreme (p-valued statistics: -log p).
inline double tail_x(const PermRow& r, double t) {
  if (r.larger) return t;
  return -std::log(std::max(t, 1e-300));
}

// Burden mask: sparse genotype vector and the variance of its score.
struct BurdenPerm {
  std::vector<uint32_t> idx;
  std::vector<float> val;
  double var = 0;
  int row = -1;
};

// Variance-component tests of one (set, mask, phenotype). The statistics are
// fixed functions of the standardised scores U_j / sigma:
//   SKAT        Q = sum (w_j U_j)^2                              (larger = more extreme)
//   SKAT-O      min over rho of p_rho(Q_rho)                     (smaller)
//   SKATO-ACAT  Cauchy combination of the p_rho                  (smaller)
//   ACAT-V      Cauchy combination of the single-variant tests   (smaller)
//   ACAT-O      Cauchy combination of burden, SKAT and ACAT-V under both weightings
// where p_rho and the SKAT p-values inside the combinations use a three-moment
// chi-square approximation. Observed and permuted data go through the same
// functions, so the permutation p-values are valid whatever their accuracy; the
// asymptotic p-values reported next to them use the exact mixture distribution.
struct VcPerm {
  std::vector<const SparseVar*> vars;
  std::shared_ptr<SparseVar> owned;  // collapsed ultra-rare pseudo-variant, if any
  Vec kdiag, w_ab, w_11, wa_ab, wa_11;
  double phi_ab = 0, phi_11 = 0;     // variance of the weighted burden scores
  std::vector<Mom3> mom_rho;         // (a,b) weights, SKAT-O rho grid (rho = 0 first)
  Mom3 mom_11;                       // SKAT with (1,1) weights
  int r_skat = -1, r_skato = -1, r_skato_acat = -1, r_acatv = -1, r_acato = -1;

  struct Stats {
    double skat, skato, skato_acat, acatv, acato;
  };
  Stats eval(const double* uz) const {
    const size_t m = vars.size();
    const auto& rho = skato_rho_grid();
    double qs = 0, sb = 0, qs11 = 0, sb11 = 0;
    for (size_t c = 0; c < m; ++c) {
      const double a = w_ab[c] * uz[c], b = w_11[c] * uz[c];
      qs += a * a;
      sb += a;
      qs11 += b * b;
      sb11 += b;
    }
    Stats s{};
    s.skat = qs;
    double pr[16];
    double pmin = 1.0;
    for (size_t r = 0; r < rho.size(); ++r) {
      pr[r] = mom_rho[r].sf((1 - rho[r]) * qs + rho[r] * sb * sb);
      pmin = std::min(pmin, pr[r]);
    }
    s.skato = pmin;
    s.skato_acat = acat(pr, nullptr, rho.size());
    double pv[64];
    std::vector<double> big;
    double* pj = pv;
    if (m > 64) {
      big.resize(m);
      pj = big.data();
    }
    for (size_t c = 0; c < m; ++c)
      pj[c] = kdiag[c] > 0 ? chi2_sf(uz[c] * uz[c] / kdiag[c], 1) : std::nan("");
    s.acatv = acat(pj, wa_ab.data(), m);
    if (r_acato >= 0) {
      const double six[6] = {phi_ab > 0 ? chi2_sf(sb * sb / phi_ab, 1) : 1.0,
                             phi_11 > 0 ? chi2_sf(sb11 * sb11 / phi_11, 1) : 1.0,
                             pr[0],
                             mom_11.sf(qs11),
                             s.acatv,
                             acat(pj, wa_11.data(), m)};
      s.acato = acat(six, nullptr, 6);
    }
    return s;
  }
};

struct PermUnit {
  size_t pheno = 0;
  std::vector<PermRow> rows;
  std::vector<BurdenPerm> burden;
  std::unique_ptr<VcPerm> vc;
  bool active() const {
    for (const auto& r : rows)
      if (r.valid && !r.done) return true;
    return false;
  }
};

// One permutation's statistic for a row; stops the row at its h-th exceedance
// (Besag & Clifford). A statistic that cannot be computed counts against the row.
inline void perm_step(PermRow& r, double t, long hmax) {
  if (!r.valid || r.done) return;
  ++r.nperm;
  if (r.want_tail) r.tail.add(std::isfinite(t) ? tail_x(r, t) : std::numeric_limits<double>::infinity());
  const bool hit = r.larger ? !(t < r.tobs * (1.0 - 1e-10)) : !(t > r.tobs * (1.0 + 1e-10));
  if (hit && ++r.hits >= hmax) r.done = true;
}

// Updates all rows of a unit with one batch of permuted residuals.
// Rt holds the residuals as B x N (one sample per column), s2b the residual variances.
void perm_eval_unit(PermUnit& u, const double* Rt, long B, long Bcur, const Vec& s2b, long hmax) {
  static thread_local std::vector<double> acc, uz;
  for (auto& bp : u.burden) {
    PermRow& r = u.rows[bp.row];
    if (!r.valid || r.done) continue;
    acc.assign(Bcur, 0.0);
    for (size_t t = 0; t < bp.idx.size(); ++t) {
      const double* col = Rt + static_cast<size_t>(bp.idx[t]) * B;
      const double v = bp.val[t];
      for (long b = 0; b < Bcur; ++b) acc[b] += v * col[b];
    }
    for (long b = 0; b < Bcur && !r.done; ++b) perm_step(r, acc[b] * acc[b] / (s2b[b] * bp.var), hmax);
  }
  if (!u.vc) return;
  const VcPerm& vc = *u.vc;
  const int ids[5] = {vc.r_skat, vc.r_skato, vc.r_skato_acat, vc.r_acatv, vc.r_acato};
  auto any_active = [&]() {
    for (int id : ids)
      if (id >= 0 && u.rows[id].valid && !u.rows[id].done) return true;
    return false;
  };
  if (!any_active()) return;
  const size_t m = vc.vars.size();
  acc.assign(m * Bcur, 0.0);
  for (size_t c = 0; c < m; ++c) {
    double* a = acc.data() + c * Bcur;
    const SparseVar& sv = *vc.vars[c];
    for (size_t t = 0; t < sv.idx.size(); ++t) {
      const double* col = Rt + static_cast<size_t>(sv.idx[t]) * B;
      const double v = sv.val[t];
      for (long b = 0; b < Bcur; ++b) a[b] += v * col[b];
    }
  }
  uz.resize(m);
  for (long b = 0; b < Bcur; ++b) {
    if ((b & 15) == 0 && !any_active()) break;
    const double isd = 1.0 / std::sqrt(s2b[b]);
    for (size_t c = 0; c < m; ++c) uz[c] = acc[c * Bcur + b] * isd;
    const VcPerm::Stats s = vc.eval(uz.data());
    if (vc.r_skat >= 0) perm_step(u.rows[vc.r_skat], s.skat, hmax);
    if (vc.r_skato >= 0) perm_step(u.rows[vc.r_skato], s.skato, hmax);
    if (vc.r_skato_acat >= 0) perm_step(u.rows[vc.r_skato_acat], s.skato_acat, hmax);
    if (vc.r_acatv >= 0) perm_step(u.rows[vc.r_acatv], s.acatv, hmax);
    if (vc.r_acato >= 0) perm_step(u.rows[vc.r_acato], s.acato, hmax);
  }
}

}  // namespace

void run_genetests(const Options& opt, GenoSource& geno, Dataset& ds, Backend& be,
                   const std::map<std::string, LocoPred>& preds) {
  const size_t N = ds.N, p = ds.C.c, q = ds.pheno_names.size();
  // ---- annotation, sets, masks
  std::unordered_map<std::string, std::string> anno;  // "variant|set" -> annotation
  {
    LineReader in(opt.anno_file);
    std::string line;
    while (in.next(line)) {
      auto f = split_ws(line);
      if (f.size() < 3 || f[0][0] == '#') continue;
      anno[f[0] + "|" + f[1]] = f[2];
    }
  }
  std::vector<GeneSet> sets;
  std::unordered_map<std::string, int> needed;  // variant id -> count
  {
    LineReader in(opt.set_list);
    std::string line;
    while (in.next(line)) {
      auto f = split_ws(line);
      if (f.size() < 4 || f[0][0] == '#') continue;
      GeneSet s;
      s.name = f[0];
      s.chrom = f[1];
      s.pos = static_cast<uint32_t>(std::stoul(f[2]));
      for (const auto& v : split_char(f[3], ','))
        if (!v.empty()) {
          s.vars.push_back(v);
          needed[v]++;
        }
      sets.push_back(std::move(s));
    }
  }
  std::vector<MaskDef> masks;
  {
    LineReader in(opt.mask_def);
    std::string line;
    while (in.next(line)) {
      auto f = split_ws(line);
      if (f.size() < 2 || f[0][0] == '#') continue;
      MaskDef m;
      m.name = f[0];
      for (const auto& a : split_char(f[1], ',')) m.annos.insert(a);
      masks.push_back(std::move(m));
    }
  }
  // AAF upper bounds for the burden masks. Default: a single 1% cut-off, as in REGENIE.
  // Give 1 as a bin to build a mask from all annotated variants.
  std::vector<double> bins = opt.aaf_bins;
  if (bins.empty()) bins.push_back(0.01);
  std::sort(bins.begin(), bins.end());
  bins.erase(std::unique(bins.begin(), bins.end()), bins.end());
  log_msg("Gene-based: %zu sets, %zu masks, %zu AAF bins", sets.size(), masks.size(), bins.size());

  // ---- permutation set-up
  const bool perm = opt.perm;
  std::vector<PermPheno> perm_pheno;
  long PB = 0;                 // permutations per batch
  Mat PR;                      // N x PB scratch
  std::vector<double> Rt;      // PB x N: permuted residuals, one sample per column
  DBuf Rd, Td;
  if (perm) {
    for (size_t j = 0; j < q; ++j)
      if (ds.is_bt[j])
        fail("--perm in step 2 supports quantitative traits only (" + ds.pheno_names[j] +
             " is binary): permuting residuals is not valid for the logistic model, and SPA/Firth "
             "already handle rare variants there");
    const PermDesign design = load_perm_design(opt, geno, ds);
    perm_pheno.resize(q);
    for (size_t j = 0; j < q; ++j) perm_pheno[j] = make_perm_pheno(opt, design, ds, j, be);
    dump_permutations(opt, ds, perm_pheno[0], ds.pheno_names[0], 0);
    PB = perm_batch_size(opt, N, 3);
    PR.resize(N, PB);
    Rt.resize(static_cast<size_t>(PB) * N);
    Rd = DBuf(&be, N, PB);
    Td = DBuf(&be, p, PB);
  }
  size_t perm_rows = 0, perm_total = 0;

  std::vector<std::unique_ptr<TsvWriter>> outs(q);
  for (size_t j = 0; j < q; ++j) {
    const std::string path = opt.out + "_" + ds.pheno_names[j] + ".regenie";
    outs[j] = std::make_unique<TsvWriter>(path);
    outs[j]->write(std::string("CHROM GENPOS ID ALLELE0 ALLELE1 A1FREQ INFO N TEST BETA SE CHISQ LOG10P EXTRA") +
                   (perm ? (opt.perm_tail ? " EMP_P NPERM HITS TAIL_P TAIL_NEXC\n" : " EMP_P NPERM HITS\n") : "\n"));
    log_msg("Writing %s", path.c_str());
  }

  // Sets are matched to the genotype file by canonical chromosome label
  // ("chr1", "01" and "1" are the same chromosome).
  std::map<std::string, std::vector<size_t>> sets_by_chr;
  for (size_t s = 0; s < sets.size(); ++s) sets_by_chr[norm_chr(sets[s].chrom)].push_back(s);

  std::unordered_map<std::string, SparseVar> store;  // loaded variants for the current chromosome
  std::vector<uint8_t> set_seen(sets.size(), 0), set_tested(sets.size(), 0);
  const auto has = [&](const char* t) {
    return std::find(opt.vc_tests.begin(), opt.vc_tests.end(), t) != opt.vc_tests.end();
  };

  auto process_chr = [&](const std::string& chr) {
    auto it = sets_by_chr.find(norm_chr(chr));
    if (it == sets_by_chr.end()) {
      store.clear();
      return;
    }
    // Nulls for this chromosome.
    std::vector<Step2Null> nulls;
    for (size_t j = 0; j < q; ++j)
      nulls.push_back(make_step2_null(ds, j, preds.at(ds.pheno_names[j]).get(chr), be));
    std::vector<size_t> nused(q, 0);
    for (size_t j = 0; j < q; ++j)
      for (size_t i = 0; i < N; ++i) nused[j] += nulls[j].mask[i];

    const std::vector<size_t>& chr_sets = it->second;
    std::vector<std::vector<std::string>> set_rows(chr_sets.size(), std::vector<std::string>(q));
    std::vector<std::vector<PermUnit>> set_units(chr_sets.size());  // permutation mode
    size_t nfail = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : nfail)
    for (long si = 0; si < static_cast<long>(chr_sets.size()); ++si) try {
      const size_t s = chr_sets[si];
      const GeneSet& gs = sets[s];
      set_seen[s] = 1;
      std::vector<const SparseVar*> vars;
      std::vector<std::string> annos;
      for (const auto& vid : gs.vars) {
        auto sv = store.find(vid);
        if (sv == store.end()) continue;
        auto an = anno.find(vid + "|" + gs.name);
        if (an == anno.end()) continue;
        vars.push_back(&sv->second);
        annos.push_back(an->second);
      }
      for (const auto& mk : masks) {
        std::vector<const SparseVar*> mv;
        for (size_t t = 0; t < vars.size(); ++t)
          if (mk.annos.count(annos[t])) mv.push_back(vars[t]);
        if (mv.empty()) continue;
        set_tested[s] = 1;
        // Rows of this (set, mask): text in plain mode, permutation units otherwise.
        std::vector<std::string> rows(q);
        std::vector<PermUnit> units(perm ? q : 0);
        for (size_t j = 0; j < units.size(); ++j) units[j].pheno = j;
        auto add_row = [&](size_t j, const std::string& text) {
          if (!perm) {
            rows[j] += text;
            rows[j] += '\n';
            return -1;
          }
          units[j].rows.emplace_back();
          units[j].rows.back().text = text;
          return static_cast<int>(units[j].rows.size()) - 1;
        };
        // ---- burden masks per AAF bin
        for (double bin : bins) {
          std::vector<const SparseVar*> bv;
          for (auto* v : mv)
            if (v->aaf <= bin + 1e-12) bv.push_back(v);
          if (bv.empty()) continue;
          Vec x(N, 0.0);
          for (auto* v : bv)
            for (size_t t = 0; t < v->idx.size(); ++t) {
              double& xi = x[v->idx[t]];
              const double d = v->val[t];
              switch (opt.build_mask) {
                case BurdenBuild::Max: xi = std::max(xi, d); break;
                case BurdenBuild::Sum: xi += d; break;
                case BurdenBuild::CompHet: xi = std::min(2.0, xi + d); break;
              }
            }
          double xs = 0;
          for (double xv : x) xs += xv;
          if (xs <= 0) continue;
          const std::string id = gs.name + "." + mk.name + "." + bin_label(bin);
          for (size_t j = 0; j < q; ++j) {
            double xm = 0;
            for (size_t i = 0; i < N; ++i)
              if (nulls[j].mask[i]) xm += x[i];
            const double freq = nused[j] ? xm / (2.0 * nused[j]) : 0;
            double U = 0, Var = 0;
            step2_score_parts(ds, nulls[j], x, U, Var);
            const Step2Stat st = step2_finish(ds, nulls[j], U, Var, &x, opt);
            std::ostringstream os;
            os << gs.chrom << ' ' << gs.pos << ' ' << id << " ref " << mk.name << '.'
               << bin_label(bin) << ' ' << fmt_g(freq) << " NA " << nused[j] << " ADD "
               << fmt_g(st.beta) << ' ' << fmt_g(st.se) << ' ' << fmt_g(st.chi2) << ' '
               << fmt_g(st.log10p) << ' ' << (st.note.empty() ? "NA" : st.note);
            const int row = add_row(j, os.str());
            if (perm) {
              BurdenPerm bp;
              for (size_t i = 0; i < N; ++i)
                if (x[i] != 0.0 && nulls[j].mask[i]) {
                  bp.idx.push_back(static_cast<uint32_t>(i));
                  bp.val.push_back(static_cast<float>(x[i]));
                }
              bp.var = Var;
              bp.row = row;
              PermRow& r = units[j].rows[row];
              r.valid = Var > 1e-12 && std::isfinite(st.chi2);
              r.larger = true;
              r.tobs = st.chi2;
              r.want_tail = opt.perm_tail;
              units[j].burden.push_back(std::move(bp));
            }
          }
        }
        // ---- variance-component tests on variants with AAF <= vc_max_aaf
        // As in REGENIE (--vc-MACthr) and SAIGE-GENE+, ultra-rare variants
        // (MAC <= --ultra-rare-mac, default 10) enter the SKAT/ACAT tests as one
        // collapsed pseudo-variant (largest dosage per sample): their individual
        // score statistics are too discrete for the tests' approximations.
        std::vector<const SparseVar*> vv, ur;
        if (!opt.vc_tests.empty())
          for (auto* v : mv)
            if (v->aaf <= opt.vc_max_aaf && v->mac > 0)
              (v->mac <= opt.ultra_rare_mac + 1e-6 ? ur : vv).push_back(v);
        std::shared_ptr<SparseVar> collapsed;
        if (ur.size() == 1) {
          vv.push_back(ur[0]);
        } else if (ur.size() > 1) {
          collapsed = std::make_shared<SparseVar>();
          std::map<uint32_t, float> mx;
          for (auto* v : ur)
            for (size_t t = 0; t < v->idx.size(); ++t) {
              float& d = mx[v->idx[t]];
              d = std::max(d, v->val[t]);
            }
          double tot = 0;
          for (const auto& [i, d] : mx) {
            collapsed->idx.push_back(i);
            collapsed->val.push_back(d);
            tot += d;
          }
          collapsed->aaf = tot / (2.0 * N);
          collapsed->maf = std::min(collapsed->aaf, 1.0 - collapsed->aaf);
          collapsed->mac = 2.0 * N * collapsed->maf;
          vv.push_back(collapsed.get());
        }
        const size_t m = vv.size();
        if (m > 0) {
          // triplets sorted by sample for G'VG accumulation
          std::vector<std::tuple<uint32_t, uint32_t, float>> trip;
          for (size_t c = 0; c < m; ++c)
            for (size_t t = 0; t < vv[c]->idx.size(); ++t)
              trip.emplace_back(vv[c]->idx[t], static_cast<uint32_t>(c), vv[c]->val[t]);
          std::sort(trip.begin(), trip.end());
          std::vector<double> maf(m);
          for (size_t c = 0; c < m; ++c) maf[c] = vv[c]->maf;
          const std::string id = gs.name + "." + mk.name;
          for (size_t j = 0; j < q; ++j) {
            const Step2Null& nul = nulls[j];
            Vec U(m, 0.0);
            Mat K(m, m), GVC(m, p);
            size_t a = 0;
            while (a < trip.size()) {
              size_t b = a;
              const uint32_t i = std::get<0>(trip[a]);
              while (b < trip.size() && std::get<0>(trip[b]) == i) ++b;
              if (nul.mask[i]) {
                const double vi = nul.v[i], ri = nul.r[i];
                for (size_t t = a; t < b; ++t) {
                  const uint32_t c1 = std::get<1>(trip[t]);
                  const double g1 = std::get<2>(trip[t]);
                  U[c1] += ri * g1;
                  for (size_t cc = 0; cc < p; ++cc) GVC(c1, cc) += vi * g1 * ds.C(i, cc);
                  for (size_t t2 = a; t2 < b; ++t2)
                    K(c1, std::get<1>(trip[t2])) += vi * g1 * std::get<2>(trip[t2]);
                }
              }
              a = b;
            }
            // K -= GVC (C'VC)^-1 CVG
            Mat X(p, m);
            for (size_t c = 0; c < m; ++c)
              for (size_t cc = 0; cc < p; ++cc) X(cc, c) = GVC(c, cc);
            chol_solve(nul.CtVC_chol, X);
            for (size_t c1 = 0; c1 < m; ++c1)
              for (size_t c2 = 0; c2 < m; ++c2) {
                double sacc = 0;
                for (size_t cc = 0; cc < p; ++cc) sacc += GVC(c1, cc) * X(cc, c2);
                K(c1, c2) -= sacc;
              }
            const double sd = std::sqrt(nul.sigma2);
            Vec Uz(m);
            for (size_t c = 0; c < m; ++c) Uz[c] = U[c] / sd;  // QT: U/sigma; BT: sigma = 1

            // Binary traits: the normal approximation of the score statistics fails for
            // rare variants with unbalanced case/control counts, which inflates SKAT and
            // ACAT-V. As in SAIGE-GENE+ / REGENIE, the score variances are replaced by
            // the ones implied by the SPA- or Firth-corrected single-variant tests
            // (keeping the correlations), and the kernel is further scaled so that its
            // burden test is no more significant than the corrected burden test.
            const bool bt_fix = nul.bt && opt.bt_correction != BtCorrection::None;
            auto dense = [&](const Vec& w) {
              Vec x(N, 0.0);
              for (size_t c = 0; c < m; ++c)
                if (w[c] != 0.0)
                  for (size_t t = 0; t < vv[c]->idx.size(); ++t) x[vv[c]->idx[t]] += w[c] * vv[c]->val[t];
              return x;
            };
            // Corrected chi-square of the linear combination w'G (0 if no correction applies).
            auto corrected_chi2 = [&](const Vec& w) {
              double Uw = 0, Vw = 0;
              for (size_t c1 = 0; c1 < m; ++c1) {
                Uw += w[c1] * U[c1];
                for (size_t c2 = 0; c2 < m; ++c2) Vw += w[c1] * K(c1, c2) * w[c2];
              }
              if (!(Vw > 0) || chi2_sf(Uw * Uw / Vw, 1) >= opt.pthresh) return 0.0;
              const Vec x = dense(w);
              const Step2Stat st = step2_finish(ds, nul, Uw, Vw, &x, opt);
              return (std::isfinite(st.chi2) && st.chi2 > 0) ? st.chi2 : 0.0;
            };
            Mat Kc = K;
            if (bt_fix) {
              Vec dsc(m, 1.0), w(m, 0.0);
              for (size_t c = 0; c < m; ++c) {
                if (!(K(c, c) > 0)) continue;
                w[c] = 1.0;
                const double cc = corrected_chi2(w);
                w[c] = 0.0;
                if (cc > 0) dsc[c] = std::sqrt(U[c] * U[c] / K(c, c) / cc);
              }
              for (size_t c1 = 0; c1 < m; ++c1)
                for (size_t c2 = 0; c2 < m; ++c2) Kc(c1, c2) = dsc[c1] * K(c1, c2) * dsc[c2];
            }
            // Binary traits, SKAT / SKAT-O: resampling small-sample adjustment. Draws of the
            // score vector: exact Bernoulli outcomes for the carriers of variants whose
            // score is far from normal (expected outcome variance over carriers < 30),
            // and a normal vector with the remaining covariance for everyone else.
            const bool use_adj = bt_fix && opt.vc_resample > 0;
            Mat Usim0;
            bool have_sim = false;
            if (use_adj) {
              std::vector<uint8_t> nonnorm(m, 0);
              for (size_t c = 0; c < m; ++c) {
                double ev = 0;
                for (size_t t = 0; t < vv[c]->idx.size(); ++t) {
                  const uint32_t i = vv[c]->idx[t];
                  if (nul.mask[i]) ev += nul.v[i];
                }
                nonnorm[c] = ev < 30.0;
              }
              std::vector<uint32_t> R;
              for (size_t t = 0; t < trip.size(); ++t) {
                const uint32_t i = std::get<0>(trip[t]);
                if (nul.mask[i] && nonnorm[std::get<1>(trip[t])] && (R.empty() || R.back() != i)) R.push_back(i);
              }
              if (!R.empty()) {
                const size_t nR = R.size(), B = static_cast<size_t>(opt.vc_resample);
                Mat Gt(nR, m);
                for (size_t a2 = 0; a2 < nR; ++a2)
                  for (size_t c = 0; c < m; ++c) {
                    double acc = 0;
                    for (size_t cc = 0; cc < p; ++cc) acc += ds.C(R[a2], cc) * X(cc, c);
                    Gt(a2, c) = -acc;
                  }
                {
                  size_t a2 = 0;
                  for (size_t t = 0; t < trip.size(); ++t) {
                    const uint32_t i = std::get<0>(trip[t]);
                    while (a2 < nR && R[a2] < i) ++a2;
                    if (a2 < nR && R[a2] == i) Gt(a2, std::get<1>(trip[t])) += std::get<2>(trip[t]);
                  }
                }
                Mat Kr = K;  // covariance of the scores of all other samples
                for (size_t a2 = 0; a2 < nR; ++a2) {
                  const double vi = nul.v[R[a2]];
                  for (size_t c1 = 0; c1 < m; ++c1)
                    for (size_t c2 = 0; c2 < m; ++c2) Kr(c1, c2) -= vi * Gt(a2, c1) * Gt(a2, c2);
                }
                Vec ev;
                Mat V;
                sym_eig(Kr, ev, V);
                for (size_t c = 0; c < m; ++c) {
                  const double sq = std::sqrt(std::max(0.0, ev[c]));
                  for (size_t c1 = 0; c1 < m; ++c1) V(c1, c) *= sq;
                }
                std::mt19937_64 rng(opt.seed * 0x9E3779B97F4A7C15ULL ^ std::hash<std::string>{}(id) ^ (j * 0xBF58476D1CE4E5B9ULL));
                std::uniform_real_distribution<double> unif(0.0, 1.0);
                std::normal_distribution<double> nrm(0.0, 1.0);
                Usim0.resize(m, B);
                Vec z(m);
                for (size_t b = 0; b < B; ++b) {
                  for (size_t a2 = 0; a2 < nR; ++a2) {
                    const double mu = nul.mu[R[a2]];
                    const double e = (unif(rng) < mu ? 1.0 : 0.0) - mu;
                    for (size_t c = 0; c < m; ++c) Usim0(c, b) += Gt(a2, c) * e;
                  }
                  for (size_t c = 0; c < m; ++c) z[c] = nrm(rng);
                  for (size_t c1 = 0; c1 < m; ++c1) {
                    double acc = 0;
                    for (size_t c = 0; c < m; ++c) acc += V(c1, c) * z[c];
                    Usim0(c1, b) += acc;
                  }
                }
                have_sim = true;
              }
            }
            // Uncorrected kernel and weighted draws, for the adjusted SKAT / SKAT-O.
            auto raw_kernel = [&](const Vec& w, Mat& PhiR, Mat& Sim) {
              PhiR.resize(m, m);
              for (size_t c1 = 0; c1 < m; ++c1)
                for (size_t c2 = 0; c2 < m; ++c2) PhiR(c1, c2) = w[c1] * K(c1, c2) * w[c2];
              if (have_sim) {
                Sim = Usim0;
                for (size_t b = 0; b < Sim.c; ++b)
                  for (size_t c = 0; c < m; ++c) Sim(c, b) *= w[c];
              }
            };
            auto weighted = [&](double wa, double wb, Vec& w, Vec& Us, Mat& Phi) {
              w.resize(m);
              for (size_t c = 0; c < m; ++c) w[c] = beta_pdf(maf[c], wa, wb);
              Us.assign(m, 0.0);
              Phi.resize(m, m);
              double tot = 0, ub = 0;
              for (size_t c1 = 0; c1 < m; ++c1) {
                Us[c1] = w[c1] * Uz[c1];
                ub += Us[c1];
                for (size_t c2 = 0; c2 < m; ++c2) {
                  Phi(c1, c2) = w[c1] * Kc(c1, c2) * w[c2];
                  tot += Phi(c1, c2);
                }
              }
              if (bt_fix && tot > 0) {
                const double cc = corrected_chi2(w);
                if (cc > 0 && ub * ub / cc > tot) {
                  const double r = ub * ub / cc / tot;
                  for (auto& x : Phi.v) x *= r;
                }
              }
            };
            Vec w_ab, w_11, Us, Us11;
            Mat Phi, Phi11;
            weighted(opt.vc_beta_a, opt.vc_beta_b, w_ab, Us, Phi);
            weighted(1.0, 1.0, w_11, Us11, Phi11);
            auto emit = [&](const std::string& test, double pv) {
              const double chi2 = (pv > 0 && pv < 1) ? chi2_isf(pv, 1) : (pv >= 1 ? 0.0 : 1e300);
              const double l10 = pv > 0 ? -std::log10(pv) : 300.0;
              std::ostringstream os;
              os << gs.chrom << ' ' << gs.pos << ' ' << id << " ref " << mk.name << ' ' << "NA"
                 << " NA " << nused[j] << ' ' << test << " NA NA " << fmt_g(chi2) << ' '
                 << fmt_g(l10) << " NA";
              return add_row(j, os.str());
            };
            int r_skat = -1, r_skato = -1, r_skato_acat = -1, r_acatv = -1, r_acato = -1;
            Mat PhiR, PhiR11, Sim, Sim11;
            if (use_adj) {
              raw_kernel(w_ab, PhiR, Sim);
              raw_kernel(w_11, PhiR11, Sim11);
            }
            auto skat_p = [&](const Vec& u, const Mat& Ph, const Mat& PhR, const Mat& Sm) {
              if (!use_adj) return skat_pvalue(u, Ph);
              return have_sim ? skat_pvalue_adj(u, PhR, Sm) : skat_pvalue(u, PhR);
            };
            const double p_skat = skat_p(Us, Phi, PhiR, Sim);
            if (has("skat")) r_skat = emit("ADD-SKAT", p_skat);
            if (has("skato") || has("skato-acat")) {
              SkatoResult so = !use_adj ? skato(Us, Phi) : skato(Us, PhiR, have_sim ? &Sim : nullptr);
              if (has("skato")) r_skato = emit("ADD-SKATO", so.p_skato);
              if (has("skato-acat")) r_skato_acat = emit("ADD-SKATO-ACAT", acat(so.p_rho));
            }
            const double p_acatv = acatv(Uz, Kc, maf, opt.vc_beta_a, opt.vc_beta_b);
            if (has("acatv")) r_acatv = emit("ADD-ACATV", p_acatv);
            if (has("acato")) {
              const double p_b = burden_pvalue(Us, Phi), p_b11 = burden_pvalue(Us11, Phi11);
              const double p_s11 = skat_p(Us11, Phi11, PhiR11, Sim11);
              const double p_a11 = acatv(Uz, Kc, maf, 1.0, 1.0);
              r_acato = emit("ADD-ACATO", acat({p_b, p_b11, p_skat, p_s11, p_acatv, p_a11}));
            }
            if (perm) {
              auto vc = std::make_unique<VcPerm>();
              vc->vars = vv;
              vc->owned = collapsed;
              vc->kdiag.resize(m);
              vc->w_ab = w_ab;
              vc->w_11 = w_11;
              vc->wa_ab.resize(m);
              vc->wa_11.resize(m);
              for (size_t c = 0; c < m; ++c) {
                vc->kdiag[c] = K(c, c);
                vc->wa_ab[c] = w_ab[c] * w_ab[c] * maf[c] * (1 - maf[c]);
                vc->wa_11[c] = w_11[c] * w_11[c] * maf[c] * (1 - maf[c]);
              }
              for (double x : Phi.v) vc->phi_ab += x;
              for (double x : Phi11.v) vc->phi_11 += x;
              vc->mom_rho = skato_rho_moments(Phi);
              vc->mom_11 = mom3(sym_eigvals(Phi11));
              vc->r_skat = r_skat;
              vc->r_skato = r_skato;
              vc->r_skato_acat = r_skato_acat;
              vc->r_acatv = r_acatv;
              vc->r_acato = r_acato;
              const VcPerm::Stats so = vc->eval(Uz.data());
              auto set_obs = [&](int row, double t, bool larger) {
                if (row < 0) return;
                PermRow& r = units[j].rows[row];
                r.valid = std::isfinite(t);
                r.larger = larger;
                r.tobs = t;
                r.want_tail = opt.perm_tail;
              };
              set_obs(r_skat, so.skat, true);
              set_obs(r_skato, so.skato, false);
              set_obs(r_skato_acat, so.skato_acat, false);
              set_obs(r_acatv, so.acatv, false);
              set_obs(r_acato, so.acato, false);
              units[j].vc = std::move(vc);
            }
          }
        }
        for (size_t j = 0; j < q; ++j) {
          if (!perm) set_rows[si][j] += rows[j];
          else if (!units[j].rows.empty()) set_units[si].push_back(std::move(units[j]));
        }
      }
    } catch (const std::exception&) {
      for (auto& r : set_rows[si]) r.clear();
      set_units[si].clear();
      ++nfail;
    }
    if (nfail) log_msg("Warning: %zu set(s) on chromosome %s failed numerically and were skipped", nfail, chr.c_str());

    // ---- adaptive permutation, phenotype by phenotype; all sets share the permutations
    if (perm) {
      for (size_t j = 0; j < q; ++j) {
        const Step2Null& nul = nulls[j];
        std::vector<PermUnit*> act;
        for (auto& su : set_units)
          for (auto& u : su)
            if (u.pheno == j && u.active()) act.push_back(&u);
        double rr = 0;
        for (double v : nul.r) rr += v * v;
        const double dfres = static_cast<double>(nul.n) - static_cast<double>(p);
        Vec rrb, s2b(PB);
        for (long batch = 0; !act.empty() && batch * PB < opt.perm_max; ++batch) {
          const long Bcur = std::min<long>(PB, opt.perm_max - batch * PB);
          permuted_residuals(be, perm_pheno[j], nul.r, rr, nul.CtVC_chol, opt.seed, j, batch, PB, PR, Rd.m(), Td, rrb);
          be.download(Rd.m(), PR.data());
#pragma omp parallel for schedule(static)
          for (long i = 0; i < static_cast<long>(N); ++i) {
            double* dst = Rt.data() + static_cast<size_t>(i) * PB;
            for (long b = 0; b < PB; ++b) dst[b] = PR(i, b);
          }
          for (long b = 0; b < PB; ++b) s2b[b] = rrb[b] / dfres;
#pragma omp parallel for schedule(dynamic, 4)
          for (long t = 0; t < static_cast<long>(act.size()); ++t)
            perm_eval_unit(*act[t], Rt.data(), PB, Bcur, s2b, opt.perm_hits);
          perm_total += static_cast<size_t>(Bcur) * act.size();
          act.erase(std::remove_if(act.begin(), act.end(), [](PermUnit* u) { return !u->active(); }),
                    act.end());
        }
      }
      // Tail fits for rows that reached the cap short of --perm-hits.
      std::vector<PermRow*> need;
      if (opt.perm_tail)
        for (auto& su : set_units)
          for (auto& u : su)
            for (auto& r : u.rows)
              if (r.valid && !r.done && r.nperm > 0) need.push_back(&r);
      std::vector<TailFit> fits(need.size());
#pragma omp parallel for schedule(dynamic, 1)
      for (long t = 0; t < static_cast<long>(need.size()); ++t)
        fits[t] = gpd_tail_pvalue(need[t]->tail, tail_x(*need[t], need[t]->tobs),
                                  opt.seed ^ std::hash<std::string>{}(need[t]->text));
      std::unordered_map<const PermRow*, const TailFit*> fit_of;
      for (size_t t = 0; t < need.size(); ++t) fit_of[need[t]] = &fits[t];
      for (size_t si = 0; si < set_units.size(); ++si)
        for (const auto& u : set_units[si])
          for (const auto& r : u.rows) {
            std::string& out = set_rows[si][u.pheno];
            out += r.text;
            if (r.valid && r.nperm > 0) {
              const double emp = r.done ? static_cast<double>(r.hits) / r.nperm
                                        : (r.hits + 1.0) / (r.nperm + 1.0);
              out += ' ' + fmt_g(emp) + ' ' + std::to_string(r.nperm) + ' ' + std::to_string(r.hits);
            } else {
              out += " NA 0 0";
            }
            if (opt.perm_tail) {
              auto it = fit_of.find(&r);
              if (it != fit_of.end() && it->second->ok)
                out += ' ' + fmt_g(it->second->p) + ' ' + std::to_string(it->second->nexc);
              else
                out += " NA NA";
            }
            out += '\n';
            ++perm_rows;
          }
    }
    for (const auto& sr : set_rows)
      for (size_t j = 0; j < q; ++j) outs[j]->write(sr[j]);
    store.clear();
  };

  // ---- stream the genotype file, loading needed variants per chromosome
  ProbBlock blk;
  std::string cur_chr;
  std::set<std::string> seen_chr;
  size_t loaded = 0;
  while (geno.read_chunk(512, blk) > 0) {
    for (size_t v = 0; v < blk.nvar; ++v) {
      const auto& inf = blk.info[v];
      if (inf.chrom != cur_chr) {
        if (!cur_chr.empty()) process_chr(cur_chr);
        if (seen_chr.count(inf.chrom))
          fail("genotype file is not sorted by chromosome (" + inf.chrom + " seen twice)");
        seen_chr.insert(inf.chrom);
        cur_chr = inf.chrom;
      }
      std::string key;
      if (needed.count(inf.id)) key = inf.id;
      else if (needed.count(inf.rsid)) key = inf.rsid;
      if (key.empty()) continue;
      VariantSummary s = summarize_variant(blk.probs(v), blk.missing(v), N);
      if (!(s.n_called > 0)) continue;
      SparseVar sv;
      sv.info = inf;
      sv.aaf = s.eaf;
      sv.maf = s.maf;
      sv.mac = 2.0 * s.n_called * s.maf;
      if (!(sv.mac >= 1.0 - 1e-9)) continue;
      const float* pr = blk.probs(v);
      const uint8_t* ms = blk.missing(v);
      // Dosage of the tested allele; masks are built on it.
      for (size_t i = 0; i < N; ++i) {
        const double d = ms[i] ? 2.0 * s.eaf : pr[N + i] + 2.0 * pr[2 * N + i];
        if (d != 0.0) {
          sv.idx.push_back(static_cast<uint32_t>(i));
          sv.val.push_back(static_cast<float>(d));
        }
      }
      store[key] = std::move(sv);
      ++loaded;
    }
  }
  if (!cur_chr.empty()) process_chr(cur_chr);
  size_t n_unseen = 0, n_empty = 0;
  std::set<std::string> unseen_chr;
  for (size_t s = 0; s < sets.size(); ++s) {
    if (!set_seen[s]) {
      ++n_unseen;
      unseen_chr.insert(sets[s].chrom);
    } else if (!set_tested[s]) {
      ++n_empty;
    }
  }
  if (n_unseen) {
    std::string lab;
    for (const auto& c : unseen_chr) lab += (lab.empty() ? "" : ",") + c;
    log_msg("Warning: %zu set(s) were not tested because their chromosome (%s) is not in the "
            "genotype file", n_unseen, lab.c_str());
  }
  if (n_empty)
    log_msg("Warning: %zu set(s) had no variant that is in the genotype file, annotated for the set "
            "and included in a mask", n_empty);
  if (perm)
    log_msg("Permutation: %zu test rows, %zu unit-permutations evaluated", perm_rows, perm_total);
  log_msg("Gene-based tests done (%zu sets, %zu annotated variants loaded)",
          sets.size() - n_unseen - n_empty, loaded);
}

}  // namespace pg
