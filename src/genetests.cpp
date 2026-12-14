// Gene-based tests in REGENIE step 2 style: masks built from variant
// annotations, burden tests (max / sum / comphet), and variance-component
// tests (SKAT, SKAT-O, SKATO-ACAT, ACAT-V, ACAT-O), all on LOCO-adjusted nulls.
//
// Input files (REGENIE formats):
//   --anno-file : variant_id set_name annotation
//   --set-list  : set_name chrom pos variant1,variant2,...
//   --mask-def  : mask_name annotation1,annotation2,...
// Rare-variant genotypes are stored sparsely (non-zero ALT dosages only).
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>

#include "assoc.hpp"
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
  std::vector<double> bins = opt.aaf_bins;
  std::sort(bins.begin(), bins.end());
  if (bins.empty() || bins.back() < 1.0) bins.push_back(1.0);
  log_msg("Gene-based: %zu sets, %zu masks, %zu AAF bins", sets.size(), masks.size(), bins.size());

  std::vector<std::unique_ptr<TsvWriter>> outs(q);
  for (size_t j = 0; j < q; ++j) {
    const std::string path = opt.out + "_" + ds.pheno_names[j] + ".regenie";
    outs[j] = std::make_unique<TsvWriter>(path);
    outs[j]->write("CHROM GENPOS ID ALLELE0 ALLELE1 A1FREQ INFO N TEST BETA SE CHISQ LOG10P EXTRA\n");
    log_msg("Writing %s", path.c_str());
  }

  std::map<std::string, std::vector<size_t>> sets_by_chr;
  for (size_t s = 0; s < sets.size(); ++s) sets_by_chr[sets[s].chrom].push_back(s);

  std::unordered_map<std::string, SparseVar> store;  // loaded variants for the current chromosome
  std::vector<bool> chr_done;

  auto process_chr = [&](const std::string& chr) {
    auto it = sets_by_chr.find(chr);
    if (it == sets_by_chr.end()) {
      store.clear();
      return;
    }
    // Nulls for this chromosome.
    std::vector<Step2Null> nulls;
    for (size_t j = 0; j < q; ++j)
      nulls.push_back(make_step2_null(ds, j, preds.at(ds.pheno_names[j]).get(chr), be));

    const std::vector<size_t>& chr_sets = it->second;
    std::vector<std::vector<std::string>> set_rows(chr_sets.size(), std::vector<std::string>(q));
    size_t nfail = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : nfail)
    for (long si = 0; si < static_cast<long>(chr_sets.size()); ++si) try {
      const size_t s = chr_sets[si];
      const GeneSet& gs = sets[s];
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
        std::vector<std::ostringstream> rows(q);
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
          const std::string id = gs.name + "." + mk.name + "." + bin_label(bin);
          for (size_t j = 0; j < q; ++j) {
            size_t nused = 0;
            double xm = 0;
            for (size_t i = 0; i < N; ++i)
              if (nulls[j].mask[i]) {
                ++nused;
                xm += x[i];
              }
            const double freq = nused ? xm / (2.0 * nused) : 0;
            if (xs <= 0) continue;
            Step2Stat st = step2_test_vector(ds, nulls[j], x, opt);
            rows[j] << gs.chrom << ' ' << gs.pos << ' ' << id << " ref " << mk.name << '.'
                    << bin_label(bin) << ' ' << fmt_g(freq) << " NA " << nused << " ADD "
                    << fmt_g(st.beta) << ' ' << fmt_g(st.se) << ' ' << fmt_g(st.chi2) << ' '
                    << fmt_g(st.log10p) << ' ' << (st.note.empty() ? "NA" : st.note) << '\n';
          }
        }
        // ---- variance-component tests on variants with AAF <= vc_max_aaf
        if (!opt.vc_tests.empty()) {
          std::vector<const SparseVar*> vv;
          for (auto* v : mv)
            if (v->aaf <= opt.vc_max_aaf && v->mac > 0) vv.push_back(v);
          const size_t m = vv.size();
          if (m == 0) {
            for (size_t j = 0; j < q; ++j) set_rows[si][j] += rows[j].str();
            continue;  // next mask
          }
          // triplets sorted by sample for G'VG accumulation
          std::vector<std::tuple<uint32_t, uint32_t, float>> trip;
          for (size_t c = 0; c < m; ++c)
            for (size_t t = 0; t < vv[c]->idx.size(); ++t)
              trip.emplace_back(vv[c]->idx[t], static_cast<uint32_t>(c), vv[c]->val[t]);
          std::sort(trip.begin(), trip.end());
          std::vector<double> maf(m), mac(m);
          for (size_t c = 0; c < m; ++c) {
            maf[c] = vv[c]->maf;
            mac[c] = vv[c]->mac;
          }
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
            auto weighted = [&](double wa, double wb, Vec& Us, Mat& Phi) {
              Vec w(m);
              for (size_t c = 0; c < m; ++c) w[c] = beta_pdf(maf[c], wa, wb);
              Us.assign(m, 0.0);
              Phi.resize(m, m);
              for (size_t c1 = 0; c1 < m; ++c1) {
                Us[c1] = w[c1] * Uz[c1];
                for (size_t c2 = 0; c2 < m; ++c2) Phi(c1, c2) = w[c1] * K(c1, c2) * w[c2];
              }
            };
            Vec Us, Us11;
            Mat Phi, Phi11;
            weighted(opt.vc_beta_a, opt.vc_beta_b, Us, Phi);
            weighted(1.0, 1.0, Us11, Phi11);
            auto emit = [&](const std::string& test, double pv) {
              const double chi2 = (pv > 0 && pv < 1) ? chi2_isf(pv, 1) : (pv >= 1 ? 0.0 : 1e300);
              const double l10 = pv > 0 ? -std::log10(pv) : 300.0;
              size_t nused = 0;
              for (size_t i = 0; i < N; ++i) nused += nul.mask[i];
              rows[j] << gs.chrom << ' ' << gs.pos << ' ' << id << " ref " << mk.name << ' ' << "NA"
                      << " NA " << nused << ' ' << test << " NA NA " << fmt_g(chi2) << ' '
                      << fmt_g(l10) << " NA\n";
            };
            const auto has = [&](const char* t) {
              return std::find(opt.vc_tests.begin(), opt.vc_tests.end(), t) != opt.vc_tests.end();
            };
            double p_skat = skat_pvalue(Us, Phi);
            if (has("skat")) emit("ADD-SKAT", p_skat);
            if (has("skato") || has("skato-acat")) {
              SkatoResult so = skato(Us, Phi);
              if (has("skato")) emit("ADD-SKATO", so.p_skato);
              if (has("skato-acat")) emit("ADD-SKATO-ACAT", acat(so.p_rho));
            }
            double p_acatv = acatv(Uz, K, maf, mac, opt.vc_beta_a, opt.vc_beta_b, opt.ultra_rare_mac);
            if (has("acatv")) emit("ADD-ACATV", p_acatv);
            if (has("acato")) {
              const double p_b = burden_pvalue(Us, Phi), p_b11 = burden_pvalue(Us11, Phi11);
              const double p_s11 = skat_pvalue(Us11, Phi11);
              const double p_a11 = acatv(Uz, K, maf, mac, 1.0, 1.0, opt.ultra_rare_mac);
              emit("ADD-ACATO", acat({p_b, p_b11, p_skat, p_s11, p_acatv, p_a11}));
            }
          }
        }
        for (size_t j = 0; j < q; ++j) set_rows[si][j] += rows[j].str();
      }
    } catch (const std::exception&) {
      for (auto& r : set_rows[si]) r.clear();
      ++nfail;
    }
    if (nfail) log_msg("Warning: %zu set(s) on chromosome %s failed numerically and were skipped", nfail, chr.c_str());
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
      // ALT dosage; masks are built on the alternative allele (allele B).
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
  log_msg("Gene-based tests done (%zu annotated variants loaded)", loaded);
}

}  // namespace pg
