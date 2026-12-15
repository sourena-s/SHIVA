#include "pheno.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>

#include "sample.hpp"
#include "util.hpp"

namespace pg {

static const double kNaN = std::numeric_limits<double>::quiet_NaN();

std::vector<uint8_t> Dataset::pheno_mask(size_t j) const {
  std::vector<uint8_t> m(N);
  for (size_t i = 0; i < N; ++i) m[i] = std::isfinite(Y(i, j)) ? 1 : 0;
  return m;
}

std::unordered_set<std::string> read_id_list(const std::string& path) {
  std::unordered_set<std::string> ids;
  LineReader in(path);
  std::string line;
  while (in.next(line)) {
    auto f = split_ws(line);
    if (f.empty() || f[0][0] == '#') continue;
    ids.insert(f.size() >= 2 ? f[1] : f[0]);
  }
  return ids;
}

namespace {

// A table keyed by IID: column name -> string values.
struct Table {
  std::vector<std::string> cols;
  std::unordered_map<std::string, std::vector<std::string>> rows;
  // "FID_IID" -> (FID, IID), for genotype files that label samples that way
  std::unordered_map<std::string, std::pair<std::string, std::string>> fid_iid;
};

Table read_plink_table(const std::string& path) {
  Table t;
  LineReader in(path);
  std::string line;
  if (!in.next(line)) fail("empty file: " + path);
  auto h = split_ws(line);
  if (h.empty()) fail("empty header: " + path);
  if (!h[0].empty() && h[0][0] == '#') h[0] = h[0].substr(1);
  size_t iid_col;
  if (h.size() >= 2 && to_lower(h[0]) == "fid" && to_lower(h[1]) == "iid")
    iid_col = 1;
  else if (to_lower(h[0]) == "iid")
    iid_col = 0;
  else
    fail(path + ": header must start with FID IID or IID");
  for (size_t j = iid_col + 1; j < h.size(); ++j) t.cols.push_back(h[j]);
  while (in.next(line)) {
    auto f = split_ws(line);
    if (f.empty()) continue;
    if (f.size() != h.size())
      fail(path + ": line " + std::to_string(in.line_no()) + " has wrong number of columns");
    std::vector<std::string> vals(f.begin() + iid_col + 1, f.end());
    if (!t.rows.emplace(f[iid_col], std::move(vals)).second)
      fail(path + ": duplicate IID " + f[iid_col]);
    const std::string& fid = iid_col == 1 ? f[0] : f[iid_col];
    t.fid_iid.emplace(fid + "_" + f[iid_col], std::make_pair(fid, f[iid_col]));
  }
  return t;
}

int col_index(const std::vector<std::string>& cols, const std::string& name) {
  for (size_t j = 0; j < cols.size(); ++j)
    if (cols[j] == name) return static_cast<int>(j);
  return -1;
}

}  // namespace

void drop_collinear(Mat& C, std::vector<std::string>& names, const std::vector<uint8_t>* mask) {
  const size_t N = C.r;
  std::vector<size_t> keep;
  for (size_t j = 0; j < C.c; ++j) {
    std::vector<size_t> trial = keep;
    trial.push_back(j);
    Mat G(trial.size(), trial.size());
    for (size_t a = 0; a < trial.size(); ++a)
      for (size_t b = 0; b <= a; ++b) {
        double s = 0;
        for (size_t i = 0; i < N; ++i)
          if (!mask || (*mask)[i]) s += C(i, trial[a]) * C(i, trial[b]);
        G(a, b) = G(b, a) = s;
      }
    // Scale-invariant test: correlation-like matrix must be well conditioned.
    Mat R = G;
    for (size_t a = 0; a < R.r; ++a)
      for (size_t b = 0; b < R.c; ++b) R(a, b) = G(a, b) / std::sqrt(G(a, a) * G(b, b));
    bool ok = G(trial.size() - 1, trial.size() - 1) > 0;
    if (ok) {
      Vec ev = sym_eigvals(R);
      ok = ev.front() > 1e-8 * ev.back();
    }
    if (ok)
      keep.push_back(j);
    else
      log_msg("Note: dropping covariate '%s' (constant or collinear)", names[j].c_str());
  }
  if (keep.size() == C.c) return;
  Mat C2(N, keep.size());
  std::vector<std::string> n2;
  for (size_t a = 0; a < keep.size(); ++a) {
    std::copy(C.col(keep[a]), C.col(keep[a]) + N, C2.col(a));
    n2.push_back(names[keep[a]]);
  }
  C = std::move(C2);
  names = std::move(n2);
}

Dataset build_dataset(const Options& opt, GenoSource& geno) {
  Dataset d;
  // plink2 and REGENIE label the samples inside a BGEN file as "FID_IID". If no
  // genotype sample ID is an IID of the phenotype file but they match its FID_IID
  // pairs, use those pairs as the sample IDs from here on.
  if (!opt.pheno_file.empty()) {
    const Table t = read_plink_table(opt.pheno_file);
    const auto& raw = geno.sample_iids();
    size_t direct = 0, paired = 0;
    for (const auto& id : raw) {
      direct += t.rows.count(id);
      paired += t.fid_iid.count(id);
    }
    if (direct == 0 && paired > 0) {
      std::vector<std::string> nf = geno.sample_fids(), ni = geno.sample_iids();
      for (size_t i = 0; i < raw.size(); ++i) {
        const auto it = t.fid_iid.find(raw[i]);
        if (it != t.fid_iid.end()) {
          nf[i] = it->second.first;
          ni[i] = it->second.second;
        }
      }
      geno.rename_samples(std::move(nf), std::move(ni));
      log_msg("Note: genotype sample IDs are in FID_IID form; matched %zu of them to %s", paired,
              opt.pheno_file.c_str());
    }
  }
  const auto& giid = geno.sample_iids();
  const auto& gfid = geno.sample_fids();
  const size_t NF = giid.size();

  std::unique_ptr<SampleFile> sf;
  if (!opt.sample.empty()) sf = std::make_unique<SampleFile>(SampleFile::read(opt.sample));

  // ---- gather raw string values for phenotypes and covariates per file sample
  auto fetch = [&](const std::string& file, const std::vector<std::string>& names,
                   std::vector<std::vector<std::string>>& out, std::vector<char>& types) {
    out.assign(names.size(), std::vector<std::string>(NF, "NA"));
    types.assign(names.size(), '?');
    if (!file.empty()) {
      Table t = read_plink_table(file);
      std::vector<int> idx;
      for (const auto& n : names) {
        const int c = col_index(t.cols, n);
        if (c < 0) fail("column '" + n + "' not found in " + file);
        idx.push_back(c);
      }
      for (size_t i = 0; i < NF; ++i) {
        auto it = t.rows.find(giid[i]);
        if (it == t.rows.end()) continue;
        for (size_t k = 0; k < names.size(); ++k) out[k][i] = it->second[idx[k]];
      }
    } else {
      if (!sf) fail("no --pheno/--covar file and no --sample file to take '" + names[0] + "' from");
      if (sf->size() != NF) fail(".sample size does not match the genotype file");
      for (size_t k = 0; k < names.size(); ++k) {
        const int c = sf->find_col(names[k]);
        if (c < 0) fail("column '" + names[k] + "' not found in " + opt.sample);
        out[k] = sf->values[c];
        types[k] = sf->col_types[c];
      }
    }
  };

  std::vector<std::vector<std::string>> praw, craw;
  std::vector<char> ptypes, ctypes;
  fetch(opt.pheno_file, opt.pheno_names, praw, ptypes);
  std::vector<std::string> cnames = opt.covar_names;
  const bool want_sex_inter = (to_lower(opt.interaction) == "sex") &&
                              std::find(cnames.begin(), cnames.end(), opt.interaction) == cnames.end();
  if (!cnames.empty()) fetch(opt.covar_file, cnames, craw, ctypes);

  // sex per file sample (from .sample if present)
  std::vector<int> fsex(NF, 0);
  if (sf && sf->sex_col >= 0 && sf->size() == NF) {
    for (size_t i = 0; i < NF; ++i) {
      const std::string& s = sf->values[sf->sex_col][i];
      fsex[i] = (s == "1" || to_lower(s) == "m" || to_lower(s) == "male") ? 1
                : (s == "2" || to_lower(s) == "f" || to_lower(s) == "female") ? 2
                                                                                : 0;
    }
  }
  if (want_sex_inter) {
    bool any_sex = false;
    for (int x : fsex) any_sex = any_sex || x != 0;
    if (!any_sex)
      fail("--interaction sex needs a sex column in the .sample file (or a covariate named in "
           "--covar-name)");
    cnames.push_back("sex");
    std::vector<std::string> col(NF, "NA");
    for (size_t i = 0; i < NF; ++i)
      if (fsex[i]) col[i] = std::to_string(fsex[i]);
    craw.push_back(col);
    ctypes.push_back('D');
  }

  std::unordered_set<std::string> keep, remove;
  if (!opt.keep_file.empty()) keep = read_id_list(opt.keep_file);
  if (!opt.remove_file.empty()) remove = read_id_list(opt.remove_file);

  // ---- covariate typing: numeric or categorical
  const size_t nc = cnames.size();
  std::vector<bool> categorical(nc, false);
  for (size_t k = 0; k < nc; ++k) {
    if (ctypes[k] == 'D') categorical[k] = true;
    for (size_t i = 0; i < NF && !categorical[k]; ++i) {
      double x;
      if (!is_missing_token(craw[k][i]) && !parse_double(craw[k][i], x)) categorical[k] = true;
    }
  }

  // ---- choose analysis samples
  d.geno_map.assign(NF, -1);
  for (size_t i = 0; i < NF; ++i) {
    if (!keep.empty() && !keep.count(giid[i])) continue;
    if (remove.count(giid[i])) continue;
    bool ok = true;
    // Only NA / nan / empty are missing, for covariates and phenotypes alike; -9 is a number.
    for (size_t k = 0; k < nc && ok; ++k)
      if (is_missing_token(craw[k][i])) ok = false;
    if (!ok) continue;
    bool any_pheno = false;
    for (size_t j = 0; j < praw.size(); ++j) {
      double x;
      if (parse_double(praw[j][i], x) && std::isfinite(x)) any_pheno = true;
    }
    if (!any_pheno) continue;
    d.geno_map[i] = static_cast<int>(d.N++);
    d.iid.push_back(giid[i]);
    d.fid.push_back(gfid[i]);
    d.sex.push_back(fsex[i]);
  }
  if (d.N == 0)
    fail("no samples left after matching phenotypes/covariates to genotypes (first genotype "
         "sample ID: '" + (NF ? giid[0] : std::string()) + "'; phenotype files are matched on IID)");

  // ---- phenotypes
  const size_t q = praw.size();
  d.pheno_names = opt.pheno_names;
  d.Y.resize(d.N, q, kNaN);
  d.is_bt.assign(q, false);
  for (size_t j = 0; j < q; ++j) {
    std::set<double> levels;
    size_t n_minus9 = 0;
    for (size_t i = 0; i < NF; ++i) {
      const int a = d.geno_map[i];
      if (a < 0) continue;
      double x;
      if (!parse_double(praw[j][i], x) || !std::isfinite(x)) continue;
      if (x == -9) ++n_minus9;
      d.Y(a, j) = x;
      levels.insert(x);
    }
    if (n_minus9) {
      // PLINK writes missing phenotypes as -9; here it is an ordinary value, so say so.
      bool others_binary = levels.size() > 1;
      for (double l : levels)
        if (l != -9 && l != 0 && l != 1 && l != 2) others_binary = false;
      if (others_binary && !opt.force_qt)
        fail("phenotype " + d.pheno_names[j] + " looks like a case/control trait with -9 for missing; -9 is "
             "not a missing code, use NA or nan (or --qt to analyse the values as numbers)");
      log_msg("WARNING: %zu value(s) of -9 in %s are analysed as the number -9; write missing values as "
              "NA or nan", n_minus9, d.pheno_names[j].c_str());
    }
    bool bin_coded = !levels.empty() && levels.size() <= 3;
    for (double l : levels)
      if (l != 0 && l != 1 && l != 2) bin_coded = false;
    bool bt = (ptypes[j] == 'B') || opt.force_bt || (!opt.force_qt && bin_coded && levels.size() == 2);
    if (opt.force_qt) bt = false;
    if (bt) {
      if (!bin_coded) fail("phenotype " + d.pheno_names[j] + " is not coded 0/1 or 1/2");
      const bool plink12 = levels.count(2) > 0;
      for (size_t i = 0; i < d.N; ++i) {
        double& y = d.Y(i, j);
        if (!std::isfinite(y)) continue;
        if (plink12)
          y = (y == 2) ? 1.0 : (y == 1 ? 0.0 : kNaN);  // 0 means missing in 1/2 coding
        else
          y = (y == 1) ? 1.0 : 0.0;
      }
    }
    d.is_bt[j] = bt;
    size_t n = 0, ncase = 0;
    for (size_t i = 0; i < d.N; ++i)
      if (std::isfinite(d.Y(i, j))) {
        ++n;
        if (d.Y(i, j) == 1) ++ncase;
      }
    if (n == 0)
      fail("phenotype " + d.pheno_names[j] + " has no non-missing value among the analysed samples");
    if (bt) {
      log_msg("Phenotype %s: binary, %zu cases, %zu controls", d.pheno_names[j].c_str(), ncase,
              n - ncase);
      if (ncase == 0 || ncase == n)
        fail("binary phenotype " + d.pheno_names[j] + " has no " + (ncase == 0 ? "cases" : "controls") +
             " among the analysed samples");
    } else {
      log_msg("Phenotype %s: quantitative, %zu non-missing", d.pheno_names[j].c_str(), n);
      if (bin_coded && levels.size() == 3)
        log_msg("Note: %s takes only the values 0, 1 and 2 and is analysed as quantitative. If it is a "
                "case/control trait in PLINK coding (1 = control, 2 = case, 0 = missing), add --bt",
                d.pheno_names[j].c_str());
    }
  }

  // ---- covariates (intercept + numeric + dummy-coded categorical)
  std::vector<std::vector<double>> cols;
  d.covar_names.push_back("intercept");
  cols.emplace_back(d.N, 1.0);
  std::vector<int> first_col_of(nc, -1);
  for (size_t k = 0; k < nc; ++k) {
    first_col_of[k] = static_cast<int>(cols.size());
    if (!categorical[k]) {
      std::vector<double> c(d.N);
      for (size_t i = 0; i < NF; ++i)
        if (d.geno_map[i] >= 0) {
          double x = 0;
          if (!parse_double(craw[k][i], x) || !std::isfinite(x))
            fail("covariate " + cnames[k] + " has a non-finite value for sample " + giid[i]);
          c[d.geno_map[i]] = x;
        }
      cols.push_back(std::move(c));
      d.covar_names.push_back(cnames[k]);
    } else {
      std::map<std::string, size_t> counts;
      for (size_t i = 0; i < NF; ++i)
        if (d.geno_map[i] >= 0) counts[craw[k][i]]++;
      bool first = true;
      for (const auto& [level, cnt] : counts) {
        if (first) {
          first = false;  // reference level
          continue;
        }
        std::vector<double> c(d.N, 0.0);
        for (size_t i = 0; i < NF; ++i)
          if (d.geno_map[i] >= 0 && craw[k][i] == level) c[d.geno_map[i]] = 1.0;
        cols.push_back(std::move(c));
        d.covar_names.push_back(cnames[k] + "=" + level);
      }
    }
  }
  d.C.resize(d.N, cols.size());
  for (size_t j = 0; j < cols.size(); ++j) std::copy(cols[j].begin(), cols[j].end(), d.C.col(j));
  drop_collinear(d.C, d.covar_names, nullptr);

  if (!opt.interaction.empty()) {
    for (size_t j = 0; j < d.covar_names.size(); ++j) {
      const std::string& n = d.covar_names[j];
      if (n == opt.interaction || starts_with(n, opt.interaction + "=")) {
        if (d.interaction_col >= 0) fail("--interaction covariate must be numeric or binary (one column)");
        d.interaction_col = static_cast<int>(j);
      }
    }
    if (d.interaction_col < 0)
      fail("--interaction '" + opt.interaction + "' must be one of the covariates");
  }
  log_msg("%zu samples analysed; %zu covariate columns (incl. intercept)", d.N, d.C.c);
  geno.set_sample_map(d.geno_map, d.N);
  geno.set_haploid_dosage(opt.haploid_dosage);
  geno.set_ref_last(opt.ref_last);
  return d;
}

}  // namespace pg
