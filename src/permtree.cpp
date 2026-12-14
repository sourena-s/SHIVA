#include "permtree.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_map>

#include "util.hpp"

namespace pg {

int PermTree::add_node(bool whole, int sign, int leaf) {
  Node nd;
  nd.whole = whole;
  nd.sign = sign;
  nd.leaf = leaf;
  nodes_.push_back(nd);
  return static_cast<int>(nodes_.size()) - 1;
}

// Builds the children of `parent` from column `level` of the rows in idx.
void PermTree::make(int parent, const std::vector<int>& idx, size_t level,
                    const std::vector<std::vector<long long>>& eb) {
  const size_t L = eb[0].size();
  std::map<long long, std::vector<int>> groups;  // ascending by signed label
  for (int i : idx) groups[eb[i][level]].push_back(i);
  // PALM renumbers the sorted labels 1..n keeping their sign, then visits them in
  // ascending order of the signed new label: negative ones (largest rank first),
  // then positive ones. This order fixes which observation maps to which when two
  // blocks are swapped as wholes.
  std::vector<std::pair<long long, const std::vector<int>*>> order;
  bool all_multi = (level + 1 == L);
  for (const auto& [label, rows] : groups)
    if (rows.size() < 2) all_multi = false;
  long long rank = 0;
  for (const auto& [label, rows] : groups) {
    ++rank;
    if (all_multi) {
      // Last-level indices that cover several observations are replaced by -|index|
      // in PALM, so they end up ordered by ascending |index|.
      if (label > 0 && groups.count(-label))
        fail("exchangeability block file: last-column indices " + std::to_string(label) +
             " and " + std::to_string(-label) + " differ only in sign within one block");
      order.emplace_back(std::llabs(label) - (1LL << 62), &rows);  // negative keys, ascending |index|
    } else {
      order.emplace_back(label < 0 ? -rank : rank, &rows);
    }
  }
  std::sort(order.begin(), order.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  for (const auto& [key, rows] : order) {
    const int sign = key < 0 ? -1 : 1;
    int id;
    if (level + 1 == L) {
      if (rows->size() == 1) {
        id = add_node(false, sign, (*rows)[0]);
      } else {
        // Several observations share a last-level index: PALM ("fixleaves") turns
        // the index negative and keeps the observations in a fixed order.
        id = add_node(false, -1, -1);
        for (int i : *rows) {
          const int leaf = add_node(false, 1, i);
          nodes_[id].kids.push_back(leaf);
        }
      }
    } else {
      id = add_node(sign > 0, sign, -1);
      make(id, *rows, level + 1, eb);
    }
    nodes_[parent].kids.push_back(id);
  }
}

void PermTree::finalize(int id, int depth) {
  Node& nd = nodes_[id];
  if (nd.leaf >= 0) {
    nd.size = 1;
    nd.shape = nd.sign < 0 ? "o-" : "o+";
    return;
  }
  std::string s = nd.sign < 0 ? "-(" : "+(";
  nd.size = 0;
  for (int c : nd.kids) {
    finalize(c, depth + 1);
    nd.size += nodes_[c].size;
    s += nodes_[c].shape;
    s += ',';
  }
  s += ')';
  nd.shape = s;
  if (nd.whole && nd.kids.size() > 1) {
    const Node& first = nodes_[nd.kids[0]];
    for (int c : nd.kids) {
      const Node& k = nodes_[c];
      const std::string where = " (level " + std::to_string(depth + 1) + ")";
      if (k.size != first.size)
        fail("exchangeability blocks: sub-blocks that are shuffled as a whole must all have the "
             "same size" + where + "; note that samples dropped for missing data count");
      if (k.sign != first.sign)
        fail("exchangeability blocks: sub-blocks that are shuffled as a whole must all have the "
             "same sign" + where);
      if (k.shape != first.shape)
        fail("exchangeability blocks: sub-blocks that are shuffled as a whole must have "
             "identical structure" + where);
    }
  }
}

PermTree PermTree::free(size_t n) {
  std::vector<std::vector<long long>> eb(n);
  for (size_t i = 0; i < n; ++i) eb[i] = {1, static_cast<long long>(i) + 1};
  return build(eb);
}

PermTree PermTree::build(const std::vector<std::vector<long long>>& eb_in, EbMode mode) {
  PermTree t;
  t.nobs_ = eb_in.size();
  if (eb_in.empty()) fail("exchangeability blocks: no observations");
  const size_t L0 = eb_in[0].size();
  if (L0 == 0) fail("exchangeability block file: no columns");
  for (const auto& r : eb_in) {
    if (r.size() != L0) fail("exchangeability block file: rows have different numbers of columns");
    for (long long v : r)
      if (v == 0) fail("exchangeability block indices must be non-zero integers");
  }
  std::vector<std::vector<long long>> eb;
  if (L0 == 1) {
    // PALM: [-1 +b i] (within, default), [+1 -b i] (whole), [+1 +b i] (both).
    eb.reserve(eb_in.size());
    for (size_t i = 0; i < eb_in.size(); ++i) {
      const long long b = std::llabs(eb_in[i][0]);
      const long long obs = static_cast<long long>(i) + 1;
      if (mode == EbMode::Within) eb.push_back({-1, b, obs});
      else if (mode == EbMode::Whole) eb.push_back({1, -b, obs});
      else eb.push_back({1, b, obs});
    }
  } else {
    eb = eb_in;
    for (const auto& r : eb)
      if (r[0] != eb[0][0])
        fail("exchangeability block file: the leftmost column must be filled with a single value "
             "(as in PALM). Prepend a column of -1 to shuffle only within the first column's "
             "blocks, or +1 to shuffle those blocks as wholes");
  }
  t.levels_ = static_cast<int>(eb[0].size());
  const int root = t.add_node(eb[0][0] > 0, eb[0][0] > 0 ? 1 : -1, -1);
  std::vector<int> all(eb.size());
  for (size_t i = 0; i < eb.size(); ++i) all[i] = static_cast<int>(i);
  t.make(root, all, 1, eb);
  t.finalize(root, 1);
  std::vector<int> st{root};
  while (!st.empty()) {
    const int id = st.back();
    st.pop_back();
    const Node& nd = t.nodes_[id];
    if (nd.leaf >= 0) {
      t.canon_.push_back(static_cast<uint32_t>(nd.leaf));
      continue;
    }
    for (auto it = nd.kids.rbegin(); it != nd.kids.rend(); ++it) st.push_back(*it);
  }
  return t;
}

void PermTree::gen(int id, std::mt19937_64& rng, std::vector<uint32_t>& out) const {
  const Node& nd = nodes_[id];
  if (nd.leaf >= 0) {
    out.push_back(static_cast<uint32_t>(nd.leaf));
    return;
  }
  if (!nd.whole || nd.kids.size() < 2) {
    for (int c : nd.kids) gen(c, rng, out);
    return;
  }
  std::vector<int> order(nd.kids);
  std::shuffle(order.begin(), order.end(), rng);
  for (int c : order) gen(c, rng, out);
}

void PermTree::draw(std::mt19937_64& rng, std::vector<uint32_t>& perm) const {
  static thread_local std::vector<uint32_t> src;
  src.clear();
  gen(0, rng, src);
  perm.assign(nobs_, 0);
  for (size_t k = 0; k < nobs_; ++k) perm[canon_[k]] = src[k];
}

double PermTree::log10_count(int id) const {
  const Node& nd = nodes_[id];
  if (nd.leaf >= 0) return 0.0;
  double s = 0.0;
  for (int c : nd.kids) s += log10_count(c);
  if (nd.whole && nd.kids.size() > 1) s += std::lgamma(nd.kids.size() + 1.0) / std::log(10.0);
  return s;
}

double PermTree::log10_count() const { return log10_count(0); }

std::string PermTree::describe() const {
  char b[200];
  const double lc = log10_count();
  if (lc < 15)
    snprintf(b, sizeof(b), "%zu observations, %d levels, %zu top-level block(s), %.0f permutations",
             nobs_, levels_, nodes_[0].kids.size(), std::pow(10.0, lc));
  else
    snprintf(b, sizeof(b), "%zu observations, %d levels, %zu top-level block(s), ~10^%.1f permutations",
             nobs_, levels_, nodes_[0].kids.size(), lc);
  return b;
}

std::vector<std::vector<long long>> read_eb(const std::string& path,
                                            const std::vector<std::string>& file_ids,
                                            const std::vector<std::string>& ids) {
  LineReader in(path);
  std::string line;
  std::vector<std::vector<std::string>> rows;
  while (in.next(line)) {
    for (auto& ch : line)
      if (ch == ',' || ch == ';') ch = ' ';
    auto f = split_ws(line);
    if (!f.empty()) rows.push_back(f);
  }
  if (rows.empty()) fail("empty exchangeability block file " + path);
  auto is_int = [](const std::string& s) {
    char* e = nullptr;
    std::strtoll(s.c_str(), &e, 10);
    return e && *e == '\0' && e != s.c_str();
  };
  // Keyed by sample ID when the first field of the first line is not an integer
  // (non-numeric IDs, or a header line). Numeric IDs therefore need a header.
  const bool keyed = !is_int(rows[0][0]);
  const bool header = keyed && rows[0].size() > 1 && !is_int(rows[0][1]);
  std::unordered_map<std::string, std::vector<long long>> by_id;
  std::vector<std::vector<long long>> plain;
  for (size_t r = header ? 1 : 0; r < rows.size(); ++r) {
    const auto& f = rows[r];
    std::vector<long long> v;
    for (size_t c = keyed ? 1 : 0; c < f.size(); ++c) {
      if (!is_int(f[c]))
        fail(path + ": non-integer block index '" + f[c] + "' on line " + std::to_string(r + 1));
      v.push_back(std::strtoll(f[c].c_str(), nullptr, 10));
    }
    if (v.empty()) fail(path + ": line " + std::to_string(r + 1) + " has no block indices");
    if (keyed) {
      if (!by_id.emplace(f[0], v).second) fail(path + ": duplicate sample ID " + f[0]);
    } else {
      plain.push_back(v);
    }
  }
  if (!keyed) {
    if (plain.size() != file_ids.size())
      fail(path + " has " + std::to_string(plain.size()) + " rows but the genotype file has " +
           std::to_string(file_ids.size()) +
           " samples. Rows must follow its sample order; otherwise put the IID in the first "
           "column and start the file with a header line (e.g. \"IID level1 level2\")");
    for (size_t i = 0; i < file_ids.size(); ++i) by_id[file_ids[i]] = plain[i];
  }
  std::vector<std::vector<long long>> out;
  out.reserve(ids.size());
  for (const auto& id : ids) {
    auto it = by_id.find(id);
    if (it == by_id.end()) fail("sample " + id + " is missing from " + path);
    out.push_back(it->second);
  }
  return out;
}

}  // namespace pg
