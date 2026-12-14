#include "permtree.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_map>

#include "util.hpp"

namespace pg {

int PermTree::add_node(int sign, int leaf) {
  Node nd;
  nd.sign = sign;
  nd.leaf = leaf;
  nodes_.push_back(nd);
  return static_cast<int>(nodes_.size()) - 1;
}

void PermTree::finalize(int id) {
  Node& nd = nodes_[id];
  if (nd.leaf >= 0) {
    nd.shape = "o";
    return;
  }
  std::string s = nd.sign < 0 ? "-(" : "+(";
  for (int c : nd.kids) {
    finalize(c);
    s += nodes_[c].shape;
    s += ',';
  }
  s += ')';
  nd.shape = s;
  if (nd.sign < 0 && nd.kids.size() > 1)
    for (int c : nd.kids)
      if (nodes_[c].shape != nodes_[nd.kids[0]].shape)
        fail("exchangeability blocks: sub-blocks shuffled as a whole (negative index) must have "
             "identical structure and size; check the EB file (after sample filtering)");
}

PermTree PermTree::free(size_t n) {
  std::vector<std::vector<long long>> eb(n, std::vector<long long>{1});
  return build(eb);
}

PermTree PermTree::build(const std::vector<std::vector<long long>>& eb_in) {
  PermTree t;
  t.nobs_ = eb_in.size();
  if (eb_in.empty()) fail("exchangeability blocks: no observations");
  const size_t L = eb_in[0].size();
  for (const auto& r : eb_in)
    if (r.size() != L) fail("exchangeability block file: rows have different numbers of columns");
  // A single column follows PALM's single-level rules; express it as a tree:
  //   within-block (b > 0): root(+) -> block(-) -> observations
  //   whole-block  (b < 0): root(+) -> level(-) -> block(+) -> observations
  std::vector<std::vector<long long>> eb;
  if (L == 1) {
    bool any_pos = false, any_neg = false;
    for (const auto& r : eb_in) {
      if (r[0] > 0) any_pos = true;
      if (r[0] < 0) any_neg = true;
      if (r[0] == 0) fail("exchangeability block indices must be non-zero");
    }
    if (any_pos && any_neg) fail("single-column EB file mixes positive and negative indices");
    for (const auto& r : eb_in) {
      if (any_pos)
        eb.push_back({-std::llabs(r[0])});
      else
        eb.push_back({-1, std::llabs(r[0])});
    }
  } else {
    eb = eb_in;
    for (const auto& r : eb)
      for (long long v : r)
        if (v == 0) fail("exchangeability block indices must be non-zero");
  }
  t.levels_ = static_cast<int>(eb[0].size());
  const int root = t.add_node(+1, -1);
  // Children are created in order of first appearance; keyed by (parent, value).
  std::map<std::pair<int, long long>, int> child;
  for (size_t i = 0; i < eb.size(); ++i) {
    int cur = root;
    for (long long v : eb[i]) {
      auto key = std::make_pair(cur, v);
      auto it = child.find(key);
      int nx;
      if (it == child.end()) {
        nx = t.add_node(v < 0 ? -1 : +1, -1);
        t.nodes_[cur].kids.push_back(nx);
        child[key] = nx;
      } else {
        nx = it->second;
      }
      cur = nx;
    }
    const int leaf = t.add_node(+1, static_cast<int>(i));
    t.nodes_[cur].kids.push_back(leaf);
  }
  t.finalize(root);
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
  if (nd.sign > 0 || nd.kids.size() < 2) {
    for (int c : nd.kids) gen(c, rng, out);
    return;
  }
  // Shuffle the (structurally identical) children as whole units.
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
  if (nd.sign < 0 && nd.kids.size() > 1) s += std::lgamma(nd.kids.size() + 1.0) / std::log(10.0);
  return s;
}

double PermTree::log10_count() const { return log10_count(0); }

std::string PermTree::describe() const {
  size_t blocks_top = nodes_[0].kids.size();
  char b[160];
  snprintf(b, sizeof(b), "%zu observations, %d level(s), %zu top-level block(s), ~10^%.1f permutations",
           nobs_, levels_, blocks_top, log10_count());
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
  const bool keyed = !is_int(rows.back()[0]);
  std::unordered_map<std::string, std::vector<long long>> by_id;
  std::vector<std::vector<long long>> plain;
  for (size_t r = 0; r < rows.size(); ++r) {
    const auto& f = rows[r];
    const size_t c0 = keyed ? 1 : 0;
    if (keyed && r == 0 && f.size() > 1 && !is_int(f[1])) continue;  // header
    std::vector<long long> v;
    for (size_t c = c0; c < f.size(); ++c) {
      if (!is_int(f[c])) fail(path + ": non-integer block index '" + f[c] + "'");
      v.push_back(std::strtoll(f[c].c_str(), nullptr, 10));
    }
    if (keyed)
      by_id[f[0]] = v;
    else
      plain.push_back(v);
  }
  if (!keyed) {
    if (plain.size() != file_ids.size())
      fail(path + " has " + std::to_string(plain.size()) + " rows but the genotype file has " +
           std::to_string(file_ids.size()) + " samples (rows must follow its sample order, or start each row with the IID)");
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
