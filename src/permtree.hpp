#pragma once
// Exchangeability blocks in the format of FSL PALM (-eb), including
// multi-level blocks (Winkler et al., NeuroImage 2015, "Multi-level block
// permutation").
//
// The EB file has one row per observation and one or more integer columns.
//  * One column: positive block indices = within-block permutation (observations
//    shuffle freely inside their block, blocks stay put); negative indices =
//    whole-block permutation (blocks of equal size are shuffled as units,
//    the order inside each block is kept).
//  * Several columns (leftmost = highest level): each distinct value at a level
//    defines a node of a tree whose children are the distinct values of the next
//    column within it; observations are the children of the last level. A
//    negative node may shuffle its children with each other as whole units
//    (they must have identical structure); a positive node may not, and only
//    permutations inside its children are allowed. The level above the first
//    column is an implicit positive root.
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace pg {

class PermTree {
 public:
  // eb[row][level]; rows are observations 0..n-1.
  static PermTree build(const std::vector<std::vector<long long>>& eb);
  // Free exchange of n observations (no blocks).
  static PermTree free(size_t n);

  size_t n() const { return nobs_; }
  // Random permutation: perm[pos] = source observation placed at pos.
  void draw(std::mt19937_64& rng, std::vector<uint32_t>& perm) const;
  // log10 of the number of distinct permutations allowed by the tree.
  double log10_count() const;
  std::string describe() const;

 private:
  struct Node {
    int sign = 1;
    int leaf = -1;  // observation index for leaves
    std::vector<int> kids;
    std::string shape;
  };
  int add_node(int sign, int leaf);
  void finalize(int id);
  void gen(int id, std::mt19937_64& rng, std::vector<uint32_t>& out) const;
  double log10_count(int id) const;
  std::vector<Node> nodes_;
  std::vector<uint32_t> canon_;  // leaves in depth-first order
  size_t nobs_ = 0;
  int levels_ = 0;
};

// Reads a PALM-style EB file (CSV or whitespace; no header) whose rows follow
// `file_ids` order, or a file whose first column holds sample IDs (an optional
// header line starting with a non-numeric second field is skipped).
// Returns rows aligned to `ids` (the analysed samples).
std::vector<std::vector<long long>> read_eb(const std::string& path,
                                            const std::vector<std::string>& file_ids,
                                            const std::vector<std::string>& ids);

}  // namespace pg
