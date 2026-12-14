#pragma once
// Exchangeability blocks with the semantics of FSL PALM's -eb option, including
// multi-level blocks (Winkler et al., NeuroImage 2015, "Multi-level block
// permutation"). The rules below follow PALM's own code (palm_takeargs.m,
// palm_reindex.m, palm_tree.m, palm_permtree.m) and are tested against
// permutation sets enumerated by PALM itself.
//
// The file has one row per observation and one or more integer columns.
//
//  * One column: block indices. As in PALM, how they are used is set by flags:
//      within (default)  observations shuffle inside their block only
//      whole             equal-sized blocks shuffle as units, inner order kept
//      within + whole    both
//    which PALM expresses as the 3-column files [-1 +b i], [+1 -b i], [+1 +b i].
//
//  * Several columns, leftmost = highest level. Each distinct index at a level is
//    a node whose sub-blocks are the distinct indices of the next column inside it.
//      positive index: its sub-blocks are shuffled with each other as whole units
//                      (they must have the same size, sign and structure);
//      negative index: its sub-blocks stay in place (shuffling continues inside).
//    The first column must hold a single value; it describes the top of the tree.
//    The last column identifies the observations. If a last-column index covers
//    several observations they are kept together in a fixed order (PALM's
//    "fixleaves"), so give an explicit observation column to shuffle them.
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace pg {

enum class EbMode { Within, Whole, Both };

class PermTree {
 public:
  // eb[row][level]; rows are observations 0..n-1. `mode` applies to one-column input.
  static PermTree build(const std::vector<std::vector<long long>>& eb,
                        EbMode mode = EbMode::Within);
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
    bool whole = false;  // children are shuffled with each other as whole units
    int sign = 1;
    int leaf = -1;       // observation index for leaves
    size_t size = 0;     // number of observations below
    std::vector<int> kids;
    std::string shape;
  };
  int add_node(bool whole, int sign, int leaf);
  void make(int parent, const std::vector<int>& idx, size_t level,
            const std::vector<std::vector<long long>>& eb);
  void finalize(int id, int depth);
  void gen(int id, std::mt19937_64& rng, std::vector<uint32_t>& out) const;
  double log10_count(int id) const;
  std::vector<Node> nodes_;
  std::vector<uint32_t> canon_;  // leaves in depth-first order
  size_t nobs_ = 0;
  int levels_ = 0;
};

// Reads a block file (comma or whitespace separated).
//  * Positional (PALM layout): integers only, one row per sample of the genotype
//    file, in its sample order.
//  * Keyed: the first column holds sample IDs. Used when the first field of the
//    first line is not an integer, i.e. the IDs are non-numeric or the file starts
//    with a header line such as "IID level1 level2".
// Returns rows aligned to `ids` (the analysed samples).
std::vector<std::vector<long long>> read_eb(const std::string& path,
                                            const std::vector<std::string>& file_ids,
                                            const std::vector<std::string>& ids);

}  // namespace pg
