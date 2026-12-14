#pragma once
#include <string>
#include <vector>

namespace pg {

// Oxford .sample file (v1 and v2). First header line holds column names,
// second line holds column types: 0 (id/missing), D (discrete covariate),
// C (continuous covariate), P (continuous phenotype), B (binary phenotype).
struct SampleFile {
  std::vector<std::string> fid, iid;
  std::vector<std::string> col_names;  // columns after ID_1, ID_2, missing
  std::vector<char> col_types;
  std::vector<std::vector<std::string>> values;  // values[col][sample]
  int sex_col = -1;                              // index into col_names, or -1

  static SampleFile read(const std::string& path);
  size_t size() const { return iid.size(); }
  int find_col(const std::string& name) const;
};

}  // namespace pg
