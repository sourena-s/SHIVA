#include "sample.hpp"

#include "util.hpp"

namespace pg {

SampleFile SampleFile::read(const std::string& path) {
  SampleFile s;
  LineReader in(path);
  std::string line;
  if (!in.next(line)) fail("empty .sample file: " + path);
  auto header = split_ws(line);
  if (!in.next(line)) fail(".sample file has no type line: " + path);
  auto types = split_ws(line);
  if (header.size() < 2 || types.size() != header.size())
    fail(".sample header and type lines differ in length: " + path);
  // Columns 0,1 are IDs; column 2 is "missing" when present with type 0.
  size_t first_data = 2;
  if (header.size() >= 3 && to_lower(header[2]) == "missing") first_data = 3;
  for (size_t j = first_data; j < header.size(); ++j) {
    s.col_names.push_back(header[j]);
    s.col_types.push_back(types[j].empty() ? '0' : types[j][0]);
    const std::string ln = to_lower(header[j]);
    if (ln == "sex" || ln == "gender") s.sex_col = static_cast<int>(s.col_names.size()) - 1;
  }
  s.values.resize(s.col_names.size());
  while (in.next(line)) {
    auto f = split_ws(line);
    if (f.empty()) continue;
    if (f.size() != header.size())
      fail(path + ": line " + std::to_string(in.line_no()) + " has " + std::to_string(f.size()) +
           " columns, expected " + std::to_string(header.size()));
    s.fid.push_back(f[0]);
    s.iid.push_back(f[1]);
    for (size_t j = first_data; j < f.size(); ++j) s.values[j - first_data].push_back(f[j]);
  }
  return s;
}

int SampleFile::find_col(const std::string& name) const {
  for (size_t j = 0; j < col_names.size(); ++j)
    if (col_names[j] == name) return static_cast<int>(j);
  return -1;
}

}  // namespace pg
