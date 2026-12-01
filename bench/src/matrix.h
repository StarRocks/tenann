// Matrix mode: small synthetic cases that sweep options and edge-case data. Each case is built,
// read back through every read path and searched; the result is one JSON object.
#pragma once

#include <string>

#include "case.h"

namespace bench {

struct MatrixOpts {
  std::string dir;     // where index files go
  bool build = true;   // false: read files another version built into `dir`
  bool keep = false;   // keep the file after the case (for cross-version reads)
  bool cache = false;  // build with write_index_cache and read the cached index
};

json RunMatrixCase(const Case& c, const MatrixOpts& o);

std::string IndexPath(const std::string& dir, const std::string& name);

}  // namespace bench
