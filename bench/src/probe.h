// Reads a built index file back with faiss and reports what it really holds: the class chain,
// physical metric, storage and quantizer settings, row count and ids. Two versions given the same
// case may build different things (a base silently ignores an option it does not know), and
// comparing recall across them would then be meaningless.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tenann/common/json.h"

namespace bench {

// `want_ids`: ids every live row should have, in insertion order (checked against IndexIDMap).
// Fields: chain, faiss_metric, ntotal, trained, storage, qtype/pq_m/pq_nbits/nlist, ids_ok,
// bad_nbrs (HNSW neighbor ids out of range), isolated (HNSW vertices without level-0 neighbors);
// probe_exc when faiss cannot read the file.
tenann::json ProbeFile(const std::string& path, const std::vector<int64_t>& want_ids);

// The fields two versions must agree on before their results are comparable.
tenann::json ConfigOf(const tenann::json& probe);

std::string Md5(const std::string& path);

}  // namespace bench
