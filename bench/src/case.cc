#include "case.h"

#include <stdexcept>

namespace bench {

using namespace tenann;

namespace {

template <typename T>
void Get(const json& j, const char* k, T* v) {
  if (j.contains(k) && !j[k].is_null()) *v = j[k].get<T>();
}

int QuantizerCode(const std::string& q) {
  if (q == "flat") return 0;
  if (q == "sq4") return 1;
  if (q == "sq8") return 2;
  if (q == "pq") return 3;
  throw std::runtime_error("unknown quant " + q);
}

}  // namespace

Case Case::FromJson(const json& j) {
  Case c;
  Get(j, "name", &c.name);
  Get(j, "index", &c.index);
  Get(j, "quant", &c.quant);
  Get(j, "metric", &c.metric);
  Get(j, "backend", &c.backend);
  Get(j, "normed", &c.normed);
  Get(j, "dim", &c.dim);
  Get(j, "n", &c.n);
  Get(j, "data", &c.data);
  Get(j, "ids", &c.ids);
  Get(j, "flush_rows", &c.flush_rows);
  Get(j, "flushes", &c.flushes);
  Get(j, "batch", &c.batch);
  Get(j, "int8", &c.int8);
  Get(j, "acct", &c.acct);
  Get(j, "seed", &c.seed);
  if (j.contains("params")) c.params = j["params"];
  if (j.contains("search")) c.search = j["search"];
  if (c.name.empty()) throw std::runtime_error("case without a name");
  return c;
}

json Case::ToJson() const {
  return json{{"name", name},   {"index", index},   {"quant", quant},     {"metric", metric},
              {"backend", backend}, {"normed", normed}, {"dim", dim},     {"n", n},
              {"data", data},   {"ids", ids},       {"flush_rows", flush_rows},
              {"flushes", flushes}, {"batch", batch}, {"int8", int8},    {"acct", acct},
              {"seed", seed},   {"params", params}, {"search", search}};
}

int64_t RowId(const Case& c, int64_t i) { return c.ids == "ids" || c.ids == "ids-null" ? 1000000 + 7 * i : i; }

IndexMeta MakeMeta(const Case& c, bool cache) {
  IndexMeta meta;
  meta.SetMetaVersion(0);
  meta.SetIndexFamily(IndexFamily::kVectorIndex);
  if (c.index == "hnsw") {
    meta.SetIndexType(IndexType::kFaissHnsw);
    meta.index_params()["M"] = 16;
    meta.index_params()["efConstruction"] = 40;
    meta.index_params()["quantizer"] = QuantizerCode(c.quant);
    meta.search_params()["efSearch"] = 64;
  } else if (c.index == "ivfpq") {
    meta.SetIndexType(IndexType::kFaissIvfPq);
    meta.search_params()["nprobe"] = 4;
  } else if (c.index == "ivfsq") {
    meta.SetIndexType(IndexType::kFaissIvfSq);
    meta.search_params()["nprobe"] = 4;
  } else {
    throw std::runtime_error("unknown index " + c.index);
  }
  for (auto& [k, v] : c.params.items()) meta.index_params()[k] = v;
  for (auto& [k, v] : c.search.items()) meta.search_params()[k] = v;

  meta.common_params()["dim"] = c.dim;
  meta.common_params()["is_vector_normed"] = c.normed;
  meta.common_params()["metric_type"] = c.metric == "l2"   ? MetricType::kL2Distance
                                        : c.metric == "ip" ? MetricType::kInnerProduct
                                                           : MetricType::kCosineSimilarity;
  // Options a base without the feature ignores; probe.cc reads back what the file really holds.
  meta.index_writer_options()["hnsw_int8_build"] = c.int8;
  if (c.IsCos() && !c.backend.empty())
    meta.index_writer_options()["cosine_backend"] = c.backend == "ip" ? "inner_product" : "l2";
  meta.index_writer_options()["write_index_cache"] = cache;
  meta.index_reader_options()["cache_index_file"] = cache;
  return meta;
}

}  // namespace bench
