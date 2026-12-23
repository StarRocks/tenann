#include "probe.h"

#include <cstdio>
#include <memory>

#include "faiss/IndexFlat.h"
#include "faiss/IndexHNSW.h"
#include "faiss/IndexIDMap.h"
#include "faiss/IndexIVFPQ.h"
#include "faiss/IndexPQ.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/IndexScalarQuantizer.h"
#include "faiss/index_io.h"

namespace bench {

using tenann::json;

namespace {

std::string StorageName(const faiss::Index* s, json* out) {
  if (auto* sq = dynamic_cast<const faiss::IndexScalarQuantizer*>(s)) {
    (*out)["qtype"] = int(sq->sq.qtype);
    return "SQ";
  }
  if (auto* pq = dynamic_cast<const faiss::IndexPQ*>(s)) {
    (*out)["pq_m"] = pq->pq.M;
    (*out)["pq_nbits"] = pq->pq.nbits;
    return "PQ";
  }
  if (dynamic_cast<const faiss::IndexFlat*>(s)) return "Flat";
  return "Other";
}

}  // namespace

json ProbeFile(const std::string& path, const std::vector<int64_t>& want_ids) {
  json p;
  std::unique_ptr<faiss::Index> idx;
  try {
    idx.reset(faiss::read_index(path.c_str()));
  } catch (const std::exception& e) {
    p["probe_exc"] = std::string(e.what()).substr(0, 160);
    return p;
  }
  std::string chain;
  const faiss::Index* cur = idx.get();
  p["ntotal"] = cur->ntotal;
  p["trained"] = cur->is_trained;
  if (auto* m = dynamic_cast<const faiss::IndexIDMap*>(cur)) {
    chain += "IDMap/";
    p["ids_ok"] = std::vector<int64_t>(m->id_map.begin(), m->id_map.end()) == want_ids;
    cur = m->index;
  }
  if (auto* t = dynamic_cast<const faiss::IndexPreTransform*>(cur)) {
    chain += "PreTransform/";
    cur = t->index;
  }
  p["faiss_metric"] = int(cur->metric_type);
  if (auto* h = dynamic_cast<const faiss::IndexHNSW*>(cur)) {
    chain += "HNSW/";
    p["storage_trained"] = h->storage->is_trained;
    chain += StorageName(h->storage, &p);
    int64_t bad = 0, isolated = 0;
    for (int64_t v = 0; v < h->ntotal; v++) {
      size_t b0, e0;
      h->hnsw.neighbor_range(v, 0, &b0, &e0);
      int deg = 0;
      for (size_t k = b0; k < e0 && h->hnsw.neighbors[k] >= 0; k++, deg++)
        if (h->hnsw.neighbors[k] >= h->ntotal) bad++;
      if (deg == 0) isolated++;
    }
    p["bad_nbrs"] = bad;
    p["isolated"] = h->ntotal > 1 ? isolated : 0;
  } else if (auto* ivfpq = dynamic_cast<const faiss::IndexIVFPQ*>(cur)) {
    chain += "IVFPQ";
    p["nlist"] = ivfpq->nlist;
    p["pq_m"] = ivfpq->pq.M;
    p["pq_nbits"] = ivfpq->pq.nbits;
  } else if (auto* ivfsq = dynamic_cast<const faiss::IndexIVFScalarQuantizer*>(cur)) {
    chain += "IVFSQ";
    p["nlist"] = ivfsq->nlist;
    p["qtype"] = int(ivfsq->sq.qtype);
  } else {
    chain += StorageName(cur, &p);
  }
  p["chain"] = chain;
  return p;
}

json ConfigOf(const json& probe) {
  json c;
  for (const char* k : {"chain", "faiss_metric", "qtype", "pq_m", "pq_nbits", "nlist"})
    if (probe.contains(k)) c[k] = probe[k];
  return c;
}

std::string Md5(const std::string& path) {
  std::string cmd = "md5sum '" + path + "' 2>/dev/null";
  std::string s;
  if (FILE* p = popen(cmd.c_str(), "r")) {
    char buf[64] = {0};
    if (fgets(buf, sizeof(buf), p)) s.assign(buf, 32);
    pclose(p);
  }
  return s;
}

}  // namespace bench
