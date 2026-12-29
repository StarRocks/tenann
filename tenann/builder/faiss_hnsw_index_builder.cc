/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

#include "tenann/builder/faiss_hnsw_index_builder.h"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>

#include "faiss/IndexHNSW.h"
#include "faiss/IndexIDMap.h"
#include "faiss/IndexPQ.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/IndexRaBitQ.h"
#include "faiss/IndexScalarQuantizer.h"
#include "faiss/VectorTransform.h"
#include "faiss/index_factory.h"
#include "faiss/utils/distances.h"
#include "faiss_hnsw_index_builder.h"
#include "tenann/common/logging.h"
#include "tenann/common/typed_seq_view.h"
#include "tenann/index/index.h"
#include "tenann/index/internal/faiss_index_util.h"
#include "tenann/index/internal/hnsw_build_storage.h"
#include "tenann/index/internal/metric_util.h"
#include "tenann/index/internal/pipnn/hnsw_pipnn_build.h"
#include "tenann/index/internal/rabitq_util.h"
#include "tenann/index/internal/sq8_fold.h"
#include "tenann/index/parameter_serde.h"
#include "tenann/util/runtime_profile.h"
#include "tenann/util/runtime_profile_macros.h"

namespace tenann {

namespace {
double Seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

FaissHnswIndexBuilder::FaissHnswIndexBuilder(const IndexMeta& meta)
    : FaissIndexBuilderWithBuffer(meta) {
  FetchParameters(meta, &index_params_);
  FetchParameters(meta, &search_params_);

  auto q = index_params_.quantizer;
  T_CHECK(q == static_cast<int>(ScalarQuantizerType::kFlat) ||
          q == static_cast<int>(ScalarQuantizerType::kSQ4) ||
          q == static_cast<int>(ScalarQuantizerType::kSQ8) ||
          q == static_cast<int>(ScalarQuantizerType::kPQ) ||
          q == static_cast<int>(ScalarQuantizerType::kRaBitQ))
      << "invalid HNSW quantizer value: " << q;

  if (q == static_cast<int>(ScalarQuantizerType::kPQ)) {
    T_CHECK_GE(index_params_.nbits_pq, 4);
    T_CHECK_LE(index_params_.nbits_pq, 16);
    T_CHECK_GT(index_params_.m_pq, 0);
    T_CHECK_EQ(common_params_.dim % index_params_.m_pq, 0)
        << "HNSW+PQ requires dim (" << common_params_.dim << ") to be divisible by m_pq ("
        << index_params_.m_pq << ")";
    faiss_util::EstimateHnswPqSdcBytes(index_params_.m_pq, index_params_.nbits_pq);
  }
}

FaissHnswIndexBuilder::~FaissHnswIndexBuilder() {}

size_t FaissHnswIndexBuilder::GetMinTrainRows() const {
  switch (static_cast<ScalarQuantizerType>(index_params_.quantizer)) {
    case ScalarQuantizerType::kPQ:
      // faiss' recommendation: at least 100 training rows per centroid; the
      // PQ codebook has 2^nbits_pq centroids.
      T_CHECK_LT(static_cast<size_t>(index_params_.nbits_pq), std::numeric_limits<size_t>::digits);
      T_CHECK_LE(static_cast<size_t>(1) << index_params_.nbits_pq,
                 std::numeric_limits<size_t>::max() / 100);
      return (static_cast<size_t>(1) << index_params_.nbits_pq) * 100;
    case ScalarQuantizerType::kSQ4:
    case ScalarQuantizerType::kSQ8:
      return 1;
    case ScalarQuantizerType::kRaBitQ:
    case ScalarQuantizerType::kFlat:
    default:
      return 0;
  }
}

IndexRef FaissHnswIndexBuilder::InitIndex() {
  try {
    const int q = index_params_.quantizer;
    // create faiss index factory string
    auto factory_string =
        faiss_util::GetHnswRepr(common_params_, index_params_, use_custom_row_id_);
    const auto faiss_metric = ToFaissMetric(physical_metric_);

    // create faiss index
    auto index = std::unique_ptr<faiss::Index>(
        faiss::index_factory(common_params_.dim, factory_string.c_str(), faiss_metric));
    auto [id_map, transform, index_hnsw] =
        faiss_util::CheckAndUnpackHnswMutable(index.get(), &common_params_);
    const bool rabitq = q == static_cast<int>(ScalarQuantizerType::kRaBitQ);
    if (rabitq) {
      // The factory made an IndexHNSWFlat. A plain IndexHNSW takes its place and its storage, so
      // that the index serializes as a plain HNSW over whatever storage it ends up with.
      auto plain =
          std::make_unique<faiss::IndexHNSW>(common_params_.dim, index_params_.M, faiss_metric);
      plain->own_fields = true;
      plain->storage = index_hnsw->storage;
      index_hnsw->storage = nullptr;
      index_hnsw->own_fields = false;
      faiss::IndexHNSW* replaced = index_hnsw;
      index_hnsw = plain.get();
      if (transform != nullptr) {
        transform->index = plain.release();
        delete replaced;
      } else if (id_map != nullptr) {
        id_map->index = plain.release();
        delete replaced;
      } else {
        index.reset(plain.release());
      }
    }
    T_CHECK_EQ(index_hnsw->metric_type, faiss_metric)
        << "faiss HNSW factory ignored the requested metric";
    T_CHECK_EQ(index_hnsw->storage->metric_type, faiss_metric)
        << "faiss HNSW storage ignored the requested metric";

    // set index parameters
    index_hnsw->hnsw.efConstruction = index_params_.efConstruction;
    // set default search paremeters
    index_hnsw->hnsw.efSearch = search_params_.efSearch;
    index_hnsw->hnsw.check_relative_distance = search_params_.check_relative_distance;

    VLOG(VERBOSE_DEBUG) << "efConstruction: " << index_hnsw->hnsw.efConstruction
                        << ", efSearch: " << index_hnsw->hnsw.efSearch
                        << ", check_relative_distance: "
                        << index_hnsw->hnsw.check_relative_distance;

    // Swap in the build storage. For Flat it serializes as the IndexFlat it replaces; an SQ/PQ
    // storage is set aside, untrained, until Flush encodes the rows into it. A transform other than
    // the L2Norm that GetHnswRepr adds keeps the generic path.
    build_storage_ = nullptr;
    quantized_storage_.reset();
    graph_on_codes_ = false;
    rabitq_ = rabitq;
    normalize_rows_ = false;
    unit_rows_ = false;
    pipnn_pending_ = false;
    staged_rows_normalized_ = false;
    staged_ids_.clear();
    graph_broken_ = false;
    const bool l2norm_only =
        transform == nullptr ||
        (transform->chain.size() == 1 &&
         dynamic_cast<const faiss::NormalizationTransform*>(transform->chain[0]) != nullptr);
    const bool flat = q == static_cast<int>(ScalarQuantizerType::kFlat);
    const faiss::Index* storage = index_hnsw->storage;
    const bool stageable =
        flat || rabitq ? dynamic_cast<const faiss::IndexFlat*>(storage) != nullptr
                       : dynamic_cast<const faiss::IndexScalarQuantizer*>(storage) != nullptr ||
                             dynamic_cast<const faiss::IndexPQ*>(storage) != nullptr;
    if (stageable && l2norm_only && index_hnsw->own_fields) {
      normalize_rows_ = transform != nullptr;
      graph_on_codes_ = dynamic_cast<const faiss::IndexScalarQuantizer*>(storage) != nullptr;
      unit_rows_ =
          normalize_rows_ || (common_params_.metric_type == MetricType::kCosineSimilarity &&
                              common_params_.is_vector_normed);
      auto build_storage = std::make_unique<HnswBuildStorage>(
          common_params_.dim, faiss_metric, memory_accountant_,
          index_writer_options_.hnsw_int8_build && !graph_on_codes_, unit_rows_);
      if (flat || rabitq) {
        // RaBitQ: the storage is made at Flush(), once the rows' mean is known.
        delete index_hnsw->storage;
      } else {
        quantized_storage_.reset(index_hnsw->storage);
        // PQ: the float rows need no training; the HNSW adds to them before the quantizer is
        // trained.
        index_hnsw->is_trained = !graph_on_codes_;
      }
      index_hnsw->storage = build_storage.release();
      build_storage_ = static_cast<HnswBuildStorage*>(index_hnsw->storage);
    }
    T_CHECK(!rabitq || build_storage_ != nullptr)
        << "HNSW RaBitQ stages its rows; a transform other than L2Norm is not supported";

    graph_build_info_ = GraphBuildInfo();
    graph_build_info_.pipnn_requested = index_writer_options_.pipnn_requested;
    pipnn_skip_at_open_ = GraphBuildInfo::PipnnSkip::kNone;
    if (index_writer_options_.pipnn_requested) {
      pipnn_skip_at_open_ = PipnnSkipAtOpen();
      graph_build_info_.pipnn_skip = pipnn_skip_at_open_;
      pipnn_pending_ = pipnn_skip_at_open_ == GraphBuildInfo::PipnnSkip::kNone;
    }

    // create shared index ref
    return std::make_shared<Index>(index.release(),        //
                                   IndexType::kFaissHnsw,  //
                                   [](void* index) { delete static_cast<faiss::Index*>(index); });
  }
  CATCH_FAISS_ERROR
  CATCH_JSON_ERROR
}

IndexBuilder& FaissHnswIndexBuilder::Flush() {
  GraphBuildInfo& info = graph_build_info_;
  info = GraphBuildInfo();
  info.pipnn_requested = index_writer_options_.pipnn_requested;
  if (info.pipnn_requested && !pipnn_pending_) {
    info.pipnn_skip = pipnn_skip_at_open_ != GraphBuildInfo::PipnnSkip::kNone
                          ? pipnn_skip_at_open_
                          : GraphBuildInfo::PipnnSkip::kNotFirstBuild;
  }
  if (build_storage_ == nullptr) {
    // Rows went through the parent's buffer, or into a quantized storage after the first Flush().
    info.method = GraphBuildInfo::Method::kInsertion;
    return FaissIndexBuilderWithBuffer::Flush();
  }
  // Checked before the graph build changes the index, not after it as FaissIndexBuilder::Flush
  // does.
  T_LOG_IF(ERROR, !is_opened_) << "index builder has not been opened";
  T_LOG_IF(ERROR, is_closed_) << "index builder has already been closed";
  CheckGraphIntact();
  try {
    // The graph build; FaissIndexBuilder::Flush adds the write to the same timer.
    T_SCOPED_TIMER(flush_total_timer_);
    const double t0 = Seconds();
    info.rows = build_storage_->num_staged();
    // One batch build over all rows, or insertion as before; the graph only joins the index once it
    // is whole.
    const bool held_back = pipnn_pending_;
    std::unique_ptr<faiss::HNSW> graph;
    const bool by_pipnn = pipnn_pending_ && BuildGraphWithPipnn(&graph);
    pipnn_pending_ = false;
    if (by_pipnn) {
      info.method = GraphBuildInfo::Method::kPipnn;
    } else if (info.rows > 0 || build_storage_->ntotal > 0) {
      // Also when Add() built every row already, at a flush threshold.
      info.method = GraphBuildInfo::Method::kInsertion;
    }
    if (graph_on_codes_) {
      BuildOnQuantizedStorage(graph.get());
    } else {
      if (by_pipnn) {
        AdoptGraph(graph.get());
      } else {
        BuildStaged(held_back);
      }
      build_storage_->FinishBuild();
      std::vector<idx_t>().swap(staged_ids_);
      if (quantized_storage_ != nullptr) {
        EncodeIntoQuantizedStorage();
      } else if (rabitq_) {
        EncodeIntoRaBitQStorage();
      }
    }
    info.build_seconds = Seconds() - t0;
  }
  CATCH_FAISS_ERROR;
  return FaissIndexBuilder::Flush();
}

GraphBuildInfo::PipnnSkip FaissHnswIndexBuilder::PipnnSkipAtOpen() const {
  // Rows are compared by inner product, or by L2: right for L2 rows and unit rows of a cosine
  // index.
  const bool comparable =
      common_params_.metric_type == MetricType::kInnerProduct ||
      common_params_.metric_type == MetricType::kL2Distance ||
      (common_params_.metric_type == MetricType::kCosineSimilarity && unit_rows_);
  if (!comparable) return GraphBuildInfo::PipnnSkip::kMetric;
  if (pipnn::BestKernels() == nullptr) return GraphBuildInfo::PipnnSkip::kCpu;
  if (build_storage_ == nullptr || static_cast<size_t>(common_params_.dim) > pipnn::kMaxDim) {
    return GraphBuildInfo::PipnnSkip::kStorage;
  }
  return GraphBuildInfo::PipnnSkip::kNone;
}

bool FaissHnswIndexBuilder::BuildGraphWithPipnn(std::unique_ptr<faiss::HNSW>* graph) {
  GraphBuildInfo& info = graph_build_info_;
  const idx_t n = build_storage_->num_staged();
  const size_t min_rows =
      std::max<size_t>(pipnn::kMinRows, std::max(0, index_writer_options_.pipnn_min_rows));
  if (static_cast<size_t>(n) < min_rows) {
    info.pipnn_skip = GraphBuildInfo::PipnnSkip::kTooFewRows;
    return false;
  }
  if (n > std::numeric_limits<int32_t>::max()) {
    info.pipnn_skip = GraphBuildInfo::PipnnSkip::kStorage;
    return false;
  }

  // From here to the finished graph nothing touches the index, and nothing thrown may leave
  // Flush() as anything but a tenann::Error: without memory the build goes on by insertion.
  pipnn::HnswPipnnStats stats;
  const double t0 = Seconds();
  try {
    auto [id_map, transform, index_hnsw] = faiss_util::UnpackHnswMutable(GetFaissIndex());
    const pipnn::Int8Kernels* kernels = pipnn::BestKernels();
    if (kernels == nullptr || index_hnsw->ntotal != 0) {
      info.pipnn_skip = kernels == nullptr ? GraphBuildInfo::PipnnSkip::kCpu
                                           : GraphBuildInfo::PipnnSkip::kNotFirstBuild;
      return false;
    }
    // Room for the row ids now: once the graph is built nothing may fail before the index has it.
    if (id_map != nullptr) id_map->id_map.reserve(id_map->id_map.size() + staged_ids_.size());

    pipnn::HnswPipnnParams params;
    // Within range, then the nearest multiple of 3, as the partition is 3 ways at its second level.
    const int fanout = std::min(std::max(index_writer_options_.pipnn_fanout, 3), pipnn::kMaxFanout);
    params.fanout = (fanout + 1) / 3 * 3;
    params.candidates =
        std::min(std::max(index_writer_options_.pipnn_candidates, 1), pipnn::kMaxCandidates);
    params.inner_product = common_params_.metric_type == MetricType::kInnerProduct;
    params.threads = omp_get_max_threads();
    info.fanout = params.fanout;
    info.candidates = params.candidates;
    info.kernel = kernels->name;

    float* rows = build_storage_->staged_data();
    if (normalize_rows_ && !staged_rows_normalized_) {
      faiss::fvec_renorm_L2(common_params_.dim, n, rows);
      staged_rows_normalized_ = true;
    }
    // An empty graph with the index's degrees, efConstruction and level generator.
    *graph = std::make_unique<faiss::HNSW>(index_hnsw->hnsw);
    switch (pipnn::BuildHnswGraph(*kernels, rows, n, common_params_.dim, params, graph->get(),
                                  &stats)) {
      case pipnn::HnswPipnnResult::kBuilt:
        break;
      case pipnn::HnswPipnnResult::kUnencodableRows:
        info.pipnn_skip = GraphBuildInfo::PipnnSkip::kUnencodableRows;
        break;
      case pipnn::HnswPipnnResult::kCoarseCodes:
        info.pipnn_skip = GraphBuildInfo::PipnnSkip::kCoarseCodes;
        break;
      case pipnn::HnswPipnnResult::kUnevenLengths:
        info.pipnn_skip = GraphBuildInfo::PipnnSkip::kUnevenLengths;
        break;
      case pipnn::HnswPipnnResult::kRowsNotFound:
        info.pipnn_skip = GraphBuildInfo::PipnnSkip::kRowsNotFound;
        break;
      case pipnn::HnswPipnnResult::kTooManyUnreached:
        info.pipnn_skip = GraphBuildInfo::PipnnSkip::kUnreachedRows;
        break;
    }
  } catch (const std::bad_alloc&) {
    info.pipnn_skip = GraphBuildInfo::PipnnSkip::kNoMemory;
  } catch (const std::length_error&) {
    // A size no allocation could serve.
    info.pipnn_skip = GraphBuildInfo::PipnnSkip::kNoMemory;
  } catch (const std::exception& e) {
    graph->reset();
    T_LOG(ERROR) << "PiPNN graph build failed: " << e.what();
  }
  // What the batch build did, also where it gave up: the caller logs why and at what cost.
  info.pipnn_seconds = Seconds() - t0;
  info.median_pair_steps = stats.level0.pair_steps;
  info.length_spread = stats.level0.length_spread;
  info.blocks_per_row = static_cast<double>(stats.level0.block_rows) / n;
  info.repeated_rows = stats.level0.copies;
  info.sample_unreached = stats.sample_unreached;
  info.unreached_rows = stats.unreached_rows;
  info.repaired_rows = stats.repaired_rows;
  info.unreached_after_repair = stats.unreached_after_repair;
  info.found_share = stats.found_share;
  info.sample_seconds = stats.sample_s;
  info.encode_seconds = stats.level0.encode_s;
  info.blocks_seconds = stats.level0.blocks_s;
  info.prune_seconds = stats.level0.prune_s;
  info.backlinks_seconds = stats.level0.backlinks_s;
  info.upper_levels_seconds = stats.upper_levels_s;
  info.repair_seconds = stats.repair_s;
  if (info.pipnn_skip != GraphBuildInfo::PipnnSkip::kNone) {
    graph->reset();
    return false;
  }
  return true;
}

void FaissHnswIndexBuilder::AdoptGraph(faiss::HNSW* graph) {
  auto [id_map, transform, index_hnsw] = faiss_util::UnpackHnswMutable(GetFaissIndex());
  const idx_t n = build_storage_->num_staged();
  T_CHECK(id_map == nullptr || static_cast<idx_t>(staged_ids_.size()) == n)
      << "rows of an index with custom row ids must be added with their row ids";
  // What IndexHNSW::add does around its insertions: the rows join the storage, in place, and the
  // wrappers' bookkeeping follows. The storage's 8-bit copy, kept until now for an insertion build
  // the batch build could still fall back to, is not filled.
  graph_broken_ = true;
  build_storage_->DropInt8();
  build_storage_->add(n, build_storage_->staged_data());
  index_hnsw->ntotal = build_storage_->ntotal;
  index_hnsw->hnsw = std::move(*graph);
  if (transform != nullptr) transform->ntotal = index_hnsw->ntotal;
  if (id_map != nullptr) {
    id_map->id_map.insert(id_map->id_map.end(), staged_ids_.begin(), staged_ids_.end());
    id_map->ntotal = index_hnsw->ntotal;
  }
  graph_broken_ = false;
  staged_ids_.clear();
  staged_rows_normalized_ = false;
}

void FaissHnswIndexBuilder::EncodeIntoQuantizedStorage() {
  auto [id_map, transform, index_hnsw] = faiss_util::UnpackHnswMutable(GetFaissIndex());
  HnswBuildStorage* rows = build_storage_;
  const idx_t n = rows->ntotal;
  graph_broken_ = true;
  index_hnsw->storage = quantized_storage_.get();
  try {
    if (n > 0) {
      // IndexHNSWPQ::train trains the storage and the code-to-code table that later inserts compare
      // with; then the rows, normalized already for cosine, are encoded.
      index_hnsw->train(n, rows->get_xb());
      index_hnsw->storage->add(n, rows->get_xb());
    }
    TakeQuantizedStorage(n > 0);
  } catch (...) {
    // The index owns the float rows again; the quantized storage stays ours.
    index_hnsw->storage = rows;
    throw;
  }
  graph_broken_ = false;
}

void FaissHnswIndexBuilder::EncodeIntoRaBitQStorage() {
  auto [id_map, transform, index_hnsw] = faiss_util::UnpackHnswMutable(GetFaissIndex());
  HnswBuildStorage* rows = build_storage_;
  const idx_t n = rows->ntotal;
  const size_t dim = common_params_.dim;

  // Everything that can fail happens before the index is touched: it still holds the float rows
  // and its graph if this throws.
  auto rotation = rabitq::MakeRotation(common_params_.dim);
  const int d_out = rotation->d_out;
  auto storage = std::make_unique<faiss::IndexRaBitQ>(d_out, index_hnsw->metric_type,
                                                      index_params_.rabitq_nbits);
  storage->qb = kRaBitQQueryBits;
  if (n > 0) {
    // The rows are normalized already for cosine. A rotation is linear, so the mean of the rotated
    // rows is the rotated mean.
    std::vector<float> mean;
    rabitq::FiniteMean(n, dim, rows->get_xb(), &mean);
    storage->center.resize(d_out);
    rabitq::RotateOne(*rotation, mean.data(), storage->center.data());
    storage->is_trained = true;
    const size_t code_size = storage->code_size;
    storage->codes.resize(static_cast<size_t>(n) * code_size);
    rabitq::ForEachRotatedBatch(
        *rotation, n, rows->get_xb(), [&](size_t first, size_t num_rows, const float* rotated) {
          storage->sa_encode(num_rows, rotated, storage->codes.data() + first * code_size);
        });
    storage->ntotal = n;
  } else {
    // No rows, no mean: the storage stays untrained, as an empty quantized HNSW does.
    storage->is_trained = false;
  }
  std::unique_ptr<faiss::IndexPreTransform> new_transform;
  if (transform == nullptr) {
    new_transform = std::make_unique<faiss::IndexPreTransform>();
    new_transform->chain.reserve(1);
  } else {
    transform->chain.reserve(transform->chain.size() + 1);
  }

  // No throw from here on.
  const bool trained = n > 0;
  index_hnsw->storage = storage.release();
  index_hnsw->d = d_out;
  index_hnsw->is_trained = trained;
  build_storage_ = nullptr;
  delete rows;
  if (transform != nullptr) {
    transform->chain.push_back(rotation.release());
    transform->is_trained = trained;
  } else {
    faiss::IndexPreTransform* pt = new_transform.release();
    pt->d = common_params_.dim;
    pt->metric_type = index_hnsw->metric_type;
    pt->ntotal = index_hnsw->ntotal;
    pt->is_trained = trained;
    pt->own_fields = true;
    pt->index = index_hnsw;
    pt->chain.push_back(rotation.release());
    if (id_map != nullptr) {
      id_map->index = pt;
    } else {
      index_ref_->SetIndexRaw(pt);
    }
  }
  if (id_map != nullptr) id_map->is_trained = trained;
}

void FaissHnswIndexBuilder::BuildOnQuantizedStorage(faiss::HNSW* graph) {
  auto [id_map, transform, index_hnsw] = faiss_util::UnpackHnswMutable(GetFaissIndex());
  HnswBuildStorage* rows = build_storage_;
  const idx_t n = rows->num_staged();
  T_CHECK(id_map == nullptr || static_cast<idx_t>(staged_ids_.size()) == n)
      << "rows of an index with custom row ids must be added with their row ids";
  float* x = rows->staged_data();
  if (normalize_rows_ && !staged_rows_normalized_) faiss::fvec_renorm_L2(common_params_.dim, n, x);
  staged_rows_normalized_ = false;
  graph_broken_ = true;
  index_hnsw->storage = quantized_storage_.get();
  try {
    if (n > 0) {
      // As faiss builds IndexHNSWSQ: train the quantizer, then add, which encodes the rows and
      // inserts them comparing codes.
      index_hnsw->train(n, x);
      // Compare codes through the folded kernels during the graph build too.
      if (faiss::IndexScalarQuantizer* folded =
              MakeFoldedSq(dynamic_cast<faiss::IndexScalarQuantizer*>(quantized_storage_.get()))) {
        quantized_storage_.reset(folded);
        index_hnsw->storage = folded;
      }
      if (graph != nullptr) {
        // PiPNN built the graph already: the rows are encoded only.
        index_hnsw->storage->add(n, x);
        index_hnsw->ntotal = index_hnsw->storage->ntotal;
        index_hnsw->hnsw = std::move(*graph);
      } else {
        index_hnsw->add(n, x);
      }
    }
    if (transform != nullptr) transform->ntotal = index_hnsw->ntotal;
    if (id_map != nullptr) {
      id_map->id_map.insert(id_map->id_map.end(), staged_ids_.begin(), staged_ids_.end());
      id_map->ntotal = index_hnsw->ntotal;
    }
    TakeQuantizedStorage(n > 0);
  } catch (...) {
    // As above: until TakeQuantizedStorage() is through, the quantized storage has its owner here.
    index_hnsw->storage = rows;
    throw;
  }
  std::vector<idx_t>().swap(staged_ids_);
  graph_broken_ = false;
}

void FaissHnswIndexBuilder::TakeQuantizedStorage(bool trained) {
  // The one step that can throw: from here on the storage changes hands.
  auto [id_map, transform, index_hnsw] = faiss_util::UnpackHnswMutable(GetFaissIndex());
  HnswBuildStorage* rows = build_storage_;
  index_hnsw->storage = quantized_storage_.release();
  build_storage_ = nullptr;
  delete rows;
  index_hnsw->is_trained = trained;
  if (transform != nullptr) transform->is_trained = trained;
  if (id_map != nullptr) id_map->is_trained = trained;
}

void FaissHnswIndexBuilder::AddRaw(const TypedSliceIterator<float>& input_row_iterator) {
  CheckCanAddRows();
  if (build_storage_ == nullptr) {
    return FaissIndexBuilderWithBuffer::AddRaw(input_row_iterator);
  }
  CheckGraphIntact();
  input_row_iterator.ForEach(
      [&](idx_t, const float* slice_data, idx_t) { StageRow(slice_data, nullptr); });
}

void FaissHnswIndexBuilder::AddWithRowIds(const TypedSliceIterator<float>& input_row_iterator,
                                          const idx_t* row_ids) {
  CheckCanAddRows();
  if (build_storage_ == nullptr) {
    return FaissIndexBuilderWithBuffer::AddWithRowIds(input_row_iterator, row_ids);
  }
  CheckGraphIntact();
  input_row_iterator.ForEach(
      [&](idx_t i, const float* slice_data, idx_t) { StageRow(slice_data, row_ids + i); });
}

void FaissHnswIndexBuilder::AddWithRowIdsAndNullFlags(
    const TypedSliceIterator<float>& input_row_iterator, const idx_t* row_ids,
    const uint8_t* null_flags) {
  CheckCanAddRows();
  if (build_storage_ == nullptr) {
    return FaissIndexBuilderWithBuffer::AddWithRowIdsAndNullFlags(input_row_iterator, row_ids,
                                                                  null_flags);
  }
  CheckGraphIntact();
  input_row_iterator.ForEach([&](idx_t i, const float* slice_data, idx_t) {
    if (null_flags[i] == 0) StageRow(slice_data, row_ids + i);
  });
}

void FaissHnswIndexBuilder::CheckGraphIntact() const {
  T_LOG_IF(ERROR, graph_broken_)
      << "an earlier HNSW graph build failed part way; the index can't be added to or written";
}

void FaissHnswIndexBuilder::CheckCanAddRows() const {
  T_LOG_IF(ERROR, rabitq_ && build_storage_ == nullptr)
      << "rows can't be added to an HNSW RaBitQ index after its first Flush: inserting a row into "
         "the graph compares stored vectors with each other, which RaBitQ codes can't do";
}

void FaissHnswIndexBuilder::StageRow(const float* row, const idx_t* row_id) {
  // Room for the id comes first: once the row is staged nothing may throw before its id is kept.
  if (row_id != nullptr && staged_ids_.size() == staged_ids_.capacity()) {
    staged_ids_.reserve(std::max<size_t>(1024, staged_ids_.capacity() * 2));
  }
  float* dst = build_storage_->StageRow();
  memcpy(dst, row, common_params_.dim * sizeof(float));
  if (row_id != nullptr) staged_ids_.push_back(*row_id);
  // While a PiPNN build is pending the rows wait for Flush(), which builds over all of them.
  if (!graph_on_codes_ && !pipnn_pending_ && flush_threshold_rows_ > 0 &&
      static_cast<size_t>(build_storage_->num_staged()) >= flush_threshold_rows_) {
    BuildStaged();
  }
}

// Builds the graph for the staged rows. The rows are added to the HNSW directly, below the IDMap
// and the L2Norm transform, whose bookkeeping is then brought up to date; the transform's copy is
// never made.
//
// |held_back|: the rows waited for a PiPNN build which then did not happen, so they can number
// more than the flush threshold. They go in as the batches of that many rows which Add() would have
// built, and the graph is the one insertion gives. Otherwise all staged rows are one batch, as
// ever.
void FaissHnswIndexBuilder::BuildStaged(bool held_back) {
  const idx_t total = build_storage_->num_staged();
  if (total == 0) return;
  auto [id_map, transform, index_hnsw] = faiss_util::UnpackHnswMutable(GetFaissIndex());
  T_CHECK(id_map == nullptr || static_cast<idx_t>(staged_ids_.size()) == total)
      << "rows of an index with custom row ids must be added with their row ids";
  const idx_t batch =
      held_back && flush_threshold_rows_ > 0 ? static_cast<idx_t>(flush_threshold_rows_) : total;
  for (idx_t done = 0; done < total;) {
    const idx_t n = std::min(batch, total - done);
    float* rows = build_storage_->staged_data();
    if (normalize_rows_ && !staged_rows_normalized_) {
      // What faiss's NormalizationTransform does to the rows it adds, over the whole batch at once.
      faiss::fvec_renorm_L2(common_params_.dim, n, rows);
    }
    // faiss has advanced the storage and the HNSW's ntotal before it inserts the vertices, and none
    // of this can be undone, so a throw from here on leaves the index broken for good.
    graph_broken_ = true;
    index_hnsw->add(n, rows);
    if (transform != nullptr) transform->ntotal = index_hnsw->ntotal;
    if (id_map != nullptr) {
      id_map->id_map.insert(id_map->id_map.end(), staged_ids_.begin() + done,
                            staged_ids_.begin() + done + n);
      id_map->ntotal = index_hnsw->ntotal;
    }
    graph_broken_ = false;
    done += n;
  }
  staged_ids_.clear();
  staged_rows_normalized_ = false;
}

}  // namespace tenann
