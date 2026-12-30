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
#include "faiss/utils/distances.h"
#include "tenann/common/logging.h"
#include "tenann/common/typed_seq_view.h"
#include "tenann/index/index.h"
#include "tenann/index/internal/hnsw_build_storage.h"
#include "tenann/index/internal/hnsw_quantizer.h"
#include "tenann/index/internal/metric_util.h"
#include "tenann/index/internal/mutable_hnsw_index.h"
#include "tenann/index/internal/pipnn/hnsw_pipnn_build.h"
#include "tenann/index/parameter_serde.h"
#include "tenann/util/runtime_profile.h"
#include "tenann/util/runtime_profile_macros.h"

namespace tenann {

namespace {

double Seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <typename Params>
Params Fetch(const IndexMeta& meta) {
  Params params;
  FetchParameters(meta, &params);
  return params;
}

// Lends |storage| to the HNSW: it has its own back when this goes, also when a build throws.
class LentStorage {
 public:
  LentStorage(faiss::IndexHNSW* hnsw, faiss::Index* storage) : hnsw_(hnsw), own_(hnsw->storage) {
    hnsw_->storage = storage;
  }
  ~LentStorage() { hnsw_->storage = own_; }
  T_FORBID_COPY_AND_ASSIGN(LentStorage);

 private:
  faiss::IndexHNSW* hnsw_;
  faiss::Index* own_;
};

}  // namespace

FaissHnswIndexBuilder::FaissHnswIndexBuilder(const IndexMeta& meta)
    : FaissIndexBuilderWithBuffer(meta),
      index_params_(Fetch<FaissHnswIndexParams>(meta)),
      search_params_(Fetch<FaissHnswSearchParams>(meta)),
      quantizer_(
          HnswQuantizer::Create(common_params_, index_params_, ToFaissMetric(physical_metric_))) {}

FaissHnswIndexBuilder::~FaissHnswIndexBuilder() {}

size_t FaissHnswIndexBuilder::GetMinTrainRows() const { return quantizer_->MinTrainRows(); }

IndexRef FaissHnswIndexBuilder::InitIndex() {
  try {
    const auto faiss_metric = ToFaissMetric(physical_metric_);
    auto faiss_index = quantizer_->CreateIndex(use_custom_row_id_);
    MutableHnswIndex index(faiss_index.get(), &common_params_);
    faiss::IndexHNSW* index_hnsw = index.hnsw();
    T_CHECK_EQ(index_hnsw->metric_type, faiss_metric)
        << "faiss HNSW factory ignored the requested metric";
    T_CHECK(index_hnsw->storage == nullptr || index_hnsw->storage->metric_type == faiss_metric)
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

    // Swap in the build storage. For Flat it serializes as the IndexFlat it replaces; otherwise the
    // codes take its place at Flush. A transform other than the L2Norm that GetHnswRepr adds keeps
    // the generic path.
    build_storage_ = nullptr;
    untrained_storage_.reset();
    normalize_rows_ = false;
    unit_rows_ = false;
    pipnn_pending_ = false;
    staged_rows_normalized_ = false;
    staged_ids_.clear();
    graph_broken_ = false;
    if ((!index.has_transform() || index.only_normalizes()) && index_hnsw->own_fields) {
      normalize_rows_ = index.has_transform();
      unit_rows_ =
          normalize_rows_ || (common_params_.metric_type == MetricType::kCosineSimilarity &&
                              common_params_.is_vector_normed);
      auto build_storage = std::make_unique<HnswBuildStorage>(
          common_params_.dim, faiss_metric, memory_accountant_,
          index_writer_options_.hnsw_int8_build && !quantizer_->BuildsGraphOnCodes(), unit_rows_);
      untrained_storage_.reset(index_hnsw->storage);
      build_storage_ = build_storage.release();
      index_hnsw->storage = build_storage_;
      // The float rows need no training: the HNSW adds to them before the quantizer is trained.
      index_hnsw->is_trained = !quantizer_->BuildsGraphOnCodes();
    }
    T_CHECK(index_hnsw->storage != nullptr)
        << "this HNSW quantizer stages its rows; a transform other than L2Norm is not supported";

    graph_build_info_ = GraphBuildInfo();
    graph_build_info_.pipnn_requested = index_writer_options_.pipnn_requested;
    pipnn_skip_at_open_ = GraphBuildInfo::PipnnSkip::kNone;
    if (index_writer_options_.pipnn_requested) {
      pipnn_skip_at_open_ = PipnnSkipAtOpen();
      graph_build_info_.pipnn_skip = pipnn_skip_at_open_;
      pipnn_pending_ = pipnn_skip_at_open_ == GraphBuildInfo::PipnnSkip::kNone;
    }

    // create shared index ref
    return std::make_shared<Index>(faiss_index.release(),  //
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
    if (quantizer_->BuildsGraphOnCodes()) {
      // SQ: train, then encode the rows and build the graph on the codes.
      BuildOnCodes(graph.get());
    } else {
      // Flat, PQ, RaBitQ: build the graph on the float rows, then put their codes, if any, in their
      // place under the same graph.
      if (by_pipnn) {
        AdoptGraph(graph.get());
      } else {
        BuildStaged(held_back);
      }
      build_storage_->FinishBuild();
      std::vector<idx_t>().swap(staged_ids_);
      ReplaceRowsWithCodes();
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
    MutableHnswIndex index(GetFaissIndex());
    const pipnn::Int8Kernels* kernels = pipnn::BestKernels();
    if (kernels == nullptr || index.hnsw()->ntotal != 0) {
      info.pipnn_skip = kernels == nullptr ? GraphBuildInfo::PipnnSkip::kCpu
                                           : GraphBuildInfo::PipnnSkip::kNotFirstBuild;
      return false;
    }
    // Room for the row ids now: once the graph is built nothing may fail before the index has it.
    index.ReserveRowIds(staged_ids_.size());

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

    NormalizeStaged(n);
    staged_rows_normalized_ = normalize_rows_;
    // An empty graph with the index's degrees, efConstruction and level generator.
    *graph = std::make_unique<faiss::HNSW>(index.hnsw()->hnsw);
    switch (pipnn::BuildHnswGraph(*kernels, build_storage_->staged_data(), n, common_params_.dim,
                                  params, graph->get(), &stats)) {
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
  MutableHnswIndex index(GetFaissIndex());
  const idx_t n = build_storage_->num_staged();
  CheckRowIds(index, n);
  // The rows join the storage in place. Its 8-bit copy, kept until now for an insertion build the
  // batch build could still fall back to, is not filled.
  graph_broken_ = true;
  build_storage_->DropInt8();
  build_storage_->add(n, build_storage_->staged_data());
  index.AdoptGraph(n, std::move(*graph), staged_ids_);
  graph_broken_ = false;
  staged_ids_.clear();
  staged_rows_normalized_ = false;
}

void FaissHnswIndexBuilder::ReplaceRowsWithCodes() {
  MutableHnswIndex index(GetFaissIndex());
  const idx_t n = build_storage_->ntotal;
  const float* rows = build_storage_->get_xb();
  // A failure leaves the index whole, with the float rows and their graph, and Flush() can be
  // called again. Not for PQ, though: Train() takes untrained_storage_, and there is no second one
  // to train.
  graph_broken_ = untrained_storage_ != nullptr;
  HnswCodes codes = quantizer_->Train(std::move(untrained_storage_), n, rows);
  if (codes.storage != nullptr) {
    if (n > 0) quantizer_->Encode(&codes, n, rows);
    InstallCodes(&index, std::move(codes), n > 0);
  }
  graph_broken_ = false;
}

void FaissHnswIndexBuilder::BuildOnCodes(faiss::HNSW* graph) {
  MutableHnswIndex index(GetFaissIndex());
  const idx_t n = build_storage_->num_staged();
  CheckRowIds(index, n);
  NormalizeStaged(n);
  staged_rows_normalized_ = false;
  const float* rows = build_storage_->staged_data();
  graph_broken_ = true;
  HnswCodes codes = quantizer_->Train(std::move(untrained_storage_), n, rows);
  // Insertion hands the storage the rows as they are. If the transform pads them it would read past
  // their end; if not, it would encode them untransformed, and only the recall would show it.
  T_CHECK(codes.transform == nullptr) << "can't build a graph on the codes of transformed rows";
  {
    LentStorage lent(index.hnsw(), codes.storage.get());
    if (n > 0 && graph != nullptr) {
      quantizer_->Encode(&codes, n, rows);
      index.AdoptGraph(n, std::move(*graph), staged_ids_);
    } else if (n > 0) {
      // Encodes the rows, then inserts them comparing codes.
      index.hnsw()->is_trained = true;
      index.AddRows(n, rows, staged_ids_, 0);
    }
  }
  InstallCodes(&index, std::move(codes), n > 0);
  std::vector<idx_t>().swap(staged_ids_);
  graph_broken_ = false;
}

void FaissHnswIndexBuilder::InstallCodes(MutableHnswIndex* index, HnswCodes codes, bool trained) {
  index->ReplaceStorage(std::move(codes.storage), std::move(codes.transform), trained);
  build_storage_ = nullptr;
  index_ref_->SetIndexRaw(index->root());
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

void FaissHnswIndexBuilder::CheckRowIds(const MutableHnswIndex& index, idx_t num_rows) const {
  T_CHECK(!index.has_row_ids() || static_cast<idx_t>(staged_ids_.size()) == num_rows)
      << "rows of an index with custom row ids must be added with their row ids";
}

void FaissHnswIndexBuilder::CheckGraphIntact() const {
  T_LOG_IF(ERROR, graph_broken_)
      << "an earlier HNSW graph build failed part way; the index can't be added to or written";
}

void FaissHnswIndexBuilder::CheckCanAddRows() const {
  T_LOG_IF(ERROR, !quantizer_->CanInsertIntoCodes() && build_storage_ == nullptr)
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
  if (!quantizer_->BuildsGraphOnCodes() && !pipnn_pending_ && flush_threshold_rows_ > 0 &&
      static_cast<size_t>(build_storage_->num_staged()) >= flush_threshold_rows_) {
    BuildStaged();
  }
}

void FaissHnswIndexBuilder::NormalizeStaged(idx_t n) {
  // What faiss's NormalizationTransform does to the rows it adds, over the whole batch at once.
  if (normalize_rows_ && !staged_rows_normalized_) {
    faiss::fvec_renorm_L2(common_params_.dim, n, build_storage_->staged_data());
  }
}

// Builds the graph for the staged rows. They are normalized in place and added to the IndexHNSW
// directly, as the L2Norm transform would make a copy of them all.
//
// |held_back|: the rows waited for a PiPNN build which then did not happen, so they can number
// more than the flush threshold. They go in as the batches of that many rows which Add() would have
// built, and the graph is the one insertion gives. Otherwise all staged rows are one batch, as
// ever.
void FaissHnswIndexBuilder::BuildStaged(bool held_back) {
  const idx_t total = build_storage_->num_staged();
  if (total == 0) return;
  MutableHnswIndex index(GetFaissIndex());
  CheckRowIds(index, total);
  const idx_t batch =
      held_back && flush_threshold_rows_ > 0 ? static_cast<idx_t>(flush_threshold_rows_) : total;
  for (idx_t done = 0; done < total;) {
    const idx_t n = std::min(batch, total - done);
    NormalizeStaged(n);
    // faiss has advanced the storage and the HNSW's ntotal before it inserts the vertices, and none
    // of this can be undone, so a throw from here on leaves the index broken for good.
    graph_broken_ = true;
    index.AddRows(n, build_storage_->staged_data(), staged_ids_, done);
    graph_broken_ = false;
    done += n;
  }
  staged_ids_.clear();
  staged_rows_normalized_ = false;
}

}  // namespace tenann
