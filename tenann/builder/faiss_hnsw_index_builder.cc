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

#include <algorithm>
#include <limits>
#include <sstream>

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
#include "tenann/index/internal/rabitq_util.h"
#include "tenann/index/internal/sq8_fold.h"
#include "tenann/index/parameter_serde.h"
#include "tenann/util/runtime_profile.h"
#include "tenann/util/runtime_profile_macros.h"

namespace tenann {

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
      const bool normalized =
          normalize_rows_ || (common_params_.metric_type == MetricType::kCosineSimilarity &&
                              common_params_.is_vector_normed);
      auto build_storage = std::make_unique<HnswBuildStorage>(
          common_params_.dim, faiss_metric, memory_accountant_,
          index_writer_options_.hnsw_int8_build && !graph_on_codes_, normalized);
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

    // create shared index ref
    return std::make_shared<Index>(index.release(),        //
                                   IndexType::kFaissHnsw,  //
                                   [](void* index) { delete static_cast<faiss::Index*>(index); });
  }
  CATCH_FAISS_ERROR
  CATCH_JSON_ERROR
}

IndexBuilder& FaissHnswIndexBuilder::Flush() {
  if (build_storage_ == nullptr) {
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
    if (graph_on_codes_) {
      BuildOnQuantizedStorage();
    } else {
      BuildStaged();
      build_storage_->FinishBuild();
      std::vector<idx_t>().swap(staged_ids_);
      if (quantized_storage_ != nullptr) {
        EncodeIntoQuantizedStorage();
      } else if (rabitq_) {
        EncodeIntoRaBitQStorage();
      }
    }
  }
  CATCH_FAISS_ERROR;
  return FaissIndexBuilder::Flush();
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
  } catch (...) {
    // The index owns the float rows again; the quantized storage stays ours.
    index_hnsw->storage = rows;
    throw;
  }
  TakeQuantizedStorage(n > 0);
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

void FaissHnswIndexBuilder::BuildOnQuantizedStorage() {
  auto [id_map, transform, index_hnsw] = faiss_util::UnpackHnswMutable(GetFaissIndex());
  HnswBuildStorage* rows = build_storage_;
  const idx_t n = rows->num_staged();
  T_CHECK(id_map == nullptr || static_cast<idx_t>(staged_ids_.size()) == n)
      << "rows of an index with custom row ids must be added with their row ids";
  float* x = rows->staged_data();
  if (normalize_rows_) faiss::fvec_renorm_L2(common_params_.dim, n, x);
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
      index_hnsw->add(n, x);
    }
  } catch (...) {
    index_hnsw->storage = rows;
    throw;
  }
  if (transform != nullptr) transform->ntotal = index_hnsw->ntotal;
  if (id_map != nullptr) {
    id_map->id_map.insert(id_map->id_map.end(), staged_ids_.begin(), staged_ids_.end());
    id_map->ntotal = index_hnsw->ntotal;
  }
  std::vector<idx_t>().swap(staged_ids_);
  TakeQuantizedStorage(n > 0);
  graph_broken_ = false;
}

void FaissHnswIndexBuilder::TakeQuantizedStorage(bool trained) {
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
  if (!graph_on_codes_ && flush_threshold_rows_ > 0 &&
      static_cast<size_t>(build_storage_->num_staged()) >= flush_threshold_rows_) {
    BuildStaged();
  }
}

// Builds the graph for the staged rows. The rows are added to the HNSW directly, below the IDMap
// and the L2Norm transform, whose bookkeeping is then brought up to date; the transform's copy is
// never made.
void FaissHnswIndexBuilder::BuildStaged() {
  const idx_t n = build_storage_->num_staged();
  if (n == 0) return;
  auto [id_map, transform, index_hnsw] = faiss_util::UnpackHnswMutable(GetFaissIndex());
  T_CHECK(id_map == nullptr || static_cast<idx_t>(staged_ids_.size()) == n)
      << "rows of an index with custom row ids must be added with their row ids";
  float* rows = build_storage_->staged_data();
  if (normalize_rows_) {
    // What faiss's NormalizationTransform does to the rows it adds, over the whole batch at once.
    faiss::fvec_renorm_L2(common_params_.dim, n, rows);
  }
  // faiss has advanced the storage and the HNSW's ntotal before it inserts the vertices, and none
  // of this can be undone, so a throw from here on leaves the index broken for good.
  graph_broken_ = true;
  index_hnsw->add(n, rows);
  if (transform != nullptr) transform->ntotal = index_hnsw->ntotal;
  if (id_map != nullptr) {
    id_map->id_map.insert(id_map->id_map.end(), staged_ids_.begin(), staged_ids_.end());
    id_map->ntotal = index_hnsw->ntotal;
  }
  graph_broken_ = false;
  staged_ids_.clear();
}

}  // namespace tenann
