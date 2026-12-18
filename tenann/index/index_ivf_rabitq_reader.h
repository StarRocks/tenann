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

#pragma once

#include "tenann/index/faiss_index_reader.h"

namespace tenann {

/// Reads an IVF-RaBitQ index. The whole file is read as FaissIndexReader reads any faiss index;
/// with `cache_index_block`, only the header, the transform chain and the coarse centroids are
/// read, and each inverted list is loaded into the block cache when a search first probes it.
class IndexIvfRaBitQReader final : public FaissIndexReader {
 public:
  explicit IndexIvfRaBitQReader(const IndexMeta& meta) : FaissIndexReader(meta) {}
  ~IndexIvfRaBitQReader() override;

  T_FORBID_COPY_AND_ASSIGN(IndexIvfRaBitQReader);
  T_FORBID_MOVE(IndexIvfRaBitQReader);

  IndexRef ReadIndexFile(const std::string& path) override;
};

}  // namespace tenann
