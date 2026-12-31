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

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "faiss/IndexIVF.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/impl/io.h"
#include "tenann/index/index_cache.h"
#include "tenann/index/index_reader.h"
#include "tenann/store/index_file_reader.h"

namespace tenann {

/// Reads an index with `read` from `file_reader`, or if that is null from the local file at `path`,
/// and adds the time it took to `stats`. With a file reader, the time inside its Read() counts as
/// reading and the rest as initializing. With a local file, what `read` stores in `init_ns` counts
/// as initializing and the rest as reading.
IndexRef ReadIndexWith(
    const std::string& path, const IndexFileReaderPtr& file_reader, IndexType index_type,
    IndexReadTimingStats* stats,
    const std::function<std::unique_ptr<faiss::Index>(faiss::IOReader* f, int64_t* init_ns)>& read);

/// Reads an IndexPreTransform, after its fourcc "IxPT", up to the index it holds.
std::unique_ptr<faiss::IndexPreTransform> ReadTransformChain(faiss::IOReader* f);

/// Gives `ivf` the inverted lists that come next in the file. None is read here: each is loaded
/// into the cache when a search first needs it.
void OpenInvertedListsThroughCache(faiss::IndexIVF* ivf, faiss::IOReader* f,
                                   IndexCache* index_cache, const IndexFileReaderPtr& file_reader);

}  // namespace tenann
