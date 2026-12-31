# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

set(TENANN_SRC
    version.cc
    bench/evaluator.cc
    bench/range_search_evaluator.cc
    bench/topk_search_evaluator.cc
    builder/graph_build_info.cc
    builder/index_builder.cc
    builder/faiss_index_builder.cc
    builder/faiss_index_builder_with_buffer.cc
    builder/faiss_hnsw_index_builder.cc
    builder/faiss_ivf_pq_index_builder.cc
    builder/faiss_ivf_sq_index_builder.cc
    builder/faiss_ivf_rabitq_index_builder.cc
    common/logging.cc
    common/simd_info.cc
    factory/index_factory.cc
    factory/ann_searcher_factory.cc
    index/internal/metric_util.cc
    index/internal/sq8_fold.cc
    index/internal/sq_fold_kernels_arm.cc
    index/internal/sq_fold_kernels_x86.cc
    index/internal/hnsw_build_storage.cc
    index/internal/hnsw_quantizer.cc
    index/internal/mutable_hnsw_index.cc
    index/internal/rabitq_util.cc
    index/internal/pipnn/hnsw_pipnn_build.cc
    index/internal/pipnn/insert_layer.cc
    index/internal/pipnn/int8_rows.cc
    index/internal/pipnn/int8_rows_avx2.cc
    index/internal/pipnn/int8_rows_avx512.cc
    index/internal/pipnn/int8_rows_avx512bw.cc
    index/internal/pipnn/int8_rows_dotprod.cc
    index/internal/pipnn/partition.cc
    index/internal/pipnn/pipnn_graph.cc
    index/internal/block_cache_inverted_lists.cc
    index/internal/index_ivfpq.cc
    index/internal/ivf_read_util.cc
    index/internal/emeans.cc
    index/internal/ivf_training.cc
    index/internal/parallel_flat.cc
    index/index_ivfpq_writer.cc
    index/index_ivfpq_reader.cc
    index/index_ivf_rabitq_reader.cc
    index/index.cc
    index/default_index_cache.cc
    index/index_cache.cc
    index/index_reader.cc
    index/faiss_index_reader.cc
    index/index_writer.cc
    index/faiss_index_writer.cc
    searcher/id_filter.cc
    searcher/searcher.cc
    searcher/ann_searcher.cc
    searcher/faiss_hnsw_ann_searcher.cc
    searcher/faiss_ivf_pq_ann_searcher.cc
    searcher/faiss_ivf_sq_ann_searcher.cc
    searcher/faiss_ivf_rabitq_ann_searcher.cc
    searcher/internal/ivf_search_util.cc
    store/index_meta.cc
    store/lru_cache.cc
    util/runtime_profile.cc
    util/spinlock.cc
    util/threads.cc
)

# The coverage report leaves index/internal out (test/CMakeLists.txt). Counting there slows the
# kernels down many times over, most of all where several threads count in one place.
if(WITH_TESTS STREQUAL "ON")
  set(TENANN_INTERNAL_SRC ${TENANN_SRC})
  list(FILTER TENANN_INTERNAL_SRC INCLUDE REGEX "^index/internal/")
  set_source_files_properties(${TENANN_INTERNAL_SRC} PROPERTIES
    COMPILE_OPTIONS "-fno-profile-arcs;-fno-test-coverage")
endif()

# TenANN library target
add_library(tenann STATIC ${TENANN_SRC})

########################################################
# Thrid-party dependicies
########################################################

# fmt
add_library(fmt STATIC IMPORTED)
set_target_properties(fmt PROPERTIES IMPORTED_LOCATION ${TENANN_THIRDPARTY}/installed/lib64/libfmt.a)

# Two targets (faiss and faiss_avx2) will be imported
add_library(faiss STATIC IMPORTED)
set_target_properties(faiss PROPERTIES IMPORTED_LOCATION ${TENANN_THIRDPARTY}/installed/lib/libfaiss.a)

add_library(faiss_avx2 STATIC IMPORTED)
set_target_properties(faiss_avx2 PROPERTIES IMPORTED_LOCATION ${TENANN_THIRDPARTY}/installed/lib/libfaiss_avx2.a)

add_library(faiss_sve STATIC IMPORTED)
set_target_properties(faiss_sve PROPERTIES IMPORTED_LOCATION ${TENANN_THIRDPARTY}/installed/lib/libfaiss_sve.a)

# openblas
find_package(OpenBLAS REQUIRED PATHS "${TENANN_THIRDPARTY}/installed/lib/cmake/openblas")

# openmp
find_package(OpenMP REQUIRED)

set(WL_START_GROUP "-Wl,--start-group")
set(WL_END_GROUP "-Wl,--end-group")

# TenANN link options
set(TENANN_LINK_LIBS
    fmt
    faiss
    ${OpenBLAS_LIBRARIES}
    OpenMP::OpenMP_CXX
    -lm)

target_link_libraries(tenann
    ${WL_START_GROUP}
    ${TENANN_LINK_LIBS}
    ${WL_END_GROUP})

########################################################
# tenann_avx2
########################################################

add_library(tenann_avx2 STATIC ${TENANN_SRC})
if(NOT WITH_AVX2 STREQUAL "ON")
  set_target_properties(tenann_avx2 PROPERTIES EXCLUDE_FROM_ALL TRUE)
endif()

target_compile_options(tenann_avx2 PRIVATE ${FAISS_AVX2_CXX_FLAGS})

set(TENANN_AVX2_LINK_LIBS
    fmt
    faiss_avx2
    ${OpenBLAS_LIBRARIES}
    OpenMP::OpenMP_CXX
    -lm)

target_link_libraries(tenann_avx2
    ${WL_START_GROUP}
    ${TENANN_AVX2_LINK_LIBS}
    ${WL_END_GROUP})

########################################################
# tenann_sve (ARM64 SVE support)
########################################################

add_library(tenann_sve STATIC ${TENANN_SRC})
if(NOT WITH_SVE STREQUAL "ON")
  set_target_properties(tenann_sve PROPERTIES EXCLUDE_FROM_ALL TRUE)
endif()

target_compile_options(tenann_sve PRIVATE ${FAISS_SVE_CXX_FLAGS})

set(TENANN_SVE_LINK_LIBS
    fmt
    faiss_sve
    ${OpenBLAS_LIBRARIES}
    OpenMP::OpenMP_CXX
    -lm)

target_link_libraries(tenann_sve
    ${WL_START_GROUP}
    ${TENANN_SVE_LINK_LIBS}
    ${WL_END_GROUP})
