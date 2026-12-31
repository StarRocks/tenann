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

set(TENANN_TEST_SRC
    tenann_test.cc
    alloc_failure_injector.cc
    faiss_test_base.cc
    builder/test_faiss_index_builder.cc
    builder/test_faiss_hnsw_index_builder.cc
    builder/test_faiss_hnsw_pipnn_builder.cc
    builder/test_faiss_hnsw_quantized_builder.cc
    builder/test_hnsw_build_storage.cc
    builder/test_failed_build.cc
    builder/test_faiss_ivf_pq_index_builder.cc
    builder/test_faiss_ivf_sq_index_builder.cc
    builder/test_ivf_centroid_training.cc
    index/test_index.cc
    index/test_index_ivfpq.cc
    index/test_emeans.cc
    index/test_parallel_flat.cc
    index/test_hnsw_quantizer_params.cc
    index/test_hnsw_factory_string.cc
    index/test_ivf_sq_params.cc
    index/test_rabitq_rotation.cc
    index/test_hnsw_rabitq.cc
    index/test_ivf_rabitq.cc
    index/test_ivfpq_pq8_simd.cc
    index/test_sq8_fold.cc
    index/test_pipnn_hnsw_build.cc
    index/test_pipnn_int8_rows.cc
    common/test_logging.cc
    common/test_simd_info.cc
    searcher/test_faiss_hnsw_ann_searcher.cc
    searcher/test_faiss_ivf_pq_ann_searcher.cc
    searcher/test_faiss_ivf_sq_ann_searcher.cc
    searcher/test_ivf_pq_range_search.cc
    searcher/test_range_search.cc
    store/test_index_meta.cc
    store/test_lru_cache.cc
    store/test_index_file_reader.cc
    store/test_zero_copy_index_read.cc
    store/test_reader_supplied_memory.cc
    store/test_index_file_writer.cc
    searcher/test_file_reader_search.cc
    thirdparty/test_fmt.cc
    thirdparty/test_faiss_pq_train.cc
    thirdparty/test_faiss_rabitq.cc
    util/test_runtime_profile.cc
    util/test_bruteforce_search.cc
    util/test_distance_util.cc
)

# Nor does the coverage report show the tests themselves.
set_source_files_properties(${TENANN_TEST_SRC} PROPERTIES
  COMPILE_OPTIONS "-fno-profile-arcs;-fno-test-coverage")

add_executable(tenann_test ${TENANN_TEST_SRC})

add_executable(tenann_test_avx2 ${TENANN_TEST_SRC})
if(NOT WITH_AVX2 STREQUAL "ON")
  set_target_properties(tenann_test_avx2 PROPERTIES EXCLUDE_FROM_ALL TRUE)
endif()

target_compile_options(tenann_test_avx2 PRIVATE ${FAISS_AVX2_CXX_FLAGS})
target_link_libraries(tenann_test_avx2 tenann_avx2 GTest::gtest ${TENANN_AVX2_LINK_LIBS})

add_executable(tenann_test_sve ${TENANN_TEST_SRC})
if(NOT WITH_SVE STREQUAL "ON")
  set_target_properties(tenann_test_sve PROPERTIES EXCLUDE_FROM_ALL TRUE)
endif()

target_compile_options(tenann_test_sve PRIVATE ${FAISS_SVE_CXX_FLAGS})
target_link_libraries(tenann_test_sve tenann_sve GTest::gtest ${TENANN_SVE_LINK_LIBS})

# add gtest lib
set(GTest_DIR "${TENANN_THIRDPARTY}/installed/lib/cmake/GTest" CACHE PATH "gtest search path")
find_package(GTest REQUIRED)

target_link_libraries(tenann_test PRIVATE tenann GTest::gtest)
include(GoogleTest)

# add tenann_test to ctest, log path: build_Release/Testing/Temporary/LastTest.log
gtest_discover_tests(tenann_test)
if(WITH_AVX2 STREQUAL "ON")
  gtest_discover_tests(tenann_test_avx2 TEST_SUFFIX _avx2)
endif()
if(WITH_SVE STREQUAL "ON")
  gtest_discover_tests(tenann_test_sve TEST_SUFFIX _sve)
endif()

add_custom_target(coverage
  COMMAND lcov --capture --directory . --output-file coverage.info
  COMMAND lcov --extract coverage.info '*/tenann/tenann/*' --output-file coverage.info
  COMMAND lcov --remove coverage.info '*/tenann/tenann/common*' --output-file coverage.info
  COMMAND lcov --remove coverage.info '*/tenann/tenann/util*' --output-file coverage.info
  COMMAND lcov --remove coverage.info '*/tenann/tenann/index/internal*' --output-file coverage.info
  COMMAND lcov --list coverage.info
  COMMAND genhtml coverage.info --output-directory coverage_html --rc genhtml_hi_limit=50 --rc genhtml_med_limit=30
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
  COMMENT "Generating code coverage report")
