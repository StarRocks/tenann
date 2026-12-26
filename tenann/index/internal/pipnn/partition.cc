// Copyright 2021-present StarRocks, Inc. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Derived from faiss/impl/pipnn/Partition.cpp (randomized ball carving), with the rows compared as
// 8-bit codes and squared L2 only:
//
// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of the faiss source tree.

#include "tenann/index/internal/pipnn/partition.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <memory>
#include <utility>

#include "faiss/utils/random.h"
#include "tenann/index/internal/pipnn/omp_guard.h"

namespace tenann {
namespace pipnn {

uint64_t MixSeed(uint64_t a, uint64_t b) {
  return faiss::SplitMix64RandomGenerator(int64_t(a ^ (b + (a << 6) + (a >> 2)))).next();
}

namespace {

/// Rows per work item of a split. Changing it changes nothing but the load balance.
constexpr size_t kStripe = 1024;
/// Positions per counting-sort block.
constexpr size_t kScatterBlock = 65536;
/// Rows (counted once per group they are in) whose groups are split side by side. It bounds memory,
/// 18 bytes for each of them (the 3 centers a row goes to and its place under each), and changes
/// nothing else.
constexpr size_t kWaveBudget = size_t(1) << 22;
/// Groups at this depth are cut into slices by row id instead of being split.
constexpr int kMaxDepth = 32;
/// Above any center index, so the merge-order seed never equals a child's.
constexpr uint64_t kMergeShuffleIndex = uint64_t(1) << 33;

constexpr size_t kNoSplit = std::numeric_limits<size_t>::max();

/// `ids` is sorted and owned by a LevelStorage (or the root list).
struct Node {
  const int32_t* ids;
  size_t size;
  uint64_t seed;
  int depth;
};

/// Owns the id lists of every node of one level.
struct LevelStorage {
  std::unique_ptr<int32_t[]> child_ids;
  std::vector<std::vector<int32_t>> merge_pools;
};

/// Inputs and stats shared by every level of one partition.
struct LevelContext {
  const Rows8& rows;
  const Int8Kernels& kernels;
  int top_fanout;
  int threads;
  const BlockVisitor& on_block;
  PartitionStats& stats;

  int FanoutAt(int depth) const { return depth == 0 ? top_fanout : depth == 1 ? kSecondFanout : 1; }
};

/// A block (split == kNoSplit) or kStripe rows of a split node from `begin`.
struct WorkItem {
  size_t node;
  size_t split;
  size_t begin;
};

struct SplitInfo {
  size_t node = 0;
  std::vector<int32_t> centers;  // ascending ids
  int fanout = 0;
  size_t offset = 0;  // start in the level assignment / child-id buffers
  size_t n_blocks = 0;
  size_t count_offset = 0;        // start in the level count buffer
  std::vector<size_t> child_off;  // |centers| + 1 offsets into the child-id buffer
};

struct LevelPlan {
  std::vector<WorkItem> items;
  std::vector<SplitInfo> splits;
  size_t n_instances = 0;  // (row, chosen center) pairs of all splits
  size_t n_counts = 0;     // entries of the count buffer
};

/// Next-level nodes of one split. Merged groups have ids == nullptr until CollectChildren points
/// them into their pool.
struct SplitOutput {
  std::vector<Node> nodes;
  std::vector<size_t> pool_offsets;
  std::vector<int32_t> pool;
};

/// min(max(ceil(kCenterFraction * size), 4 * fanout), kMaxCenters, size)
size_t CenterCount(size_t size, int fanout) {
  const size_t by_fraction = static_cast<size_t>(std::ceil(double(kCenterFraction) * double(size)));
  const size_t count = std::min(std::max(by_fraction, size_t(4) * size_t(fanout)), kMaxCenters);
  return std::min(count, size);
}

/// k distinct positions of [0, N), ascending (Floyd's algorithm).
void SamplePositions(size_t N, size_t k, uint64_t seed, std::vector<size_t>* out) {
  out->clear();
  out->reserve(k);
  faiss::SplitMix64RandomGenerator rng(static_cast<int64_t>(seed));
  for (size_t j = N - k; j < N; j++) {
    const size_t t = static_cast<size_t>(rng.next() % (static_cast<uint64_t>(j) + 1));
    auto it = std::lower_bound(out->begin(), out->end(), t);
    if (it != out->end() && *it == t) {
      out->push_back(j);  // every sampled position is < j
    } else {
      out->insert(it, t);
    }
  }
}

void PushSlices(const Node& child, SplitOutput* out) {
  for (size_t o = 0; o < child.size; o += kMaxBlockRows) {
    out->nodes.push_back(
        Node{child.ids + o, std::min(kMaxBlockRows, child.size - o), child.seed, child.depth});
  }
}

// Nodes that fit a block become one work item; larger ones get their centers and one item per
// stripe.
LevelPlan PlanLevel(const LevelContext& ctx, const std::vector<Node>& nodes) {
  size_t n_items = 0, n_splits = 0;
  for (const Node& nd : nodes) {
    if (nd.size <= kMaxBlockRows) {
      n_items++;
    } else {
      n_items += (nd.size + kStripe - 1) / kStripe;
      n_splits++;
    }
  }
  LevelPlan plan;
  plan.splits.reserve(n_splits);
  plan.items.reserve(n_items);
  std::vector<size_t> positions;
  for (size_t i = 0; i < nodes.size(); i++) {
    const Node& nd = nodes[i];
    if (nd.size <= kMaxBlockRows) {
      ctx.stats.blocks++;
      ctx.stats.block_rows += nd.size;
      plan.items.push_back(WorkItem{i, kNoSplit, 0});
      continue;
    }
    SplitInfo sp;
    sp.node = i;
    const size_t n_centers = CenterCount(nd.size, ctx.FanoutAt(nd.depth));
    SamplePositions(nd.size, n_centers, nd.seed, &positions);
    sp.centers.resize(n_centers);
    for (size_t c = 0; c < n_centers; c++) sp.centers[c] = nd.ids[positions[c]];
    // A row joins a quarter of the centers at most, the share their number is sized for: with
    // more, the groups approach the node itself and are cut into slices instead of split.
    sp.fanout = std::min(ctx.FanoutAt(nd.depth), std::max(1, static_cast<int>(n_centers / 4)));
    sp.offset = plan.n_instances;
    plan.n_instances += nd.size * sp.fanout;
    sp.n_blocks = (nd.size + kScatterBlock - 1) / kScatterBlock;
    sp.count_offset = plan.n_counts;
    plan.n_counts += sp.n_blocks * n_centers;
    for (size_t b = 0; b < nd.size; b += kStripe)
      plan.items.push_back(WorkItem{i, plan.splits.size(), b});
    plan.splits.push_back(std::move(sp));
  }
  return plan;
}

// Runs the work items: visits the blocks, and returns each row's `fanout` nearest centers for the
// splits.
std::unique_ptr<uint16_t[]> VisitBlocksAndAssignCenters(const LevelContext& ctx,
                                                        const std::vector<Node>& nodes,
                                                        const LevelPlan& plan) {
  std::unique_ptr<uint16_t[]> assign(new uint16_t[plan.n_instances]);
  OmpGuard guard;
#pragma omp parallel num_threads(ctx.threads)
  {
    // One thread packs the centers of a split once for the consecutive stripes it gets.
    std::unique_ptr<Centers8> centers;
    std::unique_ptr<Scratch> scratch;
    size_t packed_split = kNoSplit;
#pragma omp for schedule(dynamic)
    for (int64_t i = 0; i < static_cast<int64_t>(plan.items.size()); i++) {
      guard.Run([&] {
        const WorkItem& item = plan.items[i];
        const Node& nd = nodes[item.node];
        if (item.split == kNoSplit) {
          ctx.on_block(nd.ids, nd.size, omp_get_thread_num());
          return;
        }
        const SplitInfo& sp = plan.splits[item.split];
        if (centers == nullptr) {
          centers = std::make_unique<Centers8>();
          scratch = std::make_unique<Scratch>();
        }
        if (packed_split != item.split) {
          ctx.kernels.pack_centers(ctx.rows, sp.centers.data(), sp.centers.size(), centers.get());
          packed_split = item.split;
        }
        const size_t S = std::min(kStripe, nd.size - item.begin);
        ctx.kernels.assign_centers(ctx.rows, nd.ids + item.begin, S, *centers, sp.fanout,
                                   scratch.get(),
                                   assign.get() + sp.offset + item.begin * sp.fanout);
      });
    }
  }
  guard.Rethrow();
  return assign;
}

// Counting sort per (split, block): count, prefix sums in (center, block) order, scatter. Every
// child comes out in parent order, so its ids are sorted. Fills child_off and returns the child
// ids, owned by next_storage.
const int32_t* ScatterChildren(const LevelContext& ctx, const std::vector<Node>& nodes,
                               LevelPlan* plan, const uint16_t* assign,
                               LevelStorage* next_storage) {
  std::vector<SplitInfo>& splits = plan->splits;
  std::vector<std::pair<size_t, size_t>> blocks;
  for (size_t s = 0; s < splits.size(); s++) {
    for (size_t b = 0; b < splits[s].n_blocks; b++) blocks.emplace_back(s, b);
  }
  std::unique_ptr<size_t[]> counts(new size_t[plan->n_counts]);
#pragma omp parallel for schedule(dynamic) num_threads(ctx.threads)
  for (int64_t i = 0; i < static_cast<int64_t>(blocks.size()); i++) {
    const SplitInfo& sp = splits[blocks[i].first];
    const size_t b = blocks[i].second;
    const Node& nd = nodes[sp.node];
    const size_t L = sp.centers.size();
    size_t* cnt = counts.get() + sp.count_offset + b * L;
    std::fill(cnt, cnt + L, 0);
    const uint16_t* a = assign + sp.offset;
    const size_t end = std::min(nd.size, (b + 1) * kScatterBlock);
    for (size_t pos = b * kScatterBlock; pos < end; pos++) {
      for (int j = 0; j < sp.fanout; j++) cnt[a[pos * sp.fanout + j]]++;
    }
  }
  for (SplitInfo& sp : splits) {
    const size_t L = sp.centers.size();
    sp.child_off.resize(L + 1);
    size_t running = sp.offset;
    for (size_t l = 0; l < L; l++) {
      sp.child_off[l] = running;
      for (size_t b = 0; b < sp.n_blocks; b++) {
        size_t& c = counts[sp.count_offset + b * L + l];
        const size_t block_count = c;
        c = running;
        running += block_count;
      }
    }
    sp.child_off[L] = running;
  }
  next_storage->child_ids.reset(new int32_t[plan->n_instances]);
  int32_t* child_ids = next_storage->child_ids.get();
#pragma omp parallel for schedule(dynamic) num_threads(ctx.threads)
  for (int64_t i = 0; i < static_cast<int64_t>(blocks.size()); i++) {
    const SplitInfo& sp = splits[blocks[i].first];
    const size_t b = blocks[i].second;
    const Node& nd = nodes[sp.node];
    size_t* cursor = counts.get() + sp.count_offset + b * sp.centers.size();
    const uint16_t* a = assign + sp.offset;
    const size_t end = std::min(nd.size, (b + 1) * kScatterBlock);
    for (size_t pos = b * kScatterBlock; pos < end; pos++) {
      for (int j = 0; j < sp.fanout; j++) child_ids[cursor[a[pos * sp.fanout + j]]++] = nd.ids[pos];
    }
  }
  return child_ids;
}

// Child rules, in order: below kMinBlockRows it is merged with other small ones in a seeded random
// order; up to kMaxBlockRows it is a block; at kMaxDepth, or when it kept all rows of its parent,
// it is sliced; else it is split.
void ClassifyChildren(const Node& nd, const SplitInfo& sp, const int32_t* child_ids,
                      SplitOutput* out) {
  const int child_depth = nd.depth + 1;
  std::vector<uint32_t> small_children;
  for (size_t l = 0; l < sp.centers.size(); l++) {
    const Node child{child_ids + sp.child_off[l], sp.child_off[l + 1] - sp.child_off[l],
                     MixSeed(nd.seed, l), child_depth};
    if (child.size < kMinBlockRows) {
      small_children.push_back(static_cast<uint32_t>(l));
    } else if (child.size <= kMaxBlockRows) {
      out->nodes.push_back(child);
    } else if (child_depth >= kMaxDepth || child.size == nd.size) {
      PushSlices(child, out);
    } else {
      out->nodes.push_back(child);
    }
  }

  std::vector<int> merge_order(small_children.size());
  faiss::rand_perm_splitmix64(merge_order.data(), merge_order.size(),
                              static_cast<int64_t>(MixSeed(nd.seed, kMergeShuffleIndex)));
  std::vector<int32_t> group;
  auto close_group = [&]() {
    std::sort(group.begin(), group.end());
    group.erase(std::unique(group.begin(), group.end()), group.end());
    out->pool_offsets.push_back(out->pool.size());
    out->pool.insert(out->pool.end(), group.begin(), group.end());
    // At most a block of rows, so its seed is never used.
    out->nodes.push_back(Node{nullptr, group.size(), 0, child_depth});
    group.clear();
  };
  for (int i : merge_order) {
    const uint32_t l = small_children[i];
    const int32_t* c = child_ids + sp.child_off[l];
    const size_t size = sp.child_off[l + 1] - sp.child_off[l];
    if (!group.empty() && group.size() + size > kMaxBlockRows) close_group();
    group.insert(group.end(), c, c + size);
  }
  if (!group.empty()) close_group();
}

void CollectChildren(const LevelContext& ctx, const std::vector<Node>& nodes,
                     const std::vector<SplitInfo>& splits, const int32_t* child_ids,
                     std::vector<Node>* next, LevelStorage* next_storage) {
  std::vector<SplitOutput> outputs(splits.size());
  OmpGuard guard;
#pragma omp parallel for schedule(dynamic) num_threads(ctx.threads)
  for (int64_t s = 0; s < static_cast<int64_t>(splits.size()); s++) {
    guard.Run([&] { ClassifyChildren(nodes[splits[s].node], splits[s], child_ids, &outputs[s]); });
  }
  guard.Rethrow();
  size_t n_next = next->size();
  for (const SplitOutput& out : outputs) n_next += out.nodes.size();
  next->reserve(n_next);
  next_storage->merge_pools.reserve(outputs.size());
  for (SplitOutput& out : outputs) {
    next_storage->merge_pools.push_back(std::move(out.pool));
    const int32_t* pool = next_storage->merge_pools.back().data();
    size_t k = 0;
    for (Node& child : out.nodes) {
      if (child.ids == nullptr) child.ids = pool + out.pool_offsets[k++];
    }
    next->insert(next->end(), out.nodes.begin(), out.nodes.end());
    std::vector<Node>().swap(out.nodes);
    std::vector<size_t>().swap(out.pool_offsets);
  }
}

// One level: blocks are visited, larger nodes are split into the nodes of the next level.
void RunLevel(const LevelContext& ctx, const std::vector<Node>& nodes, std::vector<Node>* next,
              LevelStorage* next_storage) {
  LevelPlan plan = PlanLevel(ctx, nodes);
  const std::unique_ptr<uint16_t[]> assign = VisitBlocksAndAssignCenters(ctx, nodes, plan);
  if (plan.splits.empty()) return;
  const int32_t* child_ids = ScatterChildren(ctx, nodes, &plan, assign.get(), next_storage);
  CollectChildren(ctx, nodes, plan.splits, child_ids, next, next_storage);
}

}  // namespace

void PartitionIntoBlocks(const Rows8& rows, const Int8Kernels& kernels,
                         const std::vector<int32_t>& ids, int top_fanout, uint64_t seed,
                         int threads, const BlockVisitor& on_block, PartitionStats* stats) {
  PartitionStats st;
  const LevelContext ctx{rows, kernels, top_fanout, threads, on_block, st};
  const size_t n = ids.empty() ? rows.n : ids.size();
  if (n > 0) {
    std::unique_ptr<int32_t[]> root_ids(new int32_t[n]);
    for (size_t i = 0; i < n; i++) root_ids[i] = ids.empty() ? static_cast<int32_t>(i) : ids[i];
    std::vector<Node> root_children;
    LevelStorage root_storage;
    RunLevel(ctx, {Node{root_ids.get(), n, seed, 0}}, &root_children, &root_storage);
    root_ids.reset();

    // The first-level groups go down in waves of at most kWaveBudget rows.
    size_t w0 = 0;
    while (w0 < root_children.size()) {
      size_t w1 = w0, load = 0;
      while (w1 < root_children.size() &&
             (w1 == w0 || load + root_children[w1].size <= kWaveBudget)) {
        load += root_children[w1].size;
        w1++;
      }
      std::vector<Node> nodes(root_children.begin() + w0, root_children.begin() + w1);
      std::unique_ptr<LevelStorage> level_storage;
      while (!nodes.empty()) {
        std::vector<Node> next;
        auto next_storage = std::make_unique<LevelStorage>();
        RunLevel(ctx, nodes, &next, next_storage.get());
        nodes = std::move(next);
        level_storage = std::move(next_storage);  // frees the parent lists
      }
      w0 = w1;
    }
  }
  if (stats != nullptr) *stats = st;
}

}  // namespace pipnn
}  // namespace tenann
