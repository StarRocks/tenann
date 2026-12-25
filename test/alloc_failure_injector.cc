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

#include "test/alloc_failure_injector.h"

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <new>

namespace {

std::atomic<bool> g_armed{false};
std::atomic<bool> g_fired{false};
std::atomic<long> g_count{0};
std::atomic<long> g_fail_at{0};

// Whether this allocation is the one to fail.
bool FailNow() {
  if (!g_armed.load(std::memory_order_relaxed)) return false;
  if (g_count.fetch_add(1, std::memory_order_relaxed) + 1 !=
      g_fail_at.load(std::memory_order_relaxed)) {
    return false;
  }
  g_fired.store(true);
  return true;
}

void* Allocate(size_t size, size_t alignment) {
  void* p = nullptr;
  if (alignment <= alignof(std::max_align_t)) {
    p = malloc(size != 0 ? size : 1);
  } else if (posix_memalign(&p, alignment, size != 0 ? size : 1) != 0) {
    p = nullptr;
  }
  return p;
}

void* AllocateOrThrow(size_t size, size_t alignment) {
  void* p = FailNow() ? nullptr : Allocate(size, alignment);
  if (p == nullptr) throw std::bad_alloc();
  return p;
}

}  // namespace

namespace tenann {

void AllocFailureInjector::Arm(long k) {
  g_count.store(0);
  g_fired.store(false);
  g_fail_at.store(k);
  g_armed.store(true);
}

long AllocFailureInjector::Disarm() {
  g_armed.store(false);
  return g_count.load();
}

bool AllocFailureInjector::fired() { return g_fired.load(); }

}  // namespace tenann

// Every form the standard library and the code under test use. Memory comes from malloc in all of
// them, so the deallocation functions below, and the default ones, pair with any of them.
void* operator new(size_t size) { return AllocateOrThrow(size, 1); }
void* operator new[](size_t size) { return AllocateOrThrow(size, 1); }
void* operator new(size_t size, std::align_val_t alignment) {
  return AllocateOrThrow(size, static_cast<size_t>(alignment));
}
void* operator new[](size_t size, std::align_val_t alignment) {
  return AllocateOrThrow(size, static_cast<size_t>(alignment));
}
void* operator new(size_t size, const std::nothrow_t&) noexcept {
  return FailNow() ? nullptr : Allocate(size, 1);
}
void* operator new[](size_t size, const std::nothrow_t&) noexcept {
  return FailNow() ? nullptr : Allocate(size, 1);
}
void operator delete(void* p) noexcept { free(p); }
void operator delete[](void* p) noexcept { free(p); }
void operator delete(void* p, size_t) noexcept { free(p); }
void operator delete[](void* p, size_t) noexcept { free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free(p); }
void operator delete(void* p, size_t, std::align_val_t) noexcept { free(p); }
void operator delete[](void* p, size_t, std::align_val_t) noexcept { free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { free(p); }
