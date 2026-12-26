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

#pragma once

namespace tenann {

/// Makes one allocation of the test program fail, to see how code ends without memory.
///
/// The test programs replace the global operator new (alloc_failure_injector.cc). While armed, it
/// counts the allocations of every thread and fails the k-th once: operator new throws
/// std::bad_alloc, its nothrow form returns null. Disarmed, as it is outside the tests that use
/// it, allocation is malloc and nothing else.
class AllocFailureInjector {
 public:
  /// Counts from 0 again; the k-th allocation from now fails. k <= 0 only counts.
  static void Arm(long k);
  /// Stops counting and failing; returns the allocations counted since Arm().
  static long Disarm();
  /// Whether an allocation was failed since Arm().
  static bool fired();
};

}  // namespace tenann
