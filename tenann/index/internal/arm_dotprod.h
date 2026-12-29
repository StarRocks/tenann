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

#if defined(__aarch64__)

#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#endif

// Marks a function that uses the byte dot products (sdot, udot) of Armv8.2, which the oldest arm64
// CPUs lack: call it only where CpuHasDotprod(). tenann is built for armv8-a, so that one package
// runs on all of them, or for armv8-a+sve. NEON intrinsics are only inlined into a function that
// has every feature the file is built with, so the SVE build has to name SVE here too.
#if defined(__ARM_FEATURE_DOTPROD)
#define TENANN_ARM_DOTPROD
#elif defined(__ARM_FEATURE_SVE)
#define TENANN_ARM_DOTPROD __attribute__((target("arch=armv8.2-a+sve+dotprod")))
#else
#define TENANN_ARM_DOTPROD __attribute__((target("arch=armv8.2-a+dotprod")))
#endif

namespace tenann {

inline bool CpuHasDotprod() {
#if defined(__ARM_FEATURE_DOTPROD)
  return true;
#elif defined(__linux__)
  constexpr unsigned long kAsimdDp = 1ul << 20;  // HWCAP_ASIMDDP, which old kernel headers lack
  return (getauxval(AT_HWCAP) & kAsimdDp) != 0;
#else
  return false;
#endif
}

}  // namespace tenann

#endif  // __aarch64__
