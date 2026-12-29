// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>

namespace {
constexpr int Rows = 6, Cards = 4, Top = 512, Stripe = Top / Cards, Room = 1024;

struct Mail {
  unsigned count[Cards][Rows];     // places + 1, zero until posted
  uint2 place[Cards][Rows][Room];  // place + 1, score's order + 65536
};

__device__ __forceinline__ int owned(int n, int card) {
  return n / Top * Stripe + min(max(n % Top - card * Stripe, 0), Stripe);
}

// The six-row sender sends every place that fits. Only a larger share can be cut
// to its best 512 and the rest of their bin, up to the mailbox limit.
__device__ __forceinline__ bool valid_count(unsigned count, int n, int card) {
  const int share = owned(n, card);
  return share <= Room ? count == unsigned(share + 1) : count >= Top + 1 && count <= Room + 1;
}
}  // namespace
