// SPDX-License-Identifier: Apache-2.0
// Test only. Compare every pair of halves on the card, including the
// unused tail. A whole sweep would otherwise return over half a TB.
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int Rows = 4096, Picks = 6, H = 5120 / 2, M = 576 / 2;
using Pair = uint32_t;

__global__ void fill(int rows, const Pair* x, const int* ids, Pair* hidden, int* picks,
                     uint16_t* order, Pair* mid, Pair* out) {
  const int r = blockIdx.x, t = threadIdx.x;
  if (r < rows) {
    const int from = (211 * r + rows) % Rows;
    for (int i = t; i < H; i += blockDim.x) hidden[r * H + i] = x[from * H + i];
    if (t < Picks) picks[r * Picks + t] = ids[from * Picks + t];
  }
  if (!t) order[r] = UINT16_MAX;
  for (int i = t; i < H; i += blockDim.x) out[r * H + i] = UINT32_MAX;
  for (int i = t; i < M; i += blockDim.x) mid[r * M + i] = UINT32_MAX;
}

__global__ void compare(int rows, const Pair* want, const Pair* inner, const uint16_t* order,
                        const Pair* mid, const Pair* out, unsigned* bad) {
  const int r = blockIdx.x, t = threadIdx.x;
  const bool live = r < rows * Picks;
  const int route = order[r];
  if (live ? route >= rows * Picks : route != UINT16_MAX) {
    if (!t) atomicMin(bad, unsigned(r));
    return;
  }
  // Output is in the order of the input. The middle follows the plan.
  const int which = live ? ((r / Picks * 211 + rows) % Rows) * Picks + r % Picks : 0;
  const int source = live ? ((route / Picks * 211 + rows) % Rows) * Picks + route % Picks : 0;
  bool different = false;
  for (int i = t; i < H; i += blockDim.x)
    different |= out[r * H + i] != (live ? want[which * H + i] : UINT32_MAX);
  for (int i = t; i < M; i += blockDim.x)
    different |= mid[r * M + i] != (live ? inner[source * M + i] : UINT32_MAX);
  if (different) atomicMin(bad, unsigned(r));
}
}  // namespace

extern "C" int sweep_fill(cudaStream_t stream, int rows, const Pair* x, const int* ids, Pair* hidden,
                          int* picks, uint16_t* order, Pair* mid, Pair* out) {
  fill<<<Rows * Picks, 256, 0, stream>>>(rows, x, ids, hidden, picks, order, mid, out);
  return cudaGetLastError();
}

extern "C" int sweep_compare(cudaStream_t stream, int rows, const Pair* want, const Pair* inner,
                             const uint16_t* order, const Pair* mid, const Pair* out, unsigned* bad) {
  compare<<<Rows * Picks, 256, 0, stream>>>(rows, want, inner, order, mid, out, bad);
  return cudaGetLastError();
}
