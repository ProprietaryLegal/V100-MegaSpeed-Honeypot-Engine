// SPDX-License-Identifier: Apache-2.0
// Caps the scores of whole rows and finds the best word of each. A row is cut into slices, a block each; the blocks
// leave their best and wait for each other, then the first block of a row picks among them.
#include "../common/door.hpp"
#include "../common/warp.cuh"
#include "../include/head_doors.h"

#include <cooperative_groups.h>

#include <algorithm>

namespace honeypot {
namespace {

constexpr int Threads = 512;
constexpr int Blocks = 160;     // two on each of the V100's 80 processors
constexpr int Worthwhile = 4;   // eights for each thread, below which more blocks bring nothing
constexpr uint32_t None = 0xfc00u;  // -inf as a half

// A rank and, below it, the column upside down: of two the larger is the better one, and among equals the lower column.
using Best = unsigned long long;

struct Capped {
  uint4* scores;
  Best* found;
  int* best;
  int eights, slice, words;  // eights of a row and of a slice of it
  float cap, by;
};

// Halves in their order as whole numbers; both zeros are one, and what is no number (a positive NaN, the only kind the
// card makes) stands above all.
__device__ __forceinline__ uint32_t rank(uint32_t bits) { return bits & 0x8000u ? 0x10000u - bits : 0x8000u + bits; }
constexpr uint32_t Infinite = 0x8000u + 0x7c00u;

__global__ __launch_bounds__(Threads, 2) void capped_kernel(Capped a) {
  __shared__ Best room[Threads / 32];
  const int t = threadIdx.x, lane = t & 31, row = blockIdx.y;
  uint4* scores = a.scores + size_t(row) * a.eights;
  const int end = min(a.eights, int(blockIdx.x + 1) * a.slice);
  uint32_t top = 0;
  int column = 0;
  const auto cap = [&](uint32_t pair, int first) {
    const float2 x = as_floats(pair);
    uint32_t bits = as_bits(__floats2half2_rn(tanhf(x.x * a.by) * a.cap, tanhf(x.y * a.by) * a.cap));
    if (first >= a.words) bits = None << 16 | None;
    else if (first + 1 >= a.words) bits = None << 16 | (bits & 0xffffu);
    if (const uint32_t r = rank(bits & 0xffffu); r > top) top = r, column = first;
    if (const uint32_t r = rank(bits >> 16); r > top) top = r, column = first + 1;
    return bits;
  };
  for (int i = blockIdx.x * a.slice + t; i < end; i += Threads) {
    uint4 x = scores[i];
    x.x = cap(x.x, i * 8);
    x.y = cap(x.y, i * 8 + 2);
    x.z = cap(x.z, i * 8 + 4);
    x.w = cap(x.w, i * 8 + 6);
    scores[i] = x;
  }
  Best mine = Best(top) << 32 | uint32_t(~column);
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) mine = max(mine, __shfl_xor_sync(~0u, mine, mask));
  if (!lane) room[t >> 5] = mine;
  __syncthreads();
  Best* found = a.found + row * gridDim.x;
  if (t == 0) {
#pragma unroll
    for (int i = 0; i < Threads / 32; ++i) mine = max(mine, room[i]);
    found[blockIdx.x] = mine;
  }
  cooperative_groups::this_grid().sync();
  if (blockIdx.x == 0 && t == 0) {
    for (unsigned i = 1; i < gridDim.x; ++i) mine = max(mine, __ldcg(found + i));
    a.best[row] = uint32_t(mine >> 32) > Infinite ? -1 : int(~uint32_t(mine));
  }
}

const Kernels kernels(capped_kernel);

}  // namespace
}  // namespace honeypot

using namespace honeypot;

int32_t head_capped(const head_capped_t* d, void* queue) {
  constexpr char Door[] = "head_capped";
  if (d->columns % 8) return refuse(Door, "columns are no multiple of 8");
  if (d->words > d->columns) return refuse(Door, "there are more words than columns");
  if (!(d->cap > 0.f)) return refuse(Door, "the cap is not above zero");
  const int eights = d->columns / 8, worthwhile = Threads * Worthwhile;
  const int slices = std::clamp((eights + worthwhile - 1) / worthwhile, 1, Blocks / d->rows);
  const Capped a{static_cast<uint4*>(d->scores), static_cast<Best*>(d->found), static_cast<int*>(d->best),
                 eights, (eights + slices - 1) / slices, d->words, d->cap, 1.f / d->cap};
  return launch_together(Door, capped_kernel, dim3(slices, d->rows), Threads, a, queue);
}
