// SPDX-License-Identifier: Apache-2.0
#include <math_constants.h>
#include "../state/rows.cuh"
#include "../include/head_doors.h"

namespace {
using namespace honeypot::rows;

struct Offer {
  float score;
  unsigned id;
};

__device__ Offer better(Offer x, Offer y) {
  if (x.id == UINT_MAX || y.id == UINT_MAX) return {0.f, UINT_MAX};
  return y.score > x.score || (y.score == x.score && y.id < x.id) ? y : x;
}

// A target round can ask about scattered rows. Gather them once per group
// so the shared row dot product can reuse each weight across the tile.
template <int Tile>
__global__ void shortlist(head_shortlist_t a) {
  __shared__ Offer votes[Tile][8];
  __shared__ half gathered[Tile == 1 ? 1 : Tile * 3072];
  const int r = blockIdx.y * Tile, group = blockIdx.x, w = threadIdx.x / 32;
  const int count = min(Tile, a.rows - r);
  const half* x;
  if constexpr (Tile == 1) {
    x = h(a.input) + ints(a.ask)[r] * 3072;
  } else {
    for (int i = threadIdx.x; i < count * 3072; i += 256)
      gathered[i] = h(a.input)[ints(a.ask)[r + i / 3072] * 3072 + i % 3072];
    __syncthreads();
    x = gathered;
  }
  Offer best[Tile];
#pragma unroll
  for (int i = 0; i < Tile; ++i) best[i] = {-CUDART_INF_F, 0};
  for (int j = w; j < 64; j += 8) {
    int row = group * 64 + j;
    float scores[Tile];
    dots(scores, x, 3072, h(a.matrix) + row * 3072, 3072, count);
#pragma unroll
    for (int i = 0; i < Tile; ++i)
      best[i] = better(best[i], {scores[i], isfinite(scores[i]) ? unsigned(a.first + row) : UINT_MAX});
  }
#pragma unroll
  for (int i = 0; i < Tile; ++i)
    if (!lane()) votes[i][w] = best[i];
  __syncthreads();
  if (threadIdx.x < count) {
    int i = threadIdx.x;
    Offer pick = votes[i][0];
    for (int j = 1; j < 8; ++j) pick = better(pick, votes[i][j]);
    uint64_t pair = (uint64_t(__float_as_uint(pick.score)) << 32) | pick.id;
    static_cast<uint64_t*>(a.offers)[(r + i) * (a.columns / 64) + group] = pair;
  }
}

__global__ void winner(head_winner_t a) {
  __shared__ Offer votes[256];
  const int r = blockIdx.x, t = threadIdx.x;
  Offer best = {-CUDART_INF_F, 0};
  for (int card = 0; card < a.cards; ++card) {
    for (int j = t; j < a.columns / 64; j += 256) {
      uint64_t pair = static_cast<const uint64_t*>(a.offers)[(card * a.rows + r) * (a.columns / 64) + j];
      float score = __uint_as_float(pair >> 32);
      best = better(best, {score, isfinite(score) ? unsigned(pair) : UINT_MAX});
    }
  }
  votes[t] = best;
  for (int stride = 128; stride; stride /= 2) {
    __syncthreads();
    if (t < stride) votes[t] = better(votes[t], votes[t + stride]);
  }
  if (!t) ints(a.best)[r] = int(votes[0].id);
}
honeypot::Kernels brought(shortlist<1>, shortlist<2>, shortlist<4>, winner);
}  // namespace

int32_t head_shortlist(const head_shortlist_t* d, void* queue) {
  int tile = d->rows == 1 ? 1 : d->rows == 2 ? 2 : 4;
  auto fn = tile == 1 ? shortlist<1> : tile == 2 ? shortlist<2> : shortlist<4>;
  return honeypot::launch("head_shortlist", fn, dim3(d->columns / 64, (d->rows + tile - 1) / tile), 256, *d, queue);
}
int32_t head_winner(const head_winner_t* d, void* queue) {
  return honeypot::launch("head_winner", winner, d->rows, 256, *d, queue);
}
