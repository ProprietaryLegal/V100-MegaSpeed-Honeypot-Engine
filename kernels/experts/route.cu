// SPDX-License-Identifier: Apache-2.0
// Adapted and changed by PLI Labs: the counts with their prefix, the histogram and its scan; whose work it goes back to: README.md, Credits.
// The dispatch order is stable. A slot is eight times its row plus its rank.
#include "qwen.cuh"
#include <cooperative_groups.h>
#include "../include/experts_doors.h"

namespace {
using namespace honeypot::rows;

using honeypot::qwen::winners;

// A single token still has 256 independent router scores. Keep the
// 32 lanes and the original reduction tree of each dot, but let all
// 32 warps of the block read weights at once.
template <bool Direct>
__global__ __launch_bounds__(1024) void choose(experts_route_t a) {
  __shared__ float scores[256];
  const int r = blockIdx.x, t = threadIdx.x;
  if constexpr (Direct) {
    // Each winning slot is a valid singleton group for both skinny projections.
    if (t < 8) {
      const int slot = r * 8 + t;
      ints(a.perm)[slot] = slot;
      ints(a.offsets)[slot] = slot;
    }
    if (!r && !t) ints(a.offsets)[8 * a.rows] = 8 * a.rows;
  }
  const int first = (t / 32) * 8;
  const half* x = h(a.hidden) + r * 2048;
  const half* w = h(a.router) + first * 2048;
  float sums[8] = {};
#pragma unroll 2
  for (int i = lane(); i < 2048; i += 32) {
    const float v = float(x[i]);
#pragma unroll
    for (int j = 0; j < 8; ++j) sums[j] = fmaf(v, float(w[j * 2048 + i]), sums[j]);
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float s = honeypot::warp_sum(sums[j]);
    if (!lane()) scores[first + j] = s;
  }
  __syncthreads();
  // The first warp owns the 256 scores for this row. The denominator
  // of the full softmax cancels in the selected-eight renormalization.
  if (t >= 32) return;
  winners(a, r, t, scores);
}

#include "read_route.cuh"

__global__ void dispatch(experts_route_t a) {
  __shared__ int counts[256], cursor[256], by_warp[8][256], s_wc[8], s_wt[8];
  const int tx = threadIdx.x, warp = tx / 32, lane = tx % 32;
  const int slots = 8 * a.rows;
  counts[tx] = 0;
  __syncthreads();
  for (int i = tx; i < slots; i += 256) atomicAdd(&counts[ints(a.ids)[i]], 1);
  __syncthreads();
  const int c = counts[tx], nt = c > 0;
  int vc = c;
  int vt = nt;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int pc = __shfl_up_sync(0xffffffffu, vc, d);
    const int pt = __shfl_up_sync(0xffffffffu, vt, d);
    if (lane >= d) {
      vc += pc;
      vt += pt;
    }
  }
  if (lane == 31) {
    s_wc[warp] = vc;
    s_wt[warp] = vt;
  }
  __syncthreads();

  if (warp == 0) {
    int wc = (lane < 8) ? s_wc[lane] : 0;
    int wt = (lane < 8) ? s_wt[lane] : 0;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      const int pwc = __shfl_up_sync(0xffffffffu, wc, d);
      const int pwt = __shfl_up_sync(0xffffffffu, wt, d);
      if (lane >= d) {
        wc += pwc;
        wt += pwt;
      }
    }
    if (lane < 8) {
      s_wc[lane] = wc;
      s_wt[lane] = wt;
    }
  }
  __syncthreads();

  const int warp_off_c = (warp > 0) ? s_wc[warp - 1] : 0;
  const int warp_off_t = (warp > 0) ? s_wt[warp - 1] : 0;
  const int begin = warp_off_c + vc - c, group = warp_off_t + vt - nt;
  cursor[tx] = begin;

  // Count by warp before advancing cursors. Atomic scatter would make the
  // permutation depend on the order in which warps arrive.
  for (int base = 0; base < slots; base += 256) {
#pragma unroll
    for (int w = 0; w < 8; ++w) by_warp[w][tx] = 0;
    __syncthreads();
    const int i = base + tx;
    const int expert = i < slots ? ints(a.ids)[i] : 256;
    const unsigned same = __match_any_sync(~0u, expert);
    const int prior = __popc(same & ((1u << lane) - 1));
    if (i < slots && !prior) by_warp[warp][expert] = __popc(same);
    __syncthreads();
    int pos = cursor[tx];
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      int number = by_warp[w][tx];
      by_warp[w][tx] = pos;
      pos += number;
    }
    cursor[tx] = pos;
    __syncthreads();
    if (i < slots) ints(a.perm)[by_warp[warp][expert] + prior] = i;
    __syncthreads();
  }
  if (c) {
    ints(a.ids)[group] = tx;
    ints(a.offsets)[group] = begin;
  }
  for (int i = s_wt[7] + tx; i < slots; i += 256) {
    ints(a.ids)[i] = -1;
    ints(a.offsets)[i] = slots;
  }
  if (!tx) ints(a.offsets)[slots] = slots;
}

// Leave one slot per winner for the small pass. Larger batches use
// the same dots in groups of eight rows and group the winners afterwards.
template <int Cards, int Rows>
__global__ __launch_bounds__(128, Rows == 1 ? 8 : 4) void gate_and_route(honeypot::qwen::SharedGate<Cards> a) {
  using namespace honeypot;
  const int block = blockIdx.x, t = threadIdx.x;
  static_assert(Rows == 1 || Rows == 2 || Rows == 8);
  constexpr bool Direct = Rows < 8;
  constexpr int panels = qwen::SharedGate<Cards>::columns / 8;
  const int tiles = Direct ? 1 : (a.rows + 7) / 8;
  const int scores = Direct ? (a.rows + Rows - 1) / Rows * 64 : 64;
  const int blocks = scores + panels;
  for (int task = block; task < tiles * blocks + a.rows; task += gridDim.x) {
    const int first = task / blocks * 8, panel = task % blocks;
    if (task >= tiles * blocks) {
      if (t < 32) {
        if constexpr (Rows == 1) qwen::solo_score(a, 256, task - tiles * blocks);
        else qwen::gain(a, task - tiles * blocks);
      }
    } else if (panel < scores) {
      if constexpr (Rows == 1) qwen::solo_score(a, (panel % 64) * 4 + t / 32, panel / 64);
      else if constexpr (Direct) qwen::route_scores<2>(a, (panel % 64) * 4 + t / 32, panel / 64 * 2);
      else qwen::group_scores(a, panel * 4 + t / 32, first);
    } else {
      dense::few_tile<qwen::SharedGate<Cards>, 16>(a, Direct ? 0 : first, (panel - scores) * 8);
      if constexpr (!Direct) __syncthreads();
    }
    if constexpr (Direct) break;
  }
  cooperative_groups::this_grid().sync();

  if (block < a.rows && t < 32) {
    const experts_route_t route{a.rows, a.hidden, a.router, a.weights, a.perm, a.ids, a.offsets};
    if constexpr (Direct) {
      if (t < 8) {
        const int slot = block * 8 + t;
        ints(a.perm)[slot] = ints(a.offsets)[slot] = slot;
      }
      if (!block && !t) ints(a.offsets)[8 * a.rows] = 8 * a.rows;
    }
    winners(route, block, t, f(a.scores) + block * 256);
  }
}

__global__ void gains(experts_qwen_route_t a) {
  const int r = warp();
  if (r < a.rows) honeypot::qwen::gain(a, r);
}

template <int Cards>
int shared_route(const experts_qwen_route_t& d, void* queue) {
  using namespace honeypot;
  constexpr auto name = "experts_qwen_route";
  const qwen::SharedGate<Cards> gate{d};
  // Up to four rows, give every score a warp. For five to eight,
  // reuse weights in pairs to keep the cooperative grid resident.
  if (d.rows <= 8) {
    const int tiles = d.rows <= 4 ? d.rows : (d.rows + 1) / 2;
    auto kernel = d.rows <= 4 ? gate_and_route<Cards, 1> : gate_and_route<Cards, 2>;
    return launch_together(name, kernel, tiles * 64 + gate.columns / 8 + d.rows, 128, gate, queue);
  }

  const experts_route_t route{d.rows, d.hidden, d.router, d.weights, d.perm, d.ids, d.offsets};
  if (d.rows <= 64) {
    if (int e = launch_together(name, gate_and_route<Cards, 8>, 256, 128, gate, queue)) return e;
    return launch(name, dispatch, 1, 256, route, queue);
  }
  if (int e = experts_route(&route, queue)) return e;
  if (int e = dense::run<16>(name, gate, queue)) return e;
  return launch(name, gains, (d.rows + 7) / 8, 256, d, queue);
}

template <int Cards>
honeypot::Kernels routes() {
  using namespace honeypot;
  using Gate = qwen::SharedGate<Cards>;
  return Kernels(gate_and_route<Cards, 1>, gate_and_route<Cards, 2>, gate_and_route<Cards, 8>,
                 dense::few<Gate, 16>, dense::many<Gate, 16>);
}
const auto two = routes<2>(), four = routes<4>();
honeypot::Kernels brought(gains, choose<false>, choose<true>, read_route_b<8>, read_route_b<16>, read_route_b<32>, dispatch);
}

int32_t experts_route(const experts_route_t* d, void* queue) {
  int e = 0;
  if (d->rows > 1024) {
    e = honeypot::launch("experts_route", read_route_b<32>, (d->rows + 31) / 32, RouteThreads, *d, queue);
  } else if (d->rows > 512) {
    e = honeypot::launch("experts_route", read_route_b<16>, (d->rows + 15) / 16, RouteThreads, *d, queue);
  } else if (d->rows >= 128) {
    e = honeypot::launch("experts_route", read_route_b<8>, (d->rows + 7) / 8, RouteThreads, *d, queue);
  } else {
    e = honeypot::launch("experts_route", choose<false>, d->rows, 1024, *d, queue);
  }
  if (e) return e;
  return honeypot::launch("experts_route", dispatch, 1, 256, *d, queue);
}

int32_t experts_direct(const experts_direct_t* d, void* queue) {
  experts_route_t route{d->rows, d->hidden, d->router, d->weights, d->perm, d->ids, d->offsets};
  return honeypot::launch("experts_direct", choose<true>, d->rows, 1024, route, queue);
}

int32_t experts_qwen_route(const experts_qwen_route_t* d, void* queue) {
  if ((d->cards != 2 && d->cards != 4) || d->rank < 0 || d->rank >= d->cards)
    return honeypot::refuse("experts_qwen_route", "invalid rank");
  return d->cards == 2 ? shared_route<2>(*d, queue) : shared_route<4>(*d, queue);
}
