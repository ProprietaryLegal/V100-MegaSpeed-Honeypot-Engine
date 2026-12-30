// SPDX-License-Identifier: Apache-2.0
#include "../common/door.hpp"
#include "../links/exchange.cuh"
#include "nano_pass_experts.cuh"
#include "nano_read.cuh"
#include "../state/nano_read_gdp.cuh"
#include "../state/nano_rows.cuh"

namespace honeypot::nano_read {

// Counting and scattering need the same 512 cursors. Within one expert the
// order is immaterial: every tile stores to the original row and choice.
__global__ void group(experts_nano_read_t d) {
  __shared__ int next[512], totals[16];
  const int i = threadIdx.x, warp = i >> 5, lane = i & 31;
  const int slots = d.rows * 10;
  const auto* ids = static_cast<const int*>(d.ids);
  Plan& p = plan(d);
  next[i] = 0;
  __syncthreads();
  for (int j = i; j < slots; j += 512) atomicAdd(next + ids[j], 1);
  __syncthreads();
  const int rows = next[i];
  int start = rows;
#pragma unroll
  for (int off = 1; off < 32; off *= 2) {
    int n = __shfl_up_sync(~0u, start, off);
    if (lane >= off) start += n;
  }
  if (lane == 31) totals[warp] = start;
  __syncthreads();
  start -= rows;
  for (int w = 0; w < warp; ++w) start += totals[w];
  p.offset[i] = next[i] = start;
  if (i == 0) p.offset[512] = slots;
  __syncthreads();
  for (int j = i; j < slots; j += 512) {
    const int at = atomicAdd(next + ids[j], 1);
    p.perm[at] = j;
  }
}

// The reference pack shifts the largest scale of each matrix to 2^15.
// Find the same exponent on the plain planes, skipping unrouted experts.
__global__ void shifts(experts_nano_read_t d) {
  Plan& p = plan(d);
  const int e = blockIdx.x, which = blockIdx.y;
  if (p.offset[e] == p.offset[e + 1]) return;
  constexpr int words = 768 * 1024 / 32 / 4;
  const auto* scales = static_cast<const unsigned*>(which ? d.s2 : d.s1) + e * words;
  unsigned high = 0;
#pragma unroll
  for (int j = threadIdx.x; j < words; j += 256) high = __vmaxu4(high, __ldg(scales + j));
  high = __vmaxu4(high, high >> 16);
  int m = max(high & 255u, (high >> 8) & 255u);
  __shared__ int peaks[8];
#pragma unroll
  for (int mask = 16; mask; mask /= 2) m = max(m, __shfl_xor_sync(~0u, m, mask));
  if (!(threadIdx.x & 31)) peaks[threadIdx.x >> 5] = m;
  __syncthreads();
  if (!threadIdx.x) {
#pragma unroll
    for (int w = 1; w < 8; ++w) m = max(m, peaks[w]);
    p.shift[which][e] = m ? 142 - m : 0;
  }
}

__global__ void activation(experts_nano_read_t d) {
  unsigned i = blockIdx.x * 256 + threadIdx.x;
  float x = __half2float(__ushort_as_half(i));
  half a = __float2half_rn(x <= 0.f ? 0.f : 16.f * tanhf(x / 16.f));
  plan(d).activation[i] = __hmul(a, a);
}

__global__ void sum(experts_nano_read_t d) {
  const int row = blockIdx.x;
  const auto* w = static_cast<const float*>(d.gains) + 10 * row;
  const auto* parts = static_cast<const half2*>(d.mid) + 384 * 10 * row;
#pragma unroll
  for (int k = threadIdx.x; k < 384; k += 128) {
    float x = 0.f, y = 0.f;
#pragma unroll
    for (int j = 0; j < 10; ++j) {
      float2 z = __half22float2(parts[j * 384 + k]);
      x = fmaf(w[j], z.x, x);
      y = fmaf(w[j], z.y, y);
    }
    static_cast<half2*>(d.output)[row * 384 + k] = __floats2half2_rn(x, y);
  }
}


struct Together {
  state_nano_read_t gdp;
  experts_nano_read_t experts;
};

// Recurrence has six heads with eight independent stripes each. The
// remaining processors start the expert tiles for the same block.
// Both products keep their own scratch. No block waits for another.
__global__ __launch_bounds__(kWholeThreads, 1) void beside(Together d) {
  extern __shared__ __align__(16) uint4 sm[];
  if (blockIdx.x < 48) {
    if (threadIdx.x >= 128) return;
    nano_gdp::span<true>(d.gdp, *reinterpret_cast<nano_gdp::GdpRecurrentSmem*>(sm));
  } else {
    expert_tile(d.experts, blockIdx.x - 48, sm);
  }
}

// A long pass by rows (nano_pass_mix): each card keeps a quarter of the rows, the first cards one more, and gets what the others made of them straight into its memory.
struct Mix {
  experts_nano_pass_mix_t d;
  links::Group g;
  uint4 shape;
  int firsts[4];

  __device__ int owner(int row) const { return (row >= firsts[1]) + (row >= firsts[2]) + (row >= firsts[3]); }
  __device__ static half* one(void* a, void* b, void* c, void* e, int k) { return static_cast<half*>(k < 2 ? (k == 0 ? a : b) : (k == 2 ? c : e)); }
};

__global__ void met(Mix a) {
  if (threadIdx.x == 0) links::meet(a.g, a.shape, 0, 1);
}

// `sum` and `finish` with another place for what comes out. On the test's one card all rows stay where they are.
__global__ void sum_out(Mix a) {
  const auto& d = a.d;
  const int row = blockIdx.x, card = d.cards == 1 ? d.rank : a.owner(row), local = row - a.firsts[card], most = (d.rows + 3) / 4;
  if (d.cards == 1 && a.owner(row) != card) return;
  const auto* w = static_cast<const float*>(d.gains) + 10 * row;
  const auto* parts = static_cast<const half2*>(d.mid) + 384 * 10 * row;
  auto* to = reinterpret_cast<half2*>(Mix::one(d.shares0, d.shares1, d.shares2, d.shares3, card)) + (size_t(d.rank) * most + local) * 384;
#pragma unroll
  for (int k = threadIdx.x; k < 384; k += 128) {
    float x = 0.f, y = 0.f;
#pragma unroll
    for (int j = 0; j < 10; ++j) {
      float2 z = __half22float2(parts[j * 384 + k]);
      x = fmaf(w[j], z.x, x);
      y = fmaf(w[j], z.y, y);
    }
    to[k] = __floats2half2_rn(x, y);
  }
}
// Keep the prompt split inside GDP. The next bank contains the
// checkpoint, just as it would after a separate long pass. A page uses
// the ordinary direct updates and leaves the same banks for the next round.
template<bool Filter>
__global__ void last_page(state_nano_read_t d) {
  const int* first = static_cast<const int*>(d.banked);
  if (first[2] < 0 || first[1] == d.rows) return;
  const int next = nano::Banks(first[3]).behind(0, first[1]);
  const int page[] = {first[1], d.rows - first[1], first[2], 16 * next};
  state_gdp_t g{d.rows, 6, d.slots, 1, page, d.projected, d.taps, d.decay, d.bias, d.norm,
                d.tail, d.state, nullptr, d.conv, d.gated};
  if constexpr (Filter) {
    const int channel = blockIdx.x * 256 + threadIdx.x;
    if (channel < 4224) nano::state::channel(g, page, channel, nullptr);
  } else {
    nano::state::correct_column(g, 0, rows::warp());
  }
}

__global__ void finish_out(Mix a) {
  const auto& d = a.d;
  const int row = blockIdx.x, head = blockIdx.y, card = d.cards == 1 ? d.rank : a.owner(row);
  if (d.cards == 1 && a.owner(row) != card) return;
  auto* to = reinterpret_cast<half2*>(Mix::one(d.mixed0, d.mixed1, d.mixed2, d.mixed3, card)) + size_t(row - a.firsts[card]) * 768 + d.rank * 192;
  const int* first = static_cast<const int*>(d.banked);
  if (first[2] >= 0 && row >= first[1]) {
    nano::state::normalize_to(static_cast<const float*>(d.gated) + row * 384 + head * 64,
                              static_cast<const half*>(d.norm) + head * 64, reinterpret_cast<half*>(to) + head * 64);
  } else {
    to[head * 32 + threadIdx.x] = nano_gdp::finished(first[2] >= 0, static_cast<const float2*>(d.gated), static_cast<const half2*>(d.projected),
                                                     static_cast<const half2*>(d.norm), row, head, threadIdx.x);
  }
}

// `beside` with the tiles of nano_pass_experts.cuh.
__global__ __launch_bounds__(kWholeThreads, 1) void beside_rows(Together d) {
  extern __shared__ __align__(16) uint4 sm[];
  if (blockIdx.x >= 48)
    nano_experts::tile(d.experts, blockIdx.x - 48, sm);
  else if (threadIdx.x < 128)
    nano_gdp::span<true>(d.gdp, *reinterpret_cast<nano_gdp::GdpRecurrentSmem*>(sm));
}

static Kernels long_pass(met, sum_out, last_page<true>, last_page<false>, finish_out);
static Kernels long_tiles(kWholeSharedBytes, nano_experts::alone, beside_rows);
static Kernels mixer(nano_gdp::convolve, nano_gdp::prepare, nano_gdp::finish);
static Kernels prepare(group, shifts, activation, plan_whole48, sum);
static Kernels whole(kWholeSharedBytes, pf_whole48, beside);
}  // namespace honeypot::nano_read

int32_t experts_nano_read(const experts_nano_read_t* d, void* queue) {
  using namespace honeypot::nano_read;
  constexpr char name[] = "experts_nano_read";
  if (d->rows < 65 || d->rows > 4096) return honeypot::refuse(name, "requires 65 to 4096 rows");
  if (int rc = honeypot::launch(name, group, 1, 512, *d, queue)) return rc;
  if (int rc = honeypot::launch(name, shifts, dim3(512, 2), 256, *d, queue)) return rc;
  if (int rc = honeypot::launch(name, activation, 256, 256, *d, queue)) return rc;
  if (int rc = honeypot::launch(name, plan_whole48, 1, kWholePlanThreads, *d, queue)) return rc;
  if (int rc = honeypot::launch(name, pf_whole48, whole_tiles_max(d->rows * 10), kWholeThreads, *d, queue)) return rc;
  return honeypot::launch(name, sum, d->rows, 128, *d, queue);
}

int32_t experts_nano_read_beside(const experts_nano_read_beside_t* d, void* queue) {
  using namespace honeypot::nano_read;
  namespace gdp = honeypot::nano_gdp;
  using honeypot::launch;
  constexpr char name[] = "experts_nano_read_beside";
  if (d->rows != 4096 && d->rows != 1024)
    return honeypot::refuse(name, "requires a 4096 or 1024 row GDP span");
  const int tiles = d->rows / 16;
  const state_nano_read_t g{d->rows, d->slots, d->banked, d->projected, d->taps, d->decay, d->bias,
                            d->norm, d->tail, d->state, d->mixed, d->conv, d->gated, d->wy};
  const experts_nano_read_t e{d->rows, d->x, d->ids, d->gains, d->w1, d->s1, d->w2, d->s2, d->mid, d->output};
  if (int rc = launch(name, gdp::convolve, dim3(33, tiles), 128, g, queue)) return rc;
  if (int rc = launch(name, gdp::prepare, dim3(tiles, 6), 128, g, queue)) return rc;
  if (int rc = launch(name, group, 1, 512, e, queue)) return rc;
  if (int rc = launch(name, shifts, dim3(512, 2), 256, e, queue)) return rc;
  if (int rc = launch(name, activation, 256, 256, e, queue)) return rc;
  if (int rc = launch(name, plan_whole48, 1, kWholePlanThreads, e, queue)) return rc;
  if (int rc = launch(name, beside, 48 + whole_tiles_max(d->rows * 10), kWholeThreads, Together{g,e}, queue)) return rc;
  if (int rc = launch(name, sum, d->rows, 128, e, queue)) return rc;
  return launch(name, gdp::finish, dim3(d->rows, 6), 32, g, queue);
}

int32_t experts_nano_pass_mix(const experts_nano_pass_mix_t* d, void* queue) {
  using namespace honeypot::nano_read;
  namespace gdp = honeypot::nano_gdp;
  namespace links = honeypot::links;
  using honeypot::launch;
  constexpr char name[] = "experts_nano_pass_mix";
  if (d->cards != 1 && d->cards != 4) return honeypot::refuse(name, "one card or four");
  const bool recurs = d->projected, routes = d->x;
  const void* const of_recurrence[] = {d->banked, d->taps, d->decay, d->bias, d->norm, d->tail, d->state, d->conv, d->gated, d->wy};
  const void* const of_experts[] = {d->ids, d->gains, d->w1, d->s1, d->w2, d->s2, d->mid};
  void* const mixed[] = {d->mixed0, d->mixed1, d->mixed2, d->mixed3};
  void* const shares[] = {d->shares0, d->shares1, d->shares2, d->shares3};
  bool whole = recurs || routes;
  for (const void* p : of_recurrence) whole = whole && recurs == !!p;
  for (const void* p : of_experts) whole = whole && routes == !!p;
  for (int k = 0; k < 4; ++k) {
    const bool there = d->cards == 4 || k == d->rank;
    whole = whole && !!mixed[k] == (there && recurs) && !!shares[k] == (there && routes);
  }
  if (!whole) return honeypot::refuse(name, "a recurrence, experts or both, each with all its places");
  Mix a{*d, {}, {}, {}};
  for (int k = 1; k < 4; ++k) a.firsts[k] = a.firsts[k - 1] + d->rows / 4 + (k - 1 < d->rows % 4);
  if (d->cards > 1 && routes) {
    if (auto why = links::invalid(*d, 16)) return honeypot::refuse(name, why);
    a.g = links::group(*d);
    a.shape = links::described(a.g, {links::Job::Stage, d->rows, 768, 4096, 11});
    if (int rc = launch(name, met, 1, 32, a, queue)) return rc;
  }
  const int tiles = (d->rows + 15) / 16;
  const state_nano_read_t g{d->rows, d->slots, d->banked, d->projected, d->taps, d->decay, d->bias, d->norm, d->tail, d->state, nullptr, d->conv, d->gated, d->wy};
  const experts_nano_read_t e{d->rows, d->x, d->ids, d->gains, d->w1, d->s1, d->w2, d->s2, d->mid, nullptr};
  if (recurs) {
    if (int rc = launch(name, gdp::convolve, dim3(33, tiles), 128, g, queue)) return rc;
    if (int rc = launch(name, gdp::prepare, dim3(tiles, 6), 128, g, queue)) return rc;
  }
  if (routes) {
    if (int rc = launch(name, group, 1, 512, e, queue)) return rc;
    if (int rc = launch(name, shifts, dim3(512, 2), 256, e, queue)) return rc;
    if (int rc = launch(name, activation, 256, 256, e, queue)) return rc;
    if (int rc = launch(name, plan_whole48, 1, kWholePlanThreads, e, queue)) return rc;
  }
  const int of_heads = recurs ? 48 : 0, of_tiles = routes ? whole_tiles_max(d->rows * 10) : 0;
  // The two stages fit together at 24 choices per expert on average.
  // Only an actual tile of at most 24 rows uses the smaller layout.
  const bool thin = routes && d->rows * 10 <= 512 * 24;
  if (recurs) {
    if (int rc = launch(name, thin ? beside_rows : beside, of_heads + of_tiles, kWholeThreads, Together{g, e}, queue)) return rc;
    if (d->slots == 1 && d->rows > 80) {
      if (int rc = launch(name, last_page<true>, 17, 256, g, queue)) return rc;
      if (int rc = launch(name, last_page<false>, 48, 256, g, queue)) return rc;
    }
  } else {
    if (int rc = launch(name, thin ? honeypot::nano_experts::alone : pf_whole48, of_tiles, kWholeThreads, e, queue)) return rc;
  }
  if (routes)
    if (int rc = launch(name, sum_out, d->rows, 128, a, queue)) return rc;
  return recurs ? launch(name, finish_out, dim3(d->rows, 6), 32, a, queue) : 0;
}
