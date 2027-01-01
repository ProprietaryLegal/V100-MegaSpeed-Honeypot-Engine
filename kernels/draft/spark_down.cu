// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41draft5/down.cu; the four-bit code after the grouped SM70 MoE and QPN code in vLLM, derived from dnv2003/v100-skinny
// (MIT). Changed for Honeypot: the scales as they are published, so nothing is left to multiply them with.
// The end of the expert half of a layer of the drafter in one launch: the gated product of twenty rows, the second matrix of the routed experts, the shared
// expert's second matrix. A block makes 64 outputs of one expert for its rows, five at most (a guess asks three different experts). It makes those rows' gated
// products itself, in shared memory: they are few, and nobody has to wait for a launch that does it.
#include "spark_shared.cuh"

namespace {
constexpr int Routes = 15, Tiles = 2, Pairs = Hidden / 64, Warps = 8, Threads = Warps * 32;
constexpr int Groups = Inner / 16, Steps = Inner / 32, Parts = 9;

struct Down {
  const half* both;             // [20, 1152]: gate and up, rows 0 to 14 the routes', 15 to 19 the shared expert's
  const float* weight;          // [15]: a route's share
  const int *perm, *ids, *off;  // [15], [15], [16]: routes by expert, the experts, where each begins
  const uint2* code;            // the routed experts: [experts][160 tiles][36 groups][32 lanes]
  const uint8_t* scale;         // [experts][160][18][32]
  Dense shared;                 // the shared expert
  half* out;                    // [20, 5120]
};
struct Room {
  float2 part[Parts][Tiles][8][16];
  half x[Rows][Inner];
};

__device__ __forceinline__ float gated(float a, float b, float scale) {
  a = fminf(a, 10.f);
  const float s = a / (1.f + expf(-a));
  return s * fmaxf(fminf(b, 10.f), -10.f) * scale;
}

// Two or three of the eighteen pieces of 64 inputs a warp, in this order whoever computes them.
__device__ __forceinline__ void share(const Down& a, Room& m, const uint4* x, bool mine, int warp, int lane) {
#pragma unroll 1
  for (int turn = warp; turn < Tiles * Parts; turn += Warps) {
    const int nth = turn / Parts, part = turn % Parts, tile = own_block() % Pairs * Tiles + nth, from = part * (Steps / Parts);
    const uint4* const code = a.shared.codes + (size_t(tile) * Groups + from * 2) * 32 + lane;
    float c[8] = {};
    int unit = 0;
#pragma unroll 1
    for (int g = 0; g < Groups / Parts; ++g) {
      const uint4 q = __ldcs(code + g * 32);
      if (g % 2 == 0) {
        const int next = __ldcs(a.shared.scale + tile * Steps + from + g / 2);
        const float move = two_to(unit - next);
        unit = next;
#pragma unroll
        for (int i = 0; g && i < 8; ++i) c[i] = __fmul_rn(c[i], move);
      }
      const int at = (from * 2 + g) * 2;
      const uint4 x0 = mine ? x[at] : make_uint4(0u, 0u, 0u, 0u), x1 = mine ? x[at + 1] : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t y[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w}, word[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t lo, hi;
        pairs(word[k], lo, hi);
        MMA(c, y[2 * k], y[2 * k + 1], lo, hi);
      }
    }
    const float last = two_to(unit - 127 + 8);
#pragma unroll
    for (int i = 0; i < 8; i += 2)
      m.part[part][nth][row_of(lane, i)][pair_of(lane, i) ^ (row_of(lane, i) & 1) * 2] = make_float2(__fmul_rn(c[i], last), __fmul_rn(c[i + 1], last));
  }
}

// Five groups of 16 inputs a warp, the last one the 36th alone.
__device__ __forceinline__ void routed(const Down& a, Room& m, int expert, const uint4* x, bool mine, int warp, int lane) {
  const size_t tile = size_t(expert) * (Hidden / 32) + own_block() % Pairs * Tiles;
  const uint2* const code = a.code + tile * Groups * 32 + lane;
  const uint8_t* const scale = a.scale + tile * Steps * 32 + lane;
  float c[Tiles][8] = {};
  uint32_t by[Tiles][3];
#pragma unroll
  for (int n = 0; n < Tiles; ++n)
#pragma unroll
    for (int j = 0; j < 3; ++j) by[n][j] = power(__ldcs(scale + (min(warp * 5 / 2 + j, Steps - 1) + n * Steps) * 32));
#pragma unroll
  for (int j = 0; j < 5; ++j) {
    const int g = warp * 5 + j;
    if (j && warp == Warps - 1) break;
    uint2 q[Tiles];
#pragma unroll
    for (int n = 0; n < Tiles; ++n) q[n] = __ldcs(code + (g + n * Groups) * 32);
    const uint4 x0 = mine ? x[g * 2] : make_uint4(0u, 0u, 0u, 0u), x1 = mine ? x[g * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int n = 0; n < Tiles; ++n) sixteen(c[n], x0, x1, q[n], j % 2 && warp % 2 ? by[n][j / 2 + 1] : by[n][j / 2]);
  }
#pragma unroll
  for (int n = 0; n < Tiles; ++n)
#pragma unroll
    for (int i = 0; i < 8; i += 2) m.part[warp][n][row_of(lane, i)][pair_of(lane, i) ^ (row_of(lane, i) & 1) * 2] = make_float2(c[n][i], c[n][i + 1]);
}

__global__ void __launch_bounds__(Threads, 3) down_kernel(const __grid_constant__ Down a) {
  __shared__ __align__(16) Room m;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, group = int(blockIdx.x) / Pairs - 1, first_tile = int(blockIdx.x) % Pairs * Tiles;
  const bool shared = group < 0;
  const int first = shared ? Routes : a.off[group], rows = shared ? Rows : a.off[group + 1] - first;
  if (rows <= 0) return;
#pragma unroll 1
  for (int i = t; i < rows * (Inner / 2); i += Threads) {
    const int row = i / (Inner / 2), at = i % (Inner / 2), slot = shared ? first + row : a.perm[first + row];
    const uint32_t* const from = reinterpret_cast<const uint32_t*>(a.both + slot * 2 * Inner) + at;
    const float2 g = halves(__ldcg(from)), u = halves(__ldcg(from + Inner / 2));
    const float scale = shared ? 1.f : a.weight[slot];
    reinterpret_cast<uint32_t*>(m.x[row])[at] = rounded(make_float2(gated(g.x, u.x, scale), gated(g.y, u.y, scale)));
  }
  __syncthreads();
  const int own = (lane & 3) + (lane >> 4) * 4;
  const uint4* const x = reinterpret_cast<const uint4*>(m.x[own < rows ? own : 0]);
  if (shared)
    share(a, m, x, own < rows, warp, lane);
  else
    routed(a, m, a.ids[group], x, own < rows, warp, lane);
  __syncthreads();
  const int row = t / (Tiles * 16), n = t / 16 % Tiles, col = t % 16;
  if (row >= rows) return;
  float2 v = make_float2(0.f, 0.f);
#pragma unroll 1
  for (int k = 0; k < (shared ? Parts : Warps); ++k) {
    const float2 p = m.part[k][n][row][col ^ (row & 1) * 2];
    v.x = __fadd_rn(v.x, p.x), v.y = __fadd_rn(v.y, p.y);
  }
  const int slot = shared ? first + row : a.perm[first + row];
  reinterpret_cast<uint32_t*>(a.out + slot * Hidden)[(first_tile + n) * 16 + col] = rounded(v);
}
constexpr int MaxRows = 20;

struct DownMany {
  const half* both;
  const float* weight;
  const int *perm, *ids, *off;
  const uint2* code;
  const uint8_t* scale;
  Dense shared;
  half* out;
  int rows;
};
struct RoomMany {
  float2 part[Parts][MaxRows][16];  // 9 * 20 * 16 * 8 = 23,040 B (one tile at a time)
  half x[MaxRows][Inner];           // 20 * 576 * 2    = 23,040 B -> total 46,080 B <= 48 KB
};
static_assert(sizeof(RoomMany) <= 48 << 10);

__device__ __forceinline__ int out_slot_of(const DownMany& a, bool shared, int first, int row) {
  if (shared) return (row / 5) * 20 + 15 + (row % 5);
  const int slot = a.perm[first + row];
  return (slot / 15) * 20 + (slot % 15);
}

template <int Bands>
__device__ __forceinline__ void share_many(const DownMany& a, RoomMany& m, int rows, int first_tile, int warp, int lane) {
  const int t = threadIdx.x, own = (lane & 3) + (lane >> 4) * 4;
#pragma unroll 1
  for (int nth = 0; nth < Tiles; ++nth) {
    const int tile = first_tile + nth;
#pragma unroll 1
    for (int part = warp; part < Parts; part += Warps) {
      const int from = part * (Steps / Parts);
      const uint4* const code = a.shared.codes + (size_t(tile) * Groups + from * 2) * 32 + lane;
      float c[Bands][8] = {};
      int unit = 0;
#pragma unroll 1
      for (int g = 0; g < Groups / Parts; ++g) {
        const uint4 q = __ldcs(code + g * 32);
        if (g % 2 == 0) {
          const int next = __ldcs(a.shared.scale + tile * Steps + from + g / 2);
          const float move = two_to(unit - next);
          unit = next;
          if (g) {
#pragma unroll
            for (int b = 0; b < Bands; ++b)
#pragma unroll
              for (int i = 0; i < 8; ++i) c[b][i] = __fmul_rn(c[b][i], move);
          }
        }
        const int at = (from * 2 + g) * 2;
        uint32_t lo[4], hi[4];
        const uint32_t word[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) pairs(word[k], lo[k], hi[k]);
#pragma unroll
        for (int b = 0; b < Bands; ++b) {
          const int r = b * 8 + own;
          const uint4* const xp = reinterpret_cast<const uint4*>(m.x[r < rows ? r : 0]);
          const uint4 x0 = r < rows ? xp[at] : make_uint4(0u, 0u, 0u, 0u);
          const uint4 x1 = r < rows ? xp[at + 1] : make_uint4(0u, 0u, 0u, 0u);
          MMA(c[b], x0.x, x0.y, lo[0], hi[0]);
          MMA(c[b], x0.z, x0.w, lo[1], hi[1]);
          MMA(c[b], x1.x, x1.y, lo[2], hi[2]);
          MMA(c[b], x1.z, x1.w, lo[3], hi[3]);
        }
      }
      const float last = two_to(unit - 127 + 8);
#pragma unroll
      for (int b = 0; b < Bands; ++b)
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
          const int gr = b * 8 + row_of(lane, i);
          if (gr < rows)
            m.part[part][gr][pair_of(lane, i) ^ (row_of(lane, i) & 1) * 2] = make_float2(__fmul_rn(c[b][i], last), __fmul_rn(c[b][i + 1], last));
        }
    }
    __syncthreads();
    for (int idx = t; idx < rows * 16; idx += Threads) {
      const int row = idx / 16, col = idx % 16;
      float2 v = make_float2(0.f, 0.f);
#pragma unroll 1
      for (int k = 0; k < Parts; ++k) {
        const float2 p = m.part[k][row][col ^ (row & 1) * 2];
        v.x = __fadd_rn(v.x, p.x), v.y = __fadd_rn(v.y, p.y);
      }
      const int out_slot = out_slot_of(a, true, 0, row);
      reinterpret_cast<uint32_t*>(a.out + out_slot * Hidden)[tile * 16 + col] = rounded(v);
    }
    if (nth + 1 < Tiles) __syncthreads();
  }
}

template <int Bands>
__device__ __forceinline__ void routed_many(const DownMany& a, RoomMany& m, int expert, int first, int rows, int first_tile, int warp, int lane) {
  const int t = threadIdx.x, own = (lane & 3) + (lane >> 4) * 4;
#pragma unroll 1
  for (int nth = 0; nth < Tiles; ++nth) {
    const int tile = first_tile + nth;
    const size_t at = size_t(expert) * (Hidden / 32) + tile;
    const uint2* const code = a.code + at * Groups * 32 + lane;
    const uint8_t* const scale = a.scale + at * Steps * 32 + lane;
    float c[Bands][8] = {};
    uint32_t by[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) by[j] = power(__ldcs(scale + min(warp * 5 / 2 + j, Steps - 1) * 32));
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      const int g = warp * 5 + j;
      if (j && warp == Warps - 1) break;
      const uint2 q = __ldcs(code + g * 32);
      const uint32_t sc = j % 2 && warp % 2 ? by[j / 2 + 1] : by[j / 2];
      uint32_t v[8];
      spread(q.x, v), spread(q.y, v + 4);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = times(v[i], sc);
#pragma unroll
      for (int b = 0; b < Bands; ++b) {
        const int r = b * 8 + own;
        const uint4* const xp = reinterpret_cast<const uint4*>(m.x[r < rows ? r : 0]);
        const uint4 x0 = r < rows ? xp[g * 2] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x1 = r < rows ? xp[g * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
        MMA(c[b], x0.x, x0.y, v[0], v[1]);
        MMA(c[b], x0.z, x0.w, v[2], v[3]);
        MMA(c[b], x1.x, x1.y, v[4], v[5]);
        MMA(c[b], x1.z, x1.w, v[6], v[7]);
      }
    }
#pragma unroll
    for (int b = 0; b < Bands; ++b)
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int gr = b * 8 + row_of(lane, i);
        if (gr < rows) m.part[warp][gr][pair_of(lane, i) ^ (row_of(lane, i) & 1) * 2] = make_float2(c[b][i], c[b][i + 1]);
      }
    __syncthreads();
    for (int idx = t; idx < rows * 16; idx += Threads) {
      const int row = idx / 16, col = idx % 16;
      float2 v = make_float2(0.f, 0.f);
#pragma unroll 1
      for (int k = 0; k < Warps; ++k) {
        const float2 p = m.part[k][row][col ^ (row & 1) * 2];
        v.x = __fadd_rn(v.x, p.x), v.y = __fadd_rn(v.y, p.y);
      }
      const int out_slot = out_slot_of(a, false, first, row);
      reinterpret_cast<uint32_t*>(a.out + out_slot * Hidden)[tile * 16 + col] = rounded(v);
    }
    if (nth + 1 < Tiles) __syncthreads();
  }
}

__global__ void __launch_bounds__(Threads, 2) down_many_kernel(const __grid_constant__ DownMany a) {
  __shared__ __align__(16) RoomMany m;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, group = int(blockIdx.x) / Pairs - 1, first_tile = int(blockIdx.x) % Pairs * Tiles;
  const bool shared = group < 0;
  const int routes = a.rows * 3;
  const int first = shared ? routes : a.off[group], cnt = shared ? a.rows : a.off[group + 1] - first;
  if (cnt <= 0) return;
#pragma unroll 1
  for (int i = t; i < cnt * (Inner / 2); i += Threads) {
    const int row = i / (Inner / 2), at = i % (Inner / 2), slot = shared ? first + row : a.perm[first + row];
    const uint32_t* const from = reinterpret_cast<const uint32_t*>(a.both + slot * 2 * Inner) + at;
    const float2 g = halves(__ldcg(from)), u = halves(__ldcg(from + Inner / 2));
    const float scale = shared ? 1.f : a.weight[slot];
    reinterpret_cast<uint32_t*>(m.x[row])[at] = rounded(make_float2(gated(g.x, u.x, scale), gated(g.y, u.y, scale)));
  }
  __syncthreads();
  if (shared) {
    if (cnt <= 16)
      share_many<2>(a, m, cnt, first_tile, warp, lane);
    else
      share_many<3>(a, m, cnt, first_tile, warp, lane);
  } else {
    const int expert = a.ids[group];
    if (cnt <= 8)
      routed_many<1>(a, m, expert, first, cnt, first_tile, warp, lane);
    else if (cnt <= 16)
      routed_many<2>(a, m, expert, first, cnt, first_tile, warp, lane);
    else
      routed_many<3>(a, m, expert, first, cnt, first_tile, warp, lane);
  }
}

honeypot::Kernels brought(down_kernel, down_many_kernel);
}  // namespace

int32_t draft_spark_down(const draft_spark_down_t* d, void* queue) {
  const Down a{static_cast<const half*>(d->both), static_cast<const float*>(d->probs), static_cast<const int*>(d->perm), static_cast<const int*>(d->ids),
               static_cast<const int*>(d->off), static_cast<const uint2*>(d->codes), static_cast<const uint8_t*>(d->scales),
               {static_cast<const uint4*>(d->shared), static_cast<const uint8_t*>(d->shared_scale)}, static_cast<half*>(d->output)};
  return honeypot::launch(__func__, down_kernel, (Routes + 1) * Pairs, Threads, a, queue);
}

int32_t draft_spark_down_many(const draft_spark_down_many_t* d, void* queue) {
  if (d->rows < 10 || d->rows > MaxRows || d->rows % 5 != 0) return honeypot::refuse(__func__, "rows must be 10, 15, or 20");
  const DownMany a{static_cast<const half*>(d->both), static_cast<const float*>(d->probs), static_cast<const int*>(d->perm), static_cast<const int*>(d->ids),
                   static_cast<const int*>(d->off), static_cast<const uint2*>(d->codes), static_cast<const uint8_t*>(d->scales),
                   {static_cast<const uint4*>(d->shared), static_cast<const uint8_t*>(d->shared_scale)}, static_cast<half*>(d->output), d->rows};
  return honeypot::launch(__func__, down_many_kernel, (d->rows * 3 + 1) * Pairs, Threads, a, queue);
}
