// SPDX-License-Identifier: Apache-2.0
// PLI Labs, Nemo 3891324fc1. Adapted to plain HPK rows and direct slot stores.
#pragma once

#include "../common/tensor.cuh"
#include "../include/experts_doors.h"
#include <cuda_fp16.h>
#include <type_traits>

namespace honeypot::nano_read {

constexpr int kWholeRows = 48, kWholeThreads = 256;
// W1's result, [6 groups][128 k8][8 rows] words of 16 bytes: all that a block may have.
constexpr int kWholeSharedBytes = 6 * 128 * 8 * 16;
static_assert(kWholeSharedBytes == 96 * 1024);
// The planner has a thread for each of the 512 experts.
constexpr int kWholePlanThreads = 512;

// A tile in one word: rows - 1, expert, first place in the permutation. At most
// 4,096 rows of ten experts, so a place needs 16 bits.
__host__ __device__ __forceinline__ int whole_tile(int rows, int expert, int pos) {
  return ((rows - 1) << 25) | (expert << 16) | pos;
}

// A short tail can cost at most 47 extra rows per expert.
constexpr int whole_tiles_max(int slots) {
  // There are always more than 512 slots (65 rows x 10).
  return (slots + (kWholeRows - 1) * 512) / kWholeRows;
}

struct Plan {
  int offset[513];
  int perm[4096 * 10];
  int tiles[whole_tiles_max(4096 * 10)];
  int count;
  int shift[2][512];
  half activation[65536];
};

// The 768 half outputs for each choice leave room for the plan even at 65 rows.
static_assert(sizeof(Plan) <= 65 * 10 * (1024 - 768) * sizeof(half));

__device__ inline Plan& plan(experts_nano_read_t d) {
  return *reinterpret_cast<Plan*>(static_cast<half*>(d.mid) + d.rows * 10 * 768);
}

// The list of tiles. An expert of 48 rows or more keeps its tiles together, the
// rest behind the full ones, so that SMs that run side by side find its weights in
// L2. A smaller expert reads its weights from the card's memory for few rows: these
// are spread evenly between the others, the tall ones first, except for the last 80,
// one for each SM, which end the launch with short blocks.
// Every count of the prefix sum lies in one 64-bit word: the tiles of the large
// experts in 11 bits, the small experts in 10 bits for each of five heights.
__global__ void plan_whole48(experts_nano_read_t d) {
  Plan& p = plan(d);
  const int* goff = p.offset;
  int* tiles = p.tiles;
  using Counts = unsigned long long;
  constexpr int kWarps = kWholePlanThreads / 32, kLast = 80;
  __shared__ Counts warp_sums[kWarps];
  const int g = threadIdx.x, lane = g & 31, warp = g >> 5;
  const int pos = goff[g], rows = goff[g + 1] - pos;
  const bool large = rows >= kWholeRows;
  const int height = 5 - min((rows + 7) >> 3, 5);
  auto of_large = [](Counts c) { return static_cast<int>(c & 2047); };
  auto of_small = [](Counts c, int h) { return static_cast<int>((c >> (11 + 10 * h)) & 1023); };
  const Counts mine = large  ? static_cast<Counts>((rows + kWholeRows - 1) / kWholeRows)
                      : rows ? Counts{1} << (11 + 10 * height)
                             : Counts{0};
  Counts before = mine;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const Counts left = __shfl_up_sync(~0u, before, off);
    if (lane >= off) before += left;
  }
  if (lane == 31) warp_sums[warp] = before;
  __syncthreads();
  before -= mine;
  Counts all = 0;
#pragma unroll 1
  for (int w = 0; w < kWarps; ++w) {
    if (w < warp) before += warp_sums[w];
    all += warp_sums[w];
  }
  const int larges = of_large(all);
  int smalls = 0, rank = of_small(before, height);
#pragma unroll
  for (int h = 0; h < 5; ++h) {
    if (h < height) rank += of_small(all, h);
    smalls += of_small(all, h);
  }
  // Small tile r of the first `spread` comes behind large tile floor(r * larges / spread).
  const int spread = max(smalls - kLast, 0);
  if (large) {
#pragma unroll 1
    for (int i = 0; i * kWholeRows < rows; ++i) {
      const int at = of_large(before) + i;
      tiles[at + (at * spread + larges - 1) / larges] =
          whole_tile(min(kWholeRows, rows - i * kWholeRows), g, pos + i * kWholeRows);
    }
  } else if (rows) {
    const int ahead = rank < spread ? min(larges, rank * larges / spread + 1) : larges;
    tiles[rank + ahead] = whole_tile(rows, g, pos);
  }
  if (g == 0) p.count = larges + smalls;
}

// One lane takes a 16-byte group of 32 adjacent weights from an HPK row.
// The scale shift is common to the matrix of one expert. It keeps the small
// E2M1 numbers representable and is undone once, after FP32 accumulation.
template <int K, int S>
struct WholeStrips {
  static constexpr int kSteps = K / 32;
  const uint4* codes;
  const uint8_t* scales;
  uint4 w[S];
  uint32_t s[S];
  int shift;

  __device__ __forceinline__ WholeStrips(const void* c, const void* sc, int strip,
                                         int lane, int rebase) : shift(rebase) {
    const Seat seat(lane);
    const int pos = (strip * 32 + seat.group * 8 + seat.line) * kSteps;
    codes = static_cast<const uint4*>(c) + pos;
    scales = static_cast<const uint8_t*>(sc) + pos;
    load_scales(0);
    load_codes(0);
  }
  __device__ __forceinline__ void load_scales(int ahead) {
#pragma unroll
    for (int n = 0; n < S; ++n) s[n] = __ldg(reinterpret_cast<const uint32_t*>(scales + ahead + n * K));
  }
  __device__ __forceinline__ void load_codes(int ahead) {
#pragma unroll
    for (int n = 0; n < S; ++n) w[n] = __ldg(codes + ahead + n * K);
  }
  __device__ __forceinline__ half2 scale(int n) const {
    const unsigned raw = s[n] & 255;
    const int e = static_cast<int>(raw) + shift;
    return __float2half2_rn(raw && e >= 103 ? __uint_as_float(unsigned(e) << 23) : 0.f);
  }
  __device__ __forceinline__ void unpack(int k8, int n, half2 multiplier, half2 (&b)[4]) const {
    const uint32_t q = reinterpret_cast<const uint32_t*>(&w[n])[k8];
    // Even and odd high bytes of E2M1 * 2^-14. The low bytes are zero.
    const uint32_t lo = ((q << 4) & 0x80808080u) | ((q << 1) & 0x0e0e0e0eu);
    const uint32_t hi = (q & 0x80808080u) | ((q >> 3) & 0x0e0e0e0eu);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint32_t bytes = __byte_perm(lo, hi, 0x5140 + j * 0x2222);
      const uint32_t a = __byte_perm(bytes, 0, 0x1404);
      const uint32_t z = __byte_perm(bytes, 0, 0x3424);
      b[2 * j] = __hmul2(*reinterpret_cast<const half2*>(&a), multiplier);
      b[2 * j + 1] = __hmul2(*reinterpret_cast<const half2*>(&z), multiplier);
    }
  }
  __device__ __forceinline__ void next(int step) {
    // Four adjacent scales belong to the same output channel.
    if ((step & 3) == 3) {
      if (step + 1 < kSteps) load_scales(1);
    } else {
#pragma unroll
      for (int n = 0; n < S; ++n) s[n] >>= 8;
    }
    ++codes;
    ++scales;
  }
};

// 8 rows by 8 columns by 4 k for each of a warp's S strips. `at`: the pair of B.
template <int S>
__device__ __forceinline__ void whole_mma(float (&c)[S][8], uint32_t a0, uint32_t a1,
                                          const half2 (&b)[S][4], int at) {
#pragma unroll
  for (int n = 0; n < S; ++n) {
    const auto* p = reinterpret_cast<const uint32_t*>(b[n]) + at;
    auto& r = c[n];
    Tile t{r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]};
    t.add_row_column(make_uint2(a0, a1), make_uint2(p[0], p[1]));
    r[0] = t.v0; r[1] = t.v1; r[2] = t.v2; r[3] = t.v3;
    r[4] = t.v4; r[5] = t.v5; r[6] = t.v6; r[7] = t.v7;
  }
}

// W1 for G groups of 8 rows. The input lies as [group][96 k8][8 rows], row r of
// k8 at r ^ (k8 & 7). 192 of the registers hold sums, so the input is read in
// halves of 4 k and the next scales are loaded when the last ones are used up.
template <int G>
__device__ __forceinline__ void whole_multiply1(float (&c)[G][4][8], const uint4* a, int frag,
                                                WholeStrips<768, 4>& v) {
  int from = frag;
#pragma unroll 1
  for (int step = 0; step < v.kSteps; ++step) {
    const bool more = step + 1 < v.kSteps;
    const half2 mul[4] = {v.scale(0), v.scale(1), v.scale(2), v.scale(3)};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      half2 b[4][4];
#pragma unroll
      for (int n = 0; n < 4; ++n) v.unpack(k, n, mul[n], b[n]);
      if (k == 3 && more) v.load_codes(1);
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int g = 0; g < G; ++g) {
          // Volatile: else the compiler joins the halves again and keeps every
          // group's input in registers, which it does not have.
          const auto x = reinterpret_cast<const volatile unsigned long long*>(
              a + (g * 768 + k * 8 + (from ^ k)))[h];
          whole_mma(c[g], static_cast<uint32_t>(x), static_cast<uint32_t>(x >> 32), b, h * 2);
        }
    }
    from = (from + 32) ^ 4;
    v.next(step);
  }
}

// W2 for G groups of 8 rows. W1's result lies as [group][128 k8][8 rows]. The rows
// are exchanged in pairs in every second pair of k8, and the halves of a word in
// every second k8.
template <int G>
__device__ __forceinline__ void whole_multiply2(float (&c)[G][3][8], const uint4* a, int frag,
                                                WholeStrips<1024, 3>& v) {
#pragma unroll 1
  for (int step = 0; step < v.kSteps; ++step) {
    const bool more = step + 1 < v.kSteps;
    const half2 mul[3] = {v.scale(0), v.scale(1), v.scale(2)};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      half2 b[3][4];
#pragma unroll
      for (int n = 0; n < 3; ++n) v.unpack(k, n, mul[n], b[n]);
      if (k == 3 && more) v.load_codes(1);
#pragma unroll
      for (int g = 0; g < G; ++g) {
        uint4 x = a[g * 1024 + k * 8 + (frag ^ (k & 2))];
        if (k & 1) x = make_uint4(x.z, x.w, x.x, x.y);
        whole_mma(c[g], x.x, x.y, b, 0);
        whole_mma(c[g], x.z, x.w, b, 2);
      }
    }
    a += 32;
    v.next(step);
  }
}

template <int G, int S>
__device__ __forceinline__ void whole_clear(float (&c)[G][S][8]) {
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < S * 8; ++i) c[g][i >> 3][i & 7] = 0.0f;
}

__device__ __forceinline__ void expert_tile(experts_nano_read_t d, int tile, uint4* sm) {
  const Plan& layout = plan(d);
  const auto* input = static_cast<const half*>(d.x);
  const auto* perm = layout.perm;
  const auto* activation = layout.activation;
  constexpr int H = 768, I = 1024;
  if (tile >= layout.count) return;
  const int word = layout.tiles[tile];
  const int base = word & 65535, expert = (word >> 16) & 511, rows = (word >> 25) + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // Where the lane stands in a multiply: its row of 8 (the first of two), its
  // quarter of the strip's columns and which pair of that.
  const int frag = (lane & 3) + ((lane & 16) >> 2);
  const int row0 = (lane & 1) + ((lane & 16) >> 2), quad = (lane >> 2) & 3, pair = (lane >> 1) & 1;

  auto run = [&](auto groups) {
    constexpr int G = decltype(groups)::value;
    {
      // The input: a warp 2 rows by 128 k at a time, which are whole cache lines.
      const int row2 = (warp & 3) * 2 + (lane >> 4), k8 = (warp >> 2) * 16 + (lane & 15);
      // The rows that a tile lacks to a multiple of 8 repeat its last one: they
      // are multiplied with the others and never written out.
      uint4 x[G][3];
#pragma unroll
      for (int g = 0; g < G; ++g) {
        const int row = min(g * 8 + row2, rows - 1);
        const uint4* const from = reinterpret_cast<const uint4*>(input) +
            (static_cast<uint32_t>(perm[base + row] / 10) * (H / 8) + k8);
#pragma unroll
        for (int j = 0; j < 3; ++j) x[g][j] = __ldg(from + j * 32);
      }
      WholeStrips<H, 4> v(d.w1, d.s1, expert * (I / 32) + warp * 4, lane, layout.shift[0][expert]);
#pragma unroll
      for (int g = 0; g < G; ++g)
#pragma unroll
        for (int j = 0; j < 3; ++j)
          sm[g * 768 + (k8 + j * 32) * 8 + (row2 ^ (k8 & 7))] = x[g][j];
      const float ep = ldexpf(16384.f, -v.shift);
      float c[G][4][8];
      whole_clear(c);
      __syncthreads();
      whole_multiply1<G>(c, sm, frag, v);
      __syncthreads();
      // W1's result goes where W2 reads it: k8 = column / 8. The 32 pairs of a
      // warp's write lie in 32 different banks, and the 8 words of a warp's read too.
#pragma unroll
      for (int g = 0; g < G; ++g)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float* f = c[g][i >> 1] + 2 * (i & 1);
          half2* dst = reinterpret_cast<half2*>(
              sm + g * 1024 + ((warp * 4 + (i >> 1)) * 4 + quad) * 8 +
              ((row0 + 2 * (i & 1)) ^ (quad & 2)));
          const int at = pair ^ ((quad & 1) * 2);
          dst[at] = __floats2half2_rn(f[0] * ep, f[1] * ep);
          dst[at ^ 2] = __floats2half2_rn(f[4] * ep, f[5] * ep);
        }
    }
    WholeStrips<I, 3> v(d.w2, d.s2, expert * (H / 32) + warp * 3, lane, layout.shift[1][expert]);
    const float ep = ldexpf(16384.f, -v.shift);
    __syncthreads();
    // The activation. Most values are negative and become zero without a look
    // at the table. A NaN takes the table's way.
#pragma unroll 1
    for (int i = tid; i < G * 1024; i += 4 * kWholeThreads) {
      uint4 x[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) x[j] = sm[i + j * kWholeThreads];
      auto* h = reinterpret_cast<unsigned short*>(x);
      half y[32];
#pragma unroll
      for (int p = 0; p < 32; ++p) {
        const uint32_t u = h[p];
        y[p] = __ushort_as_half(0);
        if (u - 0x8000u > 0x7c00u) y[p] = __ldg(activation + u);
      }
#pragma unroll
      for (int p = 0; p < 32; ++p) h[p] = __half_as_ushort(y[p]);
#pragma unroll
      for (int j = 0; j < 4; ++j) sm[i + j * kWholeThreads] = x[j];
    }
    float c[G][3][8];
    whole_clear(c);
    __syncthreads();
    whole_multiply2<G>(c, sm, frag, v);
    __syncthreads();
    // The result, [group][strip][8 rows][32 columns] as pairs. Rows 4..7 swap the
    // halves of every 8 columns, for the banks.
    const int col = quad * 4 + pair, swap = (lane & 16) ? 2 : 0;
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        const float* f = c[g][i >> 1] + 2 * (i & 1);
        half2* dst = reinterpret_cast<half2*>(sm) + (g * 24 + warp * 3 + (i >> 1)) * 128 +
                     (row0 + 2 * (i & 1)) * 16;
        dst[col ^ swap] = __floats2half2_rn(f[0] * ep, f[1] * ep);
        dst[(col + 2) ^ swap] = __floats2half2_rn(f[4] * ep, f[5] * ep);
      }
    __syncthreads();
  };
  switch ((rows + 7) >> 3) {
    case 1: run(std::integral_constant<int, 1>{}); break;
    case 2: run(std::integral_constant<int, 2>{}); break;
    case 3: run(std::integral_constant<int, 3>{}); break;
    case 4: run(std::integral_constant<int, 4>{}); break;
    case 5: run(std::integral_constant<int, 5>{}); break;
    default: run(std::integral_constant<int, 6>{}); break;
  }
#pragma unroll 1
  for (int i = tid; i < rows * (H / 8); i += kWholeThreads) {
    const int r = i / (H / 8), col8 = i % (H / 8);
    uint4 x = sm[((r >> 3) * 24 + (col8 >> 2)) * 32 + (r & 7) * 4 + (col8 & 3)];
    if (r & 4) x = make_uint4(x.z, x.w, x.x, x.y);
    static_cast<uint4*>(d.mid)[perm[base + r] * (H / 8) + col8] = x;
  }
}

__global__ __launch_bounds__(kWholeThreads, 1) void pf_whole48(experts_nano_read_t d) {
  extern __shared__ __align__(16) uint4 sm[];
  expert_tile(d, blockIdx.x, sm);
}

}  // namespace honeypot::nano_read
