// SPDX-License-Identifier: Apache-2.0
// Attention for the many rows of a prompt. Their keys and values lie in their slots already; Q comes as the multiply
// left it, and the gate is part of it.
//
// 128 queries in a block share their keys. A warp owns 16 queries from start to finish. The window,
// short passes and shorter histories take 64 keys at a time. Long full attention takes six pages
// at a time in eight fixed stripes. A second program joins the stripes and applies the gate.
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include "rows.cuh"
#include "muse_ink.cuh"

namespace honeypot {
namespace {

constexpr int Threads = 256;
constexpr int Queries = 128;  // of a block
constexpr int Step = 64;      // keys
constexpr int Tiles = 2;      // of a warp: of 8 queries each, and of 32 keys each
static_assert(Step == 4 * Page);

constexpr int Processors = 80;  // of a V100
constexpr int MostParts = 320;  // blocks that share keys, all together: `sums` has room for so many
constexpr int ShortRows = 80;   // last pass size before wide multiplies, see muse::round::FEW
// Fill one wave at 80 rows with a window, four with the full history. Division by the head count gives 4..64 parts.
// Their number must be a power of two and must not change when a neighbour leaves.
constexpr int WindowParts = Processors * Queries / ShortRows;
constexpr int FullParts = MostParts * Queries / ShortRows;
static_assert(WindowParts == 128 && FullParts == 512);
constexpr int Found = Queries * (Head + 2);  // floats that such a block leaves: 128 sums a query, then peak and weights
static_assert(MostParts == 320 && Found == 16640, "doors.def says so many for `sums`");

struct Prompt {
  const uint2* q;
  const half* gate;
  const float* angles;
  const int *length, *positions, *table;
  const uint4 *keys, *values;
  float* sums;
  half* output;
  int rows, heads, kv_heads;
  float eps, scale;
  // Tiles of 128 queries, in the order of their rows. The first `shared` ones have `parts` blocks each, the `whole` ones
  // behind them have one.
  int whole, shared, parts;
  bool eight;

  __device__ __forceinline__ int together() const { return heads / kv_heads; }
  // Row of the pass, and place in the outputs of the pass, of a tile's query n.
  __device__ __forceinline__ int row(int tile, int n) const { return tile / kv_heads * (Queries / together()) + n / together(); }
  __device__ __forceinline__ size_t place(int tile, int n) const {
    return (size_t(row(tile, n)) * heads + tile % kv_heads * together() + n % together()) * Head;
  }
};

// Eight threads read four rows twice. The second set of rows is eight below
// the first in K. Shift it by four vectors so all eight use different banks.
constexpr int Pitch = Head / 8 + 1;
constexpr int KeyStride = 8 * Pitch + 4;
__device__ __forceinline__ int key_start(int row) { return row * Pitch + row / 8 * 4; }

struct Room {
  uint4 queries[Queries * Pitch];
  uint4 keys[Step / 8 * KeyStride];
  uint4 values[Step][Head / 8];
  // One eight more than there are keys, so that rows begin in different banks.
  half weights[Queries][Step + 8];
};

// A thread brings eight halves per page.
template <int Pages>
struct Ahead {
  int page[Pages];
  uint4 k[Pages], v[Pages];

  __device__ __forceinline__ void look(const Prompt& a, int step, int first, int end) {
#pragma unroll
    for (int i = 0; i < Pages; ++i) {
      const int row = step + i * Page + (threadIdx.x >> 4);
      page[i] = row >= first && row < end ? __ldg(a.table + row / Page) : Nobody;
    }
  }
  __device__ __forceinline__ void bring(const Prompt& a, int kv_head) {
#pragma unroll
    for (int i = 0; i < Pages; ++i) {
      const int at = ((page[i] * Page + (threadIdx.x >> 4)) * a.kv_heads + kv_head) * (Head / 8) + (threadIdx.x & 15);
      if (page[i] >= 0 && a.eight) {
        k[i] = muse_ink::read<ink::kv8::Key>(a.keys, at);
        v[i] = muse_ink::read<ink::kv8::Value>(a.values, at);
      } else {
        k[i] = page[i] >= 0 ? __ldg(a.keys + at) : key_without_page(page[i]);
        v[i] = page[i] >= 0 ? __ldg(a.values + at) : uint4{};
      }
    }
  }
  // In V, eight lanes read two groups of four rows. Bits zero and two of
  // the vector index select the row, bit one distinguishes the two groups.
  __device__ __forceinline__ void put_down(Room& room) const {
    const int eight = threadIdx.x & 15;
#pragma unroll
    for (int i = 0; i < Pages; ++i) {
      const int row = i * Page + (threadIdx.x >> 4), at = (row & 1) | ((row & 2) << 1);
      room.keys[key_start(row) + eight] = k[i];
      room.values[row][eight ^ at] = v[i];
    }
  }
};

// A different split of the keys changes where weights round. On short passes
// retain the rounding error in a second half, then multiply it by V too.
// A power of two brings small weights into range and cancels in the quotient.
struct Remainder {
  uint2 bits[Tiles][4];

  __device__ __forceinline__ float weigh(int i, int j, const Softmax& row, float x, float y, float z, float w, half* to) {
    const auto pair = [&](float p, float q, uint32_t& rest, half* at) {
      const float a = 4096.f * exp2_fast(p - row.peak), b = 4096.f * exp2_fast(q - row.peak);
      const half2 high = __floats2half2_rn(a, b);
      const float2 rounded = __half22float2(high);
      *reinterpret_cast<half2*>(at) = high;
      rest = as_bits(__floats2half2_rn(a - rounded.x, b - rounded.y));
      return a + b;
    };
    return pair(x, y, bits[i][j].x, to) + pair(z, w, bits[i][j].y, to + 4);
  }

  __device__ __forceinline__ void put(Room& room, int first, int column) const {
#pragma unroll
    for (int i = 0; i < Tiles; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        half* at = room.weights[first + i * 8 + (j & 2)] + column + (j & 1) * 32;
        *reinterpret_cast<uint32_t*>(at) = bits[i][j].x;
        *reinterpret_cast<uint32_t*>(at + 4) = bits[i][j].y;
      }
  }
};

// Bits 0 to n - 1 of a word.
__device__ __forceinline__ unsigned lowest(int n) { return n <= 0 ? 0u : n > 31 ? ~0u : ~(~0u << n); }

template <bool Window, bool Short>
__global__ __launch_bounds__(Threads, 1) void prompt_kernel(Prompt a) {
  extern __shared__ __align__(16) char bytes[];
  Room& room = *reinterpret_cast<Room*>(bytes);
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const Seat seat(lane);

  // The last rows have the most keys: they come first. Blocks that start together look at the same keys.
  const int block = blockIdx.x, sharing = block - a.whole;
  const int tile = sharing < 0 ? a.shared + a.whole - 1 - block : sharing % a.shared, kv_head = tile % a.kv_heads;
  const auto row_of = [&](int n) { return a.row(tile, n); };
  const int before = __ldg(a.length) - a.rows;
  const int last = before + min(a.rows, row_of(Queries));  // behind the last key that one of the rows sees
  const int first = Window ? max(0, before + row_of(0) - (Back - 1)) : 0;
  int begin = first & -Step, end = last;
  if constexpr (Short) {
    const int part = sharing / a.shared;
    // Absolute group g belongs to part g mod parts even if the cut moves the beginning of the window.
    begin += ((part - begin / Step) & (a.parts - 1)) * Step;
  } else if (sharing >= 0) {
    // The borders are the same for all rows that are shared out.
    const int low = Window ? max(0, before - (Back - 1)) & -Step : 0, high = before + min(a.rows, a.row(a.shared + a.kv_heads - 1, 0));
    const int steps = (high - low + Step - 1) / Step, part = sharing / a.shared;
    begin = max(begin, low + steps * part / a.parts * Step);
    end = min(end, low + steps * (part + 1) / a.parts * Step);
  }

  const int advance = Short ? a.parts * Step : Step;
  Ahead<Step / Page> ahead;
  ahead.look(a, begin, first, last);
  ahead.bring(a, kv_head);
  ahead.look(a, begin + advance, first, last);

  constexpr int Mine = Queries / (Threads / 32);
#pragma unroll 1
  for (int half_of_them = 0; half_of_them < Mine; half_of_them += Mine / 2) {
    uint2 q[Mine / 2];
#pragma unroll
    for (int i = 0; i < Mine / 2; ++i) {
      const int n = warp * Mine + half_of_them + i;
      q[i] = row_of(n) < a.rows ? __ldcs(a.q + a.place(tile, n) / 4 + lane) : uint2{};
    }
#pragma unroll
    for (int i = 0; i < Mine / 2; ++i) {
      const int n = warp * Mine + half_of_them + i, row = row_of(n);
      const float* angles = Window ? a.angles + size_t(row < a.rows ? __ldg(a.positions + row) : 0) * Head : nullptr;
      reinterpret_cast<uint2*>(room.queries + n * Pitch + (lane >> 1))[lane & 1] = norm_and_turn<Window>(q[i], angles, a.eps);
    }
  }

  Softmax upper[Tiles], lower[Tiles];
  Wide out[Tiles];
#pragma unroll
  for (int i = 0; i < Tiles; ++i) out[i].clear();
  const bool live = row_of(warp * Mine) < a.rows;

#pragma unroll 1
  for (int step = begin; step < end; step += advance) {
    ahead.put_down(room);
    __syncthreads();
    Tile s[Tiles][Tiles];
    if (live) {
#pragma unroll
      for (int i = 0; i < Tiles; ++i)
#pragma unroll
        for (int j = 0; j < Tiles; ++j) s[i][j].clear();
      const uint4* queries = room.queries + (warp * Mine + seat.line) * Pitch;
      const uint4* keys = room.keys + key_start(seat.group * 8 + seat.line);
#pragma unroll 2
      for (int e = 0; e < Head / 8; ++e) {
        uint4 q[Tiles], k[Tiles];
#pragma unroll
        for (int i = 0; i < Tiles; ++i) q[i] = queries[i * 8 * Pitch + e];
#pragma unroll
        for (int j = 0; j < Tiles; ++j) k[j] = keys[j * 4 * KeyStride + e];
#pragma unroll
        for (int i = 0; i < Tiles; ++i)
#pragma unroll
          for (int j = 0; j < Tiles; ++j) s[i][j].add_row_column(make_uint2(q[i].x, q[i].y), make_uint2(k[j].x, k[j].y));
#pragma unroll
        for (int i = 0; i < Tiles; ++i)
#pragma unroll
          for (int j = 0; j < Tiles; ++j) s[i][j].add_row_column(make_uint2(q[i].z, q[i].w), make_uint2(k[j].z, k[j].w));
      }
    }

    // Issue the loads for the next step after QK. They can still finish
    // during the softmax and PV, and do not compete with the reads of Q.
    if (step + advance < end) {
      ahead.bring(a, kv_head);
      ahead.look(a, step + 2 * advance, first, last);
    }
    if (live) {
#pragma unroll
      for (int i = 0; i < Tiles; ++i)
#pragma unroll
        for (int j = 0; j < Tiles; ++j) s[i][j].scale(a.scale, a.scale);

      // Only the two ends of a window and the causal edge need a mask.
      const int sees = before + row_of(warp * Mine) + 1 - step, extra = 8 / a.together();
      if (sees < Step || (Window && sees + extra > Back)) {
#pragma unroll
        for (int i = 0; i < Tiles; ++i)
#pragma unroll
          for (int j = 0; j < Tiles; ++j) {
            const int n = sees + i * extra - j * 32;
            const unsigned seen = (lowest(n) & ~lowest(Window ? n - Back : 0)) >> seat.column;
            Tile& x = s[i][j];
            if (!(seen & 1)) x.v0 = x.v2 = -INFINITY;
            if (!(seen & 2)) x.v1 = x.v3 = -INFINITY;
            if (!(seen & 16)) x.v4 = x.v6 = -INFINITY;
            if (!(seen & 32)) x.v5 = x.v7 = -INFINITY;
          }
      }
      float top[Tiles], bottom[Tiles];
      bool raised = false;
#pragma unroll
      for (int i = 0; i < Tiles; ++i) {
        const Tile &x = s[i][0], &y = s[i][1];
        const auto largest = [](float p, float q, float r, float s) { return fmaxf(fmaxf(p, q), fmaxf(r, s)); };
        top[i] = fmaxf(largest(x.v0, x.v1, x.v4, x.v5), largest(y.v0, y.v1, y.v4, y.v5));
        bottom[i] = fmaxf(largest(x.v2, x.v3, x.v6, x.v7), largest(y.v2, y.v3, y.v6, y.v7));
        raised |= top[i] > upper[i].peak || bottom[i] > lower[i].peak;
      }

      // A warp vote saves four reductions and the rescale when no peak moves.
      float u[Tiles] = {1.f, 1.f}, l[Tiles] = {1.f, 1.f};
      if (__any_sync(~0u, raised)) {
#pragma unroll
        for (int i = 0; i < Tiles; ++i) {
          u[i] = upper[i].raise(top[i]);
          l[i] = lower[i].raise(bottom[i]);
          out[i].scale(u[i], l[i]);
        }
      }
      Remainder rest;
#pragma unroll
      for (int i = 0; i < Tiles; ++i) {
        const Tile &x = s[i][0], &y = s[i][1];
        half* weights = room.weights[warp * Mine + i * 8 + seat.row] + seat.column;
        half* below = weights + 2 * (Step + 8);
        const auto weigh = [&](int j, const Softmax& row, float p, float q, float r, float t, half* to) {
          if constexpr (Short) return rest.weigh(i, j, row, p, q, r, t, to);
          else return row.weigh(p, q, r, t, to);
        };
        upper[i].add(u[i], weigh(0, upper[i], x.v0, x.v1, x.v4, x.v5, weights) + weigh(1, upper[i], y.v0, y.v1, y.v4, y.v5, weights + 32));
        lower[i].add(l[i], weigh(2, lower[i], x.v2, x.v3, x.v6, x.v7, below) + weigh(3, lower[i], y.v2, y.v3, y.v6, y.v7, below + 32));
      }
#pragma unroll 1
      for (int pass = 0; pass < (Short ? 2 : 1); ++pass) {
        if constexpr (Short) {
          if (pass) {
            __syncwarp();
            rest.put(room, warp * Mine + seat.row, seat.column);
          }
        }
        __syncwarp();
        const uint4* weights = reinterpret_cast<const uint4*>(room.weights[warp * Mine + seat.line]);
        const int row = seat.line & 3;
        const int eight = (seat.group * 2 + (seat.line >> 2)) ^ (row & 1) ^ ((row & 2) << 1);
        const uint4* values = room.values[row] + eight;
#pragma unroll 1
        for (int e = 0; e < Step / 8; ++e) {
          uint4 p[Tiles];
#pragma unroll
          for (int i = 0; i < Tiles; ++i) p[i] = weights[i * 8 * (Step / 8 + 1) + e];
#pragma unroll
          for (int f = 0; f < 2; ++f) {
            // Rows e * 8 + f * 4 and the three behind it.
            const uint4* v = values + (e * 8 + f * 4) * (Head / 8);
            const uint4 lo = v[0], hi = v[8];
            const uint2 v0 = make_uint2(lo.x, lo.y), v1 = make_uint2(lo.z, lo.w);
            const uint2 v2 = make_uint2(hi.x, hi.y), v3 = make_uint2(hi.z, hi.w);
#pragma unroll
            for (int i = 0; i < Tiles; ++i) {
              const uint2 by = f ? make_uint2(p[i].z, p[i].w) : make_uint2(p[i].x, p[i].y);
              out[i].t0.add_row_row(by, v0);
              out[i].t1.add_row_row(by, v1);
              out[i].t2.add_row_row(by, v2);
              out[i].t3.add_row_row(by, v3);
            }
          }
        }
      }
    }
    __syncthreads();
  }

  const auto for_tiles = [&](const auto& what) {
#pragma unroll
    for (int i = 0; i < Tiles; ++i) {
      const int n = warp * Mine + i * 8 + seat.row;
      if (row_of(n) >= a.rows) return;
      what(out[i], upper[i], lower[i], n);
    }
  };
  // Each 16-byte V read feeds two adjacent sets of four columns. The
  // first tile holds columns 0..3 and 8..11, the second the other eight.
  const int column = seat.column + seat.group * 8;
  const auto for_pairs = [](const Tile& x, size_t up, size_t down, const auto& what) {
    what(up, x.v0, x.v1, true);
    what(up + 8, x.v4, x.v5, true);
    what(down, x.v2, x.v3, false);
    what(down + 8, x.v6, x.v7, false);
  };
  const auto for_wide = [&](const Wide& x, size_t up, size_t down, const auto& what) {
    for_pairs(x.t0, up, down, what);
    for_pairs(x.t1, up + 4, down + 4, what);
    for_pairs(x.t2, up + 64, down + 64, what);
    for_pairs(x.t3, up + 68, down + 68, what);
  };
  if (!Short && sharing < 0) {
    for_tiles([&](const Wide& x, const Softmax& upper, const Softmax& lower, int n) {
      const float by_up = __frcp_rn(upper.sum), by_down = __frcp_rn(lower.sum);
      for_wide(x, a.place(tile, n) + column, a.place(tile, n + 2) + column, [&](size_t to, float left, float right, bool up) {
        const float2 gate = __half22float2(__ldg(reinterpret_cast<const half2*>(a.gate + to)));
        const float by = up ? by_up : by_down;
        *reinterpret_cast<half2*>(a.output + to) = __floats2half2_rn(left * by / (1.f + __expf(-gate.x)), right * by / (1.f + __expf(-gate.y)));
      });
    });
  } else {
    float* found = a.sums + size_t(sharing) * Found;
    float2* weights = reinterpret_cast<float2*>(found + Queries * Head);
    for_tiles([&](const Wide& x, const Softmax& upper, const Softmax& lower, int n) {
      if (seat.column == 0) weights[n] = make_float2(upper.peak, upper.sum), weights[n + 2] = make_float2(lower.peak, lower.sum);
      for_wide(x, n * Head + column, (n + 2) * Head + column,
               [&](size_t to, float left, float right, bool) { *reinterpret_cast<float2*>(found + to) = make_float2(left, right); });
    });
  }
}

// Each query visits 96-key groups in fixed stripes. Stripe s starts at
// group s and takes every Stripes-th group. Its peak and sum therefore
// never depend on the width of this pass or its place in a wave.
constexpr int Mine = Queries / (Threads / 32);
// First measured history where 96 keys won at all 12 widths and head counts
// on a V100. All ranks of a pass use the same length estimate.
constexpr int LongHistory = 19456;
constexpr int Stripes = 8;
constexpr int Pieces = 3;
constexpr int Span = Pieces * 32;
constexpr int Advance = Span * Stripes;
static_assert(Span == 6 * Page && MostParts / Stripes > 0);

struct LongRoom {
  uint4 queries[Queries * Pitch];
  uint4 keys[Span * (Head / 8)], values[Span][Head / 8];
  half weights[Queries][40];  // one group of 32 at a time, eight more to shift the banks
};
static_assert(sizeof(LongRoom) == 94208);

// A lane sums the unrounded weights. Its product with V takes half
// weights, 32 keys at a time. The eight lanes of a row add up once,
// after the last step of this stripe.
__device__ __forceinline__ void product(LongRoom& room, const Seat& seat, float scale, const Tile (&score)[Tiles][Pieces],
                                        Softmax* upper, Softmax* lower, Wide* out) {
  const int lane = threadIdx.x & 31, base = (threadIdx.x >> 5) * Mine;
#pragma unroll
  for (int j = 0; j < Pieces; ++j) {
#pragma unroll
    for (int i = 0; i < Tiles; ++i) {
      const auto weigh = [&](Softmax& sum, int row, float a, float b, float c, float d) {
        const auto weight = [&](float x) { return exp2_fast(fmaf(x, scale, -sum.peak)); };
        const float x = weight(a), y = weight(b), z = weight(c), w = weight(d);
        sum.sum += (x + y) + (z + w);
        const half2 lo = __floats2half2_rn(x, y), hi = __floats2half2_rn(z, w);
        // Store 0,1,4,5 beside one another, then 2,3,6,7. Read V in that order below.
        *reinterpret_cast<uint2*>(room.weights[row] + seat.column + (lane & 2)) = make_uint2(as_bits(lo), as_bits(hi));
      };
      const Tile& x = score[i][j];
      const int row = base + i * 8 + seat.row;
      weigh(upper[i], row, x.v0, x.v1, x.v4, x.v5);
      weigh(lower[i], row + 2, x.v2, x.v3, x.v6, x.v7);
    }
    __syncwarp();
    const auto* weights = reinterpret_cast<const uint4*>(room.weights[base + seat.line]);
    const int line = (lane & 1) | ((lane & 2) << 1);
    const int column = (seat.group * 2 + (lane >> 4)) ^ line;
#pragma unroll 4
    for (int e = 0; e < 4; ++e) {
      const uint4 left = weights[e], right = weights[40 + e];
#pragma unroll
      for (int f = 0; f < 2; ++f) {
        const int row = j * 32 + e * 8 + f * 2 + line;
        const uint4 lo = room.values[row][column], hi = room.values[row][column + 8];
#pragma unroll
        for (int i = 0; i < Tiles; ++i) {
          const uint4 a = i ? right : left;
          const uint2 by = f ? make_uint2(a.z, a.w) : make_uint2(a.x, a.y);
          out[i].t0.add_row_row(by, make_uint2(lo.x, lo.y));
          out[i].t1.add_row_row(by, make_uint2(lo.z, lo.w));
          out[i].t2.add_row_row(by, make_uint2(hi.x, hi.y));
          out[i].t3.add_row_row(by, make_uint2(hi.z, hi.w));
        }
      }
    }
    __syncwarp();
  }
}

__global__ __launch_bounds__(Threads, 1) void long_kernel(Prompt a) {
  extern __shared__ __align__(16) char bytes[];
  LongRoom& room = *reinterpret_cast<LongRoom*>(bytes);
  const int t = threadIdx.x, warp = t >> 5, tile = blockIdx.x, kv_head = tile % a.kv_heads;
  const Seat seat(t & 31);
  const int before = __ldg(a.length) - a.rows;
  const int end = before + min(a.rows, a.row(tile, Queries));
  const int begin = blockIdx.y * Span;
  Ahead<Span / Page> ahead;
  ahead.look(a, begin, 0, end);
  ahead.bring(a, kv_head);

  const int lane = t & 31;
#pragma unroll 1
  for (int base = warp * Mine; base < (warp + 1) * Mine; base += 8) {
    uint2 rows[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int n = base + i;
      rows[i] = a.row(tile, n) < a.rows ? __ldcs(a.q + a.place(tile, n) / 4 + lane) : uint2{};
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      auto* q = reinterpret_cast<uint2*>(room.queries + (base + i) * Pitch);
      q[lane] = norm_and_turn<false>(rows[i], nullptr, a.eps);
    }
  }

  Softmax upper[Tiles], lower[Tiles];
  Wide out[Tiles];
#pragma unroll
  for (int i = 0; i < Tiles; ++i) out[i].clear();
  const int row = a.row(tile, warp * Mine);
#pragma unroll 1
  for (int step = begin; step < end; step += Advance) {
#pragma unroll
    for (int j = 0; j < Span / Page; ++j) {
      const int r = j * Page + (t >> 4), eight = t & 15;
      room.keys[staggered_eights(r, eight)] = ahead.k[j];
      room.values[r][eight ^ (r & 5)] = ahead.v[j];
    }
    __syncthreads();
    // Every warp, including one with padded queries, brings six
    // page addresses during QK and the next keys and values during PV.
    ahead.look(a, step + Advance, 0, end);
    Tile score[Tiles][Pieces];
#pragma unroll
    for (int i = 0; i < Tiles; ++i)
#pragma unroll
      for (int j = 0; j < Pieces; ++j) score[i][j].clear();
    const int line = seat.group * 8 + seat.line;
    const uint4* queries = room.queries + (warp * Mine + seat.line) * Pitch;
    const uint4* keys = room.keys + line * (Head / 8);
    const int shift = staggered_eights(line, 0) & 15;
#pragma unroll 16
    for (int e = Head / 8 - 1; e >= 0; --e) {
      uint4 q[Tiles], k[Pieces];
#pragma unroll
      for (int i = 0; i < Tiles; ++i) q[i] = queries[i * 8 * Pitch + e];
#pragma unroll
      for (int j = 0; j < Pieces; ++j) k[j] = keys[j * 32 * (Head / 8) + (e ^ shift)];
#pragma unroll
      for (int i = 0; i < Tiles; ++i)
#pragma unroll
        for (int j = 0; j < Pieces; ++j) score[i][j].add_row_column(make_uint2(q[i].x, q[i].y), make_uint2(k[j].x, k[j].y));
#pragma unroll
      for (int i = 0; i < Tiles; ++i)
#pragma unroll
        for (int j = 0; j < Pieces; ++j) score[i][j].add_row_column(make_uint2(q[i].z, q[i].w), make_uint2(k[j].z, k[j].w));
    }
    const int sees = before + row + 1 - step;
    if (sees < Span) {
#pragma unroll
      for (int i = 0; i < Tiles; ++i)
#pragma unroll
        for (int j = 0; j < Pieces; ++j) {
          const unsigned seen = lowest(sees + i * (8 / a.together()) - j * 32) >> seat.column;
          Tile& x = score[i][j];
          if (!(seen & 1)) x.v0 = x.v2 = -INFINITY;
          if (!(seen & 2)) x.v1 = x.v3 = -INFINITY;
          if (!(seen & 16)) x.v4 = x.v6 = -INFINITY;
          if (!(seen & 32)) x.v5 = x.v7 = -INFINITY;
        }
    }
    float top[Tiles], bottom[Tiles];
    bool raised = false;
#pragma unroll
    for (int i = 0; i < Tiles; ++i) {
      float u = -FLT_MAX, l = -FLT_MAX;
#pragma unroll
      for (int j = 0; j < Pieces; ++j) {
        const Tile& x = score[i][j];
        u = fmaxf(u, fmaxf(fmaxf(x.v0, x.v1), fmaxf(x.v4, x.v5)));
        l = fmaxf(l, fmaxf(fmaxf(x.v2, x.v3), fmaxf(x.v6, x.v7)));
      }
      top[i] = u * a.scale;
      bottom[i] = l * a.scale;
      raised |= top[i] > upper[i].peak || bottom[i] > lower[i].peak;
    }
    if (__any_sync(~0u, raised)) {
#pragma unroll
      for (int i = 0; i < Tiles; ++i) {
        const float u = upper[i].raise(top[i]), l = lower[i].raise(bottom[i]);
        upper[i].sum *= u;
        lower[i].sum *= l;
        out[i].scale(u, l);
      }
    }
    if (step + Advance < end) ahead.bring(a, kv_head);
    product(room, seat, a.scale, score, upper, lower, out);
    __syncthreads();
  }
  float* found = a.sums + size_t(blockIdx.y * a.shared + blockIdx.x) * Found;
  float2* weights = reinterpret_cast<float2*>(found + Queries * Head);
#pragma unroll
  for (int i = 0; i < Tiles; ++i) {
    const int n = warp * Mine + i * 8 + seat.row;
    const float up = row_sum(upper[i].sum), down = row_sum(lower[i].sum);
    if (seat.column == 0) {
      weights[n] = make_float2(upper[i].peak, up);
      weights[n + 2] = make_float2(lower[i].peak, down);
    }
    const auto put = [&](const Tile& x, int offset) {
      float* pair = found + n * Head + seat.column + seat.group * 8 + offset;
      *reinterpret_cast<float2*>(pair) = make_float2(x.v0, x.v1);
      *reinterpret_cast<float2*>(pair + 8) = make_float2(x.v4, x.v5);
      *reinterpret_cast<float2*>(pair + 2 * Head) = make_float2(x.v2, x.v3);
      *reinterpret_cast<float2*>(pair + 2 * Head + 8) = make_float2(x.v6, x.v7);
    };
    put(out[i].t0, 0);
    put(out[i].t1, 4);
    put(out[i].t2, 64);
    put(out[i].t3, 68);
  }
}

// Adds up what the blocks that shared a tile's keys found: a warp a query.
__global__ __launch_bounds__(Threads) void gather_kernel(Prompt a) {
  const int tile = blockIdx.x, lane = threadIdx.x & 31, n = blockIdx.y * (Threads / 32) + (threadIdx.x >> 5);
  if (a.row(tile, n) >= a.rows) return;
  const auto found = [&](int part) { return a.sums + size_t(part * a.shared + tile) * Found; };
  const auto weight = [&](int part) { return __ldcs(reinterpret_cast<const float2*>(found(part) + Queries * Head) + n); };
  float peak = -FLT_MAX;
#pragma unroll 4
  for (int part = 0; part < a.parts; ++part) peak = fmaxf(peak, weight(part).x);
  float total = 0.f;
  float4 sum{};
#pragma unroll 4
  for (int part = 0; part < a.parts; ++part) {
    const float2 w = weight(part);
    const float4 x = __ldcs(reinterpret_cast<const float4*>(found(part)) + n * (Head / 4) + lane);
    const float by = exp2_fast(w.x - peak);
    total += by * w.y;
    sum = make_float4(sum.x + by * x.x, sum.y + by * x.y, sum.z + by * x.z, sum.w + by * x.w);
  }
  const size_t to = a.place(tile, n) + lane * 4;
  const uint2 gates = __ldg(reinterpret_cast<const uint2*>(a.gate + to));
  const float2 low = as_floats(gates.x), high = as_floats(gates.y);
  const auto shut = [&](float x, float gate) { return x * __frcp_rn(total) / (1.f + __expf(-gate)); };
  *reinterpret_cast<uint2*>(a.output + to) = make_uint2(as_bits(__floats2half2_rn(shut(sum.x, low.x), shut(sum.y, low.y))),
                                                        as_bits(__floats2half2_rn(shut(sum.z, high.x), shut(sum.w, high.y))));
}

const Kernels walkers(sizeof(Room), prompt_kernel<true, true>, prompt_kernel<false, true>,
                      prompt_kernel<true, false>, prompt_kernel<false, false>);
const Kernels histories(sizeof(LongRoom), long_kernel);
const Kernels adders(gather_kernel);

template <class Door>
Prompt common(const Door& d, bool eight = false) {
  return {static_cast<const uint2*>(d.q),
          static_cast<const half*>(d.gate),
          nullptr,
          static_cast<const int*>(d.length),
          nullptr,
          static_cast<const int*>(d.table),
          static_cast<const uint4*>(d.keys),
          static_cast<const uint4*>(d.values),
          static_cast<float*>(d.sums),
          static_cast<half*>(d.output),
          d.rows,
          d.heads,
          d.kv_heads,
          d.eps,
          d.scale * Log2OfE,
          0,
          0,
          1,
          eight};
}

// Into how many parts the keys of `tiles` tiles are cut, if each walks along `steps`. A block costs as much as `Start`
// steps before its first one and behind its last, the second program as much as `Sums`.
constexpr int parts_for(int tiles, int steps) {
  constexpr float Start = 1.5f, Sums = 2.f;
  int best = 1;
  float least = steps + Start;
  for (int parts = 2; tiles * parts <= MostParts; ++parts) {
    const float takes = (tiles * parts + Processors - 1) / Processors * ((steps + parts - 1) / parts + Start) + Sums;
    if (takes < least) best = parts, least = takes;
  }
  return best;
}
static_assert(parts_for(10, 34) == 7 && parts_for(63, 400) == 5 && parts_for(10, 2) == 1 && parts_for(79, 34) == 1);

template <bool Window>
int32_t go(const char* door, Prompt a, int expected, void* queue) {
  const int together = a.heads / a.kv_heads;
  if (a.heads % a.kv_heads || (together != 8 && together != 16)) return refuse(door, "it takes 8 or 16 heads for each head of K and V");
  const int block_rows = Queries / together, tiles = (a.rows + block_rows - 1) / block_rows * a.kv_heads;
  const bool fixed = a.rows <= ShortRows;
  if (!Window && !fixed && expected - a.rows >= LongHistory) {
    // Each batch of 40 tiles fills four waves. Give the last rows, which
    // have the most keys, the first full waves. Leave the end of the pass
    // fixed so length minus batch.rows gives the right absolute position.
    constexpr int Batch = MostParts / Stripes;
    static_assert(Batch % 2 == 0);  // both KV heads of a row always travel together
    for (int left = tiles; left > 0;) {
      Prompt batch = a;
      batch.parts = Stripes;
      batch.shared = min(left, Batch);
      left -= batch.shared;
      const int first = left / a.kv_heads * block_rows;
      const size_t skip = size_t(first) * a.heads * Head;
      batch.rows -= first;
      batch.q += skip / 4;
      batch.gate += skip;
      batch.output += skip;
      if (const int32_t code = launch(door, long_kernel, dim3(batch.shared, Stripes), Threads, batch, queue)) return code;
      if (const int32_t code = launch(door, gather_kernel, dim3(batch.shared, Queries / (Threads / 32)), Threads, batch, queue)) return code;
    }
    return 0;
  }
  if (fixed) {
    a.shared = tiles;
    a.parts = (Window ? WindowParts : FullParts) / a.heads;
  } else {
    a.shared = tiles % Processors;
    const int keys = max(expected - a.rows, 0) + min(a.rows, a.shared / a.kv_heads * block_rows);
    a.parts = a.shared ? parts_for(a.shared, (Window ? min(keys, Back + Step) : keys) / Step + 1) : 1;
    if (a.parts == 1) a.shared = 0;
  }
  a.whole = tiles - a.shared;
  const auto walk = fixed ? prompt_kernel<Window, true> : prompt_kernel<Window, false>;
  const int32_t said = launch(door, walk, dim3(a.whole + a.shared * a.parts), Threads, a, queue);
  return said || !a.shared ? said : launch(door, gather_kernel, dim3(a.shared, Queries / (Threads / 32)), Threads, a, queue);
}

}  // namespace
}  // namespace honeypot

using namespace honeypot;

int32_t attention_prompt_window(const attention_prompt_window_t* d, void* queue) {
  Prompt a = common(*d);
  a.angles = static_cast<const float*>(d->angles);
  a.positions = static_cast<const int*>(d->positions);
  return go<true>("attention_prompt_window", a, d->expected, queue);
}

int32_t attention_prompt_all(const attention_prompt_all_t* d, void* queue) {
  return go<false>("attention_prompt_all", common(*d), d->expected, queue);
}

int32_t attention_prompt_eight(const attention_prompt_eight_t* d, void* queue) {
  return go<false>("attention_prompt_eight", common(*d, true), d->expected, queue);
}
