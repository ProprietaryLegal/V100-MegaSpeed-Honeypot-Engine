// SPDX-License-Identifier: Apache-2.0
// PLI Labs. Products of a lightly used expert. Each thread takes 128 bytes of
// weights per output in one request group. The 16 pairs of strips of W1 and the
// 12 of W2 belong to warps by turns. On short tiles the last four pairs have a single reader.
// At 24 rows the input and all of W1's result fit together in 84 KB. The order
// of the sums and the rounding are the same as in nano_read.cuh.
#pragma once
#include "../common/lines.cuh"
#include "nano_read.cuh"

namespace honeypot::nano_experts {
using namespace honeypot::lines;
using nano_read::Plan;

constexpr int Taken = 768, Inner = 1024;       // what an expert takes and gives, and its own width on a card
constexpr int Fed = Taken;  // 16-byte words per eight input rows

// The outputs of a pair of strips that a thread multiplies with: of the first strip this one, of the second the one four outputs on. `at` counts 32 inputs: sixteen bytes of codes, one of
// scales.
struct Source {
  const void *codes, *scales;
  int at, pitch;
};

// The weights of a pair of strips on their way. `Q` times 32 inputs come together.
constexpr int Q = 8;
struct Stream {
  uint4 now[2][Q];
  uint2 scale[2];

  __device__ __forceinline__ void fetch(const Source& s, int piece) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const auto* const from = static_cast<const uint8_t*>(s.scales) + (s.at + piece * Q) + n * 4 * s.pitch;
      scale[n] = __ldg(reinterpret_cast<const uint2*>(from));
    }
    const uint4* const from = static_cast<const uint4*>(s.codes) + (s.at + piece * Q);
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int i = 0; i < Q; ++i) now[n][i] = __ldg(from + n * 4 * s.pitch + i);
  }
  // 32 inputs on.
  __device__ __forceinline__ void on() {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      scale[n].x = __funnelshift_r(scale[n].x, scale[n].y, 8);
      scale[n].y >>= 8;
#pragma unroll
      for (int i = 0; i + 1 < Q; ++i) now[n][i] = now[n][i + 1];
    }
  }
  // The scale of 32 weights, a power of two. `shift` lifts a matrix so that its smallest codes stay halves; it is taken back from the sums.
  __device__ __forceinline__ half2 factor(int n, int shift) const {
    const unsigned raw = scale[n].x & 255;
    const int e = int(raw) + shift;
    return __float2half2_rn(raw && e >= 103 ? __uint_as_float(unsigned(e) << 23) : 0.f);
  }
  // Eight weights: 0, 1/2, 1, 3/2, 2, 3, 4, 6 and a sign, times 2^-14 and the factor.
  __device__ __forceinline__ void weights(int n, int eighth, half2 factor, uint2 (&b)[2]) const {
    const uint4& w = now[n][0];
    const unsigned q = eighth == 0 ? w.x : eighth == 1 ? w.y : eighth == 2 ? w.z : w.w;
    const unsigned low = ((q << 4) & 0x80808080u) | ((q << 1) & 0x0e0e0e0eu), high = (q & 0x80808080u) | ((q >> 3) & 0x0e0e0e0eu);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const unsigned bytes = __byte_perm(low, high, 0x5140 + j * 0x2222), one = __byte_perm(bytes, 0, 0x1404), two = __byte_perm(bytes, 0, 0x3424);
      b[j].x = as_bits(__hmul2(*reinterpret_cast<const half2*>(&one), factor));
      b[j].y = as_bits(__hmul2(*reinterpret_cast<const half2*>(&two), factor));
    }
  }
};

// Adds `Steps` times 32 inputs of G times eight rows for a pair of strips. A group's rows lie `pitch` words from the next one's, eight inputs of its eight rows beside each other: of the k-th
// eight of a step row r is r ^ k * Turn. `from`: the place of the thread's row at a step's begin.
template <int Steps, int Turn, int G, class From>
__device__ __forceinline__ void add_up(honeypot::Tile (&sum)[G][2], const uint4* room, int pitch, const From& from, int shift, const Source& own) {
  static_assert(Steps % Q == 0);
  Stream s;
#pragma unroll 1
  for (int step = 0; step < Steps; ++step) {
    if (step % Q == 0) s.fetch(own, step / Q);
    const half2 factor[2] = {s.factor(0, shift), s.factor(1, shift)};
    const int at = from(step);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      uint2 b[2][2];
      s.weights(0, k, factor[0], b[0]);
      s.weights(1, k, factor[1], b[1]);
      // Volatile, or the compiler joins the two halves of a word and keeps every group's rows in registers that it does not have.
      const auto* const rows = reinterpret_cast<const volatile unsigned long long*>(room + k * 8 + (at ^ k * Turn));
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int g = 0; g < G; ++g) {
          const unsigned long long x = rows[g * pitch * 2 + h];
          const uint2 a = make_uint2(unsigned(x), unsigned(x >> 32));
          sum[g][0].add_row_column(a, b[0][h]);
          sum[g][1].add_row_column(a, b[1][h]);
        }
    }
    s.on();
  }
}

__device__ __forceinline__ uint4 rounded(Eight v, float scale) {
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] *= scale;
  return close(v);
}

// (16 tanh(max(x, 0) / 16))^2 of eight halves, from the table. Most are negative and need no look. What is no number goes the table's way.
__device__ __forceinline__ uint4 bent(const half* table, uint4 v) {
  const auto two = [&](unsigned bits) {
    const unsigned a = bits & 0xffff, b = bits >> 16;
    half x = __ushort_as_half(0), y = x;
    if (a - 0x8000u > 0x7c00u) x = __ldg(table + a);
    if (b - 0x8000u > 0x7c00u) y = __ldg(table + b);
    return unsigned(__half_as_ushort(x)) | unsigned(__half_as_ushort(y)) << 16;
  };
  return make_uint4(two(v.x), two(v.y), two(v.z), two(v.w));
}

// A tile of the plan. Read once more where it is needed again: a register that keeps it through a product is one that the product lacks.
struct Which {
  int rows, expert, base;
  __device__ __forceinline__ Which(const Plan& plan, int index) {
    const unsigned word = *const_cast<const volatile int*>(&plan.tiles[index]);
    rows = (word >> 25) + 1;
    expert = word >> 16 & 511;
    base = word & 0xffff;
  }
};

template <int G>
__device__ __forceinline__ void small_rows(const experts_nano_read_t& d, const Plan& plan, int index, const Which& of, uint4* room) {
  static_assert(G <= 3);
  constexpr int Output = G * Fed;
  static_assert((Output + G * Inner) * sizeof(uint4) <= nano_read::kWholeSharedBytes);
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  const Seat seat(lane);
  const int output = column_of(seat.group * 8 + seat.line);
  const auto source = [&](const void* codes, const void* scales, int outputs, int inputs, int pair) {
    return Source{codes, scales, (of.expert * outputs + pair * 64 + output) * (inputs / 32), inputs / 32};
  };
  const auto one = [&](int pair) { return source(d.w1, d.s1, Inner, Taken, pair); };
  const auto two = [&](int pair) { return source(d.w2, d.s2, Taken, Inner, pair); };

  {
    // The rows: a warp has two of each group and whole lines of them. What a group lacks to eight is its last row again; it is multiplied with the others and never written.
    const int row = (warp & 3) * 2 + (lane >> 4), word = (warp >> 2) * 16 + (lane & 15);
    uint4 x[3 * G];
#pragma unroll
    for (int i = 0; i < 3 * G; ++i)
      x[i] = __ldg(static_cast<const uint4*>(d.x) + plan.perm[of.base + min(i / 3 * 8 + row, of.rows - 1)] / 10 * (Taken / 8) + word + i % 3 * 32);
#pragma unroll
    for (int i = 0; i < 3 * G; ++i) room[i / 3 * Fed + (word + i % 3 * 32) * 8 + (row ^ (word & 7))] = x[i];
  }
  honeypot::Tile sum[G][2];
  const auto clear = [&] {
#pragma unroll
    for (int g = 0; g < 2 * G; ++g) sum[g / 2][g % 2].clear();
  };
  // Where the second product reads what the first one made: eight numbers of a row are a word.
  const auto place = [&](int pair, int g, int i) {
    const int word = pair * 8 + seat.group * 2 + (lane >> 1 & 1);
    return Output + g * Inner + word * 8 + ((seat.row + 2 * i) ^ (word & 3) * 2);
  };
  const auto made = [&](int g, int i, float scale) { return rounded(i ? lower(sum[g][0], sum[g][1]) : upper(sum[g][0], sum[g][1]), scale); };

  const int shift1 = plan.shift[0][of.expert], shift2 = plan.shift[1][of.expert];
  const float back1 = ldexpf(16384.f, -shift1), back2 = ldexpf(16384.f, -shift2);
  const auto of_rows = [&](int step) { return step * 32 + (seat.line ^ (step & 1) * 4); };
  const auto of_bent = [&](int step) { return step * 32 + seat.line; };
  __syncthreads();
#pragma unroll 1
  for (int pair = warp; pair < Inner / 64; pair += 8) {
    clear();
    add_up<Taken / 32, 1>(sum, room, Fed, of_rows, shift1, one(pair));
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int i = 0; i < 2; ++i) room[place(pair, g, i)] = bent(plan.activation, made(g, i, back1));
  }
  // A choice's place is at most 40,959. Both slots fit in one register.
  const Which again(plan, index);
  unsigned slots[G];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const auto slot = [&](int i) { return unsigned(plan.perm[again.base + min(g * 8 + seat.row + 2 * i, again.rows - 1)]); };
    slots[g] = slot(0) | slot(1) << 16;
  }
  __syncthreads();
#pragma unroll 1
  for (int pair = warp; pair < Taken / 64; pair += 8) {
    clear();
    add_up<Inner / 32, 2>(sum, room + Output, Inner, of_bent, shift2, two(pair));
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint4 v = made(g, i, back2);
        const int word = pair * 8 + seat.group * 2 + (lane >> 1 & 1);
        if (g * 8 + seat.row + 2 * i < again.rows)
          static_cast<uint4*>(d.mid)[size_t((slots[g] >> (16 * i)) & 0xffff) * (Taken / 8) + word] = v;
      }
  }
}

template <int G>
__device__ __forceinline__ void rows_of(const experts_nano_read_t& d, const Plan& plan, int index, const Which& of, uint4* room) {
  static_assert(G >= 4 && G <= 6);
  constexpr int Room = 6 * 1024, Bent = Inner / 2;
  // What the first pair of strips makes of the rows lies at the end of the room, the second's at its begin. As long as the rows are needed the first groups of the first may have no place yet.
  constexpr int First = Room - G * Bent, Waiting = (G * Fed - First + Bent - 1) / Bent > 0 ? (G * Fed - First + Bent - 1) / Bent : 0;
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  const Seat seat(lane);
  const int output = column_of(seat.group * 8 + seat.line);
  const auto source = [&](const void* codes, const void* scales, int outputs, int inputs, int pair) {
    return Source{codes, scales, (of.expert * outputs + pair * 64 + output) * (inputs / 32), inputs / 32};
  };
  const Source one[2] = {source(d.w1, d.s1, Inner, Taken, warp), source(d.w1, d.s1, Inner, Taken, warp + 8)};
  // The last four pairs split their rows between two warps. Only the
  // first warp writes the middle group when both have multiplied it.
  constexpr int Half = (G + 1) / 2;
  const int behind = warp < 4 ? 0 : G - Half;
  const Source two = source(d.w2, d.s2, Taken, Inner, warp), last = source(d.w2, d.s2, Taken, Inner, 8 + warp % 4);

  {
    // The rows: a warp has two of each group and whole lines of them. What a group lacks to eight is its last row again; it is multiplied with the others and never written.
    const int row = (warp & 3) * 2 + (lane >> 4), word = (warp >> 2) * 16 + (lane & 15);
    uint4 x[3 * G];
#pragma unroll
    for (int i = 0; i < 3 * G; ++i)
      x[i] = __ldg(static_cast<const uint4*>(d.x) + plan.perm[of.base + min(i / 3 * 8 + row, of.rows - 1)] / 10 * (Taken / 8) + word + i % 3 * 32);
#pragma unroll
    for (int i = 0; i < 3 * G; ++i) room[i / 3 * Fed + (word + i % 3 * 32) * 8 + (row ^ (word & 7))] = x[i];
  }
  honeypot::Tile sum[G][2];
  const auto clear = [&] {
#pragma unroll
    for (int g = 0; g < 2 * G; ++g) sum[g / 2][g % 2].clear();
  };
  // Where the second product reads what the first one made: eight numbers of a row are a word.
  const auto place = [&](int pair, int g, int i) {
    const int word = (pair & 7) * 8 + seat.group * 2 + (lane >> 1 & 1);
    return (pair < 8 ? First : 0) + g * Bent + word * 8 + ((seat.row + 2 * i) ^ (word & 3) * 2);
  };
  const auto made = [&](int g, int i, float scale) { return rounded(i ? lower(sum[g][0], sum[g][1]) : upper(sum[g][0], sum[g][1]), scale); };

  const int shift1 = plan.shift[0][of.expert], shift2 = plan.shift[1][of.expert];
  const float back1 = ldexpf(16384.f, -shift1), back2 = ldexpf(16384.f, -shift2);
  const auto of_rows = [&](int step) { return step * 32 + (seat.line ^ (step & 1) * 4); };
  const auto of_bent = [&](int step) { return (step < 16 ? First : 0) + (step & 15) * 32 + seat.line; };
  clear();
  __syncthreads();
  add_up<Taken / 32, 1>(sum, room, Fed, of_rows, shift1, one[0]);
  uint4 waits[Waiting ? Waiting : 1][2], late[G][2];
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 v = bent(plan.activation, made(g, i, back1));
      if (g < Waiting)
        waits[g < Waiting ? g : 0][i] = v;
      else
        room[place(warp, g, i)] = v;
    }
  clear();
  add_up<Taken / 32, 1>(sum, room, Fed, of_rows, shift1, one[1]);
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < 2; ++i) late[g][i] = bent(plan.activation, made(g, i, back1));
  // Where the thread's two rows of a group go: below 40,960, so both in one register.
  unsigned slots[G];
  {
    const Which again(plan, index);
#pragma unroll
    for (int g = 0; g < G; ++g) {
      const auto slot = [&](int i) { return unsigned(plan.perm[again.base + min(g * 8 + seat.row + 2 * i, again.rows - 1)]); };
      slots[g] = slot(0) | slot(1) << 16;
    }
  }
  __syncthreads();  // nobody needs the rows any more
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (g < Waiting) room[place(warp, g, i)] = waits[g < Waiting ? g : 0][i];
      room[place(warp + 8, g, i)] = late[g][i];
    }
  clear();
  __syncthreads();
  const auto give = [&](int rows, int pair, int g, int i, uint4 v) {
    if (g * 8 + seat.row + 2 * i < rows) static_cast<uint4*>(d.mid)[size_t(slots[g] >> 16 * i & 0xffff) * (Taken / 8) + pair * 8 + seat.group * 2 + (lane >> 1 & 1)] = v;
  };
  add_up<Inner / 32, 2>(sum, room, Bent, of_bent, shift2, two);
  const int rows = Which(plan, index).rows;
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < 2; ++i) give(rows, warp, g, i, made(g, i, back2));
  honeypot::Tile rest[Half][2];
#pragma unroll
  for (int g = 0; g < 2 * Half; ++g) rest[g / 2][g % 2].clear();
  add_up<Inner / 32, 2>(rest, room + behind * Bent, Bent, of_bent, shift2, last);
#pragma unroll
  for (int g = 0; g < Half; ++g)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int whole = g + behind;
      const uint4 v = rounded(i ? lower(rest[g][0], rest[g][1]) : upper(rest[g][0], rest[g][1]), back2);
#pragma unroll
      for (int k = 0; k < G; ++k)
        if (k == whole && (warp < 4 || k >= Half)) give(rows, 8 + warp % 4, k, i, v);
    }
}

// The tile-th of the plan.
__device__ __forceinline__ void tile(const experts_nano_read_t& d, int index, uint4* room) {
  const Plan& plan = nano_read::plan(d);
  if (index >= plan.count) return;
  const Which of(plan, index);
  switch ((of.rows + 7) >> 3) {
    case 1: small_rows<1>(d, plan, index, of, room); break;
    case 2: small_rows<2>(d, plan, index, of, room); break;
    case 3: small_rows<3>(d, plan, index, of, room); break;
    case 4: rows_of<4>(d, plan, index, of, room); break;
    case 5: rows_of<5>(d, plan, index, of, room); break;
    default: rows_of<6>(d, plan, index, of, room); break;
  }
}

__global__ __launch_bounds__(nano_read::kWholeThreads, 1) void alone(experts_nano_read_t d) {
  extern __shared__ __align__(16) uint4 room[];
  tile(d, blockIdx.x, room);
}
}  // namespace honeypot::nano_experts
