// SPDX-License-Identifier: Apache-2.0
// PLI Labs. The best 2,048 positions for each row that this card keeps of a long prompt.
//
// A position's score is that of its index key with four queries of the row, 128 numbers each: a product below zero counts nothing, the others are weighed and added.
//
// screen  all scores on the tensor cores, 32 rows (128 queries) by 128 keys at a time; the queries stay in the block's memory. A sheet keeps them as halves.
// choose  a block a row. Counting the halves gives the one at the cut. What is better by more than a step of a half is picked; what is within a step of the cut, a few dozen positions, is added up
//         again in FP32, in the order in which the short passes add it. Then the better score wins, and of two the same the earlier position. So the picks are those of the FP32 scores as long as
//         the tensor cores are nearer to them than half a step, a two-thousandth: they are, unless the products cancel to a thousandth of their size, and there nobody could tell which is the better.
#pragma once
#include "../common/tiles.cuh"
#include "../state/rows.cuh"

namespace honeypot::nano_pass {
using namespace honeypot::lines;
using namespace honeypot::rows;

constexpr int Best = 2048, Entry = 640, Index = 512;  // halves of a position: K 256, V 256, index key 128
constexpr int Numbers = 8;                            // what is known of a row: its mean, what its LayerNorm divides by, two free, the weights of its four index queries

struct Search {
  int own, first, pages, segments;  // rows, the first one's number in the pass, pages a chat, pieces that a band of 32 rows is searched in
  const int *where_at, *table;
  const half *asks, *cache;  // [own][4][128], [slots][640]
  const float* known;        // [own][Numbers]
  half* sheet;               // [own][16 pages]
  int* picked;               // [own][2048] in no order; nothing for a row that takes every position
};

// The chat that the rows belong to, side by side.
struct Chat {
  int begins;  // positions before the card's first row
  const int* table;
  template <class Job>
  __device__ __forceinline__ explicit Chat(const Job& a) {
    const int* const at = a.where_at + 2 * a.first;
    begins = at[0] < 0 ? -(1 << 24) : at[1];  // a pass that is nobody's
    table = a.table + size_t(max(at[0], 0)) * a.pages;
  }
  __device__ __forceinline__ int slot(int position) const { return __ldg(table + position / 16) * 16 + position % 16; }
};

constexpr int ScreenSteps = 4, ScreenShared = (ScreenSteps + 2) * tiles::Side * int(sizeof(uint4));

__global__ __launch_bounds__(128, 2) void screen(Search a) {
  using tiles::Side;
  constexpr int Steps = ScreenSteps, Window = 128;
  extern __shared__ uint4 room[];  // the queries, and two steps of 32 numbers of 128 keys
  const int t = threadIdx.x, line = t / 4, eighth = t % 4, band = 32 * blockIdx.y;
  const Chat chat(a);
  const int end = chat.begins + min(a.own, band + 32);
  if (end <= Best) return;
  const int windows = (end + Window - 1) / Window;
  const int from = windows * blockIdx.x / a.segments, to = windows * (blockIdx.x + 1) / a.segments;
  if (from == to) return;
  const Seat seat(t % 32);
  // Line 32 w + 8 h + l is query h of row 8 w + l: a thread ends with all four of its two rows.
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const half* const ask = a.asks + size_t(min(band + 8 * i + line % 8, a.own - 1)) * 512 + line / 8 * 128 + 8 * eighth;
#pragma unroll
    for (int d = 0; d < Steps; ++d) room[d * Side + i * 128 + spot(line, eighth)] = tiles::as_laid(line, eight(ask + 32 * d));
  }
  int slot[4];
  const auto turn = [&](int window) {
#pragma unroll
    for (int i = 0; i < 4; ++i) slot[i] = chat.slot(min(window * Window + column_of(line + 32 * i), end - 1));
  };
  const int row = band + t / 32 * 8 + seat.row, beside = column_of(seat);
  const auto weights = [&](int r) {
    const float4 w = reinterpret_cast<const float4*>(a.known + size_t(min(r, a.own - 1)) * Numbers)[1];
    const float root = 0.04419417382415922f;  // of 1/512
    return make_float4(w.x * root, w.y * root, w.z * root, w.w * root);
  };
  const float4 weight[2] = {weights(row), weights(row + 2)};
  uint4 next[4];
  const auto ask = [&](int step) {
#pragma unroll
    for (int i = 0; i < 4; ++i) next[i] = __ldg(reinterpret_cast<const uint4*>(a.cache + size_t(slot[i]) * Entry + Index + 32 * (step % Steps) + 8 * eighth));
  };
  const auto lay = [&](int step) {
#pragma unroll
    for (int i = 0; i < 4; ++i) room[(Steps + step % 2) * Side + 128 * i + spot(line, eighth)] = tiles::as_laid(line, next[i]);
  };
  turn(from);
  ask(0);
  lay(0);
  ask(1);
  tiles::Sixteen sum;
  sum.clear();
  const int queries = tiles::place(t / 32 * 32 + seat.line, 0), keys = 2 * Steps * Side + tiles::place(8 * seat.group + seat.line, 0);
  __syncthreads();
#pragma unroll 1
  for (int window = from; window < to; ++window) {
#pragma unroll 1
    for (int step = 0; step < Steps; ++step) {
      lay(step + 1);
      if (window + 1 < to || step + 2 < Steps) ask(step + 2);
      if (window + 1 < to && step == 1) turn(window + 1);
      const int d = step * 2 * Side, side = step % 2 * 2 * Side;
#pragma unroll
      for (int k = 0; k < 8; ++k) sum.add(reinterpret_cast<const uint2*>(room), d + (queries ^ k), side + (keys ^ k));
      if (step < Steps - 1) __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      half* const to_sheet = a.sheet + size_t(row + 2 * i) * a.pages * 16 + window * Window + beside;
#pragma unroll
      for (int x = 0; x < 2; ++x) {
        Eight all{};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const Tile &l = sum.of[h][2 * x], &m = sum.of[h][2 * x + 1];
          const Eight one = i ? lower(l, m) : upper(l, m);
          const float w = h == 0 ? weight[i].x : h == 1 ? weight[i].y : h == 2 ? weight[i].z : weight[i].w;
#pragma unroll
          for (int c = 0; c < 8; ++c) all[c] = fmaf(w, fmaxf(one[c], 0.f), all[c]);
        }
        if (row + 2 * i < a.own && window * Window + 64 * x + beside < a.pages * 16) *reinterpret_cast<uint4*>(to_sheet + 64 * x) = close(all);
      }
    }
    sum.clear();
    __syncthreads();
  }
}

// The better score has the smaller number. The two zeros are one.
constexpr unsigned Nought = 32767;
__device__ __forceinline__ unsigned code(unsigned half_bits) { return half_bits & 32768 ? (half_bits == 32768 ? Nought : half_bits) : half_bits ^ 32767; }
__device__ __forceinline__ unsigned code(float x) {
  const unsigned bits = __float_as_uint(x == 0.f ? 0.f : x);
  return bits & 0x80000000u ? bits : bits ^ 0x7fffffffu;
}

__global__ __launch_bounds__(256, 2) void choose(Search a) {
  constexpr int Threads = 256, Bins = 8192, Room = 4096, Fine = 256;
  using Key = unsigned long long;  // the FP32 score's number, and the position below it
  constexpr Key Zero = Key(0x7fffffffu) << 32;
  __shared__ union {
    unsigned bins[Bins];
    Key near[Room];
  } s;
  __shared__ unsigned count_of[256], before[8], split, cut, ahead, chosen, listed;
  __shared__ Key bound;
  const int t = threadIdx.x, lane = t % 32, warp = t / 32, r = blockIdx.x;
  const Chat chat(a);
  const int count = chat.begins + r + 1;
  if (count <= Best) return;
  const half* const scores = a.sheet + size_t(r) * a.pages * 16;
  int* const picked = a.picked + size_t(r) * Best;

  // What stands before this thread's number, over the block.
  const auto ahead_of = [&](unsigned mine) {
    unsigned at = mine;
#pragma unroll
    for (int k = 1; k < 32; k *= 2) {
      const unsigned left = __shfl_up_sync(~0u, at, k);
      if (lane >= k) at += left;
    }
    if (lane == 31) before[warp] = at;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 7; ++w)
      if (w < warp) at += before[w];
    __syncthreads();
    return at - mine;
  };
  // The numbers of the scores of eight positions from `first` on; none behind the last position.
  const auto eight_codes = [&](int first, unsigned (&c)[8]) {
    const uint4 v = *reinterpret_cast<const uint4*>(scores + first);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const unsigned two = i < 4 ? (i < 2 ? v.x : v.y) : (i < 6 ? v.z : v.w);
      c[i] = first + i < count ? code(i % 2 ? two >> 16 : two & 65535) : 1u << 20;
    }
  };

  // The scores counted by their halves. Below the best of a sample, where the cut is likely to be, every half has a bin of its own; elsewhere sixteen share one.
  if (warp == 0) {
    const float high = warp_max(float(scores[lane * (count / 32)]));
    const int start = int(code(unsigned(__half_as_ushort(__float2half_rn(high))))) - 1024;
    if (lane == 0) split = min(61440, max(0, start)) >> 4;
  }
#pragma unroll
  for (int i = t; i < Bins / 4; i += Threads) reinterpret_cast<uint4*>(s.bins)[i] = uint4{};
  __syncthreads();
  const unsigned here = split;
#pragma unroll 1
  for (int first = 8 * t; first < count; first += 8 * Threads) {
    unsigned c[8];
    eight_codes(first, c);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const unsigned wide = c[i] >> 4;
      if (wide < 4096) atomicAdd(s.bins + (wide < here ? wide : wide < here + Fine ? c[i] - 15 * here : wide + 15 * Fine), 1u);
    }
  }
  __syncthreads();
  {
    constexpr int Mine = Bins / Threads;
    unsigned sum = 0;
#pragma unroll
    for (int i = 0; i < Mine; ++i) sum += s.bins[t * Mine + i];
    unsigned at = ahead_of(sum);
    if (at < Best && at + sum >= Best) {
      unsigned bin = t * Mine;
      while (at + s.bins[bin] < Best) at += s.bins[bin++];
      cut = bin < here ? bin << 4 | 0x80000000u : bin < here + 16 * Fine ? bin + 15 * here : (bin - 15 * Fine) << 4 | 0x80000000u;
      ahead = at;
    }
  }
  if (t < 16) count_of[t] = 0;
  __syncthreads();
  if (cut & 0x80000000u) {  // sixteen halves together: once more, for these alone
    const unsigned wide = (cut & 65535) >> 4;
#pragma unroll 1
    for (int first = 8 * t; first < count; first += 8 * Threads) {
      unsigned c[8];
      eight_codes(first, c);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (c[i] >> 4 == wide) atomicAdd(count_of + (c[i] & 15), 1u);
    }
    __syncthreads();
    if (t == 0) {
      unsigned at = ahead;
      int i = 0;
      while (at + count_of[i] < Best) at += count_of[i++];
      cut = wide << 4 | i;
    }
    __syncthreads();
  }
  const unsigned limit = cut;
  if (t == 0) chosen = listed = 0;
  __syncthreads();

  // What is near the cut goes on a list. A half of nought stays nought.
  const auto key_of = [&](unsigned c, int position) { return c == Nought ? Zero | unsigned(position) : Key(position); };
#pragma unroll 1
  for (int first = 8 * t; first < count; first += 8 * Threads) {
    unsigned c[8], better = 0, close_by = 0;
    eight_codes(first, c);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      better |= unsigned(c[i] + 1 < limit) << i;
      close_by |= unsigned(c[i] + 1 >= limit && c[i] <= limit + 1) << i;
    }
    if (better) {
      unsigned at = atomicAdd(&chosen, unsigned(__popc(better)));
      for (; better; better &= better - 1) picked[at++] = first + __ffs(better) - 1;
    }
    if (close_by) {
      unsigned at = atomicAdd(&listed, unsigned(__popc(close_by)));
      for (; close_by; close_by &= close_by - 1, ++at) {
        const int i = __ffs(close_by) - 1;
        if (at < Room) s.near[at] = key_of(c[i], first + i);
      }
    }
  }
  __syncthreads();
  const unsigned need = Best - chosen;
  const int all = listed;
  __syncthreads();

  // The scores of near[from..to) in FP32, a warp a position.
  float q[4][4], w[4];
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    w[h] = a.known[size_t(r) * Numbers + 4 + h];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[h][i] = float(a.asks[size_t(r) * 512 + 128 * h + 32 * i + lane]);
  }
  const auto weigh = [&](int from, int to) {
#pragma unroll 1
    for (int i = from + warp; i < to; i += Threads / 32) {
      if (s.near[i] >> 32) continue;
      const int position = int(s.near[i]);
      const half* const key = a.cache + size_t(chat.slot(position)) * Entry + Index;
      float k[4], score = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) k[j] = float(key[32 * j + lane]);
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float v = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) v = fmaf(q[h][j], k[j], v);
        score = fmaf(w[h], fmaxf(warp_sum(v), 0.f), score);
      }
      if (lane == 0) s.near[i] = Key(code(score * rsqrtf(512.f))) << 32 | unsigned(position);
    }
    __syncthreads();
  };
  // The last of the `need` best of near[0..n), byte by byte from the top. No two keys are the same.
  const auto last_of_best = [&](int n) {
    Key prefix = 0;
    unsigned want = need;
#pragma unroll 1
    for (int shift = 56; shift >= 0; shift -= 8) {
      count_of[t] = 0;
      __syncthreads();
#pragma unroll 1
      for (int i = t; i < n; i += Threads)
        if (shift == 56 || s.near[i] >> (shift + 8) == prefix) atomicAdd(count_of + (s.near[i] >> shift & 255), 1u);
      __syncthreads();
      const unsigned mine = count_of[t], at = ahead_of(mine);
      if (at < want && at + mine >= want) {
        bound = prefix << 8 | unsigned(t);
        ahead = want - at;
      }
      __syncthreads();
      prefix = bound;
      want = ahead;
      __syncthreads();
    }
    return prefix;
  };
  if (all <= Room) {
    weigh(0, all);
    const Key last = last_of_best(all);
#pragma unroll 1
    for (int i = t; i < all; i += Threads)
      if (s.near[i] <= last) picked[atomicAdd(&chosen, 1u)] = int(s.near[i]);
    return;
  }
  // More than there is room for: a piece of the chat at a time, and only the best go on to the next.
  int kept = 0;
  Key last = ~Key(0);
#pragma unroll 1
  for (int base = 0; base < count; base += 8 * Threads) {
    if (t == 0) listed = kept;
    __syncthreads();
    const int first = base + 8 * t;
    if (first < count) {
      unsigned c[8];
      eight_codes(first, c);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (c[i] + 1 >= limit && c[i] <= limit + 1 && key_of(c[i], first + i) < last) s.near[atomicAdd(&listed, 1u)] = key_of(c[i], first + i);
    }
    __syncthreads();
    const int n = listed;
    __syncthreads();
    weigh(kept, n);
    kept = n;
    if (n >= int(need)) {
      last = last_of_best(n);
      Key mine[Room / Threads];
#pragma unroll
      for (int i = 0; i < Room / Threads; ++i) mine[i] = t + i * Threads < n ? s.near[t + i * Threads] : ~Key(0);
      __syncthreads();
      if (t == 0) listed = 0;
      __syncthreads();
#pragma unroll
      for (int i = 0; i < Room / Threads; ++i)
        if (mine[i] <= last) s.near[atomicAdd(&listed, 1u)] = mine[i];
      __syncthreads();
      kept = need;
    }
  }
#pragma unroll 1
  for (int i = t; i < kept; i += Threads) picked[atomicAdd(&chosen, 1u)] = int(s.near[i]);
}

// So many blocks search a band that the last round on a V100's 160 places is as full as it can be.
inline int search_segments(int own) {
  const int bands = (own + 31) / 32;
  int best = 1;
  float most = 0;
  for (int k = 1; k <= 32; ++k) {
    const int blocks = bands * k;
    const float full = float(blocks) / ((blocks + 159) / 160 * 160);
    if (blocks <= 640 && full > most + 0.01f) most = full, best = k;
  }
  return best;
}

}  // namespace honeypot::nano_pass
