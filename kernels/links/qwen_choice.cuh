// SPDX-License-Identifier: Apache-2.0
// Which 512 groups of four words a row reads that stands far in its chat (qwen_heads.cuh). It has four queries for them, a group has a key; what a
// query and a key come to counts if it is more than 0, and the four together are the group's score. The highest 512 are read, and of two alike
// the one that stands before. So the choice is the same whatever order the cards and blocks do it in, and the program may take any way to it:
//   score   each card has the scores of a quarter of the pages, a block those of every 80th of these. It counts how many are in each of 256
//           ranges, and the last block that is through tells all cards the card's counts
//   narrow  with the counts of four cards a block knows in which range the 512th is. If more than a few hundred are in it, these are
//           counted once more in finer ranges. All blocks then tell all cards which groups are in the range
//   settle  a block a row, of those that have no weights to bring meanwhile, finds the last one that is read
//   tell    each block says of its pages which of their groups each row reads
// The card's memory is not idle meanwhile: between these the blocks bring the parts of the projection.
#pragma once
#include "../common/count.cuh"
#include "qwen_heads.cuh"

namespace honeypot::qwen::heads {

constexpr int Blocks = Crew / Sides;

// A score that is not below 0, and its group, in one number, which orders them.
using Order = unsigned long long;
constexpr int GroupBits = 20;
static_assert(MostPages * Fours <= 1 << GroupBits);
__device__ __forceinline__ Order order_of(float score, int group) { return Order(__float_as_uint(score)) << GroupBits | unsigned((1 << GroupBits) - 1 - group); }
__device__ __forceinline__ Order order_of(uint2 v) { return Order(v.y) << 32 | v.x; }

// A range of these with the 512th in it; so many are above it, and so many of each card's are in it.
template <int C = Cards>
struct RangeT {
  Order from, to;
  int above, many[C];
};
using Range = RangeT<Cards>;
// The ranges of the first count: sixteen to each power of two, from 2^-6 to 2^10, and the first and last have all below and above.
constexpr int Coarse = 23 - 4 + GroupBits, Lowest = (127 - 6) * 16;
__device__ __forceinline__ int coarse(Order v) { return min(Bins - 1, max(0, int(v >> Coarse) - Lowest)); }
// The next count takes the same number of ranges out of one.
template <int C>
__device__ __forceinline__ int finer(const RangeT<C>& r) { return max(0, 56 - __clzll(r.to - r.from - 1)); }
template <int C>
__device__ __forceinline__ RangeT<C> part_of(const RangeT<C>& r, int level, int bin) {
  if (!level) return {bin ? Order(Lowest + bin) << Coarse : 0, bin < Bins - 1 ? Order(Lowest + bin + 1) << Coarse : 1ull << 52};
  const Order from = r.from + (Order(bin) << finer(r)), to = from + (1ull << finer(r));
  return {from, to < r.to ? to : r.to};
}

// The chats that have rows which choose. `scores`: where theirs begin, behind this card's pages of those before, each as often as the chat has rows; `pages`: all pages of those before.
template <int C, class Do>
__device__ __forceinline__ void each_far(const RoundT<C>& a, const int (&first)[Chats], const Do& what) {
  int scores = 0, pages = 0;
#pragma unroll 1
  for (int chat = 0; chat < a.chats.count; ++chat) {
    const Lines c(a.chats, chat, first[chat]);
    if (c.near() == c.rows) continue;
    what(c, scores, pages);
    scores += (c.pages() / C + 1) * c.rows, pages += c.pages();
  }
}
template <int C>
__device__ __forceinline__ bool chooses(const RoundT<C>& a, const int (&first)[Chats], int row) {
  if (row >= a.rows) return false;
  const int chat = a.chats.chat(row);
  return first[chat] + row - a.chats.first(chat) >= (Chosen + 1) * Group - 1;
}
// One page of every four is this card's, not always the same, so that a share of the reading has pages from all cards (all pages on one card).
template <int C = Cards>
__device__ __forceinline__ int page_of(int rank, int number) {
  if constexpr (C == 1) return number;
  else return number * Cards + (rank ^ (number >> 3 & 3));
}
__device__ __forceinline__ int this_block() {
  int block;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(block));
  return block;
}
// The first of this card's pages of a chat that is this block's; so is every 80th behind it.
__device__ __forceinline__ int begin_of(int scores) { return (this_block() + Blocks - scores % Blocks) % Blocks; }

// All scores of this block's pages, each to one thread.
template <int C, class Do>
__device__ __forceinline__ void each_score(const RoundT<C>& a, const int (&first)[Chats], const Do& what) {
  each_far(a, first, [&](const Lines& c, int scores, int) {
    const int t = self(), row = t % 32 / Fours, which = t % Fours, begin = begin_of(scores), last = c.pages() / C;
    if (row < c.near() || row >= c.rows) return;
#pragma unroll 1
    for (int number = begin + t / 32 * Blocks; number <= last; number += 2 * Rows * Blocks) {
      const float score = a.work->scores[scores + number * c.rows + row][which];
      if (score >= 0.f) what(c.row + row, order_of(score, page_of<C>(a.rank, number) * Fours + which));
    }
  });
}

// What a block has counted for some rows, from the launch's row `to` on, goes to the card's counts.
template <int N, int C>
__device__ __forceinline__ void add_up(const RoundT<C>& a, unsigned (&counts)[N][Bins], int to) {
#pragma unroll
  for (int i = self(); i < N * Bins; i += 256 * Sides) {
    const unsigned n = counts[i / Bins][i % Bins];
    if (n) atomicAdd(&a.work->counts[to + i / Bins][i % Bins], n), counts[i / Bins][i % Bins] = 0;
  }
}
// When all blocks have done so the last one tells all cards, for these rows.
template <int C, class Of>
__device__ __forceinline__ void tell_counts(const RoundT<C>& a, const NowT<C>& now, unsigned& last, int level, const Of& of) {
  const int t = self(), lane = t & 31, row = t >> 5;
  __syncthreads();
  if (!t) last = count_up(&a.work->counted) == Blocks - 1;
  __syncthreads();
  if (!last) return;
  const bool mine = of(row);
  uint4 told{};
  if (mine) {
    uint4* const from = reinterpret_cast<uint4*>(a.work->counts[row]) + 2 * lane;
    const uint4 low = look4(from), high = look4(from + 1);
    const auto two = [](unsigned p, unsigned q) { return min(p, 0x7fffu) | min(q, 0x7fffu) << 16 | 0x80008000u; };
    told = make_uint4(two(low.x, low.y), two(low.z, low.w), two(high.x, high.y), two(high.z, high.w));
    from[0] = from[1] = {};
  }
  if (!t) a.work->counted = 0;
  // Whoever sees what is told may count again.
  __threadfence();
  __syncthreads();
  if (mine)
#pragma unroll
    for (int k = 0; k < C; ++k) tell(&a.choice(k).ballots[now.choice].counts[level][C == 1 ? 0 : a.rank][row][lane], told);
}

struct Scoring {
  uint4 asks[Narrow / 8][Rows * Asks];
  uint2 fresh[2][Narrow / 4];  // the keys of groups that end in this round: the cache does not have them yet
  unsigned counts[Rows][Bins], last;
};
template <int C>
__device__ __forceinline__ void score(const RoundT<C>& a, Scoring& in, const NowT<C>& now, const int (&first)[Chats]) {
  using D = Dims<C>;
  const int t = self(), lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  constexpr int Threads = 256 * Sides;
  // What the launch before has left of its choice.
#pragma unroll
  for (int i = this_block() * Threads + t; i < int(sizeof(BallotT<C>) / 16); i += Blocks * Threads) reinterpret_cast<uint4*>(&a.choice(a.rank).ballots[1 - now.choice])[i] = {};
  if constexpr (C == 1) {
#pragma unroll
    for (int i = this_block() * Threads + t; i < int(sizeof(a.choice(0).pages[0]) / 16); i += Blocks * Threads)
      reinterpret_cast<uint4*>(a.choice(0).pages[1 - now.choice])[i] = {};
  }
  static_assert(sizeof(in.counts) == Threads * 16);
  reinterpret_cast<uint4*>(in.counts)[t] = {};
  each_far(a, first, [&](const Lines& c, int scores, int) {
    const int near = c.near(), whole = c.end() / Group, began = c.first / Group, begin = begin_of(scores), last = c.pages() / C;
    // A tile of the tensor cores takes the four queries of two rows, so that a thread has a row's four results.
#pragma unroll 1
    for (int i = warp; i < Rows * Asks; i += 2 * Rows) {
      const int row = i / Asks, which = i % Asks;
      if (row < near || row >= c.rows) continue;
      float4 x[1];
      hear(a, now.own.lines[c.row + row] + D::Ask + which * Narrow, x);
      settle(x, a.iqnorm, a.template letter<float>(c.chat, a.angles) + row * 128);
      reinterpret_cast<uint2*>(&in.asks[lane / 2][row / 2 * 8 + row % 2 * 2 + which % 2 + which / 2 * 4])[lane % 2] = halves(x[0]);
    }
    if (warp < 2) {
      const int group = began + warp, row = group * Group + Group - 1 - c.first, number = group / Fours / C;
      if (row < c.rows && page_of<C>(a.rank, number) == group / Fours && (number - begin) % Blocks == 0)
        in.fresh[warp][lane] = index_key(a, c, row, [&](int back) { return raw_key(a, now, c, row, back); });
    }
    __syncthreads();
    // Two pages a warp, eight groups; a group of lanes has every fourth eight of a key's numbers.
#pragma unroll 1
    for (int i = 2 * warp; begin + i * Blocks <= last; i += 4 * Rows) {
      const int page = page_of<C>(a.rank, begin + (i + seat.line / Fours) * Blocks), group = min(page * Fours + seat.line % Fours, whole - 1), ended = group * Group + Group - 1 - c.first;
      const bool fresh = ended >= 0 && a.template letter<int>(c.chat, a.places)[ended] != -1;
      const uint4* const from = fresh ? as<uint4>(in.fresh[group - began]) : as<uint4>(a.index + (size_t(a.template letter<int>(c.chat, a.table)[group / Fours]) * Fours + group % Fours) * Narrow);
      uint4 key[Narrow / 32];
#pragma unroll
      for (int k = 0; k < Narrow / 32; ++k) key[k] = from[seat.group + 4 * k];
#pragma unroll 1
      for (int e = 0; e < Rows / 2; ++e) {
        if (2 * e + 1 < near) continue;
        if (2 * e >= c.rows) break;
        __syncwarp();  // the tensor cores want the whole warp
        Tile sum;
        sum.clear();
#pragma unroll
        for (int k = 0; k < Narrow / 32; ++k) eight(sum, key[k], in.asks[seat.group + 4 * k][e * 8 + seat.line]);
        add_groups(sum);
        if (lane & 12) continue;
        const int row = 2 * e + (lane & 2) / 2;
        const auto found = [&](int line, float p, float q, float r, float s) {
          const int number = begin + (i + line / Fours) * Blocks, group = page_of<C>(a.rank, number) * Fours + line % Fours;
          if (number > last || row < near || row >= c.rows) return;
          const auto counts = [](float v) { return fmaxf(v, 0.f); };
          const float score = group < c.whole(row) ? 0.f + counts(p) + counts(q) + (counts(r) + counts(s)) : -1.f;  // never -0, which would be the highest of all
          a.work->scores[scores + number * c.rows + row][line % Fours] = score;
          if (score >= 0.f) atomicAdd(&in.counts[row][coarse(order_of(score, group))], 1u);
        };
        found(seat.row, sum.v0, sum.v1, sum.v4, sum.v5), found(seat.row + 2, sum.v2, sum.v3, sum.v6, sum.v7);
      }
    }
    __syncthreads();
    add_up(a, in.counts, c.row);
    __syncthreads();
  });
  tell_counts(a, now, in.last, 0, [&](int row) { return chooses(a, first, row); });
}

template <int C = Cards>
struct NarrowingT {
  RangeT<C> ranges[Most];
  union {
    unsigned counts[Most][Bins];
    uint2 close[C * Close];
  };
  unsigned wide, last;  // rows with too many in their range, a bit each
};
using Narrowing = NarrowingT<Cards>;
// `free`: the number of this block among those that bring no weights now, or -1 (on one card, blockIdx.x, since blocks 0..15 settle rows 0..15).
template <int C>
__device__ __forceinline__ void narrow(const RoundT<C>& a, NarrowingT<C>& in, const NowT<C>& now, const int (&first)[Chats], int free) {
  const int t = self(), lane = t & 31, row = t >> 5;
  constexpr int Threads = 256 * Sides;
  BallotT<C>& own = a.choice(a.rank).ballots[now.choice];
  bool open = chooses(a, first, row);
#pragma unroll 1
  for (int level = 0;; ++level) {
    if (!t) in.wide = 0;
    if (open) {
      uint4 got[C]{};
      await([&] { return seen_all(got, [&](int k) { return &own.counts[level][k][row][lane]; }); }, a.state);
      const auto count = [&](int card, int i) {
        const unsigned two = i < 2 ? got[card].x : i < 4 ? got[card].y : i < 6 ? got[card].z : got[card].w;
        return int(i % 2 ? two >> 16 : two) & 0x7fff;
      };
      const auto all = [&](int i) {
        int s = 0;
#pragma unroll
        for (int k = 0; k < C; ++k) s += count(k, i);
        return s;
      };
      const RangeT<C> was = in.ranges[row];
      int sum = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) sum += all(i);
      int above = sum;
#pragma unroll
      for (int far = 1; far < 32; far *= 2) {
        const int more = __shfl_down_sync(~0u, above, far);
        if (lane + far < 32) above += more;
      }
      above += (level ? was.above : 0) - sum;
      if (!lane) in.ranges[row] = {};  // for a row without good counts: then a wait has ended without what it waited for
      __syncwarp();
      int bin = -1, beyond = 0;
#pragma unroll
      for (int i = 7; i >= 0; --i) {
        const int here = all(i);
        if (above < Chosen && above + here >= Chosen) bin = i, beyond = above;
        above += here;
      }
      if (bin >= 0) {
        RangeT<C> r = part_of(was, level, lane * 8 + bin);
        r.above = beyond;
#pragma unroll
        for (int k = 0; k < C; ++k) r.many[k] = count(k, bin);
        in.ranges[row] = r;
      }
    }
    __syncthreads();
    if (open) {
      const RangeT<C>& r = in.ranges[row];
      int most = 0;
#pragma unroll
      for (int k = 0; k < C; ++k) most = max(most, r.many[k]);
      open = most > Close;
      if (open && !lane) atomicOr(&in.wide, 1u << row);
    }
    __syncthreads();
    const unsigned wide = in.wide;
    if (!wide || level + 1 == Levels) break;
#pragma unroll
    for (int i = t; i < Most * Bins / 4; i += Threads) reinterpret_cast<uint4*>(in.counts)[i] = {};
    __syncthreads();
    each_score(a, first, [&](int row, Order v) {
      const RangeT<C>& r = in.ranges[row];
      if (wide >> row & 1 && v >= r.from && v < r.to) atomicAdd(&in.counts[row][unsigned((v - r.from) >> finer(r)) % Bins], 1u);
    });
    __syncthreads();
    add_up(a, in.counts, 0);
    tell_counts(a, now, in.last, level + 1, [&](int row) { return wide >> row & 1; });
    __syncthreads();
  }
  each_score(a, first, [&](int row, Order v) {
    const RangeT<C>& r = in.ranges[row];
    if (v < r.from || v >= r.to) return;
    const unsigned at = atomicAdd(&a.work->close[row], 1u);
    if (at >= Close) return;
#pragma unroll
    for (int k = 0; k < C; ++k) tell(&a.choice(k).ballots[now.choice].close[row][C == 1 ? 0 : a.rank][at], make_uint2(unsigned(v), unsigned(v >> 32)));
  });
  if (free < 0 || !chooses(a, first, free)) return;
  // A row's groups in its range, from all cards. The one with as many of them above it as are still wanted is the last that the row reads.
  const RangeT<C> r = in.ranges[free];
  const auto of_card = [&](int k) { return min(r.many[k], Close); };
  int all = 0;
#pragma unroll
  for (int k = 0; k < C; ++k) all += of_card(k);
#pragma unroll 1
  for (int i = t; i < C * Close; i += Threads) {
    int card = 0, at = i;
#pragma unroll
    for (int k = 0; k < C - 1; ++k)
      if (card == k && at >= of_card(k)) at -= of_card(k), ++card;
    uint2 v{};
    await([&] { return i >= all || (v = look2(&own.close[free][card][at])).x != 0; }, a.state);
    if (i < all) in.close[i] = v;
  }
  __syncthreads();
#pragma unroll 1
  for (int i = t; i < all; i += Threads) {
    const uint2 v = in.close[i];
    int higher = r.above;
#pragma unroll 4
    for (int j = 0; j < all; ++j) higher += order_of(in.close[j]) > order_of(v);
    if (higher == Chosen - 1) tell(&own.least[free], v);
  }
  if (!t) a.work->close[free] = 0;
}

struct Telling {
  uint2 least[Most];
};
template <int C>
__device__ __forceinline__ void tell_pages(const RoundT<C>& a, Telling& in, const NowT<C>& now, const int (&first)[Chats]) {
  const int t = self(), lane = t & 31, warp = t >> 5;
  if (chooses(a, first, warp)) {
    uint2 v{};
    await([&] { return lane || (v = look2(&a.choice(a.rank).ballots[now.choice].least[warp])).x != 0; }, a.state);
    if (!lane) in.least[warp] = v;
  }
  __syncthreads();
  each_far(a, first, [&](const Lines& c, int scores, int pages) {
    const int near = c.near(), last = c.pages() / C;
#pragma unroll 1
    for (int number = begin_of(scores) + t * Blocks; number <= last; number += 256 * Sides * Blocks) {
      const int page = page_of<C>(a.rank, number);
      if (page >= c.pages()) continue;
      unsigned long long told = 0x8080808080808080ull;  // a byte a row
#pragma unroll 1
      for (int row = near; row < c.rows; ++row) {
        const float4 s = as<float4>(a.work->scores[scores + number * c.rows + row])[0];
        const Order least = order_of(in.least[c.row + row]);
        const auto reads = [&](int which, float score) { return unsigned(score >= 0.f && order_of(score, page * Fours + which) >= least) << which; };
        unsigned four = reads(0, s.x) | reads(1, s.y) | reads(2, s.z) | reads(3, s.w);
        const int whole = c.whole(row);  // the group behind the last whole one, if the row has a word of it, is read as well
        if (whole / Fours == page && (c.first + row + 1) % Group) four |= 1u << whole % Fours;
        told |= Order(four) << row * 8;
      }
#pragma unroll
      for (int k = 0; k < C; ++k) tell(&a.choice(k).pages[C == 1 ? now.choice : 0][pages + page], make_uint2(unsigned(told), unsigned(told >> 32)));
    }
  });
}

}  // namespace honeypot::qwen::heads
