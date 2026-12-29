// SPDX-License-Identifier: Apache-2.0
// The search of Nano's layers that look back, in a walk: of a text that is longer than what a head looks at, the 2,048 rows whose index keys have the best scores, in the order of the text.
//
// All blocks of the main chain do it together. Up to four rows of a chat are a group: they look at the same text, and that is read once for them. Every group has blocks of its own, as many as its
// text is long, and each of those has its part of the text: it makes the scores and keeps them. What the blocks of a group tell each other is first how many scores each class has, classes that go
// with the size of a score; so all know the class of the last good one. Then every block writes down its few scores of that class, and how many better ones it has: so all find the last good score
// for themselves, and where their own rows begin among the picks.
//
// The products are tensor steps: a query's 128 numbers in four quarters, each from its first to its last, then the quarters by pairs. attention/nano_search.cuh adds in another order; how far both are
// from FP64, and how rarely that picks another row, is in the test. A row has the same scores whoever stands beside it.
#pragma once
#include "../common/tensor.cuh"
#include "../state/rows.cuh"
#include "nano_list.cuh"

namespace honeypot::nano {

constexpr int Slot = Drafts ? 580 : 640;  // halves of a row in the cache: key, value, index; for the drafter the index in codes of eight bits, and behind them a scale for each half of them
constexpr int Together = 4;               // rows of a group at most
constexpr int Lap = 32, Ahead = 4;        // keys that a block multiplies at a time, and how many such laps are on their way
constexpr int ClassBits = 10, Classes = 1 << ClassBits;
constexpr int Digits = 5;                 // counts at most: the first and 32 bits
constexpr int Few = 128;                  // of a row's scores in the class of the last good one: when there are no more, they are written down
constexpr int Listed = 1024;              // places of such a list: each block has as many, a power of two

// What the blocks of a group tell each other of a row, in the room of its scores: those are made behind the search. keys_step() clears the counts.
struct Tally {
  uint32_t met[16];  // of the group's first row: how many blocks have come to each of its meetings
  uint32_t scores[Digits][Classes];
  uint32_t found[Team];     // of each block: how many are better than those of the list, and in the upper half how many it would list
  uint32_t listed[Listed];  // the scores themselves, ~0u where there is none
};
constexpr int Cleared = (sizeof(Tally::met) + sizeof(Tally::scores)) / 16;
static_assert(sizeof(Tally) <= Heads * MostKeys * sizeof(float));
__device__ __forceinline__ Tally& tally(void* scores, int row) { return *reinterpret_cast<Tally*>(rows::f(scores) + size_t(row) * Heads * MostKeys); }

struct SeekRoom {
  static constexpr int Words = 8960;                              // scores that there is room for
  uint32_t scores[Words];                                         // of the group's first row all that this block makes, then of the next one
  union {
    uint4 keys[Lap][16];                                          // turned by the key, so that no load meets a bank twice
    uint16_t counts[Together][Classes];
    uint32_t list[Together][Classes / 2];                         // what this block writes down of each row
    uint32_t all[Together][2][Few];                               // and what all have: how far it is above `low`, and the top bit for what stands before this block's part
    uint32_t good[Words / Lap + Together];                        // of each lot of thirty-two scores: how many are better than the last good one, and in the upper half how many as good
  };
  int pages[MostShare / 16 + 2];
  int4 groups[Rows];                                              // while the blocks are dealt out: first row, rows, slot, and how long the text is
  // The last good score of a row is between low and high, and so many of those between are wanted, or ~0u: then all below `low` are good and no others.
  struct Bar {
    uint32_t low, high, want, there;
  } bar[Together];
  uint32_t half[Together], better[Together], same[Together];
  int have[2 * Together];
  uint2 part[2 * Together];
  struct {
    uint32_t above, taken, better, same;                          // the last good one, how many of those like it are good, and what stands before this block's part
  } last[Together];
};
static_assert(sizeof(SeekRoom) <= sizeof(walk::Hall::room));

// A score as a number of which the smallest is the best, and never ~0u. Both zeros are the same.
__device__ __forceinline__ uint32_t ordered(float x) {
  const uint32_t bits = __float_as_uint(x == 0.f ? 0.f : x);
  return bits & 0x80000000u ? min(bits, ~1u) : bits ^ 0x7fffffffu;
}
// The first count: 64 classes an octave, of both signs, for sizes from 1 to 256. What is larger or smaller is in the last ones.
constexpr int FirstShift = 27 - ClassBits;
constexpr uint32_t Least = 0x3f800000u, Half = Classes / 2;
__device__ __forceinline__ uint32_t first_class(uint32_t key) {
  const uint32_t size = key & 0x80000000u ? key ^ 0x80000000u : key ^ 0x7fffffffu, class_ = size < Least ? 0u : min((size - Least) >> FirstShift, Half - 1);
  return key & 0x80000000u ? Half + class_ : Half - 1 - class_;
}
__device__ __forceinline__ uint2 first_range(uint32_t class_) {
  const bool minus = class_ >= Half;
  const uint32_t of = minus ? class_ - Half : Half - 1 - class_, low = of ? Least + (of << FirstShift) : 0u, high = of == Half - 1 ? (minus ? 0x7ffffffeu : 0x7fffffffu) : Least + ((of + 1) << FirstShift) - 1;
  return minus ? uint2{low | 0x80000000u, high | 0x80000000u} : uint2{high ^ 0x7fffffffu, low ^ 0x7fffffffu};
}
// The next ones: the range in as many classes as there are.
__device__ __forceinline__ int shift_of(uint32_t low, uint32_t high) { return high == low ? 0 : max(32 - ClassBits - __clz(high - low), 0); }

// What the lanes before this one have.
__device__ __forceinline__ int before(int mine) {
  const int lane = threadIdx.x & 31;
  int sum = mine;
#pragma unroll
  for (int by = 1; by < 32; by *= 2) {
    const int other = __shfl_up_sync(~0u, sum, by);
    if (lane >= by) sum += other;
  }
  return sum - mine;
}

// Which groups the next search is for, from row `from` on, and which of them this block works for. A warp does it, a lane a row and then a group: every block finds the same.
__device__ __forceinline__ void deal(SeekRoom& room, Kept& kept, int from, int block) {
  const int i = threadIdx.x;
  const int2 at = i < Rows ? kept.where[i] : int2{-1, -1}, left = i && i <= Rows ? kept.where[i - 1] : int2{-1, -1};
  const bool asks = i >= from && searched(at), begins = asks && (i == from || left.x != at.x || !searched(left));
  // How many rows a group may have: the scores of a block's part have to find room when all blocks have the longest text.
  int longest = asks ? at.y + 1 : 0;
#pragma unroll
  for (int by = 16; by; by >>= 1) longest = max(longest, __shfl_xor_sync(~0u, longest, by));
  const int share = (longest + 8 * Team - 1) / (8 * Team) * 8, together = share * 4 <= SeekRoom::Words ? 4 : share * 2 <= SeekRoom::Words ? 2 : 1;
  const uint32_t all = __ballot_sync(~0u, asks), chats = __ballot_sync(~0u, begins), upto = (2u << i) - 1;
  const int first = 31 - __clz(chats & upto), place = i - first;
  const bool leads = asks && place % together == 0;
  const uint32_t leaders = __ballot_sync(~0u, leads);
  int most = asks ? at.y + 1 : 0;
#pragma unroll
  for (int k = 1; k < Together; ++k) {
    const int other = __shfl_down_sync(~0u, most, 1);  // of the lanes behind this one, as far as they belong to the group
    if (k < together && i + k < 32 && (leaders >> (i + 1) & ((1u << k) - 1)) == 0 && all >> (i + k) & 1) most = max(most, other);
  }
  if (leads) {
    const uint32_t behind = i == 31 ? 0u : (leaders | ~all) >> (i + 1);
    room.groups[__popc(leaders & upto) - 1] = {i, behind ? __ffs(behind) : 32 - i, at.x, most};
  }
  __syncwarp();
  const int groups = __popc(leaders);
  const int4 mine = i < groups ? room.groups[i] : int4{0, 0, 0, 0};
  const int longer = before(mine.w);
#pragma unroll 1
  for (int now = groups; now; now = now == 1 ? 0 : (now + 1) / 2) {
    // Each has one block, and the others go by the length of the text.
    const int whole = __shfl_sync(~0u, longer + mine.w, now - 1), begin = i < now ? i + int(uint32_t(Team - now) * uint32_t(longer) / uint32_t(whole)) : Team;
    const int next = __shfl_down_sync(~0u, begin, 1), blocks = (i + 1 == now ? Team : next) - begin;
    const int size = i < now ? (mine.w + 8 * blocks - 1) / (8 * blocks) * 8 : 0;
    if (!__all_sync(~0u, size <= MostShare && size * mine.y <= SeekRoom::Words)) continue;
    const int row = now < groups ? __shfl_sync(~0u, mine.x, now) : Rows;
    if (i < now && block >= begin && block < begin + blocks) kept.of = {mine.x, mine.y, mine.z, mine.w, begin, blocks, size, row};
    break;
  }
}

// A lot of thirty-two scores of a row, and the next one that this warp has.
struct Lot {
  int row = 0, at;
  __device__ __forceinline__ explicit Lot(int number) : at(number * Lap) {}
  // False behind the last one.
  __device__ __forceinline__ bool settle(int rows, int size) {
#pragma unroll 1
    while (row < rows && at >= size) at -= (size + Lap - 1) / Lap * Lap, ++row;
    return row < rows;
  }
};

// The class of a row that the last good score is in, from sixteen counts of each thread of two warps; and then the bar.
__device__ __forceinline__ void lower(SeekRoom& room, int row, bool exists, const uint4 (&many)[4], bool first) {
  const int t = threadIdx.x, lane = t & 31, second = t >> 5 & 1;
  const bool open = exists && room.bar[row].want != ~0u && room.bar[row].low != room.bar[row].high;
  const uint32_t want = open ? room.bar[row].want : 0u, low = open ? room.bar[row].low : 0u, high = open ? room.bar[row].high : 0u;
  uint32_t mine = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) mine += (many[k].x + many[k].y) + (many[k].z + many[k].w);
  uint32_t sum = before(int(mine));
  if (open && !second && lane == 31) room.half[row] = sum + mine;
  __syncthreads();
  if (open && second) sum += room.half[row];
  if (open && sum < want && want <= sum + mine) {
    uint32_t class_ = 0, left = 0, there = 0;
    const auto count = [&](uint32_t these, int k) __attribute__((always_inline)) {
      if (sum < want && want <= sum + these) class_ = k, left = want - sum, there = these;
      sum += these;
    };
#pragma unroll
    for (int k = 0; k < 4; ++k) count(many[k].x, 4 * k), count(many[k].y, 4 * k + 1), count(many[k].z, 4 * k + 2), count(many[k].w, 4 * k + 3);
    class_ += (second * 32 + lane) * 16;
    const int shift = shift_of(low, high);
    const uint2 range = first ? first_range(class_) : uint2{low + (class_ << shift), min(high, low + (class_ << shift) + ((1u << shift) - 1))};
    // All of them are taken: then every score below the next one is good. Or they are all alike, and only the first in the text are taken.
    const bool all = left == there;
    room.bar[row] = {all ? range.y + 1 : range.x, range.y, all ? ~0u : left, there};
  }
  __syncthreads();
}

// Leaves in `picked` where the rows lie in the cache, not their numbers in the text. It waits for its step itself: what does not hang on this round is asked for before that.
__device__ __forceinline__ void seek(Here& here) {
  const auto door = [&]() -> const attention_sparse_mqa_t& { return here.step().as<attention_sparse_mqa_t>(); };
  SeekRoom& room = *reinterpret_cast<SeekRoom*>(here.room());
  Kept& kept = here.kept();
  const Group& of = kept.of;
  const int t = here.thread(), lane = t & 31, warp = t >> 5, block = here.block();
  const Seat seat(lane);

#pragma unroll 1
  for (int from = 0; from < Rows; from = of.next) {
    // The texts are the same for all layers, and so are the parts: what a block has found out for the first of them it keeps, if it has only one search and room for the pages.
    const bool dealt = kept.dealt;
    if (warp == 0 && !dealt) deal(room, kept, from, block);
    __syncthreads();
    const int size = of.size, start = (block - of.first) * size;  // of this block's part of the text
    // The pages of it, all at once.
    {
      int page[2];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int number = start / 16 + t + k * 256;
        page[k] = dealt ? (t + k * 256 < Kept::Pages ? kept.pages[t + k * 256] : 0)
                        : number * 16 < min(start + size, of.most) ? __ldcg(rows::ints(door().table) + size_t(of.slot) * door().pages + number) : 0;
      }
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        if (t + k * 256 < MostShare / 16 + 2) room.pages[t + k * 256] = page[k];
        if (!Drafts && !dealt && t + k * 256 < Kept::Pages) kept.pages[t + k * 256] = page[k];
      }
      __syncthreads();
      if (!Drafts && t == 0) kept.dealt = !from && of.next == Rows && size / 16 + 2 <= Kept::Pages;
    }

    // Thirty-two keys: a thread has sixteen bytes of two of them, or eight numbers of four of the drafter's.
    constexpr int Each = Drafts ? 4 : 2;
    struct Coming {
      uint4 key[2];
    };
    const int old = of.most - Rows - int(Drafts), exist = min(size, of.most - start);  // those before `old` are of earlier rounds
    const auto ask = [&](Coming& to, int at, bool late, bool soon) __attribute__((always_inline)) {
#pragma unroll
      for (int i = 0; i < Each; ++i) {
        const int k = at + (Drafts ? warp + 8 * i : (t >> 4) + 16 * i);
        if (k >= exist || (start + k < old ? !soon : !late)) continue;
        const half* const index = rows::h(door().cache) + (size_t(room.pages[(start % 16 + k) / 16]) * 16 + (start + k) % 16) * Slot + 512;
        if constexpr (Drafts) {
          const uint32_t codes = __ldcg(reinterpret_cast<const uint32_t*>(index) + lane);
          const float scale = __ldcg(reinterpret_cast<const float*>(index + 64) + (lane >> 4));
          (i == 0 ? to.key[0].x : i == 1 ? to.key[0].y : i == 2 ? to.key[0].z : to.key[0].w) = codes;
          (i == 0 ? to.key[1].x : i == 1 ? to.key[1].y : i == 2 ? to.key[1].z : to.key[1].w) = __float_as_uint(scale);
        } else {
          to.key[i] = __ldcg(reinterpret_cast<const uint4*>(index) + (t & 15));
        }
      }
    };
    const auto lay = [&](const Coming& coming) __attribute__((always_inline)) {
#pragma unroll
      for (int i = 0; i < Each; ++i) {
        if constexpr (Drafts) {
          const uint32_t codes = i == 0 ? coming.key[0].x : i == 1 ? coming.key[0].y : i == 2 ? coming.key[0].z : coming.key[0].w;
          const float scale = __uint_as_float(i == 0 ? coming.key[1].x : i == 1 ? coming.key[1].y : i == 2 ? coming.key[1].z : coming.key[1].w);
          const auto value = [&](int byte) { return __float2half_rn(float(int8_t(codes >> 8 * byte)) * scale); };
          reinterpret_cast<uint2*>(&room.keys[warp + 8 * i][(lane >> 1) ^ warp])[lane & 1] = {as_bits(half2{value(0), value(1)}), as_bits(half2{value(2), value(3)})};
        } else {
          const int k = (t >> 4) + 16 * i;
          room.keys[k][(t & 15) ^ (k & 7)] = coming.key[i];
        }
      }
    };

    Coming coming[Ahead] = {};
#pragma unroll
    for (int s = 0; s < Ahead; ++s) ask(coming[s], s * Lap, from, true);
    if (!from) {
      here.wait_for_all();
      if (start + exist > old)
#pragma unroll
        for (int s = 0; s < Ahead; ++s) ask(coming[s], s * Lap, true, false);
    }
    // What two rows of the group ask, four heads each, and what these weigh. The first four warps have the first two rows, the others the next two.
    const int pair = (warp >> 2) * 2;
    uint4 query[4] = {};
    float weight[2] = {};
    {
      const int asks = pair + (seat.line >> 2), holds = pair + (lane >> 4);
      if (asks < of.rows)
#pragma unroll
        for (int k = 0; k < 4; ++k) query[k] = __ldcg(reinterpret_cast<const uint4*>(rows::h(door().iq) + (of.row + asks) * 512) + (seat.line & 3) * 16 + seat.group * 4 + k);
      if (holds < of.rows)
#pragma unroll
        for (int k = 0; k < 2; ++k) weight[k] = __half2float(__ushort_as_half(__ldcg(reinterpret_cast<const uint16_t*>(rows::h(door().raw) + (of.row + holds) * 132 + 128 + (lane & 1) + 2 * k))));
    }
    if (t < Together) room.bar[t] = {0u, ~1u, uint32_t(MostKeys), 0u}, room.better[t] = room.same[t] = 0;
    const bool multiplies = pair < of.rows;
    const int mine = pair + (lane >> 4), exists = mine < of.rows ? min(size, kept.where[of.row + mine].y + 1 - start) : 0;
    uint32_t* const to = room.scores + mine * size;
#pragma unroll 1
    for (int at = 0; at < size;) {
#pragma unroll
      for (int s = 0; s < Ahead; ++s) {
        if (at >= size) continue;
        lay(coming[s]);
        ask(coming[s], at + Ahead * Lap, true, true);
        __syncthreads();
        if (multiplies) {
          Tile sum;
          sum.clear();
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const uint4 x = query[k], y = room.keys[(warp & 3) * 8 + seat.line][(seat.group * 4 + k) ^ seat.line];
            sum.add_row_column(make_uint2(x.x, x.y), make_uint2(y.x, y.y));
            sum.add_row_column(make_uint2(x.z, x.w), make_uint2(y.z, y.w));
          }
          // The quarters by pairs. Of what two groups have both, each goes on with one half: at the end a thread has two heads of one row for one key.
          const auto fold = [&](float& keep, float give, int mask) { keep += __shfl_xor_sync(~0u, give, mask); };
          const bool back = seat.group & 1, second = seat.group >> 1;
          float a0 = back ? sum.v4 : sum.v0, a1 = back ? sum.v5 : sum.v1, b0 = back ? sum.v6 : sum.v2, b1 = back ? sum.v7 : sum.v3;
          fold(a0, back ? sum.v0 : sum.v4, 4), fold(a1, back ? sum.v1 : sum.v5, 4), fold(b0, back ? sum.v2 : sum.v6, 4), fold(b1, back ? sum.v3 : sum.v7, 4);
          float a = second ? a1 : a0, b = second ? b1 : b0;
          fold(a, second ? a0 : a1, 8), fold(b, second ? b0 : b1, 8);
          const float part = __fmaf_rn(weight[1], fmaxf(b, 0.f), __fmul_rn(weight[0], fmaxf(a, 0.f)));
          const float score = part + __shfl_xor_sync(~0u, part, 1);
          const int k = at + (warp & 3) * 8 + (lane & 2) + back * 4 + second;
          if (!(lane & 1) && mine < of.rows && k < size) to[k] = k < exists ? ordered(score) : ~0u;
        }
        at += Lap;
        __syncthreads();
      }
    }

    // The blocks of the group have come to this place, and may read what the others wrote before it.
    int meetings = 0;
    const auto meet = [&]() __attribute__((always_inline)) {
      asm volatile("fence.acq_rel.gpu;");
      __syncthreads();
      if (t == 0) {
        uint32_t* const count = tally(door().scores, of.row).met + meetings;
        const uint32_t all = of.blocks;
        atomicAdd(count, 1u);
        uint32_t now;
        do asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(count) : "memory");
        while (now < all);
      }
      ++meetings;
      __syncthreads();
    };
    const auto open = [&](int row) { return room.bar[row].want != ~0u && room.bar[row].low != room.bar[row].high; };
    const auto clear = [&]() __attribute__((always_inline)) {
      if (t < of.rows * Classes / 8) reinterpret_cast<uint4*>(room.counts)[t] = {};
      if (t + 256 < of.rows * Classes / 8) reinterpret_cast<uint4*>(room.counts)[t + 256] = {};
      __syncthreads();
    };
    const auto one_more = [&](int row, uint32_t class_, uint32_t n) { atomicAdd(reinterpret_cast<uint32_t*>(room.counts[row]) + class_ / 2, n << (class_ & 1) * 16); };
    const int row = warp >> 1, sixteen = (warp & 1) * 32 + lane;  // two warps judge a row

    int digit = 0;
#pragma unroll 1
    for (bool more = true; more;) {
      clear();
#pragma unroll 1
      for (Lot lot(warp); lot.settle(of.rows, size); lot.at += BlockWarps * Lap) {
        const auto& bar = room.bar[lot.row];
        const uint32_t low = bar.low, high = bar.high, key = lot.at + lane < size ? room.scores[lot.row * size + lot.at + lane] : ~0u;
        if (digit && !open(lot.row)) continue;
        const bool counts = key != ~0u && key - low <= high - low;
        const uint32_t class_ = digit == 0 ? first_class(key) : (key - low) >> shift_of(low, high);
        // Most of what two in a warp have alike is in the last class: those are added at once.
        const uint32_t last = __ballot_sync(~0u, counts && class_ == Classes - 1);
        if (counts && (class_ != Classes - 1 || lane == __ffs(last) - 1)) one_more(lot.row, class_, class_ == Classes - 1 ? __popc(last) : 1);
      }
      __syncthreads();
#pragma unroll 1
      for (int k = t; k < of.rows * Classes / 2; k += 256) {
        const uint32_t two = reinterpret_cast<const uint32_t*>(room.counts)[k];
        if (!two) continue;
        uint32_t* const there = tally(door().scores, of.row + k / (Classes / 2)).scores[digit] + k % (Classes / 2) * 2;
        if (two & 65535) atomicAdd(there, two & 65535);
        if (two >> 16) atomicAdd(there + 1, two >> 16);
      }
      meet();
      uint4 many[4] = {};
      if (row < of.rows)
#pragma unroll
        for (int k = 0; k < 4; ++k) many[k] = __ldcg(reinterpret_cast<const uint4*>(tally(door().scores, of.row + row).scores[digit]) + sixteen * 4 + k);
      lower(room, row, row < of.rows, many, digit == 0);
      ++digit;
      // Many are counted again, few are written down.
      if (__syncthreads_or(t < of.rows && open(t) && room.bar[t].there > Few) && digit < Digits) continue;
      const int bits = of.blocks == 1 ? 0 : 32 - __clz(of.blocks - 1), places = min(Listed >> bits, Classes / 2);
      if (t < Together) room.better[t] = room.same[t] = 0;
#pragma unroll 1
      for (int k = t; k < Together * places; k += 256) room.list[k / places][k % places] = ~0u;
      __syncthreads();
#pragma unroll 1
      for (Lot lot(warp); lot.settle(of.rows, size); lot.at += BlockWarps * Lap) {
        const auto& bar = room.bar[lot.row];
        const uint32_t low = bar.low, high = bar.high, key = lot.at + lane < size ? room.scores[lot.row * size + lot.at + lane] : ~0u;
        const uint32_t better = __ballot_sync(~0u, key < low), same = __ballot_sync(~0u, bar.want != ~0u && key != ~0u && key - low <= high - low);
        uint32_t place = 0;
        if (lane == 0) {
          if (better) atomicAdd(&room.better[lot.row], uint32_t(__popc(better)));
          if (same) place = atomicAdd(&room.same[lot.row], uint32_t(__popc(same)));
        }
        if (!same || !open(lot.row)) continue;
        place = __shfl_sync(~0u, place, 0) + __popc(same & ((1u << lane) - 1));
        if (same >> lane & 1 && place < uint32_t(places)) room.list[lot.row][place] = key;
      }
      __syncthreads();
      if (t < of.rows) tally(door().scores, of.row + t).found[block - of.first] = room.better[t] | room.same[t] << 16;
#pragma unroll 1
      for (int k = t; k < of.rows * places; k += 256) tally(door().scores, of.row + k / places).listed[(block - of.first) * places + k % places] = room.list[k / places][k % places];
      meet();
      more = false;
      const int place = block - of.first;
      const bool lists = row < of.rows && open(row);
      uint4 words[Listed / 256], found[2] = {};
#pragma unroll
      for (uint4& four : words) four = {~0u, ~0u, ~0u, ~0u};  // nobody has written there
      if (row < of.rows) {
        const Tally& all = tally(door().scores, of.row + row);
#pragma unroll
        for (int k = 0; k < Listed / 256; ++k)
          if (lists && (sixteen + k * 64) * 4 < of.blocks * places) words[k] = __ldcg(reinterpret_cast<const uint4*>(all.listed) + sixteen + k * 64);
#pragma unroll
        for (int k = 0; k < 2; ++k)
          if ((sixteen + k * 64) * 4 < of.blocks) found[k] = __ldcg(reinterpret_cast<const uint4*>(all.found) + sixteen + k * 64);
      }
      const auto word = [&](const uint4& four, int i) { return i == 0 ? four.x : i == 1 ? four.y : i == 2 ? four.z : four.w; };
      uint32_t better = 0, same = 0;
      bool too_many = false;
#pragma unroll
      for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int number = (sixteen + k * 64) * 4 + i;
          const uint32_t n = word(found[k], i);
          too_many |= lists && number < of.blocks && n >> 16 > uint32_t(places);
          if (number < place) better += n & 65535, same += n >> 16;
        }
      if (__syncthreads_or(too_many) && digit < Digits) {
        more = true;
        continue;
      }
      // What all have written down of a row, each of its two warps a part.
      const uint32_t low = lists ? room.bar[row].low : 0u;
      int have = 0;
      if (lists)
#pragma unroll
        for (int k = 0; k < Listed / 256; ++k)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const uint32_t key = word(words[k], i), those = __ballot_sync(~0u, key != ~0u);
            if (key != ~0u) room.all[row][warp & 1][have + __popc(those & ((1u << lane) - 1))] = (key - low) | uint32_t(((sixteen + k * 64) * 4 + i) / places < place) << 31;
            have += __popc(those);
          }
#pragma unroll
      for (int by = 16; by; by >>= 1) better += __shfl_xor_sync(~0u, better, by), same += __shfl_xor_sync(~0u, same, by);
      if (!lane) room.have[warp] = have, room.part[warp] = {better, same};
      __syncthreads();
      // The last good one is the `want`-th from the best. A warp has them all, and finds it bit by bit from the top: those with a nought are better than those with a one.
      if (lists && !(warp & 1)) {
        constexpr int Each = Few / 32;
        const int front = room.have[row * 2], there = front + room.have[row * 2 + 1];
        uint32_t above[Each];
        bool before[Each], in[Each];
#pragma unroll
        for (int k = 0; k < Each; ++k) {
          const int i = k * 32 + lane;
          const uint32_t one = i < front ? room.all[row][0][i] : i < there ? room.all[row][1][i - front] : 0u;
          above[k] = one & ~(1u << 31), before[k] = one >> 31, in[k] = i < there;
        }
        uint32_t want = room.bar[row].want, last = 0;
        const auto those = [&](auto which) __attribute__((always_inline)) {
          uint32_t n = 0;
#pragma unroll
          for (int k = 0; k < Each; ++k) n += __popc(__ballot_sync(~0u, which(k)));
          return n;
        };
#pragma unroll 1
        for (int bit = 31 - __clz(room.bar[row].high - low); bit >= 0; --bit) {
          const uint32_t better = those([&](int k) { return in[k] && !(above[k] >> bit & 1); }), one = want > better;
          if (one) want -= better;
          last |= one << bit;
#pragma unroll
          for (int k = 0; k < Each; ++k) in[k] = in[k] && (above[k] >> bit & 1) == one;
        }
        const uint32_t less_before = those([&](int k) { return before[k] && above[k] < last; }), like_before = those([&](int k) { return before[k] && above[k] == last; });
        if (!lane) room.last[row] = {last, want, less_before, like_before};
      }
      __syncthreads();
      if (t < of.rows) {
        uint32_t better = room.part[2 * t].x + room.part[2 * t + 1].x, same = room.part[2 * t].y + room.part[2 * t + 1].y;
        if (open(t)) {
          const auto last = room.last[t];
          const uint32_t key = room.bar[t].low + last.above;
          room.bar[t] = {key, key, last.taken, 0u}, better += last.better, same = last.same;
        }
        room.better[t] = better, room.same[t] = same;
      }
      __syncthreads();
    }

    // Which of this block's scores are good: below `low`, and of those that are just `low` the first in the text, as many as are wanted.
    const int lots = (size + Lap - 1) / Lap;
#pragma unroll 1
    for (Lot lot(warp); lot.settle(of.rows, size); lot.at += BlockWarps * Lap) {
      const uint32_t low = room.bar[lot.row].low, key = lot.at + lane < size ? room.scores[lot.row * size + lot.at + lane] : ~0u;
      const uint32_t better = __popc(__ballot_sync(~0u, key < low)), same = __popc(__ballot_sync(~0u, key == low && room.bar[lot.row].want != ~0u));
      if (lane == 0) room.good[lot.row * lots + lot.at / Lap] = better + (same << 16);
    }
    __syncthreads();
#pragma unroll 1
    for (Lot lot(warp); lot.settle(of.rows, size); lot.at += BlockWarps * Lap) {
      uint32_t better = 0, same = 0;
#pragma unroll 1
      for (int k = lane; k < lot.at / Lap; k += 32) {
        const uint32_t n = room.good[lot.row * lots + k];
        better += n & 65535, same += n >> 16;
      }
#pragma unroll
      for (int by = 16; by; by >>= 1) better += __shfl_xor_sync(~0u, better, by), same += __shfl_xor_sync(~0u, same, by);
      better += room.better[lot.row], same += room.same[lot.row];
      const auto& bar = room.bar[lot.row];
      const uint32_t key = lot.at + lane < size ? room.scores[lot.row * size + lot.at + lane] : ~0u, wanted = bar.want == ~0u ? 0u : bar.want;
      const bool good = key < bar.low, tie = key == bar.low && wanted;
      const uint32_t below = (1u << lane) - 1;
      better += __popc(__ballot_sync(~0u, good) & below), same += __popc(__ballot_sync(~0u, tie) & below);
      if (good || (tie && same < wanted)) {
        const int number = lot.at + lane;
        rows::ints(door().picked)[size_t(of.row + lot.row) * MostKeys + better + min(same, wanted)] = room.pages[(start % 16 + number) / 16] * 16 + (start + number) % 16;
      }
    }
    here.meet();
  }
}
}  // namespace honeypot::nano
