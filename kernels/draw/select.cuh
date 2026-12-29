// SPDX-License-Identifier: Apache-2.0
// Selection uses integer histograms. Neither completion order nor the location
// of a shard in a round can decide which of two equal scores survives.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace honeypot::draw {

constexpr int Threads = 256;
constexpr int Width = 4096;
constexpr int Keep = 64;
using Key = unsigned long long;
constexpr Key Fault = ~Key(0);

__device__ inline int word(Key key) { return int(~uint32_t(key)); }
__device__ inline unsigned rank(Key key) { return unsigned(key >> 32); }

__device__ inline float score(Key key) {
  unsigned r = rank(key);
  return __half2float(__ushort_as_half(r >= 32768 ? r - 32768 : 65536 - r));
}

// Empty slots sort last. NaNs of either sign and positive infinity win over
// every word so a corrupt tile cannot be discarded by an otherwise good row.
__device__ inline Key pack(unsigned h, int id) {
  if (h == 0xfc00) return 0;
  if ((h & 0x7fff) >= 0x7c00) return Fault;
  unsigned r = h < 32768 ? 32768 + h : 65536 - h;
  return (Key(r) << 32) | ~unsigned(id);
}

// Parts lie one behind another, each with all its rows. The single-part case
// and one tile on one card have no gaps.
struct Scores {
  const uint16_t* here;
  int size, first, columns, gap;

  __device__ Key operator()(int i) const {
    int at = gap ? i + (i / columns) * gap : i;
    return pack(here[at], first + i);
  }
};

template <class Door>
__device__ Scores scores(const Door& a, int row) {
  return {static_cast<const uint16_t*>(a.scores) + row * a.columns, a.words, 0, a.columns,
          a.parts == 1 ? 0 : (a.rows - 1) * a.columns};
}

struct Tiles {
  const Key* here;
  int size, columns, gap;

  __device__ Key operator()(int i) const { return here[gap ? i + (i / columns) * gap : i]; }
};

struct Crossing {
  unsigned bin;
  Key remaining;
  bool exact;
};

struct Winner {
  double value;
  int id;
};

struct Scratch {
  unsigned counts[Threads];
  Key mass[Threads];
  Key totals[Threads / 32];
  Crossing crossing;
  Key high;
  unsigned filled;
  Key kept[Keep];
  Winner winners[Threads / 32];
  double sums[Threads / 32];
};

__device__ inline Key greatest(Scratch& s, Key mine) {
  int t = threadIdx.x;
  for (int delta = 16; delta; delta /= 2) mine = max(mine, __shfl_xor_sync(~0u, mine, delta));
  if (t % 32 == 0) s.totals[t / 32] = mine;
  __syncthreads();
  if (!t) {
    for (int i = 1; i < Threads / 32; ++i) mine = max(mine, s.totals[i]);
    s.high = mine;
  }
  __syncthreads();
  return s.high;
}

// Inclusive sum from higher scores down. Each warp owns 32 consecutive bins.
template <class T>
__device__ inline T scan(T x) {
  for (int d = 1; d < 32; d *= 2) {
    T y = __shfl_up_sync(~0u, x, d);
    if (int(threadIdx.x % 32) >= d) x += y;
  }
  return x;
}

template <class T>
__device__ inline Crossing locate(Scratch& s, T count, Key target, float fraction = 1.f) {
  int t = threadIdx.x;
  T prefix = scan(count);
  if (t % 32 == 31) s.totals[t / 32] = prefix;
  __syncthreads();
  if (t < 32) {
    Key total = scan(t < Threads / 32 ? s.totals[t] : 0ull);
    if (t < Threads / 32) s.totals[t] = total;
  }
  __syncthreads();
  Key through = prefix + (t >= 32 ? s.totals[t / 32 - 1] : 0ull);
  Key sum = s.totals[Threads / 32 - 1];
  if (fraction < 1.f) target = __double2ull_ru(double(sum) * fraction);
  if (through >= target && through - count < target)
    s.crossing = {255u - unsigned(t), target - (through - count), through == target};
  __syncthreads();
  return sum < target ? Crossing{0, 0, true} : s.crossing;
}

// Count a group that hits the same bin with one atomic increment.
__device__ inline void count_at(unsigned* counts, unsigned bin) {
  unsigned peers = __match_any_sync(__activemask(), bin);
  if (int(threadIdx.x % 32) == __ffs(peers) - 1) atomicAdd(counts + bin, __popc(peers));
}

struct Range {
  Key best, least;
};

// Cut first on the two bytes of the ordered half. Only a tie that
// straddles k needs any of the three bytes of the inverted global ID.
template <class Row>
__device__ inline Range select(Scratch& s, Row row, unsigned k) {
  const int t = threadIdx.x;
  const bool limited = k > 1 && k < unsigned(row.size);
  s.counts[t] = 0;
  __syncthreads();
  Key high = 0;
  for (int i = t; i < row.size; i += Threads) {
    Key key = row(i);
    high = max(key, high);
    if (limited && key) count_at(s.counts, (rank(key) >> 8) & 255);
  }
  high = greatest(s, high);
  if (!high || high == Fault || k == 1) return {high, high};
  if (!limited) return {high, 1};
  Crossing found = locate(s, s.counts[255 - t], k);
  if (!found.remaining) return {high, 1};
  Key floor = Key(found.bin) << 40;
  for (int shift = 32; !found.exact; shift = shift == 32 ? 16 : shift - 8) {
    // The skipped high byte of every inverted 19-bit ID is all ones.
    if (shift == 16) floor |= 0xff000000ull;
    s.counts[t] = 0;
    __syncthreads();
    for (int i = t; i < row.size; i += Threads) {
      Key key = row(i);
      if ((key >> (shift + 8)) == (floor >> (shift + 8)))
        count_at(s.counts, (key >> shift) & 255);
    }
    __syncthreads();
    found = locate(s, s.counts[255 - t], found.remaining);
    floor |= Key(found.bin) << shift;
    // All global IDs are unique. A missing or repeated ID here is a bad list.
    if (!found.remaining || (shift == 0 && !found.exact)) return {Fault, Fault};
  }
  return {high, floor};
}

// Only integer maxima and sums consume the unordered list.
template <class Row>
__device__ inline void collect(Scratch& s, Row row, Key least) {
  if (threadIdx.x == 0) s.filled = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < row.size; i += Threads) {
    Key key = row(i);
    if (key >= least) {
      unsigned at = atomicAdd(&s.filled, 1u);
      if (at < Keep) s.kept[at] = key;
    }
  }
  __syncthreads();
}

}  // namespace honeypot::draw
