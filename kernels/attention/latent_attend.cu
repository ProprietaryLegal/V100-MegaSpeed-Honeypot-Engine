// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// An indexed layer's attention for the six rows of a round, from the queries to this card's part of the result, in one launch: the reading
// (latent_quick.cuh) and the two output products behind it (v41lean6/lean6.cu of PLI Labs' twelve-card build e1bc3acc3a2a355b). The same
// sums in the same order, so the bytes of latent_mixed, latent_groups and latent_back one after the other.
//
// What it wins is waiting: in a round, behind other weights and other code, those three take 50.6 us and this one 46.0 (V100, 877 MHz).
// The products have 14 MB of weights to fetch, and while the reading multiplies, the card's memory has nothing to do. So
//  - four more warps of a block fetch the first product's weights as soon as its reading has all it needs, and four of the reading's own
//    as soon as only the last chain is left. The weights wait in registers;
//  - the 16 units that do not read fetch the second product's, slowly, for each load of theirs stands before one of the reading's;
//  - no launch ends in between and no fence waits: a number says itself that it has come. What lies between two parts holds Empty before
//    and after.
//
// 80 blocks of 384 threads, one on a unit, so none that waits keeps another out:
//    0 to 59  read, with warps 0 to 7;
//    0 to 63  make a tile of the first product each, the first 32 for the first eight heads: warps 4 to 11 have two of its 16 chains each;
//    all      make two tiles of the second, warps 0 to 3 one and 4 to 7 the other, a chain each. Warps 8 to 11 put Empty back.
#include "../common/count.cuh"
#include "../common/door.hpp"
#include "../include/attention_doors.h"
#include "latent_quick.cuh"
#include "latent_sums.cuh"

namespace {
using namespace honeypot;
using latent::Panel, latent::Rows, latent::Sums;
using quick::Empty;
constexpr int Blocks = 80, Threads = 384, Reading = quick::Rows * quick::Slices, Readers = quick::Threads / 32, Chain = quick::Chains;
constexpr int Seen = quick::Heads * quick::Dim, Mid = 2048, Hidden = 5120;
constexpr int Tiles = Mid / Panel, Side = Tiles / 2, Pair = Hidden / Panel / Blocks;  // of the first product, one a block; of the second
constexpr int FirstGroups = Seen / 2 / 128, SecondGroups = Mid / 128, Held = 4;        // a tile's groups of 128 inputs; a warp's
constexpr int Pause = 6500;  // cycles in which the reading asks for nearly all it needs
constexpr int SumsAt = 48 * 1024;
constexpr unsigned Fault = 25;
static_assert(Pair == 2 && FirstGroups == 32 && SecondGroups == 16 && SumsAt >= Rows * Seen && SumsAt + 16 * int(sizeof(Sums)) <= quick::SharedBytes);

struct Whole {
  quick::Args read;  // [6, 8192] Empty where its outputs come
  five::Plane first[2], last;
  half *mid, *output;  // [6, 2048], Empty as well; [6, 5120]
  unsigned* laid;      // blocks that have read all of `mid`; 0 before and after
  unsigned zero;       // is 0, but the compiler does not know it: so an address can hang on a value
};

// Of a block's barriers: all its threads; the warps that read; all again, once the reading has what it needs of the memory; the last four.
__device__ __forceinline__ void all() { asm volatile("bar.sync 0, 384;" ::: "memory"); }
__device__ __forceinline__ void readers() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
__device__ __forceinline__ void asked() { asm volatile("bar.sync 2, 384;" ::: "memory"); }
__device__ __forceinline__ void clearers() { asm volatile("bar.sync 3, 128;" ::: "memory"); }

__device__ __forceinline__ uint4 look(const uint4* from) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(from) : "memory");
  return v;
}
__device__ __forceinline__ bool come(unsigned v) { return v != Empty; }
__device__ __forceinline__ bool come(const uint4& v) { return come(v.x) && come(v.y) && come(v.z) && come(v.w); }

// Waits for a warp's pieces and lays them into shared memory: piece i of a lane from from(i) to to(i). At first one lane looks for the
// first number of each half, for a look at all of them stands before the loads of others. A wait that ends says so and goes on.
template <int Pieces, class From, class To>
__device__ __forceinline__ void lay(const Whole& w, From&& from, To&& to) {
  const uint64_t end = quick::now() + quick::WaitNs;
  const auto over = [&] {
    if (!__any_sync(~0u, quick::now() > end)) return false;
    atomicCAS(w.read.status, 0u, Fault);
    return true;
  };
#pragma unroll
  for (int i = 0; i < Pieces; i += Pieces / 2)
    for (;;) {
      unsigned first = 0;
      if (!(threadIdx.x & 31)) asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(first) : "l"(from(i)) : "memory");
      if (come(__shfl_sync(~0u, first, 0)) || over()) break;
    }
  uint4 v[Pieces];
  for (;;) {
    bool good = true;
#pragma unroll
    for (int i = 0; i < Pieces; ++i) v[i] = look(from(i)), good &= come(v[i]);
    if (__all_sync(~0u, good) || over()) break;
  }
#pragma unroll
  for (int i = 0; i < Pieces; ++i) *to(i) = v[i];
}

// A warp's four groups of a plane. No more than Flight of its loads are on their way: the address of one hangs on the value of an earlier one.
template <int Flight>
__device__ __forceinline__ void fetch(five::Group (&held)[Held], const five::Plane& p, const int (&at)[Held], unsigned zero) {
  const int lane = threadIdx.x & 31;
  uint32_t got[6 * Held];
#pragma unroll
  for (int i = 0; i < 6 * Held; ++i) {
    const int k = i / 6, j = i % 6;
    const uint4* from = j < 4 ? p.codes + (at[k] * 4 + j) * 32 + lane : (j == 4 ? p.high : p.scale) + at[k] * 32 + lane;
    if (i >= Flight) from += got[i - Flight] & zero;
    const uint4 v = __ldcs(from);
    (j < 4 ? held[k].code[j] : j == 4 ? held[k].high : held[k].scale) = v;
    got[i] = v.x;
  }
}
// Into the second cache only, a warp for four groups `apart` from each other.
__device__ __forceinline__ void bring(const uint4* line) { asm volatile("prefetch.global.L2 [%0];" :: "l"(line)); }
__device__ __forceinline__ void bring(const five::Plane& p, int group) {
  const int lane = threadIdx.x & 31;
  if (lane < 16) bring(p.codes + group * 128 + lane * 8);
  if (lane < 4) bring(p.scale + group * 32 + lane * 8), bring(p.high + group * 32 + lane * 8);
}
// The first of a warp's groups makes room for the next: a short loop, whose instructions are fetched once.
__device__ __forceinline__ five::Group next(five::Group (&held)[Held]) {
  const five::Group g = held[0];
#pragma unroll
  for (int i = 1; i < Held; ++i) held[i - 1] = held[i];
  return g;
}

__global__ void __launch_bounds__(Threads, 1) attend(const __grid_constant__ Whole w) {
  extern __shared__ __align__(16) uint8_t shared[];
  __shared__ __align__(16) bool kept[quick::Slice];
  __shared__ unsigned before;
  const long long start = clock64();
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, block = blockIdx.x;
  const bool reads = block < Reading, far = block % quick::Slices < quick::Outs, makes = block < Tiles;
  const int side = block / Side & 1, eighth = warp - Chain;
  int firsts[Held], seconds[Held];  // the warp's groups
#pragma unroll
  for (int k = 0; k < Held; ++k) firsts[k] = block % Side * FirstGroups + eighth + 8 * k, seconds[k] = (block * Pair + warp / 4) * SecondGroups + warp % 4 + 4 * k;
  five::Group held[Held];
  const auto hold = [&] { fetch<4>(held, w.first[side], firsts, w.zero); };
  const auto bring_second = [&](int i) {  // four warps for a tile
#pragma unroll
    for (int k = 0; k < Held; ++k) bring(w.last, (block * Pair + i) * SecondGroups + warp % 4 + 4 * k);
  };

  bool holds = false;
  if (reads && warp < Readers) {
    quick::read_row<356>(w.read, shared, kept, [] { readers(); }, [] { asked(); }, [&] { hold(), bring_second(0); });
    holds = far && warp >= Chain;
  } else if (reads) {
    asked(), hold(), holds = true;
  } else if (!makes) {
    if (block == Blocks - 1 && w.read.late.rows) w.read.late.make();
    while (clock64() - start < Pause) {}
    if (warp < Readers) {
      fetch<2>(held, w.last, seconds, w.zero);
    } else {  // what a reading block's own warps load during its last chain: 64 warps, a tile each
      const int own = (block - Tiles) * 4 + warp - Readers;
#pragma unroll 1
      for (int g = 0; g < 16; ++g) bring(w.first[own / Side], own % Side * FirstGroups + g % 4 + g / 4 * 8);
    }
  }
  if (makes && warp >= Chain && !holds) hold();
  if (reads && !far && warp < Chain) bring_second(0);

  // Rows lie in shared memory as [eights of inputs][row], so that a warp's lanes read side by side.
  uint4* rows = reinterpret_cast<uint4*>(shared);
  Sums* sums = reinterpret_cast<Sums*>(shared + SumsAt);
  const uint4* line = rows + latent::line_of(lane);
  Tile sum;
  all();
  if (makes) {
    // Eight heads of the reading's outputs. A warp has two of their 24 pieces, a row's 128 columns of all eight.
    const auto place = [&](int i) { return make_int2(warp * 2 + i / 4, (i % 4 * 2 + (lane >> 4)) * 64 + lane % 16); };
    const uint4* from = reinterpret_cast<const uint4*>(w.read.out + side * (Seen / 2));
    lay<8>(w, [&](int i) { const int2 p = place(i); return from + p.x / 4 * (Seen / 8) + p.y + p.x % 4 * 16; },
           [&](int i) { const int2 p = place(i); return rows + (p.y + p.x % 4 * 16) * Rows + p.x / 4; });
    all();
    if (warp < Chain) {
#pragma unroll
      for (int k = 0; k < Held; ++k) held[k] = five::load(w.last, seconds[k], lane);
      bring_second(1);
    } else {
#pragma unroll 1
      for (int k = 0; k < Held; ++k) {
        if (k % 2 == 0) sum.clear();
        latent::multiply<Rows>(sum, line + (eighth + 8 * k) * 16 * Rows, next(held));
        if (k % 2) sums[eighth + k / 2 * 8].put(sum);
      }
      if (warp < Readers)
#pragma unroll
        for (int k = 0; k < Held; ++k) held[k] = five::load(w.last, seconds[k], lane);
    }
    all();
    if (t < Rows * Panel / 2) {
      const int row = t / (Panel / 2), pair = t % (Panel / 2);
      const float2 u = latent::chained<8>(sums, row, pair), v = latent::chained<8>(sums + 8, row, pair);  // of the first half of the inputs, of the second
      reinterpret_cast<half2*>(w.mid + row * Mid + block * Panel)[pair] = latent::rounded({u.x + v.x, u.y + v.y});
    }
  }
  {
    const int row = warp / 2, at = warp % 2 * 128 + lane;
    lay<4>(w, [&](int i) { return reinterpret_cast<const uint4*>(w.mid) + row * (Mid / 8) + at + i * 32; }, [&](int i) { return rows + (at + i * 32) * Rows + row; });
  }
  all();
  if (warp < Readers) {
    sum.clear();
#pragma unroll 1
    for (int k = 0; k < Held; ++k) latent::multiply<Rows>(sum, line + (warp % 4 + 4 * k) * 16 * Rows, next(held));
    sums[warp].put(sum);
  } else {
    // All of `mid` is there, so nobody reads the reading's outputs any more. The last block that has it all empties `mid` itself.
    const uint4 none = make_uint4(Empty, Empty, Empty, Empty);
    const int own = t - quick::Threads;
    if (reads && far) {
      const int slice = block % quick::Slices;
      reinterpret_cast<uint4*>(w.read.out)[(block / quick::Slices * quick::Heads + slice / 4 * 8 + own / 16) * 64 + slice % 4 * 16 + own % 16] = none;
    }
    if (!own) before = count_up(w.laid);
    clearers();
    if (before == Blocks - 1) {
#pragma unroll
      for (int i = 0; i < Rows * Mid / 8 / 128; ++i) reinterpret_cast<uint4*>(w.mid)[i * 128 + own] = none;
      if (!own) *w.laid = 0;
    }
  }
  all();
  if (t < Pair * Rows * Panel / 2) {
    const int i = t / (Rows * Panel / 2), row = t / (Panel / 2) % Rows, pair = t % (Panel / 2);
    reinterpret_cast<half2*>(w.output + row * Hidden + (block * Pair + i) * Panel)[pair] = latent::rounded(latent::chained<4>(sums + 4 * i, row, pair));
  }
}
}  // namespace

static honeypot::Kernels ready(quick::SharedBytes, attend);

int32_t attention_latent_attend(const attention_latent_attend_t* d, void* queue) {
  const auto plane = [](const void* codes, const void* high, const void* scale) {
    return five::Plane{static_cast<const uint4*>(codes), static_cast<const uint4*>(high), static_cast<const uint4*>(scale)};
  };
  Whole w{};
  if (const char* wrong = quick::given(*d, w.read)) return refuse(__func__, wrong);
  w.read.out = static_cast<half*>(d->seen);
  w.first[0] = plane(d->codes0, d->high0, d->scale0), w.first[1] = plane(d->codes1, d->high1, d->scale1), w.last = plane(d->codes2, d->high2, d->scale2);
  w.mid = static_cast<half*>(d->mid), w.output = static_cast<half*>(d->output), w.laid = static_cast<unsigned*>(d->laid);
  return launch_together(__func__, attend, Blocks, Threads, w, queue);
}
