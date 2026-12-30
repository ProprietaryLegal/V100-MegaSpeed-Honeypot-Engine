// SPDX-License-Identifier: Apache-2.0
// The drafter's next word without multiplying every word in full: by codes of four bits in its reduced basis, and in full only the two words of each part of the vocabulary that look best by these.
//
// A block has a processor for itself, and its rows lie in shared memory once for all its words.
#include "../include/head_doors.h"
#include "codes.cuh"

namespace {
using namespace honeypot;
using namespace honeypot::head;
using rows::h;

constexpr int Width = 768, Blocks = 80, Warps = 16, Rows = 8, MostStrips = Strips / Blocks + 1;
constexpr int Slots = 128;  // offers of a card for a row, each block one

struct Room {
  uint4 rows[Width / 128][4][32];  // as the threads of a warp want them: [32 inputs of each quarter][eight of them][thread]
  float looks[Rows][MostStrips * 8];
  Offer best[2][Rows];
};

struct Share {
  int first, many;  // strips of this block
  __device__ __forceinline__ Share() : first(int(blockIdx.x) * Strips / Blocks), many((int(blockIdx.x) + 1) * Strips / Blocks - first) {}
};

// Brings eight rows from number `first` on, zeros behind the last of `rows`.
__device__ __forceinline__ void bring(Room& room, const half* input, int first, int rows) {
  const Seat seat(threadIdx.x & 31);
  const int row = first + seat.line;
  constexpr int Loads = (Width + 511) / 512;
#pragma unroll
  for (int i = 0; i < Loads; ++i) {
    const int at = i * 512 + int(threadIdx.x);
    if (at >= Width) continue;
    const auto* const from = reinterpret_cast<const uint4*>(input + size_t(row) * Width + seat.group * (Width / 4) + (threadIdx.x / 128 + i * 4) * 32 + threadIdx.x / 32 % 4 * 8);
    reinterpret_cast<uint4*>(room.rows)[at] = row < rows ? __ldcg(from) : uint4{};
  }
}

// What the codes say of every word of this block, for all rows.
__device__ __forceinline__ void scan(Room& room, const uint8_t* codes, const float2* scales, const Share& share) {
  constexpr int Steps = Width / 128;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const Seat seat(lane);
  Codes<4> even, odd;  // of the next two steps
  static_assert(Steps % 2 == 0);
  const auto ask = [&](Codes<4>& to, int strip, int step) __attribute__((always_inline)) {
    if (step >= Steps) step -= Steps, strip += Warps;
    if (strip < share.many) to.ask(codes + (size_t(share.first + strip) * Steps + step) * Codes<4>::Bytes, seat.group * 8 + seat.line);
  };
  ask(even, warp, 0);
  ask(odd, warp, 1);
#pragma unroll 1
  for (int strip = warp; strip < share.many; strip += Warps) {
    Tile sum[1];
    sum[0].clear();
#pragma unroll 1
    for (int step = 0; step < Steps; step += 2) {
      const Codes<4> one = even;
      ask(even, strip, step + 2);
      one.multiply(sum, &room.rows[step][0][lane]);
      const Codes<4> two = odd;
      ask(odd, strip, step + 3);
      two.multiply(sum, &room.rows[step + 1][0][lane]);
    }
    const auto quarters = [](float v) { return v += __shfl_xor_sync(~0u, v, 4), v + __shfl_xor_sync(~0u, v, 8); };
    Tile all{quarters(sum[0].v0), quarters(sum[0].v1), quarters(sum[0].v2), quarters(sum[0].v3), quarters(sum[0].v4), quarters(sum[0].v5), quarters(sum[0].v6), quarters(sum[0].v7)};
    if (seat.group) continue;
    const int column = strip * 8 + seat.column;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float4 two = __ldg(reinterpret_cast<const float4*>(scales + size_t(share.first) * 8 + column + i * 4));
      const int at = column + i * 4;
      room.looks[seat.row][at] = (i ? all.v4 : all.v0) * two.x, room.looks[seat.row][at + 1] = (i ? all.v5 : all.v1) * two.z;
      room.looks[seat.row + 2][at] = (i ? all.v6 : all.v2) * two.x, room.looks[seat.row + 2][at + 1] = (i ? all.v7 : all.v3) * two.z;
    }
  }
}

// The words that a warp looks after for its row: half of the block's.
struct Half {
  int row, from, upto;
  __device__ __forceinline__ explicit Half(const Share& share)
      : row(threadIdx.x >> 5 & 7), from(threadIdx.x >> 8 ? share.many / 2 * 8 : 0), upto(threadIdx.x >> 8 ? share.many * 8 : share.many / 2 * 8) {}
};

// The word that looks best in the warp's half, those left out that it has had already; of equal ones the first.
__device__ __forceinline__ int look(const Room& room, const Half& half, int had) {
  Offer best{Least, unsigned(half.from)};
  for (int j = half.from + (threadIdx.x & 31); j < half.upto; j += 32)
    if (j != had && room.looks[half.row][j] > best.score) best = {room.looks[half.row][j], unsigned(j)};
  return int(best_of_warp(best).id);
}

// The better of the two halves' offers, for the first eight warps.
__device__ __forceinline__ Offer join(Room& room, const Half& half, Offer mine) {
  if ((threadIdx.x & 31) == 0) room.best[threadIdx.x >> 8][half.row] = mine;
  __syncthreads();
  return better(room.best[0][half.row], room.best[1][half.row]);
}
__device__ __forceinline__ void leave(void* offers, int row, Offer best) {
  auto* const to = static_cast<uint64_t*>(offers) + row * Slots + blockIdx.x;
  *to = packed(best);
  if (blockIdx.x < Slots - Blocks) to[Blocks] = packed({Least, 0});  // nobody wins with these
}

__global__ __launch_bounds__(512, 1) void guess(head_guess_t a) {
  __shared__ Room room;
  const Share share;
  const Half half(share);
#pragma unroll 1
  for (int from = 0; from < a.rows; from += Rows) {
    __syncthreads();
    bring(room, h(a.projected), from, a.rows);
    __syncthreads();
    scan(room, static_cast<const uint8_t*>(a.codes), static_cast<const float2*>(a.scales), share);
    __syncthreads();
    const int row = from + half.row;
    Offer mine{Least, 0};
    if (row < a.rows) {
      const int one = look(room, half, -1), two = look(room, half, one);
      mine = in_full<2>(h(a.input) + size_t(row) * Full, h(a.matrix) + size_t(share.first) * 8 * Full, a.first + share.first * 8, {one, two});
    }
    const Offer best = join(room, half, mine);
    if (row < a.rows && threadIdx.x < 256 && (threadIdx.x & 31) == 0) leave(a.offers, row, best);
  }
}

honeypot::Kernels brought(guess);
}  // namespace

int32_t head_guess(const head_guess_t* d, void* queue) {
  if (d->first % Columns) return refuse("head_guess", "expected a quarter of the vocabulary");
  return launch("head_guess", guess, Blocks, 512, *d, queue);
}
