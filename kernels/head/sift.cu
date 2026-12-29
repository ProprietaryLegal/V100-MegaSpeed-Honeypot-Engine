// SPDX-License-Identifier: Apache-2.0
// The best word of a row without multiplying every word in full.
//
// Each word has codes of a few bits. Their products with eight rows at once cost little but the reading, and it is known how far such a product can be from the true one: the row's length times the
// length of what the codes get wrong. head_sift multiplies in full what looks best in each part of the vocabulary, and then only the words that could still beat the best of these: its answer is that
// of head_shortlist and head_winner, to the last bit. head_guess, for the drafter, has codes in the reduced basis and multiplies in full the two that look best in each part.
//
// A block has a processor for itself, and its rows lie in shared memory once for all its words.
#include "../include/head_doors.h"
#include "codes.cuh"

namespace {
using namespace honeypot;
using namespace honeypot::head;
using rows::h;

constexpr int Blocks = 80, Warps = 16, Rows = 8, MostStrips = Strips / Blocks + 1;
constexpr int Slots = 128;         // offers of a card for a row, each block one
constexpr unsigned Turns = 2048;  // the count of a meeting goes on by so many a launch

template <int Width>
struct Room {
  uint4 rows[Width / 128][4][32];  // as the threads of a warp want them: [32 inputs of each quarter][eight of them][thread]
  float looks[Rows][MostStrips * 8], misses[MostStrips * 8];
  float squares[Warps][Rows];
  Offer best[2][Rows];
};

struct Share {
  int first, many;  // strips of this block
  __device__ __forceinline__ Share() : first(int(blockIdx.x) * Strips / Blocks), many((int(blockIdx.x) + 1) * Strips / Blocks - first) {}
};

// Brings the rows that `at` gives, zeros where there is none, and their lengths.
template <int Width, class At>
__device__ __forceinline__ void bring(Room<Width>& room, const half* input, const At& at) {
  const Seat seat(threadIdx.x & 31);
  const int row = at(seat.line);
  constexpr int Loads = (Width + 511) / 512;
  uint4 x[Loads]{};
  const auto input_of = [&](int i) { return seat.group * (Width / 4) + (threadIdx.x / 128 + i * 4) * 32 + threadIdx.x / 32 % 4 * 8; };
#pragma unroll
  for (int i = 0; i < Loads; ++i)
    if (row >= 0 && i * 512 + int(threadIdx.x) < Width) x[i] = __ldcg(reinterpret_cast<const uint4*>(input + size_t(row) * Width + input_of(i)));
  float square = 0.f;
#pragma unroll
  for (int i = 0; i < Loads; ++i) {
    if (i * 512 + int(threadIdx.x) >= Width) continue;
    reinterpret_cast<uint4*>(room.rows)[i * 512 + threadIdx.x] = x[i];
    for (unsigned two : {x[i].x, x[i].y, x[i].z, x[i].w}) {
      const float2 v = as_floats(two);
      square = fmaf(v.y, v.y, fmaf(v.x, v.x, square));
    }
  }
  square += __shfl_xor_sync(~0u, square, 4);
  square += __shfl_xor_sync(~0u, square, 8);
  if (seat.group == 0) room.squares[threadIdx.x >> 5][seat.line] = square;
}

// What the codes say of every word of this block, for all rows.
template <int Bits, int Width>
__device__ __forceinline__ void scan(Room<Width>& room, const uint8_t* codes, const float2* scales, const Share& share) {
  constexpr int Steps = Width / 128;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const Seat seat(lane);
  Codes<Bits> even, odd;  // of the next two steps
  static_assert(Steps % 2 == 0);
  const auto ask = [&](Codes<Bits>& to, int strip, int step) __attribute__((always_inline)) {
    if (step >= Steps) step -= Steps, strip += Warps;
    if (strip < share.many) to.ask(codes + (size_t(share.first + strip) * Steps + step) * Codes<Bits>::Bytes, seat.group * 8 + seat.line);
  };
  ask(even, warp, 0);
  ask(odd, warp, 1);
#pragma unroll 1
  for (int strip = warp; strip < share.many; strip += Warps) {
    Tile sum[1];
    sum[0].clear();
#pragma unroll 1
    for (int step = 0; step < Steps; step += 2) {
      const Codes<Bits> one = even;
      ask(even, strip, step + 2);
      one.multiply(sum, &room.rows[step][0][lane]);
      const Codes<Bits> two = odd;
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
      if (seat.row == 0) room.misses[at] = two.y, room.misses[at + 1] = two.w;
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
template <int Width>
__device__ __forceinline__ int look(const Room<Width>& room, const Half& half, int had) {
  Offer best{Least, unsigned(half.from)};
  for (int j = half.from + (threadIdx.x & 31); j < half.upto; j += 32)
    if (j != had && room.looks[half.row][j] > best.score) best = {room.looks[half.row][j], unsigned(j)};
  return int(best_of_warp(best).id);
}

// The better of the two halves' offers, for the first eight warps.
template <int Width>
__device__ __forceinline__ Offer join(Room<Width>& room, const Half& half, Offer mine) {
  if ((threadIdx.x & 31) == 0) room.best[threadIdx.x >> 8][half.row] = mine;
  __syncthreads();
  return better(room.best[0][half.row], room.best[1][half.row]);
}
__device__ __forceinline__ void leave(void* offers, int row, Offer best) {
  auto* const to = static_cast<uint64_t*>(offers) + row * Slots + blockIdx.x;
  *to = packed(best);
  if (blockIdx.x < Slots - Blocks) to[Blocks] = packed({Least, 0});  // nobody wins with these
}

__global__ __launch_bounds__(512, 1) void sift(head_sift_t a) {
  extern __shared__ __align__(16) char hall[];
  Room<Full>& room = *reinterpret_cast<Room<Full>*>(hall);
  const Share share;
  const Half half(share);
  const int lane = threadIdx.x & 31;
  const auto* const ask = static_cast<const int*>(a.ask);
  auto* const count = static_cast<uint32_t*>(a.met);
  uint32_t began = 0;
#pragma unroll 1
  for (int from = 0, met = Blocks; from < a.rows; from += Rows, met += Blocks) {
    __syncthreads();
    bring(room, h(a.input), [&](int i) { return from + i < a.rows ? ask[from + i] : -1; });
    __syncthreads();
    scan<6>(room, static_cast<const uint8_t*>(a.codes), static_cast<const float2*>(a.scales), share);
    __syncthreads();
    const int row = from + half.row;
    const bool works = row < a.rows;
    const ::half* const x = h(a.input) + size_t(works ? ask[row] : 0) * Full;
    const int first = a.first + share.first * 8;
    const ::half* const matrix = h(a.matrix) + size_t(share.first) * 8 * Full;
    int own = 0;
    Offer mine{Least, 0};
    if (works) own = look(room, half, -1), mine = in_full<1>(x, matrix, first, {own});
    // The bar: the best of what each part multiplied in full. All blocks have to have said theirs.
    auto* const bars = static_cast<float*>(a.bars) + row * Blocks;
    const Offer both = join(room, half, mine);
    if (works && threadIdx.x < 256 && lane == 0) bars[blockIdx.x] = both.score;
    asm volatile("fence.acq_rel.gpu;");
    __syncthreads();
    if (threadIdx.x == 0) {
      const uint32_t before = atomicAdd(count, 1u);
      if (from == 0) began = before / Turns * Turns;
      if (from + Rows >= a.rows && before - began == met - 1) atomicAdd(count, Turns - met);
      uint32_t now;
      do asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(count) : "memory");
      while (now - began < unsigned(met));
    }
    __syncthreads();
    if (works) {
      float bar = Least;
      for (int i = lane; i < Blocks; i += 32) bar = fmaxf(bar, __ldcg(bars + i));
      bar = warp_max(bar);
      float square = 0.f;
#pragma unroll
      for (int i = 0; i < Warps; ++i) square += room.squares[i][half.row];
      const float length = sqrtf(square);
      unsigned todo = 0;
      for (int j = half.from + lane, i = 0; j < half.upto; j += 32, ++i)
        if (j != own && !(room.looks[half.row][j] + length * room.misses[j] < bar)) todo |= 1u << i;
#pragma unroll 1
      while (const unsigned who = __ballot_sync(~0u, todo != 0)) {
        const int lead = __ffs(who) - 1, i = __shfl_sync(~0u, __ffs(todo) - 1, lead);
        if (lane == lead) todo &= todo - 1;
        mine = better(mine, in_full<1>(x, matrix, first, {half.from + lead + i * 32}));
      }
    }
    const Offer best = join(room, half, mine);
    if (works && threadIdx.x < 256 && lane == 0) leave(a.offers, row, best);
  }
}

__global__ __launch_bounds__(512, 1) void guess(head_guess_t a) {
  constexpr int Width = 768;
  __shared__ Room<Width> room;
  const Share share;
  const Half half(share);
#pragma unroll 1
  for (int from = 0; from < a.rows; from += Rows) {
    __syncthreads();
    bring(room, h(a.projected), [&](int i) { return from + i < a.rows ? from + i : -1; });
    __syncthreads();
    scan<4>(room, static_cast<const uint8_t*>(a.codes), static_cast<const float2*>(a.scales), share);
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

honeypot::Kernels brought(guess), large(int(sizeof(Room<Full>)), sift);
static_assert(sizeof(Room<Full>) <= 96 << 10);
}  // namespace

int32_t head_sift(const head_sift_t* d, void* queue) {
  if (d->first % Columns) return refuse("head_sift", "expected a quarter of the vocabulary");
  return launch("head_sift", sift, Blocks, 512, *d, queue);
}
int32_t head_guess(const head_guess_t* d, void* queue) {
  if (d->first % Columns) return refuse("head_guess", "expected a quarter of the vocabulary");
  return launch("head_guess", guess, Blocks, 512, *d, queue);
}
