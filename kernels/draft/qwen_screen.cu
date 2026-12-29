// SPDX-License-Identifier: Apache-2.0
// Four guesses per group of 388 words. Spread neighbouring vocabulary ids
// over all 160 groups, since common words cluster early in the vocabulary.
// Only the drafter uses this approximate screen. The target is unchanged.
#include "shared.cuh"
#include "../common/tensor.cuh"
#include "../round/half_rows.cuh"
#include <cfloat>

namespace honeypot::drafting {
namespace {
constexpr int Blocks = 80, Groups = 2 * Blocks, WordsPerGroup = 388;
constexpr int Columns = Groups * WordsPerGroup, Width = 2048, Steps = Width / 128;
constexpr int Strips = Columns / (Blocks * 8), Warps = 16;
static_assert(Columns == 62080 && Strips * 8 == 2 * WordsPerGroup);

// Same four-bit tensor layout as Nano's head_guess. A thread has
// 0 2 4 6 1 3 5 7, so each pair of adjacent codes needs a single shift.
struct Codes {
  uint4 high{};
  __device__ __forceinline__ static unsigned pair(unsigned x, int j) {
    return as_bits(__hsub2(as_halves(((x >> (4 * j)) & 0x000f000fu) | 0x64006400u), as_halves(0x64086408u)));
  }
  __device__ __forceinline__ void multiply(Tile& sum, const uint4* rows) const {
    const unsigned fours[4] = {high.x, high.y, high.z, high.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 x = rows[j * 32];
      sum.add_row_column(make_uint2(x.x, x.y), make_uint2(pair(fours[j], 0), pair(fours[j], 1)));
      sum.add_row_column(make_uint2(x.z, x.w), make_uint2(pair(fours[j], 2), pair(fours[j], 3)));
    }
  }
};

struct Room {
  uint4 rows[Steps][4][32];
  float looks[8][2 * WordsPerGroup];
};

__device__ __forceinline__ float quarters(float x) {
  x += __shfl_xor_sync(~0u, x, 4);
  return x + __shfl_xor_sync(~0u, x, 8);
}

__device__ __forceinline__ void scan(Room& room, const uint4* codes, const float* scales) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const Seat seat(lane);
  Codes even, odd;
  const auto ask = [&](Codes& to, int strip, int step) __attribute__((always_inline)) {
    if (step >= Steps) step -= Steps, strip += Warps;
    if (strip < Strips) to.high = __ldcs(codes + (strip * Steps + step) * 32 + seat.group * 8 + seat.line);
  };
  ask(even, warp, 0);
  ask(odd, warp, 1);
#pragma unroll 1
  for (int strip = warp; strip < Strips; strip += Warps) {
    Tile sum{};
#pragma unroll 1
    for (int step = 0; step < Steps; step += 2) {
      const Codes one = even;
      ask(even, strip, step + 2);
      one.multiply(sum, &room.rows[step][0][lane]);
      const Codes two = odd;
      ask(odd, strip, step + 3);
      two.multiply(sum, &room.rows[step + 1][0][lane]);
    }
    const Tile all{quarters(sum.v0), quarters(sum.v1), quarters(sum.v2), quarters(sum.v3),
                   quarters(sum.v4), quarters(sum.v5), quarters(sum.v6), quarters(sum.v7)};
    if (seat.group) continue;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int at = strip * 8 + seat.column + i * 4;
      const float2 two = __ldg(reinterpret_cast<const float2*>(scales + at));
      room.looks[seat.row][at] = (i ? all.v4 : all.v0) * two.x;
      room.looks[seat.row][at + 1] = (i ? all.v5 : all.v1) * two.y;
      room.looks[seat.row + 2][at] = (i ? all.v6 : all.v2) * two.x;
      room.looks[seat.row + 2][at + 1] = (i ? all.v7 : all.v3) * two.y;
    }
  }
}

__global__ __launch_bounds__(512, 1) void screen(draft_qwen_screen_t d) {
  extern __shared__ __align__(16) char hall[];
  auto& room = *reinterpret_cast<Room*>(hall);
  const int t = threadIdx.x, lane = t % 32, first = blockIdx.y * 8;
  const Seat seat(lane);
  const int from = first + seat.line;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int k = seat.group * (Width / 32) + (t / 128 + 4 * i) * 4 + (t / 32) % 4;
    const uint4 x = from < d.rows ? __ldcg(read<uint4>(d.input) + from * (Width / 8) + k) : uint4{};
    reinterpret_cast<uint4*>(room.rows)[i * 512 + t] = x;
  }
  // Each block clears a consecutive range. Only the next kernel scatters
  // scores to the interleaved positions. Ranking requires finite halves.
  constexpr unsigned low = 0xfbfffbffu;  // two copies of -65504
  for (int i = t; i < 8 * Strips; i += 512) {
    const int row = first + i / Strips;
    if (row < d.rows)
      write<uint4>(d.output)[row * (Columns / 8) + blockIdx.x * Strips + i % Strips] = make_uint4(low, low, low, low);
  }
  __syncthreads();
  scan(room, read<uint4>(d.codes) + blockIdx.x * Strips * Steps * 32, read<float>(d.scales) + blockIdx.x * Strips * 8);
  __syncthreads();
  const int row = first + t / 32 % 8, side = t / 256, group = blockIdx.x + side * Blocks;
  if (row >= d.rows) return;
  constexpr int Count = (WordsPerGroup + 31) / 32;
  float scores[Count];
#pragma unroll
  for (int i = 0; i < Count; ++i) {
    const int j = lane + i * 32, word = group + j * Groups;
    scores[i] = j < WordsPerGroup && d.rank * Columns + word < 248077
                    ? room.looks[row - first][side * WordsPerGroup + j] : -FLT_MAX;
    // Nonfinite products must reach the ranker and raise its fault.
    if (!isfinite(scores[i])) scores[i] = FLT_MAX;
  }
#pragma unroll 1
  for (int pick = 0; pick < 4; ++pick) {
    float best = -FLT_MAX;
    int where = lane;
#pragma unroll
    for (int i = 0; i < Count; ++i) {
      if (scores[i] > best) where = lane + i * 32;
      best = fmaxf(best, scores[i]);
    }
    int winner = best == warp_max(best) ? where : WordsPerGroup;
#pragma unroll
    for (int i = 16; i; i /= 2) winner = min(winner, __shfl_xor_sync(~0u, winner, i));
    if (lane == 0) write<int>(d.selected)[(row * Groups + group) * 4 + pick] = group + winner * Groups;
#pragma unroll
    for (int i = 0; i < Count; ++i)
      if (lane + i * 32 == winner) scores[i] = -FLT_MAX;
  }
}

// A block has the eight selected words of two groups and a single mask.
// Keep the exact same 16 pieces, tensor steps and additions as half_rows.
__global__ void rescore(draft_qwen_screen_t d) {
  __shared__ project::Strip<true> strip;
  const int row = blockIdx.y, base = (row * Blocks + blockIdx.x) * 8;
  const int* ids = read<int>(d.selected) + base;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const Seat seat(lane);
  const int piece = 4 * warp + seat.group;
  const uint4* x = read<uint4>(d.input) + row * (Width / 8);
  Tile sum{};
#pragma unroll 1
  for (int k = 0; k < 16; k += 8) {
    const int at = (4 * warp + lane / 8) * 16 + k + lane % 8;
    uint4 load[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) load[j] = __ldcs(read<uint4>(d.matrix) + ids[j] * (Width / 8) + at);
#pragma unroll
    for (int j = 0; j < 8; ++j) strip.part[warp].weights[lane / 8][j][(lane % 8) ^ j] = load[j];
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint4 left = x[piece * 16 + k + j];
      const uint4 right = strip.part[warp].weights[seat.group][seat.line][j ^ seat.line];
      sum.add_row_column(make_uint2(left.x, left.y), make_uint2(right.x, right.y));
      sum.add_row_column(make_uint2(left.z, left.w), make_uint2(right.z, right.w));
    }
    __syncwarp();
  }
  if (!seat.row) {
    const int c = (seat.column & 7) / 2;
    strip.at(piece, 0, c) = make_float2(sum.v0, sum.v1);
    strip.at(piece, 0, c + 2) = make_float2(sum.v4, sum.v5);
  }
  __syncthreads();
  if (threadIdx.x < 4) {
    float2 both{};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float2 v = strip.at(j, 0, lane);
      both.x += v.x;
      both.y += v.y;
    }
    half* out = write<half>(d.output) + row * Columns;
    out[ids[2 * lane]] = __float2half_rn(both.x);
    out[ids[2 * lane + 1]] = __float2half_rn(both.y);
  }
}

static_assert(sizeof(Room) <= 96 << 10);
const Kernels large(int(sizeof(Room)), screen), kernels(rescore);
}
}

int32_t draft_qwen_screen(const draft_qwen_screen_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::drafting;
  constexpr char Door[] = "draft_qwen_screen";
  if (d->rank < 0 || d->rank >= 4 || d->rows < 1 || d->rows > 64)
    return refuse(Door, "expected a Qwen4 head quarter and 1 to 64 masks");
  if (int rc = launch(Door, screen, dim3(Blocks, (d->rows + 7) / 8), 512, *d, queue)) return rc;
  return launch(Door, rescore, dim3(Blocks, d->rows), 128, *d, queue);
}
