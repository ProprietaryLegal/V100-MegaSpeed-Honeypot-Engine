// SPDX-License-Identifier: Apache-2.0
// Panel arithmetic adapted and changed by PLI Labs; whose work it goes back to: README.md, Credits.
// Concatenate five taps in row order and read them in a single panel pass.
#include "shared.cuh"
#include "../common/nvfp4.cuh"
#include "../common/tensor.cuh"

namespace honeypot::drafting {
namespace {

template <class D, int N = 5>
__global__ void tap(D d) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  int Row = H / 8;
  if constexpr (requires { d.hidden; }) Row = d.hidden / 8;
  if (i < d.rows * Row)
    write<uint4>(d.taps)[(i / Row * N + d.tap) * Row + i % Row] = read<uint4>(d.input)[i];
}

// One thread walks each tree. Prompts have one draw and no tree to walk.
__global__ void follow(draft_follow_t d) {
  const int t = threadIdx.x;
  int* path = write<int>(d.path);
  if (t < d.rows) path[t] = t;
  __syncthreads();
  if (t < d.chats) {
    const int* request = read<int>(d.requests) + t * 5;
    const int first = request[0], rows = request[1], pick = request[2];
    int last = 0, taken = 0;
    for (int i = 1; i < rows; ++i) {
      const int parent = index_of(d.family, first + last) & 255;
      const bool child = (index_of(d.family, first + i) & 255) == (parent | (1 << i));
      if (child && index_of(d.word, first + i) == index_of(d.best, pick + last)) {
        last = i;
        path[first + ++taken] = first + i;
      }
    }
    for (int i = taken + 1; i < rows; ++i) path[first + i] = -1;
    write<int>(d.anchor)[t] = index_of(d.best, pick + last);
    write<int>(d.extra)[t] = taken;
  }
  __syncthreads();
  if (t < d.rows) {
    const int source = path[t] < 0 ? t : path[t];
    write<int>(d.from_common)[t] = index_of(d.common, source);
    write<int>(d.from_window)[t] = index_of(d.window, source);
  }
}

// One block owns a complete layer of K or V. All sources are read before any destination changes.
__global__ void shift(draft_shift_t d) {
  constexpr int Row = 2 * 128 / 8;
  __shared__ uint4 saved[64 * Row];
  uint4* pool = write<uint4>(d.pool) + size_t(blockIdx.x) * d.slots * Row;
  for (int i = threadIdx.x; i < d.rows * Row; i += blockDim.x) {
    const int from = index_of(d.source, i / Row), to = index_of(d.to, i / Row);
    if (from != to && unsigned(from) < unsigned(d.slots))
      saved[i] = pool[size_t(from) * Row + i % Row];
  }
  __syncthreads();
  for (int i = threadIdx.x; i < d.rows * Row; i += blockDim.x) {
    const int from = index_of(d.source, i / Row), to = index_of(d.to, i / Row);
    if (from != to && unsigned(from) < unsigned(d.slots) && unsigned(to) < unsigned(d.slots))
      pool[size_t(to) * Row + i % Row] = saved[i];
  }
}

__device__ __forceinline__ void part(Tile& even, Tile& odd, uint32_t bits, half2 scale, const half* x) {
  const uint4 line = *reinterpret_cast<const uint4*>(x);
  half2 a, b, c, d;
  values_of_panel(bits, scale, a, b, c, d);
  even.add_row_column(make_uint2(line.x, line.y), make_uint2(as_bits(a), as_bits(b)));
  odd.add_row_column(make_uint2(line.z, line.w), make_uint2(as_bits(c), as_bits(d)));
}

__global__ void features(draft_features_t d) {
  constexpr int Chunks = Groups * 5 / 8;
  __shared__ float pieces[8][256];
  const int t = threadIdx.x, lane = t % 32, piece = t / 32;
  const Seat seat(lane);
  const int first = blockIdx.y * 8;
  const int row = first + seat.line < d.rows ? first + seat.line : first;
  Tile even, odd;
  even.clear();
  odd.clear();
  for (int i = 0; i < Chunks; ++i) {
    const int g = piece * Chunks + i;
    const int at = (blockIdx.x * 5 * Groups + g) * 32 + lane;
    const half* x = read<half>(d.taps) + row * 5 * H + g * 16;
    const uint2 codes = __ldcs(read<uint2>(d.codes) + at);
    const half2 scale = scale_pair(read<uint8_t>(d.scales)[at]);
    part(even, odd, codes.x, scale, x);
    part(even, odd, codes.y, scale, x + 8);
  }
  even.add(odd);
  float* tile = pieces[piece] + 32 * seat.row + seat.column;
  tile[0] = even.v0;
  tile[1] = even.v1;
  tile[64] = even.v2;
  tile[65] = even.v3;
  tile[4] = even.v4;
  tile[5] = even.v5;
  tile[68] = even.v6;
  tile[69] = even.v7;
  __syncthreads();
  if (first + piece < d.rows) {
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum += pieces[j][t];
    write<half>(d.output)[(first + piece) * H + blockIdx.x * 32 + lane] = __float2half_rn(sum * (d.scale * Undone));
  }
}

const Kernels kernels(tap<draft_tap_t>, tap<draft_sized_tap_t>, tap<draft_sized_tap_ten_t, 10>, follow, shift, features);
}  // namespace
}  // namespace honeypot::drafting

using namespace honeypot;
using namespace honeypot::drafting;

int32_t draft_tap(const draft_tap_t* d, void* queue) {
  if (!pass_rows(d->rows) || d->tap < 0 || d->tap >= 5) return refuse("draft_tap", "expected 1 to 8192 rows and a tap from 0 to 4");
  return launch("draft_tap", tap<draft_tap_t>, (d->rows * (H / 8) + 255) / 256, 256, *d, queue);
}

int32_t draft_follow(const draft_follow_t* d, void* queue) {
  if (d->rows < 1 || d->rows > 64 || d->chats < 1 || d->chats > d->picks || d->picks > d->rows)
    return refuse("draft_follow", "expected a draw per chat, at most one per row and up to 64 rows");
  return launch("draft_follow", follow, 1, 64, *d, queue);
}

int32_t draft_shift(const draft_shift_t* d, void* queue) {
  if (d->rows < 1 || d->rows > 64 || d->layers < 1 || d->layers > 52 || d->slots < 16 || d->slots % 16)
    return refuse("draft_shift", "expected 1 to 64 rows, 1 to 52 layers and whole pages");
  return launch("draft_shift", shift, d->layers * 2, 256, *d, queue);
}

int32_t draft_features(const draft_features_t* d, void* queue) {
  if (!pass_rows(d->rows)) return refuse("draft_features", "expected 1 to 8192 rows");
  return launch("draft_features", features, dim3(H / 32, (d->rows + 7) / 8), 256, *d, queue);
}

int32_t draft_sized_tap(const draft_sized_tap_t* d, void* queue) {
  if (!rows_ok(d->rows) || d->tap < 0 || d->tap >= 5 || d->hidden % 8 || d->hidden < 2048 || d->hidden > H)
    return refuse("draft_sized_tap", "invalid target tap");
  return launch("draft_sized_tap", tap<draft_sized_tap_t>, (d->rows * (d->hidden / 8) + 255) / 256, 256, *d, queue);
}

int32_t draft_sized_tap_ten(const draft_sized_tap_ten_t* d, void* queue) {
  if (!rows_ok(d->rows) || d->tap < 0 || d->tap >= 10 || d->hidden % 8 || d->hidden < 2048 || d->hidden > H)
    return refuse("draft_sized_tap_ten", "invalid target tap");
  if (bad_ptrs(d->input, d->taps)) return refuse("draft_sized_tap_ten", "null or misaligned pointer");
  return launch("draft_sized_tap_ten", tap<draft_sized_tap_ten_t, 10>, (d->rows * (d->hidden / 8) + 255) / 256, 256, *d, queue);
}
