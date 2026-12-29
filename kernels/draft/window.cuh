// SPDX-License-Identifier: Apache-2.0
// The drafter's memory of a chat and its look back. The context comes from target residuals; keys of a block of guesses
// never enter its pages. `KvHeads`: a card alone has all eight heads of keys and the 32 of queries over them, of two or
// four cards each has its share.
#pragma once

#include <type_traits>

#include "shared.cuh"
#include "../attention/rows.cuh"

namespace honeypot::drafting {

constexpr int Stride = Head + 2;  // what a piece says of a query: 128 sums, log2 of the largest weight, the sum of the weights

__device__ __forceinline__ void turn(const half* input, const void* norm, const float* angles, half* output, float epsilon = Epsilon) {
  const int lane = threadIdx.x % 32;
  float x[4];
  float sum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    x[j] = __half2float(input[lane + j * 32]);
    sum = fmaf(x[j], x[j], sum);
  }
  const float inverse = rsqrtf(warp_sum(sum) / Head + epsilon);
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int c = lane + 32 * j;
    const float a = x[j] * inverse * number(norm, c);
    const float b = x[j + 2] * inverse * number(norm, c + 64);
    const float cos = angles[c], sin = angles[c + 64];
    output[c] = __float2half_rn(a * cos - b * sin);
    output[c + 64] = __float2half_rn(b * cos + a * sin);
  }
}

// K and V of confirmed rows to their slots, K normed and turned.
template <int KvHeads, class Door>
__global__ void remember(Door d) {
  const int row = blockIdx.x;
  const int source = d.path ? index_of(d.path, row) : row, slot = index_of(d.places, row);
  if (source < 0 || source >= d.rows || slot < 0 || slot >= d.slots) return;
  const int head = threadIdx.x / 32;
  const int from = (source * KvHeads + head) * Head;
  const size_t to = (size_t(slot) * KvHeads + head) * Head;
  turn(read<half>(d.k) + from, d.weight, read<float>(d.angles) + source * Head, write<half>(d.keys) + to);
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int c = 0; c < Head; c += 32) write<half>(d.values)[to + lane + c] = read<half>(d.v)[from + lane + c];
}

// The same for Q and K of a block, where they lie: a warp has a head of a row, the queries first and the keys behind them.
template <int KvHeads, class Door>
__device__ __forceinline__ void rotate(const Door& d, int row, int head) {
  const int chat = row / d.block;
  const int extra = d.extra ? index_of(d.extra, chat) : 0;
  const int pos = chat * (d.block + 7) + extra + row % d.block;
  const float* angles = read<float>(d.angles) + pos * Head;
  int Heads = KvHeads * 4;
  float epsilon = Epsilon;
  if constexpr (requires { d.queries; }) {
    Heads = d.queries;
    epsilon = d.epsilon;
  }
  if (head >= Heads + KvHeads) return;
  const bool query = head < Heads;
  half* values = query ? write<half>(d.q) + (row * Heads + head) * Head
                       : write<half>(d.k) + (row * KvHeads + head - Heads) * Head;
  turn(values, query ? d.q_norm : d.k_norm, angles, values, epsilon);
}
template <int KvHeads, class Door>
__global__ void rotate_block(Door d) { rotate<KvHeads>(d, blockIdx.y, blockIdx.x * 8 + threadIdx.x / 32); }

// The window is cut into tiles of 32 keys, and `Pieces` blocks share those of one head of keys. A block looks at them
// for all four heads of queries over it and all rows of the chat: a warp has eight queries, two rows by four heads.
template <int KvHeads>
constexpr int Pieces = KvHeads == 8 ? 20 : 32;  // of eight heads: 160 blocks a chat, two on each processor
constexpr int Queries = 4 * 16;                 // of one head of keys

// Where a key lies: in a slot, or as one of the block's own rows; -1 if its page is missing, `Nobody` if no row looks at it.
__device__ __forceinline__ int own(int row) { return -2 - row; }

// 32 keys and their values on the way from the card's memory. Eight threads read a row, 16 values each.
template <int KvHeads>
struct Keys {
  uint4 k[2], v[2];

  template <class Door>
  __device__ __forceinline__ void read(const Door& d, int chat, int kv, int place) {
    constexpr int Row = KvHeads * (Head / 8);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int at = kv * (Head / 8) + i * 8 + (threadIdx.x & 7);
      if (place >= 0) {
        const size_t from = size_t(place) * Row + at;
        k[i] = __ldcs(static_cast<const uint4*>(d.keys) + from);
        v[i] = __ldcs(static_cast<const uint4*>(d.values) + from);
      } else if (place >= own(15) && place <= own(0)) {
        const int from = (chat * d.block + own(place)) * Row + at;
        k[i] = __ldcg(static_cast<const uint4*>(d.k) + from);
        v[i] = __ldcg(static_cast<const uint4*>(d.v) + from);
      } else {
        k[i] = key_without_page(place);
        v[i] = uint4{};
      }
    }
  }
};

__device__ __forceinline__ void put(half* to, int row, int eight, uint4 x) {
  uint2* line = reinterpret_cast<uint2*>(to) + row * 32;
  line[staggered(row, eight * 2)] = make_uint2(x.x, x.y);
  line[staggered(row, eight * 2 + 1)] = make_uint2(x.z, x.w);
}

// A thread writes down what its piece found for one of its two queries: 16 of the 128 sums.
template <int KvHeads, bool Lower, class Door>
__device__ __forceinline__ void say(const Door& d, int chat, int kv, int query, int piece, int column, const Softmax& softmax, const Wide& out) {
  if (query >= d.block * 4) return;
  const int head = ((chat * d.block + query / 4) * KvHeads + kv) * 4 + query % 4;
  float* to = write<float>(d.sums) + (size_t(head) * Pieces<KvHeads> + piece) * Stride;
  const auto tile = [&](const Tile& x, int at) {
    to[at] = Lower ? x.v2 : x.v0;
    to[at + 1] = Lower ? x.v3 : x.v1;
    to[at + 4] = Lower ? x.v6 : x.v4;
    to[at + 5] = Lower ? x.v7 : x.v5;
  };
  tile(out.t0, column);
  tile(out.t1, column + 32);
  tile(out.t2, column + 64);
  tile(out.t3, column + 96);
  if (!(threadIdx.x & 14)) {
    to[Head] = softmax.peak;
    to[Head + 1] = softmax.sum;
  }
}

constexpr int LookRoom = Queries * Head + 2 * 32 * Head + Queries * 40;  // halves of a block's shared memory
// `meanwhile`, if there is one, is called when the first keys are on their way that were there before this round; when it returns, Q and K of the block are normed and turned.
template <int KvHeads, class Door, class Meanwhile = std::nullptr_t>
__device__ __forceinline__ void look_back(const Door& d, int chat, int kv, int piece, half* room, const Meanwhile& meanwhile = nullptr) {
  constexpr bool Waits = !std::is_same_v<Meanwhile, std::nullptr_t>;
  constexpr int Apart = Pieces<KvHeads> * 32;                    // from one tile of this block to its next
  constexpr int Most = (Back - 1 + 16 + 31 + 31) / Apart + 1;    // tiles of a block
  half *const queries = room, *const keys = queries + Queries * Head, *const values = keys + 32 * Head, *const weights = values + 32 * Head;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int line = index_of(d.requests, 5 * chat + 4);
  const int context = index_of(d.requests, 5 * chat + 3) + (d.extra ? index_of(d.extra, chat) : 0);
  const int first = max(0, context - (Back - 1)), end = context + d.block;
  const int start = (first / 32 + piece) * 32;

  int places[Most];  // of the thread's key in each tile
#pragma unroll
  for (int n = 0; n < Most; ++n) {
    const int row = start + n * Apart + (t >> 3);
    places[n] = Nobody;
    if (row >= context && row < end) {
      places[n] = own(row - context);
    } else if (row >= first && row < context) {
      const bool listed = unsigned(line) < unsigned(d.tables) && row / 16 < d.pages;
      const int page = listed ? index_of(d.table, line * d.pages + row / 16) : -1;
      places[n] = unsigned(page) < unsigned(d.slots / 16) ? page * 16 + row % 16 : -1;
    }
  }

  const Seat seat(lane);
  const bool live = warp * 2 < d.block;
  Softmax upper, lower;
  Wide out;
  out.clear();
  Keys<KvHeads> next = {};
  const bool early = Waits && start + 32 <= context;
  if constexpr (Waits) {
    if (early) next.read(d, chat, kv, places[0]);
    meanwhile();
  }
  if (start < end) {
    if (!early) next.read(d, chat, kv, places[0]);
#pragma unroll
    for (int i = 0; i < Queries * 16 / 256; ++i) {
      const int at = i * 256 + t, query = at / 16;
      const int from = (((chat * d.block + query / 4) * KvHeads + kv) * 4 + query % 4) * 16 + at % 16;
      put(queries, query, at % 16, query < d.block * 4 ? read<uint4>(d.q)[from] : uint4{});
    }
    const float scale = Log2OfE * rsqrtf(float(Head));
    const int row = warp * 8 + seat.row;
#pragma unroll 1
    for (int tile = start; tile < end; tile += Apart) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        put(keys, t >> 3, i * 8 + (t & 7), next.k[i]);
        put(values, t >> 3, i * 8 + (t & 7), next.v[i]);
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < Most - 1; ++i) places[i] = places[i + 1];
      if (tile + Apart < end) next.read(d, chat, kv, places[0]);
      if (live) {
        Tile s;
        s.clear();
        add_scores(s, queries, keys, warp * 8 + seat.line, seat.group * 8 + seat.line);
        // Bit c: the row sees key tile + c. Each row sees 2,047 before it and the whole block.
        unsigned seen = end - tile > 31 ? ~0u : ~(~0u << (end - tile));
        const int gone = context + row / 4 - (Back - 1) - tile;
        if (gone > 0) seen &= gone > 31 ? 0u : ~0u << gone;
        seen >>= seat.column;
        const auto score = [&](float x, int c) { return seen >> c & 1u ? x * scale : -INFINITY; };
        const float u = upper.take(score(s.v0, 0), score(s.v1, 1), score(s.v4, 4), score(s.v5, 5), weights + row * 40 + seat.column);
        const float l = lower.take(score(s.v2, 0), score(s.v3, 1), score(s.v6, 4), score(s.v7, 5), weights + (row + 2) * 40 + seat.column);
        out.scale(u, l);
        __syncwarp();
        add_values(out, weights + (warp * 8 + seat.line) * 40, values, seat, seat.line);
      }
      __syncthreads();
    }
  }

  if (live) {
    say<KvHeads, false>(d, chat, kv, warp * 8 + seat.row, piece, seat.column, upper, out);
    say<KvHeads, true>(d, chat, kv, warp * 8 + seat.row + 2, piece, seat.column, lower, out);
  }
}

template <class Door>
const char* wrong_look(const Door& d) {
  if constexpr (requires { d.cards; })
    if (d.cards != 2 && d.cards != 4) return "a share of the heads is that of two or of four cards";
  return chats_ok(d.chats) && d.tables >= 1 && d.tables <= 65 && block_ok(d.block) && d.slots >= 16 && d.slots % 16 == 0 && d.pages >= 1
             ? nullptr : "expected 1 to 16 chats, page tables, blocks of 2 to 16 and whole pages";
}

template <int KvHeads, class Door>
__global__ __launch_bounds__(256, 2) void attend(Door d) {
  __shared__ __align__(16) half room[LookRoom];
  if constexpr (requires { d.ahead(); }) d.ahead();  // what this program can bring for the next one
  look_back<KvHeads>(d, blockIdx.z, blockIdx.y, blockIdx.x, room);
}

// One head of one row out of what all pieces found for it: 128 threads.
template <int KvHeads, class Door>
__device__ __forceinline__ void combine_head(const Door& d, int i) {
  const int column = threadIdx.x % Head, lane = column % 32;
  const float* pieces = read<float>(d.sums) + size_t(i) * Pieces<KvHeads> * Stride;
  const bool there = lane < Pieces<KvHeads>;
  const float peak = there ? pieces[lane * Stride + Head] : -FLT_MAX;
  const float share = exp2_fast(peak - warp_max(peak));
  const float total = warp_sum(there ? share * pieces[lane * Stride + Head + 1] : 0.f);
  float sum = 0;
#pragma unroll
  for (int p = 0; p < Pieces<KvHeads>; ++p) sum = fmaf(pieces[p * Stride + column], __shfl_sync(~0u, share, p), sum);
  write<half>(d.output)[i * Head + column] = __float2half_rn(sum / total);
}
template <int KvHeads, class Door>
__global__ void combine(Door d) { combine_head<KvHeads>(d, blockIdx.x); }

}  // namespace honeypot::drafting
