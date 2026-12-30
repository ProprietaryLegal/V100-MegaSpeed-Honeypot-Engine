// SPDX-License-Identifier: Apache-2.0
// What a round is made of: the 1 to 8 rows of one chat, whether they have a program to themselves (round.cu) or share
// one with other chats (rounds.cu). A row's numbers are the same bits either way.
//
// The keys are cut into tiles of 32, and `Tiles` blocks share them. A block works out what its tiles give for eight heads
// of every row: one warp a row. When all have done so, blocks add up what was found, a head of a row each. Which block
// has which tile hangs on the place in the chat only, so a row's sums are taken in the same order whoever stands beside
// it.
#pragma once

#include "../common/door.hpp"
#include "../common/threads.cuh"
#include "../include/attention_doors.h"
#include "rows.cuh"
#include "muse_ink.cuh"

namespace honeypot {

constexpr int Blocks = 160;  // of a round: two on each of the V100's 80 processors
// 2,048 keys and seven more rows touch at most 66 tiles.
constexpr int WindowTiles = (Back + 7 + 31 + 31) / 32;

struct Round {
  uint2* q;
  const uint2 *k, *v;
  const half* gate;
  const float* angles;
  const int *length, *positions, *places, *table, *family;
  uint2 *keys, *values;
  float* sums;
  half* output;
  int rows : 31;
  unsigned eight : 1;
  int first_page;  // of the chat in `table`
  float eps, scale;
};

// How the heads of Q are shared out: `Groups` groups of eight. The first two of four share a head of K and V, and so do
// the last two.
template <bool InWindow, int GroupsOfEight>
struct Form {
  static constexpr bool Window = InWindow;
  static constexpr int Groups = GroupsOfEight, KvHeads = Groups == 4 ? 2 : 1;
  static constexpr int Tiles = Window && KvHeads == 1 ? WindowTiles : Blocks / Groups;  // blocks for each group
  static constexpr int Teams = Groups == 4 ? 2 : 1;                                     // heads that a block adds up
  static_assert(Tiles * Groups <= Blocks && Tiles >= 40);
};

// The same for a card that has a share of the heads, one or two groups over one head of K and V (kernels/links): the keys lie in as many tiles as for all 32 heads, for what a tile
// gives is rounded once, and a row's bits must not hang on how many cards there are.
template <bool InWindow, int GroupsOfEight>
struct Slice : Form<InWindow, GroupsOfEight> {
  static constexpr int Tiles = Form<InWindow, 4>::Tiles, Teams = Form<InWindow, 4>::Teams;
};

// What the blocks of eight heads found, for the second half. A block's sums over the values are rounded to 16 bits
// with a step for each head: half the traffic. [head of a row][block]...
struct Found {
  uint2* vectors;  // [32]: 128 sums as whole numbers of 16 bits
  float2* weights;  // log2 of the largest weight, and the sum of the weights relative to it
  float* steps;    // what one whole number is worth
  static constexpr int Floats = Head / 2 + 2 + 1;  // for each head of a row and each block

  template <class Form>
  static __device__ __forceinline__ Found of(const Round& a, int group) {
    const int each = a.rows * 8 * Form::Tiles;
    float* room = a.sums + group * each * Floats;
    return {reinterpret_cast<uint2*>(room), reinterpret_cast<float2*>(room + each * (Head / 2)), room + each * (Head / 2 + 2)};
  }
};

__device__ __forceinline__ void put(half* to, int row, int quad, uint2 x) {
  reinterpret_cast<uint2*>(to)[row * 32 + staggered(row, quad)] = x;
}

__device__ __forceinline__ void add_scores_by_eights(Tile& scores, const half* queries, const half* keys, int query, int key) {
#pragma unroll 8
  for (int j = 0; j < 16; ++j) {
    const uint4 q = reinterpret_cast<const uint4*>(queries)[staggered_eights(query, j)];
    const uint4 k = reinterpret_cast<const uint4*>(keys)[staggered_eights(key, j)];
    scores.add_row_column(make_uint2(q.x, q.y), make_uint2(k.x, k.y));
    scores.add_row_column(make_uint2(q.z, q.w), make_uint2(k.z, k.w));
  }
}

// 32 rows of K and V on their way from the card's memory. Eight threads read a row.
template <int KvHeads>
struct Keys {
  uint4 k[2], v[2];
  int from;  // the page they are read from, or Nobody

  // The page of a thread's row.
  static __device__ __forceinline__ int page(const Round& a, int tile, int first, int length) {
    const int row = tile + (threadIdx.x >> 3);
    return row >= first && row < length ? __ldg(a.table + a.first_page + (row >> 4)) : Nobody;
  }

  // Asks for the rows and goes on. Nothing here may choose between what is loaded and something else: the compiler makes a copy of such
  // a choice, and the copy waits until the rows are there (MEASURED on a V100: 750 cycles a tile). So a row without a page is read from
  // the first page, and put_down() lays down what it is instead.
  __device__ __forceinline__ void read(const Round& a, int kv_head, int page) {
    const int t = threadIdx.x;
    from = page;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int at = ((max(page, 0) * 16 + (t >> 3 & 15)) * KvHeads + kv_head) * 16 + i * 8 + (t & 7);
      k[i] = a.eight ? muse_ink::read<ink::kv8::Key>(a.keys, at) : __ldcs(reinterpret_cast<const uint4*>(a.keys) + at);
      v[i] = a.eight ? muse_ink::read<ink::kv8::Value>(a.values, at) : __ldcs(reinterpret_cast<const uint4*>(a.values) + at);
    }
  }

  template <bool Eights>
  __device__ __forceinline__ void put_down(half* keys, half* values) const {
    const int row = threadIdx.x >> 3;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int eight = i * 8 + (threadIdx.x & 7);
      const uint4 key = from >= 0 ? k[i] : key_without_page(from), value = from >= 0 ? v[i] : uint4{};
      if constexpr (Eights) {
        reinterpret_cast<uint4*>(keys)[staggered_eights(row, eight)] = key;
      } else {
        put(keys, row, eight * 2, make_uint2(key.x, key.y));
        put(keys, row, eight * 2 + 1, make_uint2(key.z, key.w));
      }
      put(values, row, eight * 2, make_uint2(value.x, value.y));
      put(values, row, eight * 2 + 1, make_uint2(value.z, value.w));
    }
  }
};

// Whole numbers from -32,767 to 32,767 through the low half of an FP32: near 2^23 + 2^22 its steps are 1.
constexpr float Middle = 12615680.f;
constexpr uint32_t MiddleBits = 0x4b400000u;

__device__ __forceinline__ uint32_t to_whole(float a, float b) {
  return __byte_perm(__float_as_uint(a + Middle), __float_as_uint(b + Middle), 0x5410);
}
__device__ __forceinline__ float2 from_whole(uint32_t pair) {
  return make_float2(__uint_as_float(__byte_perm(pair, MiddleBits, 0x7610)) - Middle,
                     __uint_as_float(__byte_perm(pair, MiddleBits, 0x7632)) - Middle);
}

template <bool Lower>
__device__ __forceinline__ float largest(const Tile& t) {
  if constexpr (Lower) return fmaxf(fmaxf(fabsf(t.v2), fabsf(t.v3)), fmaxf(fabsf(t.v6), fabsf(t.v7)));
  else return fmaxf(fmaxf(fabsf(t.v0), fabsf(t.v1)), fmaxf(fabsf(t.v4), fabsf(t.v5)));
}
template <bool Lower>
__device__ __forceinline__ float step(const Wide& o) {
  const float a = fmaxf(largest<Lower>(o.t0), largest<Lower>(o.t1)), b = fmaxf(largest<Lower>(o.t2), largest<Lower>(o.t3));
  return row_max(fmaxf(a, b)) * (1.f / 32767.f);
}

template <class Form>
__device__ __forceinline__ const float* angles_of(const Round& a, int row) {
  return Form::Window ? a.angles + size_t(__ldg(a.positions + row)) * Head : nullptr;
}

// A block norms and turns eight heads of Q of one row, where they lie.
template <class Form>
__device__ __forceinline__ void ready_queries(const Round& a, int group, int row) {
  uint2* q = a.q + (row * Form::Groups + group) * 256 + threadIdx.x;
  *q = norm_and_turn<Form::Window>(__ldcg(q), angles_of<Form>(a, row), a.eps);
}

// A block brings one head of K and V of every row to their slots, a warp a row.
template <class Form>
__device__ __forceinline__ void keep_rows(const Round& a, int kv_head) {
  const int row = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (row >= a.rows) return;
  const int place = __ldg(a.places + row);
  if (place < 0) return;
  const int from = (row * Form::KvHeads + kv_head) * 32 + lane;
  const size_t to = (size_t(place) * Form::KvHeads + kv_head) * 32 + lane;
  const Kept x = kept<Form::Window>(__ldcg(a.k + from), __ldcg(a.v + from), angles_of<Form>(a, row), a.eps);
  if (a.eight) {
    muse_ink::store<ink::kv8::Key>(a.keys, to, x.key);
    muse_ink::store<ink::kv8::Value>(a.values, to, x.value);
  } else {
    a.keys[to] = x.key;
    a.values[to] = x.value;
  }
}

constexpr int RoomFloats = 64 * Head + 64 * 20;  // a block's shared memory

// Which part of the first half a block does: one group of heads, the tiles that have its number, and of the round's rows `rows` from `first` on.
struct Stand {
  int group, block, first = 0, rows = 8;
};

// The first half: what the tiles of one block give for one group of heads. `chat` gives the round and `where` the part;
// both are asked again at the end, so that they take up no registers in between, `chat` for each tile too if `AskAlways`. `meanwhile`
// is called while the first keys are on their way; when it returns, the queries are ready and K and V of the round lie
// in their slots. If it has a part `first`, that comes before anything is asked for, and the first keys are laid down before it is called.
// `earlier`: so many rows of the round stand before the chat's, and some of them may be its own.
template <class Form, bool AskAlways = false, class Chat, class Where, class Meanwhile>
__device__ __forceinline__ void look(const Chat& chat, const Where& where, float* room, const Meanwhile& meanwhile, int earlier = 0) {
  constexpr bool Window = Form::Window;
  constexpr int Groups = Form::Groups;
  half* queries = reinterpret_cast<half*>(room);  // [64][128]
  half* keys = queries + 64 * Head;               // [32][128]
  half* values = keys + 32 * Head;                // [32][128]
  half* weights = values + 32 * Head;             // [64][40]

  const Round a = chat();
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const Stand stand = where();
  const int kv_head = Form::KvHeads == 1 ? 0 : stand.group / 2, length = __ldg(a.length), before = length - a.rows;
  const int first = Window ? max(0, before - (Back - 1)) : 0;
  const int begin = first / 32;
  const int first_tile = (Window ? begin + (stand.block + Form::Tiles - begin % Form::Tiles) % Form::Tiles : stand.block) * 32;
  const int rows = min(stand.rows, a.rows - stand.first);
  const bool live = warp < rows;
  const unsigned link = live ? unsigned(__ldg(a.family + stand.first + warp)) : 0u;
  const unsigned family = link & 255u;
  const int position = before + int(link >> 8);
  const Seat seat(lane);
  const auto row_of = [&] { return int(threadIdx.x) / 32 * 8 + seat.row; };  // asked again as well
  Softmax upper, lower;
  Wide out;
  out.clear();

  // Only what was kept before this round may be read already: the ring gives the oldest slots to the new rows.
  Keys<Form::KvHeads> next{};  // with a value in every case: in a walk (round/) it would count as in use through all other steps
  const int first_page = next.page(a, first_tile, first, length);
  int page = next.page(a, first_tile + Form::Tiles * 32, first, length);
  const bool early = first_tile + 32 <= before - earlier;
  constexpr bool Parted = requires { meanwhile.first(); };
  if constexpr (Parted) meanwhile.first();
  if (early) next.read(a, kv_head, first_page);
  if constexpr (Parted)
    if (early) next.template put_down<!Window>(keys, values);
  meanwhile();

  if (first_tile < length) {
    if (!early) next.read(a, kv_head, first_page);
    // Each block begins at another place, for all of them ask at the same moment, and 256 bytes come from one slice of the second cache at 32 bytes a cycle.
    const int turned = stand.block * 32 + t;
    uint4 q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int at = (i * Threads + turned) % (4 * Threads);  // of the 16 x 64 eights of this group's queries
      q[i] = at < rows * 128 ? __ldcg(reinterpret_cast<const uint4*>(a.q) + ((stand.first + at / 128) * Groups + stand.group) * 128 + at % 128) : uint4{};
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int at = (i * Threads + turned) % (4 * Threads);
      if constexpr (Window) {
        put(queries, at / 16, at % 16 * 2, make_uint2(q[i].x, q[i].y));
        put(queries, at / 16, at % 16 * 2 + 1, make_uint2(q[i].z, q[i].w));
      } else {
        reinterpret_cast<uint4*>(queries)[staggered_eights(at / 16, at % 16)] = q[i];
      }
    }
#pragma unroll 1
    for (int tile = first_tile; tile < length; tile += Form::Tiles * 32) {
      const int then = tile + Form::Tiles * 32;
      if (!(Parted && early && tile == first_tile)) next.template put_down<!Window>(keys, values);
      __syncthreads();
      const Round now = AskAlways ? chat() : a;
      const int before = length - now.rows, first = Window ? max(0, before - (Back - 1)) : 0;  // once more: kept through the loop they would send the next keys to a stack
      if (then < length) {
        next.read(now, kv_head, page);
        page = next.page(now, then + Form::Tiles * 32, first, length);
      }
      if (live) {
        const int warp = threadIdx.x >> 5;  // once more: registers are short in a walk
        const Seat seat(threadIdx.x & 31);
        Tile s;
        s.clear();
        if constexpr (Window) add_scores(s, queries, keys, warp * 8 + seat.line, seat.group * 8 + seat.line);
        else add_scores_by_eights(s, queries, keys, warp * 8 + seat.line, seat.group * 8 + seat.line);
        // Bit c: the row sees key tile + c. All rows of the round see what was there before; a key of the round is
        // seen by the rows that descend from it.
        const int old = before - tile;
        unsigned seen = old > 31 ? ~0u : old > 0 ? ~(~0u << old) : 0u;
        seen |= old >= 0 ? __funnelshift_lc(0u, family, old) : family >> -old;
        if constexpr (Window) {
          const int gone = position - (Back - 1) - tile;
          if (gone > 0) seen &= gone > 31 ? 0u : ~0u << gone;
        }
        seen >>= seat.column;
        const auto score = [&](float x, int c) { return seen >> c & 1u ? x * now.scale : -INFINITY; };
        half* const at = weights + row_of() * 40 + seat.column;
        const float u = upper.take(score(s.v0, 0), score(s.v1, 1), score(s.v4, 4), score(s.v5, 5), at);
        const float l = lower.take(score(s.v2, 0), score(s.v3, 1), score(s.v6, 4), score(s.v7, 5), at + 80);
        out.scale(u, l);
        __syncwarp();
        add_values(out, weights + (warp * 8 + seat.line) * 40, values, seat, seat.line);
      }
      __syncthreads();
    }
  }

  const auto [group, block, first_row, most] = where();
  const Found found = Found::of<Form>(chat(), group);
  if (live) {
    const bool any = first_tile < length;
    const float upper_step = any ? step<false>(out) : 0.f, lower_step = any ? step<true>(out) : 0.f;
    if (any) {
      out.scale(upper_step > 0.f ? __frcp_rn(upper_step) : 0.f, lower_step > 0.f ? __frcp_rn(lower_step) : 0.f);
      float* to = room + row_of() * Head + seat.column;
      const auto put_down = [](const Tile& x, float* to) {
        *reinterpret_cast<float2*>(to) = make_float2(x.v0, x.v1);
        *reinterpret_cast<float2*>(to + 4) = make_float2(x.v4, x.v5);
        *reinterpret_cast<float2*>(to + 2 * Head) = make_float2(x.v2, x.v3);
        *reinterpret_cast<float2*>(to + 2 * Head + 4) = make_float2(x.v6, x.v7);
      };
      put_down(out.t0, to);
      put_down(out.t1, to + 32);
      put_down(out.t2, to + 64);
      put_down(out.t3, to + 96);
      __syncwarp();
#pragma unroll 1
      for (int h = 0; h < 8; ++h) {
        const float4 x = reinterpret_cast<const float4*>(room)[(warp * 8 + h) * 32 + lane];
        found.vectors[(((first_row + warp) * 8 + h) * Form::Tiles + block) * 32 + lane] = make_uint2(to_whole(x.x, x.y), to_whole(x.z, x.w));
      }
    }
    if (!(lane & 14)) {  // one thread a row
      const int row = first_row * 8 + row_of();
      found.steps[row * Form::Tiles + block] = upper_step;
      found.steps[(row + 2) * Form::Tiles + block] = lower_step;
      found.weights[row * Form::Tiles + block] = make_float2(upper.peak, upper.sum);
      found.weights[(row + 2) * Form::Tiles + block] = make_float2(lower.peak, lower.sum);
    }
  }
}

// The second half: a team of threads makes one head of one row out of what all blocks found for it. `block`: of those of
// the group, each of which has room for `Form::Teams` teams.
template <class Form>
__device__ __forceinline__ void add_up(const Round& a, int group, int block_of_heads, float* room) {
  constexpr int Tiles = Form::Tiles, Teams = Form::Teams, Team = Threads / Teams, Warps = Team / 32;
  const int team = threadIdx.x / Team, t = threadIdx.x % Team, lane = t & 31, warp = t >> 5;
  const int head = block_of_heads * Teams + team;  // of the eight of a row
  if (head >= a.rows * 8) return;
  const int length = __ldg(a.length);
  const Found found = Found::of<Form>(a, group);
  room += team * 1024;
  float *peaks = room + 256, *totals = peaks + 8, *vector = room + 288;

  const float2 weight = t < Tiles ? __ldcg(found.weights + head * Tiles + t) : make_float2(-FLT_MAX, 0.f);
  const float whole = t < Tiles ? __ldcg(found.steps + head * Tiles + t) : 1.f;
  const int to = ((head / 8 * Form::Groups + group) * 8 + head % 8) * Head + t;
  const float gate = t < Head ? __half2float(__ldcg(a.gate + to)) : 0.f;

  // A block that had no tile left no vector.
  constexpr int Each = (Tiles + Warps - 1) / Warps;
  const int blocks = min(Tiles, (length + 31) / 32);
  uint2 sums[Each];
#pragma unroll
  for (int i = 0; i < Each; ++i) {
    const int block = warp + i * Warps;
    bool there = block < blocks;
    if constexpr (Tiles == WindowTiles) {
      const int first = max(0, length - a.rows - (Back - 1)) / 32;
      const int tile = first + (block + Tiles - first % Tiles) % Tiles;
      there = block < Tiles && tile * 32 < length;
    }
    sums[i] = there ? __ldcg(found.vectors + (head * Tiles + block) * 32 + lane) : uint2{};
  }

  const float high = warp_max(weight.x);
  if (!lane) peaks[warp] = high;
  __syncthreads();
  float peak = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < Warps; ++i) peak = fmaxf(peak, peaks[i]);
  const float share = weight.y > 0.f ? exp2_fast(weight.x - peak) : 0.f;
  room[t] = share * whole;
  const float part = warp_sum(share * weight.y);
  if (!lane) totals[warp] = part;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int i = 0; i < Warps; ++i) total += totals[i];

  float4 mine{};
#pragma unroll
  for (int i = 0; i < Each; ++i) {
    const float2 low = from_whole(sums[i].x), high_pair = from_whole(sums[i].y);
    const float by = room[warp + i * Warps];
    mine.x += low.x * by;
    mine.y += low.y * by;
    mine.z += high_pair.x * by;
    mine.w += high_pair.y * by;
  }
  reinterpret_cast<float4*>(vector)[t] = mine;
  __syncthreads();
  if (t < Head) {
    float value = 0.f;
#pragma unroll
    for (int i = 0; i < Warps; ++i) value += vector[i * Head + t];
    a.output[to] = __float2half_rn(value * __frcp_rn(total) / (1.f + __expf(-gate)));
  }
}

// A door's fields that every round has, whoever it shares its programs with.
template <class Door>
Round round_of(const Door& d, bool eight = false) {
  return {static_cast<uint2*>(d.q),
          static_cast<const uint2*>(d.k),
          static_cast<const uint2*>(d.v),
          static_cast<const half*>(d.gate),
          nullptr,
          static_cast<const int*>(d.length),
          nullptr,
          static_cast<const int*>(d.places),
          static_cast<const int*>(d.table),
          static_cast<const int*>(d.family),
          static_cast<uint2*>(d.keys),
          static_cast<uint2*>(d.values),
          static_cast<float*>(d.sums),
          static_cast<half*>(d.output),
          d.rows,
          eight,
          0,
          d.eps,
          d.scale * Log2OfE};
}
template <class Door>
Round round_in_window(const Door& d) {
  Round a = round_of(d);
  a.angles = static_cast<const float*>(d.angles);
  a.positions = static_cast<const int*>(d.positions);
  return a;
}

// Calls `go` with the form of so many heads.
template <bool Window, class Go>
int32_t with_form(const char* door, int heads, int kv_heads, const Go& go) {
  if (heads == 8 && kv_heads == 1) return go(Form<Window, 1>{});
  if (heads == 16 && kv_heads == 1) return go(Form<Window, 2>{});
  if (heads == 32 && kv_heads == 2) return go(Form<Window, 4>{});
  return refuse(door, "it takes 8 or 16 heads over one head of K and V, or 32 over two");
}

}  // namespace honeypot
