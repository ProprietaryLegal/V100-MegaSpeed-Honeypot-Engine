// SPDX-License-Identifier: Apache-2.0
// Four warps share the same 32 keys. Their weights fit where the keys were, so four blocks fit in 96 KiB.
// In a walk (round/) a block has eight warps: two such teams, each with keys of its own, over the same queries.
#pragma once

#include "round.cuh"

namespace honeypot::grouped {

constexpr int FourThreads = 128;
__device__ __forceinline__ int team_thread() { return threadIdx.x & FourThreads - 1; }
template <class Form>
constexpr int GroupsPerKey = Form::Groups / Form::KvHeads;
template <class Form>
constexpr int RowsPerStrip = 4 / GroupsPerKey<Form>;

struct Strip {
  uint4 k[4], v[4];

  static __device__ __forceinline__ int2 pages(const Round& a, int tile, int first, int length) {
    if (tile >= length) return make_int2(Nobody, Nobody);
    const int at = a.first_page + tile / Page;
    return make_int2(tile + 15 >= first ? __ldg(a.table + at) : Nobody,
                     tile + Page < length ? __ldg(a.table + at + 1) : Nobody);
  }

  // A half warp reads a whole row. There are two pages in a tile, possibly at opposite ends of the pool.
  template <class Form>
  __device__ __forceinline__ void read(const Round& a, int kv, int tile, int first, int length, int2 pages) {
    const int line = team_thread() / 16, eight = threadIdx.x % 16;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int row = line + j * 8;
      const int page = tile + row >= first && tile + row < length ? (j < 2 ? pages.x : pages.y) : Nobody;
      if (page >= 0) {
        const int index = ((page * Page + row % Page) * Form::KvHeads + kv) * 16 + eight;
        k[j] = a.eight ? muse_ink::read<ink::kv8::Key>(a.keys, index) : __ldcs(reinterpret_cast<const uint4*>(a.keys) + index);
        v[j] = a.eight ? muse_ink::read<ink::kv8::Value>(a.values, index) : __ldcs(reinterpret_cast<const uint4*>(a.values) + index);
      } else {
        k[j] = key_without_page(page);
        v[j] = uint4{};
      }
    }
  }

  __device__ __forceinline__ void stage(half* keys, half* values) const {
    const int eight = threadIdx.x % 16;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int row = team_thread() / 16 + j * 8;
      reinterpret_cast<uint4*>(keys)[staggered_eights(row, eight)] = k[j];
      put(values, row, eight * 2, make_uint2(v[j].x, v[j].y));
      put(values, row, eight * 2 + 1, make_uint2(v[j].z, v[j].w));
    }
  }
};

// In each row the two adjacent pairs belong to different lanes. Stagger the pairs before reading them back together.
__device__ __forceinline__ int shift(int row) { return (row & 1) | ((row & 4) << 1); }

template <class Form>
__device__ __forceinline__ void save(const Found& found, int block, int warp, int row, int lane, bool any,
                                    Softmax upper, Softmax lower, const Wide& out, uint2* room) {
  const Seat seat(lane);
  const int head = row * 8 + seat.row;
  const float u = any ? step<false>(out) : 0.f, l = any ? step<true>(out) : 0.f;
  if (any) {
    const float by_u = u > 0.f ? __frcp_rn(u) : 0.f, by_l = l > 0.f ? __frcp_rn(l) : 0.f;
    // The walk stores the scaled FP32 values before adding Middle. A fused multiply-add would round only once.
    const auto scaled = [](float x, float y, float by) {
      return to_whole(__fmul_rn(x, by), __fmul_rn(y, by));
    };
    room += warp * 8 * 32;
    const auto pack = [&](const Tile& x, int column) {
      const int pair = ((seat.column + column) / 2) ^ (2 * shift(seat.row));
      auto* dst = reinterpret_cast<uint32_t*>(room) + seat.row * 64;
      dst[pair] = scaled(x.v0, x.v1, by_u);
      dst[pair ^ 2] = scaled(x.v4, x.v5, by_u);
      dst[128 + pair] = scaled(x.v2, x.v3, by_l);
      dst[128 + (pair ^ 2)] = scaled(x.v6, x.v7, by_l);
    };
    pack(out.t0, 0);
    pack(out.t1, 32);
    pack(out.t2, 64);
    pack(out.t3, 96);
    __syncwarp();
#pragma unroll
    for (int h = 0; h < 8; ++h)
      found.vectors[((row * 8 + h) * Form::Tiles + block) * 32 + lane] = room[h * 32 + (lane ^ shift(h))];
  }
  if (!(lane & 14)) {
    found.steps[head * Form::Tiles + block] = u;
    found.steps[(head + 2) * Form::Tiles + block] = l;
    found.weights[head * Form::Tiles + block] = make_float2(upper.peak, upper.sum);
    found.weights[(head + 2) * Form::Tiles + block] = make_float2(lower.peak, lower.sum);
  }
}

// Which part a block does: head `kv` of K and V, the tiles with the number `block` (a second team has the next one), and the chat's rows from `base` on, as many as four warps can take.
struct Place {
  int kv, block, base;
};

// What a team's tiles give for its rows. `room`: 24 KiB, and 16 more for a second team. `chat`, `where`, `meanwhile`, `earlier` and `AskAlways` as in look().
template <class Form, int Teams = 1, bool AskAlways = false, class Chat, class Where, class Meanwhile>
__device__ __forceinline__ void four(const Chat& chat, const Where& where, half* room, const Meanwhile& meanwhile, int earlier) {
  const int team = Teams == 1 ? 0 : threadIdx.x / FourThreads, thread = Teams == 1 ? threadIdx.x : team_thread();
  half *queries = room, *keys = queries + (32 + team * 64) * Head, *values = keys + 32 * Head;
  const auto meet = [&] {
    if constexpr (Teams == 1) __syncthreads();
    else asm volatile("bar.sync %0, 128;" ::"r"(1 + team) : "memory");  // FourThreads
  };
  // On one or two cards, two groups of queries share a K/V head. Both use the same strip.
  constexpr int Groups = GroupsPerKey<Form>;
  const Round a = chat();
  const Place at = where();
  const int lane = thread % 32, warp = thread / 32, row = at.base + warp / Groups, block = at.block + team;
  const bool live = row < a.rows;
  const int length = __ldg(a.length), before = length - a.rows;
  const auto first_key = [](int before) { return Form::Window ? max(0, before - (Back - 1)) : 0; };
  const int first = first_key(before), begin = first / 32;
  const int start = (Form::Window ? begin + (block + Form::Tiles - begin % Form::Tiles) % Form::Tiles : block) * 32;
  Softmax upper, lower;
  Wide out;
  out.clear();
  const unsigned link = live ? unsigned(__ldg(a.family + row)) : 0u;
  Strip next{};
  const int2 here = Strip::pages(a, start, first, length);
  int2 pages = Strip::pages(a, start + Form::Tiles * 32, first, length);
  // Only what was kept before this round may be read already: the ring gives the oldest slots to the new rows.
  const bool early = start + 32 <= before - earlier;
  if (early) next.read<Form>(a, at.kv, start, first, length, here);
  meanwhile();
  if (!early && start < length) next.read<Form>(a, at.kv, start, first, length, here);
  if (Teams > 1 || start < length) {
#pragma unroll
    for (int i = 0; i < 4 / Teams; ++i) {
      const int eight = i * Teams * FourThreads + threadIdx.x, of = eight / 128;  // of the 16 x 32 of the queries
      if (at.base + of / Groups < a.rows)
        reinterpret_cast<uint4*>(queries)[staggered_eights(eight / 16, eight % 16)] =
            __ldcg(reinterpret_cast<const uint4*>(a.q) + ((at.base + of / Groups) * Form::Groups + at.kv * Groups + of % Groups) * 128 + eight % 128);
    }
    if (Teams > 1) __syncthreads();
  }
  if (start < length) {
#pragma unroll 1
    for (int tile = start; tile < length; tile += Form::Tiles * 32) {
      next.stage(keys, values);
      meet();
      const int then = tile + Form::Tiles * 32;
      const Round now = AskAlways ? chat() : a;
      if (then < length) {
        const int first = first_key(before);
        next.read<Form>(now, where().kv, then, first, length, pages);
        pages = Strip::pages(now, then + Form::Tiles * 32, first, length);
      }
      Tile s;
      s.clear();
      if (live) {
        const int thread = team_thread(), warp = thread / 32;  // asked again for each part: registers are short
        const Seat seat(thread % 32);
        add_scores_by_eights(s, queries, keys, warp * 8 + seat.line, seat.group * 8 + seat.line);
      }
      meet();  // The keys now make room for the weights.
      if (live) {
        const int thread = team_thread(), warp = thread / 32;
        const Seat seat(thread % 32);
        const int old = before - tile;
        const unsigned family = link & 255u;
        unsigned seen = old > 31 ? ~0u : old > 0 ? ~(~0u << old) : 0u;
        seen |= old >= 0 ? __funnelshift_lc(0u, family, old) : family >> -old;
        if constexpr (Form::Window) {
          const int gone = old + int(link >> 8) - (Back - 1);
          if (gone > 0) seen &= gone > 31 ? 0u : ~0u << gone;
        }
        seen >>= seat.column;
        const auto score = [&](float x, int c) { return seen >> c & 1u ? x * now.scale : -INFINITY; };
        half* weights = keys + (warp * 8 + seat.row) * 40 + seat.column;
        const float u = upper.take(score(s.v0, 0), score(s.v1, 1), score(s.v4, 4), score(s.v5, 5), weights);
        const float l = lower.take(score(s.v2, 0), score(s.v3, 1), score(s.v6, 4), score(s.v7, 5), weights + 80);
        out.scale(u, l);
        __syncwarp();
      }
      if (live) {
        const int thread = team_thread();
        const Seat seat(thread % 32);
        add_values(out, keys + (thread / 32 * 8 + seat.line) * 40, values, seat, seat.line);
      }
      meet();
    }
  }
  if (live) {
    const Place now = where();
    save<Form>(Found::of<Form>(chat(), now.kv * Groups + warp % Groups), now.block + team, warp, now.base + warp / Groups, lane, start < length, upper, lower, out, reinterpret_cast<uint2*>(keys));
  }
}

}  // namespace honeypot::grouped
