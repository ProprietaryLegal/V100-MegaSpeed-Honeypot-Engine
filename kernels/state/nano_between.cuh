// SPDX-License-Identifier: Apache-2.0
// PLI Labs. From one mixer of Nano to the next in a long pass, on the card that keeps a row: all that is multiplied by rows, in one launch.
//
// A card keeps `own` rows beside each other. What a layer does with them is a chain of products: the mixer's numbers through its output matrix into the streams, the feed-forward product's two
// matrices, the next layer's router, and for a recurrence the product with all rows of all cards. Launch by launch each of them leaves half of the card idle at its end, because it has 80 or 190 tiles
// and the card 160 places. So all tiles of the chain stand in one line. A block takes the next one from a counter, waits until what the tile needs is there, multiplies, and comes back. The line's order
// is the order of the chain, so a tile waits for blocks that are at work already, never for one that has not begun.
//
// Shares  the four cards' sums of the experts, their norm
// Out     the mixer's numbers by its output matrix: into the streams, and the next read of them
// Inner   that read by W1, the activation
// Back    by W2, with the experts' numbers by the up matrix in the same sums: into the streams, and the reads of the next layer
// Route   the next layer's shortcut by gate and down matrix
// Choose  its ten experts; what the experts take goes to all cards
// Give    the next recurrence's input goes to all cards
// Ask     the next recurrence's product, for the rows of all cards
//
// A read z of the streams stays as it is, times the norm's weight. Only when all 24 tiles of a row are through is its size known, so each tile leaves its part of the squares, and the product that
// takes the read multiplies its sums by 1 / sqrt(mean of the squares + 1e-5).
#pragma once
#include "../common/patience.cuh"
#include "../experts/nano_choose.cuh"
#include "../include/state_doors.h"
#include "../links/exchange.cuh"
#include "../multiply/nano_tiles.cuh"

namespace honeypot::nano_between {
using namespace honeypot::rows;
using honeypot::lines::Eight;
using links::Epoch;

constexpr int Width = 3072, Latent = 768, Scored = 512, Picks = 10, Asked = 4632;
constexpr int Tile = 128, Few = 32, Parts = Width / Tile, Sizes = 32;  // the 24 parts of a row's squares have a line of the card's memory for themselves
enum Kind { Shares, Out, Inner, Back, Route, Choose, Give, Ask, Kinds };

// In every card's memory, all zeros when a launch begins.
struct Desk {
  int next;
  int through[Kinds][8];   // how many pieces of a tile of rows are done
  int came[4][8][Tile / Few];  // written by the others: these rows of theirs are here
};
static_assert(sizeof(Desk) <= 1024);

struct Place {
  Kind kind;
  int tile, piece, card;  // of its card's rows the tile-th 128; which columns, or which 32 of the rows
};

struct Sides {
  int rows, columns, width, split;
  const half *lines, *matrix, *second;  // the columns from `split` on come from `second`
  __device__ __forceinline__ const half* row(int r) const { return lines + size_t(r) * width; }
  __device__ __forceinline__ const half* column(int c) const { return c < split ? matrix + size_t(c) * width : second + size_t(c - split) * width; }
};

struct Job {
  state_nano_between_t d;
  links::Group g;
  uint4 shape;
  int firsts[4], owns[4], tiles[4];
  int from[Kinds + 1];

  template <class T>
  static __device__ __forceinline__ T* one(void* a, void* b, void* c, void* e, int k) { return static_cast<T*>(k < 2 ? (k == 0 ? a : b) : (k == 2 ? c : e)); }
  __device__ Desk& desk(int k) const { return *one<Desk>(d.desk0, d.desk1, d.desk2, d.desk3, k); }
  __device__ half* seen(int k) const { return one<half>(d.seen0, d.seen1, d.seen2, d.seen3, k); }
  __device__ float* sizes(int k) const { return one<float>(d.sizes0, d.sizes1, d.sizes2, d.sizes3, k); }
  __device__ half* latent(int k) const { return one<half>(d.latent0, d.latent1, d.latent2, d.latent3, k); }
  __device__ int* ids(int k) const { return one<int>(d.ids0, d.ids1, d.ids2, d.ids3, k); }
  __device__ float* gains(int k) const { return one<float>(d.gains0, d.gains1, d.gains2, d.gains3, k); }

  // The product whose tiles write the streams last, before the next layer reads them.
  __device__ Kind last() const { return d.inner ? Back : Out; }

  template <bool Packed>
  __device__ Place place(int task) const {
    int kind = 0;
    while (task >= from[kind + 1]) ++kind;
    const int i = task - from[kind];
    switch (kind) {
      case Out: case Back: return {Kind(kind), i / Parts, i % Parts, d.rank};
      case Inner: return {Inner, i / (d.inner / Tile), i % (d.inner / Tile), d.rank};
      case Route: return {Route, i / ((Scored + Latent) / Tile), i % ((Scored + Latent) / Tile), d.rank};
      case Ask: {
        if constexpr (Packed) {
          // The projection reads every row. Give it one 128-row grid
          // across the pass, starting at this card's first whole tile.
          const int n = (d.rows + Tile - 1) / Tile;
          const int c = i / n, r = i - c * n + (d.first + Tile - 1) / Tile;
          return {Ask, r >= n ? r - n : r, c, 0};
        }
        // The card's own rows first. Tiles beside each other in the line share their columns.
        int rest = i, card = d.rank;
        constexpr int across = (Asked + Tile - 1) / Tile;
        while (rest >= tiles[card] * across) rest -= tiles[card] * across, card = (card + 1) & 3;
        return {Ask, rest % tiles[card], rest / tiles[card], card};
      }
      default: return {Kind(kind), i / (Tile / Few), i % (Tile / Few), d.rank};
    }
  }
};

// One thread. Waits until the counter is there. False: it did not come in time, or the cards are at odds.
__device__ inline bool until(const Job& a, const int& counter, int wanted) {
  const volatile int& now = counter;
  if (now >= wanted) return true;
  links::Box* const box = a.g.here();
  const Epoch start = links::nanos();
  while (now < wanted) {
    if (box && *const_cast<volatile unsigned*>(&box->fault)) return false;
    if (links::nanos() - start > links::Patience) {
      if (box) box->fault = 48;
      return false;
    }
  }
  return true;
}

// One thread takes the next task and waits for what it needs. -1: there is none, or something is wrong.
template <bool Packed>
__device__ inline int take_task(const Job& a) {
  Desk& desk = a.desk(a.d.rank);
  if (a.d.cards > 1 && *const_cast<volatile unsigned*>(&a.g.here()->fault)) return -1;
  const int task = atomicAdd(&desk.next, 1);
  if (task >= a.from[Kinds]) return -1;
  const Place p = a.place<Packed>(task);
  const auto ready = [&](Kind kind, int pieces) { return until(a, desk.through[kind][p.tile], pieces); };
  bool good = true;
  switch (p.kind) {
    case Inner: good = ready(Out, Parts); break;
    case Back: good = ready(Inner, a.d.inner / Tile) && (!a.d.up || ready(Shares, Tile / Few)); break;
    case Route: case Give: good = ready(a.last(), Parts); break;
    case Choose: good = ready(Route, (Scored + Latent) / Tile); break;
    case Ask:
      if constexpr (Packed) {
        // Every producer was issued before the first Ask. Local rows
        // become ready 128 at a time, peer rows arrive 32 at a time.
        int r = p.tile * Tile;
        const int end = min(r + Tile, a.d.rows);
#pragma unroll 1
        while (good && r < end) {
          const int k = (r >= a.firsts[1]) + (r >= a.firsts[2]) + (r >= a.firsts[3]);
          const int offset = r - a.firsts[k], tile = offset / Tile;
          const bool here = k == a.d.rank;
          if (here)
            good = until(a, desk.through[a.last()][tile], Parts);
          else if (a.d.cards > 1)
            good = until(a, desk.came[k][tile][offset % Tile / Few], 1);
          const int next = here ? (tile + 1) * Tile : (offset / Few + 1) * Few;
          r = a.firsts[k] + min(a.owns[k], next);
        }
      } else if (p.card == a.d.rank) {
        good = ready(a.last(), Parts);
      } else if (a.d.cards > 1) {
#pragma unroll 1
        for (int i = 0; i < Tile / Few && good; ++i) good = until(a, desk.came[p.card][p.tile][i], 1);
      }
      break;
    default: break;
  }
  if (p.kind == Ask && (Packed || p.card != a.d.rank))
    asm volatile("fence.acq_rel.sys;" ::: "memory");
  else
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
  return good ? task : -1;
}

// What a tile's rows are made of, and where.
// Keep the per-card bound here. Passing end for both schedules
// changes the generated code for long reads on sm_70.
template <bool Packed>
__device__ inline Sides sides(const Job& a, const Place& p, int part, int end) {
  const auto& d = a.d;
  switch (p.kind) {
    case Out: return {d.own, Width, d.heads, Width, h(d.mixed), h(d.out), nullptr};
    case Inner: return {d.own, d.inner, Width, d.inner, h(d.fed), h(d.w1), nullptr};
    case Back:
      if (part == 1) return {d.own, Width, Latent, Width, h(d.summed), h(d.up), nullptr};
      return {d.own, Width, d.inner, Width, h(d.hidden), h(d.w2), nullptr};
    case Route: return {d.own, Scored + Latent, Width, Scored, h(d.shortcut), h(d.gate), h(d.down)};
    default: return {Packed ? end : a.firsts[p.card] + a.owns[p.card], Asked, Width, Asked, a.seen(d.rank), h(d.project), nullptr};
  }
}

// 1 / size of a row that a product takes: from its parts of squares, past the processor's own cache, in which a neighbour's line may be old.
__device__ __forceinline__ float gain_of(const float* parts) {
  float all = 0;
#pragma unroll
  for (int i = 0; i < Parts; i += 4) {
    const float4 v = __ldcg(reinterpret_cast<const float4*>(parts + i));
    all += v.x + v.y + v.z + v.w;
  }
  return rsqrtf(all / Width + 1.e-5f);
}

// A row of 128 columns is held by sixteen threads beside each other.
__device__ __forceinline__ float along(float v) {
#pragma unroll
  for (int k = 1; k < 16; k *= 2) v += __shfl_xor_sync(~0u, v, k);
  return v;
}

struct Read {
  const half *logits, *weight;
  half* to;       // [rows][3072]
  float* sizes;   // [rows][32]
};

// Adds the tile's sums to the three streams and reads them for what comes next.
template <class Sums>
__device__ __forceinline__ void into_streams(const Job& a, bool back, int row, int piece, bool there, int e, const Sums& sums) {
  const auto& d = a.d;
  const half* const writes = h(back ? d.feed_write : d.write);
  const half* const keeps = h(back ? d.feed_keep : d.keep);
  const bool feeds = d.inner && !back;
  const int own = a.firsts[d.rank] + row;
  const Read reads[2] = {feeds ? Read{h(d.feed_read), h(d.feed_norm), h(d.fed) + size_t(row) * Width, f(d.fed_sizes) + size_t(row) * Sizes}
                               : Read{h(d.next_read), h(d.next_norm), a.seen(d.rank) + size_t(own) * Width, a.sizes(d.rank) + size_t(own) * Sizes},
                         feeds || !d.short_read ? Read{} : Read{h(d.short_read), h(d.short_norm), h(d.shortcut) + size_t(row) * Width, f(d.short_sizes) + size_t(row) * Sizes}};
  const int c = piece * Tile + 8 * e;
  const Eight y = sums();
  Eight z[2]{};
#pragma unroll
  for (int s = 0; s < 3; ++s) {
    uint4* const at = reinterpret_cast<uint4*>(h(d.out ? d.streams : d.begun) + (size_t(row) * 3 + s) * Width + c);
    Eight v = y;
    if (d.out) {
      const float write = 2.f * sigmoid(float(writes[s])), keep = 1.f - .1f * sigmoid(-float(keeps[s]));
      const Eight old = lines::open(there ? *at : uint4{});
#pragma unroll
      for (int k = 0; k < 8; ++k) v[k] = fmaf(y[k], write, keep * old[k]);
    }
    const uint4 bits = lines::close(v);
    if (there) *at = bits;
    v = lines::open(bits);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      if (!reads[i].logits) continue;
      const float share = sigmoid(float(reads[i].logits[s]));
#pragma unroll
      for (int k = 0; k < 8; ++k) z[i][k] = fmaf(share, v[k], z[i][k]);
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    if (!reads[i].logits) continue;
    const Eight weight = lines::open(__ldg(reinterpret_cast<const uint4*>(reads[i].weight + c)));
    float squares = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      squares = fmaf(z[i][k], z[i][k], squares);
      z[i][k] *= weight[k];
    }
    squares = along(squares);
    if (!there) continue;
    *reinterpret_cast<uint4*>(reads[i].to + c) = lines::close(z[i]);
    if (e == 0) reads[i].sizes[piece] = squares;
  }
}

// One tile of 128 rows by 128 columns.
template <bool Packed>
__device__ __forceinline__ void product(const Job& a, const Place& p, uint4* room, float* gain) {
  const auto& d = a.d;
  const int t = threadIdx.x, first = (!Packed && p.kind == Ask ? a.firsts[p.card] : 0) + p.tile * Tile, start = p.piece * Tile;
  const int end = p.kind == Ask ? (Packed ? d.rows : a.firsts[p.card] + a.owns[p.card]) : d.own;
  tiles::Sixteen sum{};
  if (d.out || p.kind != Out) {
    if (p.kind == Inner || p.kind == Route || p.kind == Ask) {
      const float* const parts = p.kind == Inner ? f(d.fed_sizes) : p.kind == Route ? f(d.short_sizes) : a.sizes(d.rank);
      gain[t] = first + t < end ? gain_of(parts + size_t(first + t) * Sizes) : 0.f;
    }
    const int more = p.kind == Back && d.up ? 2 : 1;
#pragma unroll 1
    for (int i = 0; i < more; ++i) {
      const Sides s = sides<Packed>(a, p, i, end);
      nano_tiles::add_up(sum, s, first, start, s.width / 32, room);
    }
  }
  const int e = t % 16;
#pragma unroll 1
  for (int part = 0; part < 2; ++part) {
    nano_tiles::lay_sums(sum, room);
    __syncthreads();
#pragma unroll 1
    for (int q = t / 16; q < 64; q += 8) {
      const int line = nano_tiles::row_of(q, part), r = first + line, c = start + 8 * e;
      const bool there = r < end;
      if (p.kind == Out || p.kind == Back) {
        into_streams(a, p.kind == Back, r, p.piece, there, e, [&] {
          // The streams begin with the words' own numbers.
          return d.out ? nano_tiles::laid(room, q, e) : lines::open(there ? *reinterpret_cast<const uint4*>(h(d.mixed) + size_t(r) * Width + c) : uint4{});
        });
        continue;
      }
      if (!there) continue;
      Eight v = nano_tiles::laid(room, q, e);
      const float size = gain[line];
#pragma unroll
      for (int k = 0; k < 8; ++k) v[k] *= size;
      if (p.kind == Inner) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float bent = v[k] <= 0.f ? 0.f : 16.f * tanhf(v[k] / 16.f);
          v[k] = bent * bent;
        }
        *reinterpret_cast<uint4*>(h(d.hidden) + size_t(r) * d.inner + c) = lines::close(v);
      } else if (p.kind == Ask) {
        if (c < Asked) *reinterpret_cast<uint4*>(h(d.projected) + size_t(r) * Asked + c) = lines::close(v);
      } else if (c < Scored) {
        lines::put(f(d.logits) + size_t(r) * Scored + c, v);
      } else {
        *reinterpret_cast<uint4*>(a.latent(d.rank) + size_t(a.firsts[d.rank] + r) * Latent + c - Scored) = lines::close(v);
      }
    }
    __syncthreads();
  }
}

// The four cards' sums of a row, in their order, and their norm. Sixteen rows at a time, eight threads each.
__device__ __forceinline__ void shares(const Job& a, const Place& p) {
  const auto& d = a.d;
  const int t = threadIdx.x, most = (d.rows + 3) / 4;
#pragma unroll 1
  for (int half_of = 0; half_of < 2; ++half_of) {
    const int r = p.tile * Tile + p.piece * Few + half_of * 16 + t / 8;
    const bool there = r < d.own;
    Eight sum[Latent / 64];
    float squares = 0;
#pragma unroll
    for (int i = 0; i < Latent / 64; ++i) {
      sum[i] = {};
#pragma unroll
      for (int card = 0; card < 4; ++card) {
        const half* const from = h(d.shares) + (size_t(card) * most + r) * Latent + i * 64 + t % 8 * 8;
        const Eight v = lines::open(there ? *reinterpret_cast<const uint4*>(from) : uint4{});
#pragma unroll
        for (int k = 0; k < 8; ++k) sum[i][k] += v[k];
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) squares = fmaf(sum[i][k], sum[i][k], squares);
    }
#pragma unroll
    for (int k = 1; k < 8; k *= 2) squares += __shfl_xor_sync(~0u, squares, k);
    const float gain = rsqrtf(squares / Latent + 1.e-5f);
    if (!there) continue;
#pragma unroll
    for (int i = 0; i < Latent / 64; ++i) {
      const Eight weight = lines::open(__ldg(reinterpret_cast<const uint4*>(h(d.shares_norm) + i * 64 + t % 8 * 8)));
#pragma unroll
      for (int k = 0; k < 8; ++k) sum[i][k] = sum[i][k] * gain * weight[k];
      *reinterpret_cast<uint4*>(h(d.summed) + size_t(r) * Latent + i * 64 + t % 8 * 8) = lines::close(sum[i]);
    }
  }
}

// `count` times sixteen bytes to the same place on the other cards.
__device__ __forceinline__ void give(const Job& a, uint4* one, uint4* two, uint4* three, const uint4* from, int count) {
#pragma unroll 4
  for (int i = threadIdx.x; i < count; i += Tile) {
    const uint4 v = __ldcg(from + i);
    one[i] = v;
    two[i] = v;
    three[i] = v;
  }
}

// 32 rows to all cards: the ten experts and what they take, or the next recurrence's input.
__device__ __forceinline__ void to_all(const Job& a, const Place& p) {
  const auto& d = a.d;
  const int t = threadIdx.x, begin = p.tile * Tile + p.piece * Few, count = min(Few, d.own - begin), first = a.firsts[d.rank] + begin;
  if (p.kind == Choose) {
#pragma unroll 1
    for (int i = t / 32; i < Few; i += Tile / 32) {
      if (i < count) nano_choose::ten(f(d.logits) + size_t(begin + i) * Scored, f(d.bias), a.ids(d.rank) + size_t(first + i) * Picks, a.gains(d.rank) + size_t(first + i) * Picks);
    }
    __syncthreads();
  }
  if (d.cards == 1 || count <= 0) return;
  const int one = (d.rank + 1) & 3, two = (d.rank + 2) & 3, three = (d.rank + 3) & 3;
  const auto send = [&](auto of, size_t width) {
    // Rows of 40 bytes begin at a multiple of eight.
    using Pair = uint2;
    const auto at = [&](int card) { return reinterpret_cast<Pair*>(of(card)) + first * width; };
    const Pair* const from = at(d.rank);
    Pair *const x = at(one), *const y = at(two), *const z = at(three);
#pragma unroll 1
    for (int i = t; i < count * int(width); i += Tile) {
      const Pair v = __ldcg(from + i);
      x[i] = v;
      y[i] = v;
      z[i] = v;
    }
  };
  const auto rows_of = [&](auto of, size_t width) {
    const auto at = [&](int card) { return reinterpret_cast<uint4*>(of(card)) + first * width; };
    give(a, at(one), at(two), at(three), at(d.rank), count * int(width));
  };
  if (p.kind == Choose) {
    rows_of([&](int k) { return a.latent(k); }, Latent / 8);
    send([&](int k) { return a.ids(k); }, Picks / 2);
    send([&](int k) { return a.gains(k); }, Picks / 2);
  } else {
    rows_of([&](int k) { return a.seen(k); }, Width / 8);
    rows_of([&](int k) { return a.sizes(k); }, Sizes / 4);
  }
}

__device__ inline void finished(const Job& a, const Place& p) {
  if (p.kind == Give && a.d.cards > 1) {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#pragma unroll
    for (int k = 1; k < 4; ++k) *const_cast<volatile int*>(&a.desk((a.d.rank + k) & 3).came[a.d.rank][p.tile][p.piece]) = 1;
    return;
  }
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  atomicAdd(&a.desk(a.d.rank).through[p.kind][p.tile], 1);
}

}  // namespace honeypot::nano_between
