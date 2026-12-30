// SPDX-License-Identifier: Apache-2.0
// The five layers of Qwen4's drafter for up to sixteen rows, on one of four cards, in one launch.
//
// A chat has a block of rows: its last word and a mask for every guess. A layer has two halves, each behind a norm and between two causal filters of two words:
// a look back at the last 2,048 words, and a gated product. 50 steps of this want all that the step before has made. As launches of their own these were 105, and
// most of their time went into beginning and ending. Here every block goes through all steps, and what it waits for says itself that it is there
// (links/qwen_letters.cuh).
//
// How the work is shared. Each card has four of the sixteen heads of queries, with the one head of keys and values that they look at, and a quarter of the
// gated columns; of the two matrices behind these it has the columns that belong to its part of the rows, so that two sums a layer go over the links and nothing
// else. On a card the first 64 blocks keep 32 channels each of the streams. All that is done to a channel by itself they do, norms, filters and sums; what they
// tell is what a product takes, and all blocks have the whole rows of that in their shared memory.
//
// The weights are asked for before the wait for what they are multiplied with.
#include <cfloat>

#include "../common/count.cuh"
#include "../include/draft_doors.h"
#include "../links/qwen_tiles.cuh"
#include "silu.cuh"

namespace honeypot::drafting {
namespace {
using qwen::add_groups;
using qwen::await;
using qwen::Cards;
using qwen::eight;
using qwen::first_sign;
using qwen::here;
using qwen::Hidden;
using qwen::look;
using qwen::look2;
using qwen::Most;
using qwen::Piece;
using qwen::Rows;
using qwen::seen_all;
using qwen::self;
using qwen::shown;
using qwen::tell;
using qwen::there;
using qwen::turned_place;

constexpr int Halves = 10, Blocks = 80, Warps = 16, Threads = 32 * Warps, Part = Hidden / Warps;  // half layers; a warp has so many places of a row
constexpr int Team = 64, Share = Hidden / Team;                                                   // blocks that keep channels of the streams, and how many
constexpr int Narrow = 128, Heads = 4, Own = Heads * Narrow;                                      // a head's width; heads of queries on a card
constexpr int Taps = 4, Fine = Hidden / 16, Deltas = Taps * Fine;                                 // of the filters: two of the first, two of the second
constexpr int Asked = Own + 2 * Narrow, Inner = 6144 / Cards;
constexpr int Window = 2048, Slots = Window + 8, Keys = 32, Shares = Window / Keys;  // of the ring; the last share is the block's own rows
constexpr int Masked = 248077;

// As the pack has it, but for the two matrices with this card's columns. What comes in twos is for the attention and for the gated product.
struct Filter {
  half base[Taps][Hidden], side[Deltas][Hidden];
};
struct Layer {
  half norms[2][Hidden];
  Filter filters[2];
  half query_norm[Narrow], key_norm[Narrow];
  half keys[2 * Narrow][Hidden], values[2 * Narrow][Hidden], queries[Own][Hidden];
  half output[Hidden][Own];
  half gate[Inner][Hidden], up[Inner][Hidden];
  half down[Hidden][Inner];
};
static_assert(sizeof(Layer) == 29401600);

// Eight places of all rows, together as a tile takes them: so the threads of a warp find what they bring side by side, in memory and in the block's own.
template <int Eights>
using Places = half[Rows * Eights][8];
// What a card's blocks tell each other in a layer.
template <int Eights>
struct Step {
  Places<Eights> deltas[2][Deltas / 8];
  half asked[Rows * Eights][Asked];  // queries, then the head of keys, then that of values
  Places<Eights> seen[Own / 8];      // what the heads have found
  Places<Eights> product[Inner / 8];
};
// And in a launch. Each clears what the one before it has left.
template <int Eights>
struct Page {
  Step<Eights> steps[Halves / 2];
  Places<Eights> streams[Halves][Hidden / 8];   // in front of every half layer: each number times the weight that its norm has for it, but not yet by the row's length
  Places<Eights> filtered[Halves][Hidden / 8];  // what the half layer's products take
  float squares[Halves + 1][Rows * Eights][Team];
};
// What the shares of the words before a row have found for its heads. Whoever reads it makes it 0 again.
struct Found {
  float sums[Most][Heads][Shares + 1][Narrow];
  float2 about[Most][Heads][Shares + 1];  // the highest score, and the sum of the weights, each in relation to that word's
};
struct Work {
  unsigned turn, through;
  unsigned left[2];  // bytes of each page that a launch has written
  unsigned spare[60];
  Page<2> pages[2];
  Found found;
};
static_assert(sizeof(Work) == 6103808);

// What the cards send each other: their shares of a half layer's sum. The block that reads them makes them 0 again; the same words come once a launch.
struct Post {
  half sums[Halves][Cards][Most][Hidden];
};
static_assert(sizeof(Post) == 2621440);

template <class T>
__device__ __forceinline__ const T* as(const void* at) {
  return static_cast<const T*>(at);
}
__device__ __forceinline__ float2 floats2(uint2 v) { return make_float2(__uint_as_float(v.x), __uint_as_float(v.y)); }
__device__ __forceinline__ uint2 halves(float4 v) { return make_uint2(as_bits(__floats2half2_rn(v.x, v.y)), as_bits(__floats2half2_rn(v.z, v.w))); }
__device__ __forceinline__ float4 floats(uint2 v) {
  const float2 a = as_floats(v.x), b = as_floats(v.y);
  return make_float4(a.x, a.y, b.x, b.y);
}

// A look back at the words of one chat, for all of its rows and the card's four heads.
struct Reading {
  static constexpr int Queries = Rows * Heads;
  uint4 queries[Narrow / 8][Queries];                      // turned() at every other place, and these as turned_place() has them
  uint4 keys[Keys][Narrow / 8], values[Keys][Narrow / 8];
  float scores[Queries][Keys + 4];  // four more, so that a warp's rows do not all begin in one bank
  half weights[Queries][Keys + 8];
  float sums[Queries][Narrow + 4];
  float2 about[Queries];
};
struct Gathering {
  float4 parts[Warps][Narrow / 4];
  uint2 out[Narrow / 4];
};

template <int Eights>
struct Hall {
  static constexpr int Lines = Rows * Eights;
  union {
    uint4 x[Hidden / 8][Lines];  // what the next product takes, all rows together for every eight places, and at every other of these turned()
    Reading reading;
    Gathering gathering;
  };
  Piece pieces[Warps][2 * Eights];
  // For the block's own channels: the weights of all norms, those of all filters, the streams, and what a half layer adds to its filters' weights.
  half2 norms[Halves + 1][Share / 2], base[Halves][Taps][Share / 2];
  float2 past[Lines][Share / 2], sums[Lines][Share / 2];
  half sides[Lines][Taps][Share / 16];
  float factors[Lines];
};
static_assert(sizeof(Hall<1>) <= 96 << 10 && sizeof(Hall<2>) <= 96 << 10);

struct Chat {
  const char* sheet;
  int root, extra;
  __device__ __forceinline__ Chat(const draft_qwen_block_t& d, int chat)
      : sheet(as<char>(d.sheets) + size_t(d.which[chat]) * d.stride), root(*as<int>(sheet + d.root)), extra(d.guessed[chat] ? *as<int>(sheet + d.extra) : 0) {}
  __device__ __forceinline__ int end() const { return root + extra; }
  __device__ __forceinline__ int word(const draft_qwen_block_t& d, int chat) const {
    return *as<int>(d.guessed[chat] ? sheet + d.anchor : as<char>(d.answers) + size_t(d.which[chat]) * d.answered);
  }
};

// The rows' next `Count` times eight places, as soon as they are there. Every block begins at another place.
template <int Count, int Eights>
__device__ __forceinline__ void hear(Hall<Eights>& room, const draft_qwen_block_t& d, const Places<Eights>* from) {
  constexpr int Lines = Rows * Eights, Apart = Threads / Lines, Steps = Count / Apart, Each = Steps % 4 == 0 ? 4 : Steps % 3 == 0 ? 3 : Steps;
  const int t = self(), row = t % Lines, turn = blockIdx.x;
#pragma unroll 1
  for (int first = 0; first < Steps; first += Each) {
    const auto place = [&](int i) { return t / Lines + (first + (i + turn) % Each) * Apart; };
    uint4 got[Each]{};
    await([&] { return seen_all(got, [&](int i) { return row < d.rows ? from[place(i)][row] : nullptr; }); }, d.state);
#pragma unroll
    for (int i = 0; i < Each; ++i) room.x[place(i)][turned(row, place(i))] = got[i];
  }
  __syncthreads();
}

// 128 places of eight columns, which are rows of the matrix: sixteen bytes a thread and step.
struct Strip {
  uint4 w[4];
  __device__ __forceinline__ static const uint4* at(const half* matrix, int width, int column, int place) {
    const Seat seat(self() & 31);
    return reinterpret_cast<const uint4*>(matrix + size_t(column + seat.line) * width + place) + seat.group;
  }
  // The warp's part of it into the second cache, 64 bytes a lane: whoever asks for it later does not wait for the memory. A strip of every block is 2.6 MB, and that is
  // what the cache keeps: MEASURED 2026-12-29, of two that nobody has asked for yet it has 62 % left, of three 47 %.
  __device__ __forceinline__ static void soon(const half* matrix, int width, int column, int place) {
    const int lane = self() & 31;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(matrix + size_t(column + lane / 4) * width + place + lane % 4 * 32));
  }
  __device__ __forceinline__ void ask(const uint4* from) {
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = __ldcs(from + 4 * i);
  }
};
// The rows, whose 128 places begin at `x`, times these. As the weights are used, those at `next` are asked for.
template <int Eights>
__device__ __forceinline__ void multiply(Tile (&sum)[Eights], const uint4 (*x)[Rows * Eights], Strip& s, const uint4* next) {
  const Seat seat(self() & 31);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int e = 0; e < Eights; ++e) eight(sum[e], x[seat.group + 4 * i][e * Rows + turned(seat.line, seat.group)], s.w[i]);
    if (next) s.w[i] = __ldcs(next + 4 * i);
  }
}
template <int Eights>
__device__ __forceinline__ void clear(Tile (&sum)[Eights]) {
#pragma unroll
  for (int e = 0; e < Eights; ++e) sum[e].clear();
}
template <int Eights>
__device__ __forceinline__ void put(Hall<Eights>& room, Tile (&sum)[Eights], int first = 0) {
  const int t = self();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    add_groups(sum[e]);
    if (!(t & 12)) qwen::put_group(room.pieces[t >> 5][first + e], sum[e]);
  }
}
// A row's pair of columns, of `Many` warps from `from` on.
template <int Many, int Eights>
__device__ __forceinline__ float2 total(const Hall<Eights>& room, int from, int piece, int row, int pair) {
  float2 v{};
#pragma unroll
  for (int i = 0; i < Many; ++i) {
    const float2 p = room.pieces[from + i][piece + row / Rows][row % Rows][pair];
    v.x += p.x, v.y += p.y;
  }
  return v;
}

// Eight columns of all rows with all their places, by the whole block. They go out as halves, each row's times `by(row)`, to `to[row * apart]`.
template <int Eights, class By>
__device__ __forceinline__ void strip(Hall<Eights>& room, Strip& s, int rows, half* to, int apart, const By& by) {
  const int t = self();
  Tile sum[Eights];
  clear(sum);
  multiply(sum, room.x + (t >> 5) * (Part / 8), s, nullptr);
  put(room, sum);
  __syncthreads();
  if (const int row = t / 4; row < rows) {
    const float2 v = total<Warps>(room, 0, 0, row, t % 4);
    const float times = by(row);
    tell(reinterpret_cast<half2*>(to + row * apart) + t % 4, shown(as_bits(__floats2half2_rn(v.x * times, v.y * times))));
  }
  __syncthreads();
}

// Behind the table of the words a channel is no larger than .04, later up to 170,000: so much of it goes into a half.
__device__ __forceinline__ float told_as(int half) { return half ? 0x1p-8f : 0x1p6f; }
__device__ __forceinline__ float2 pair_of(half2 v) { return __half22float2(v); }

// A thread's two channels of a row as they are now: the block keeps them, and tells what the next half layer's first matrix takes and what they add to the row's length.
template <int Eights>
__device__ __forceinline__ void keep(Hall<Eights>& room, const draft_qwen_block_t& d, int row, int pair, float2 v, Page<Eights>& page, int half) {
  float square = 0.f;
  if (row < d.rows) {
    room.past[row][pair] = v;
    square = fmaf(v.x, v.x, v.y * v.y);
    if (half < Halves) {
      const float2 w = pair_of(room.norms[half][pair]);
      const float by = told_as(half);
      tell(reinterpret_cast<half2*>(page.streams[half][blockIdx.x * (Share / 8) + pair / 4][row]) + pair % 4, shown(as_bits(__floats2half2_rn(v.x * w.x * by, v.y * w.y * by))));
    }
  }
#pragma unroll
  for (int far = 1; far < 16; far *= 2) square += __shfl_xor_sync(~0u, square, far);
  if (row < d.rows && !pair) tell(page.squares[half][row] + blockIdx.x, shown(square));
  __syncthreads();
}

// What a block has to know about its own channels for the whole launch, and the stream in front of the first layer: of every chat its last word, and masks.
template <int Eights>
__device__ __forceinline__ void seed(Hall<Eights>& room, const draft_qwen_block_t& d, const Layer* layers, Page<Eights>& page) {
  constexpr int Of = 1 + Taps, Lots = (Halves * Of + 1) * (Share / 2);
  const int t = self(), row = t / 16, pair = t % 16;
#pragma unroll
  for (int i = t; i < Lots; i += Threads)
    if (i < Lots) {
      const int half = i / (Share / 2) / Of, what = i / (Share / 2) % Of;  // the norm, or one of the filters
      const Layer& w = layers[half / 2];
      const half2 v = as<half2>((what ? w.filters[half % 2].base[what - 1] : w.norms[half % 2]) + blockIdx.x * Share)[pair];
      (what ? room.base[half][what - 1] : room.norms[half])[pair] = v;
    }
  half2 v{};
  if (row < d.rows) {
    const int id = row % d.block ? Masked : Chat(d, row / d.block).word(d, row / d.block);
    if (unsigned(id) <= Masked) v = as<half2>(as<half>(d.embed) + size_t(id) * Hidden + blockIdx.x * Share)[pair];
  }
  __syncthreads();
  keep(room, d, row, pair, pair_of(v), page, 0);
}

// By what the rows as they are now get a mean square of 1.
template <int Eights>
__device__ __forceinline__ void measure(Hall<Eights>& room, const draft_qwen_block_t& d, const float (*squares)[Team]) {
  const int t = self(), lane = t & 31, warp = t >> 5;
  if (warp < d.rows) {
    uint2 got{};
    await([&] {
      if (!there(got)) got = look2(as<uint2>(squares[warp]) + lane);
      return there(got);
    }, d.state);
    const float2 v = floats2(got);
    const float all = warp_sum(v.x + v.y);
    if (!lane) room.factors[warp] = rsqrtf(all / Hidden + 1e-6f);
  }
  __syncthreads();
}

// One of a half layer's two filters for a thread's channels: a row takes itself and the one before it. To the weights of every sixteen channels the rows themselves have added something.
template <int Eights, class Line>
__device__ __forceinline__ float2 filtered(const Hall<Eights>& room, const draft_qwen_block_t& d, int half, int tap, int row, int pair, const Line& line) {
  const auto weight = [&](int tap) {
    const float2 w = pair_of(room.base[half][tap][pair]);
    const float more = __half2float(room.sides[row][tap][pair / 8]);
    return make_float2(w.x + more, w.y + more);
  };
  const float2 a = weight(tap), x = line(row);
  float2 v = make_float2(a.x * x.x, a.y * x.y);
  if (row % d.block) {
    const float2 b = weight(tap + 1), y = line(row - 1);
    v = make_float2(fmaf(b.x, y.x, v.x), fmaf(b.y, y.y, v.y));
  }
  return v;
}

// The first filter, of the rows brought to their length: it gives what the products of the half layer take.
template <int Eights>
__device__ __forceinline__ void filter(Hall<Eights>& room, const draft_qwen_block_t& d, const Places<Eights>* deltas, Places<Eights>* to, int half, float scale) {
  const int t = self(), b = here(blockIdx.x), row = t / 16, pair = t % 16;
  if (t < Hall<Eights>::Lines * Taps) {
    const int row = t / Taps, tap = t % Taps;
    unsigned got = 0;
    await([&] {
      if (row < d.rows && !there(got)) got = look(as<unsigned>(deltas[tap * (Fine / 8) + b / 4][row]) + b % 4);
      return row >= d.rows || there(got);
    }, d.state);
    *reinterpret_cast<unsigned*>(room.sides[row][tap]) = got;
  }
  __syncthreads();
  if (row >= d.rows) return;
  const float2 w = pair_of(room.norms[half][pair]);
  const float2 v = filtered(room, d, half, 0, row, pair, [&](int row) {
    const float2 x = room.past[row][pair];
    const float by = room.factors[row];
    return make_float2(x.x * w.x * by, x.y * w.y * by);
  });
  tell(reinterpret_cast<half2*>(to[b * (Share / 8) + pair / 4][row]) + pair % 4, shown(as_bits(__floats2half2_rn(v.x * scale, v.y * scale))));
}

// A warp's vector of 128 numbers, four a lane: brought to a mean square of 1, weighed, and turned by its word's place.
__device__ __forceinline__ uint2 settled(uint2 raw, const half* weights, const float* turns) {
  const int lane = self() & 31;
  float4 v = floats(raw);
  const float by = rsqrtf(warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)))) / Narrow + 1e-6f);
  const float4 w = floats(as<uint2>(weights)[lane]);
  v = make_float4(v.x * by * w.x, v.y * by * w.y, v.z * by * w.z, v.w * by * w.w);
  const auto other = [](float x) { return __shfl_xor_sync(~0u, x, 16); };
  const float4 u = make_float4(other(v.x), other(v.y), other(v.z), other(v.w));
  const float4 cosine = as<float4>(turns)[lane & 15], sine = as<float4>(turns)[16 + (lane & 15)];
  const float sign = lane < 16 ? -1.f : 1.f;
  const auto turn = [&](float x, float y, float c, float s) { return fmaf(x, c, sign * (y * s)); };
  return halves(make_float4(turn(v.x, u.x, cosine.x, sine.x), turn(v.y, u.y, cosine.y, sine.y), turn(v.z, u.z, cosine.z, sine.z), turn(v.w, u.w, cosine.w, sine.w)));
}

// Where a word of the ring lies, of those of a share: the one of the last 2,048 that has this place in them. Its share does not hang on who else is in the launch.
__device__ __forceinline__ int word_of(int end, int share, int i) {
  const int back = (end - 1 - (share * Keys + i)) & (Window - 1);
  return end - 1 - back;
}

// A share of a chat's words for all of its rows: 32 of those before the block, or the block's own.
__device__ __forceinline__ void read(Reading& in, const draft_qwen_block_t& d, const Layer& w, int layer, const half (*asked)[Asked], Found& found, int chat, int share) {
  constexpr int Queries = Reading::Queries;
  const int t = self(), lane = t & 31, warp = t >> 5, first = chat * d.block, queries = d.block * Heads;
  const Seat seat(lane);
  const Chat c(d, chat);
  const bool own = share == Shares;
  {
    // Those of the ring have been there since the last round.
    const int word = own ? -1 : word_of(c.end(), share, t / 16);
    uint4 key{}, value{};
    if (word >= 0) {
      const half* const at = as<half>(c.sheet + d.ring) + (size_t(layer) * 2 * Slots + word % Slots) * 2 * Narrow + d.rank / 2 * Narrow + t % 16 * 8;
      key = __ldcg(as<uint4>(at)), value = __ldcg(as<uint4>(at + size_t(Slots) * 2 * Narrow));
    }
    const int at = turned_place(t % 16, t / 16);
    in.keys[t / 16][at] = key, in.values[t / 16][at] = value;
  }
  // A vector a warp: the queries, and the keys of the block's own words behind them.
  const auto wait = [&](const half* from) {
    uint2 got{};
    await([&] {
      if (!there(got)) got = look2(as<uint2>(from) + lane);
      return there(got);
    }, d.state);
    return got;
  };
#pragma unroll 1
  for (int line = warp; line < Queries + (own ? Rows : 0); line += Warps) {
    const bool key = line >= Queries;
    const int row = key ? line - Queries : line / Heads;
    if (row >= d.block) continue;
    const uint2 v = settled(wait(asked[first + row] + (key ? Own : line % Heads * Narrow)), key ? w.key_norm : w.query_norm, as<float>(c.sheet + d.turns) + (c.extra + row) * Narrow);
    reinterpret_cast<uint2*>(key ? in.keys[row] + turned_place(lane / 2, row) : in.queries[lane / 2] + turned(line, lane / 2))[lane % 2] = v;
  }
  if (own && warp < d.block) reinterpret_cast<uint2*>(in.values[warp] + turned_place(lane / 2, warp))[lane % 2] = wait(asked[first + warp] + Own + Narrow);
  __syncthreads();
  // Eight queries and eight words a warp.
  const int queries8 = warp % 4 * 8, words8 = warp / 4 * 8;
  if (queries8 < queries) {
    Tile sum;
    sum.clear();
    const qwen::Fourths words(in.keys[words8 + seat.line], words8 + seat.line, seat.group);
#pragma unroll
    for (int i = 0; i < 4; ++i) eight(sum, in.queries[seat.group + 4 * i][queries8 + turned(seat.line, seat.group)], words[i]);
    add_groups(sum);
    if (!(lane & 12)) {
      float2* const upper = reinterpret_cast<float2*>(in.scores[queries8 + seat.row] + words8) + (lane & 2) / 2;
      float2* const lower = upper + sizeof(in.scores[0]) / 4;  // two rows of pairs
      upper[0] = make_float2(sum.v0, sum.v1), upper[2] = make_float2(sum.v4, sum.v5);
      lower[0] = make_float2(sum.v2, sum.v3), lower[2] = make_float2(sum.v6, sum.v7);
    }
  }
  __syncthreads();
  // A query a warp, a word a lane.
  const int word = own ? lane : word_of(c.end(), share, lane);
#pragma unroll 1
  for (int query = warp; query < queries; query += Warps) {
    const bool sees = own ? word <= query / Heads : word >= 0 && word > c.end() + query / Heads - Window;
    const float score = sees ? in.scores[query][lane] * 0.08838834764831845f : -FLT_MAX, high = warp_max(score);  // by the root of 128
    const half weight = __float2half_rn(sees ? expf(score - high) : 0.f);
    in.weights[query][lane] = weight;
    // A half that is no larger than 1 is a whole number of times 2^-24: so these are added without an error.
    unsigned mass = unsigned(__half2float(weight) * 0x1p24f);
#pragma unroll
    for (int far = 1; far < 32; far *= 2) mass += __shfl_xor_sync(~0u, mass, far);
    if (!lane) in.about[query] = make_float2(high, float(mass) * 0x1p-24f);
  }
  __syncthreads();
  // Eight queries and eight columns a group of lanes, with four words a step.
  if (queries8 < queries) {
    Tile sum;
    sum.clear();
#pragma unroll
    for (int i = 0; i < Keys / 4; ++i) {
      const int word = 4 * i + seat.line % 4;
      sum.add_row_row(as<uint2>(in.weights[queries8 + seat.line])[i], as<uint2>(in.values[word] + turned_place(words8 / 2 + seat.group, word))[seat.line / 4]);
    }
    float2* const upper = reinterpret_cast<float2*>(in.sums[queries8 + seat.row]) + (words8 / 2 + seat.group) * 4 + (lane & 2) / 2;
    float2* const lower = upper + sizeof(in.sums[0]) / 4;
    upper[0] = make_float2(sum.v0, sum.v1), upper[2] = make_float2(sum.v4, sum.v5);
    lower[0] = make_float2(sum.v2, sum.v3), lower[2] = make_float2(sum.v6, sum.v7);
  }
  __syncthreads();
#pragma unroll 1
  for (int i = t; i < queries * (Narrow / 4); i += Threads) {
    const int query = i / (Narrow / 4), four = i % (Narrow / 4);
    tell(found.sums[first + query / Heads][query % Heads][share] + four * 4, shown(reinterpret_cast<const uint4*>(in.sums[query])[four]));
  }
  if (t < queries) tell(&found.about[first + t / Heads][t % Heads][share], make_uint2(shown(in.about[t].x), shown(in.about[t].y)));
  __syncthreads();
}

// What all shares have found for one head of a row.
template <int Eights>
__device__ __forceinline__ void gather(Gathering& room, const draft_qwen_block_t& d, Found& found, Places<Eights>* seen, int row, int head) {
  constexpr int Each = Shares / Warps;
  const int t = self(), lane = t & 31, warp = t >> 5;
  float(*const sums)[Narrow] = found.sums[row][head];
  float2* const about = found.about[row][head];
  // A warp adds up four shares, the first one the block's own rows as well; and every warp has the scores and the weights of all.
  uint4 got[Each + 1]{};
  uint2 what[3]{};
  const auto share_of = [&](int i) { return i < Each ? warp + i * Warps : Shares; };
  await([&] {
    bool all = seen_all(got, [&](int i) { return i < Each || !warp ? sums[share_of(i)] + 4 * lane : nullptr; });
#pragma unroll
    for (int i = 0; i < 3; ++i)
      if (const int share = lane + 32 * i; share <= Shares && !there(what[i])) what[i] = look2(about + share), all = all && there(what[i]);
    return all;
  }, d.state);
  float high = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < 3; ++i)
    if (lane + 32 * i <= Shares) high = fmaxf(high, __uint_as_float(what[i].x));
  high = warp_max(high);
  float by[3], mass = 0.f;
#pragma unroll
  for (int i = 0; i < 3; ++i) by[i] = lane + 32 * i <= Shares ? expf(__uint_as_float(what[i].x) - high) : 0.f, mass = fmaf(by[i], __uint_as_float(what[i].y), mass);
  const float scale = 1.f / warp_sum(mass);
  float4 sum{};
#pragma unroll
  for (int i = 0; i <= Each; ++i) {
    const int share = share_of(i);
    const float weight = __shfl_sync(~0u, share < 32 ? by[0] : share < 64 ? by[1] : by[2], share & 31);
    const float4 v = make_float4(__uint_as_float(got[i].x), __uint_as_float(got[i].y), __uint_as_float(got[i].z), __uint_as_float(got[i].w));
    sum = make_float4(fmaf(weight, v.x, sum.x), fmaf(weight, v.y, sum.y), fmaf(weight, v.z, sum.z), fmaf(weight, v.w, sum.w));
  }
  room.parts[warp][lane] = sum;
  __syncthreads();
  if (!warp) {
    float4 all{};
#pragma unroll 1
    for (int i = 0; i < Warps; ++i) {
      const float4 v = room.parts[i][lane];
      all = make_float4(all.x + v.x, all.y + v.y, all.z + v.z, all.w + v.w);
    }
    room.out[lane] = halves(make_float4(all.x * scale, all.y * scale, all.z * scale, all.w * scale));
    __syncwarp();
    if (lane < 16) tell(seen[head * (Narrow / 8) + lane][row], shown(reinterpret_cast<const uint4*>(room.out)[lane]));
  }
#pragma unroll
  for (int i = 0; i <= Each; ++i)
    if (i < Each || !warp) *reinterpret_cast<uint4*>(sums[share_of(i)] + 4 * lane) = {};
  if (!warp)
#pragma unroll
    for (int i = 0; i < 3; ++i)
      if (lane + 32 * i <= Shares) about[lane + 32 * i] = {};
  __syncthreads();
}

// Which eight gated columns a block has: every block two eights, and those that keep no channels and sixteen others a third.
__device__ __forceinline__ int next_job(int job) {
  constexpr int Third = 2 * Blocks - (Inner / 8 - 2 * Blocks);  // from this job on somebody has one more
  return job < Blocks ? job + Blocks : job >= Third && job < 2 * Blocks ? job + 2 * Blocks - Third : -1;
}

// 32 columns of a matrix behind this card's part of the rows: a warp has eight of them and, in a turn, every fourth 128 places.
struct Down {
  const half* matrix;
  int width;
  __device__ __forceinline__ int column() const { return here(blockIdx.x) * Share + (self() >> 7) * 8; }
  __device__ __forceinline__ static int part(int turn) { return (self() >> 5) % 4 + 4 * turn; }
  __device__ __forceinline__ const uint4* at(int turn) const { return Strip::at(matrix, width, column(), part(turn) * Narrow); }
  __device__ __forceinline__ void soon(int turn) const { Strip::soon(matrix, width, column(), part(turn) * Narrow); }
};

// Eight gated columns: the gate's and the other matrix' together, so that their product can go out. Behind a block's last ones its share of the next matrix is asked for.
template <int Eights>
__device__ __forceinline__ void gated(Hall<Eights>& room, const draft_qwen_block_t& d, const Layer& w, Strip& gate, Strip& up, Places<Eights>* product, bool keeps) {
  const int t = self(), warp = t >> 5;
  const Down down{w.down[0], Inner};
#pragma unroll 1
  for (int job = blockIdx.x; job >= 0;) {
    const int next = next_job(job);
    const auto of = [&](const half (*matrix)[Hidden], int turn) { return next >= 0 ? Strip::at(matrix[next * 8], Hidden, 0, warp * Part) : keeps ? down.at(turn) : nullptr; };
    Tile open[Eights], wide[Eights];
    clear(open);
    multiply(open, room.x + warp * (Part / 8), gate, of(w.gate, 0));
    put(room, open);
    clear(wide);
    multiply(wide, room.x + warp * (Part / 8), up, of(w.up, 1));
    put(room, wide, Eights);
    __syncthreads();
    if (const int row = t / 4; row < d.rows) {
      const float2 g = total<Warps>(room, 0, 0, row, t % 4), u = total<Warps>(room, 0, Eights, row, t % 4);
      const float2 a = as_floats(as_bits(__floats2half2_rn(g.x, g.y))), b = as_floats(as_bits(__floats2half2_rn(u.x, u.y)));
      tell(reinterpret_cast<half2*>(product[job][row]) + t % 4, shown(as_bits(__floats2half2_rn(held(activation(a.x, b.x)), held(activation(a.y, b.y))))));
    }
    __syncthreads();
    job = next;
  }
}

// A block's 32 columns of such a matrix, for all cards.
template <int Eights>
__device__ __forceinline__ void send(Hall<Eights>& room, const draft_qwen_block_t& d, Strip& first, Strip& other, const Down& down, float scale, half (*const (&to)[Cards])[Hidden]) {
  const int t = self();
  const bool more = down.width > 4 * Narrow;
  const auto x = [&](int turn) { return room.x + down.part(turn) * (Narrow / 8); };
  Tile sum[Eights];
  clear(sum);
  multiply(sum, x(0), first, more ? down.at(2) : nullptr);
  if (more) multiply(sum, x(1), other, nullptr), multiply(sum, x(2), first, nullptr);
  put(room, sum);
  __syncthreads();
  if (const int row = t / 16, pair = t % 16; row < d.rows) {
    const float2 v = total<4>(room, pair / 4 * 4, 0, row, pair % 4);
    const unsigned word = shown(as_bits(__floats2half2_rn(v.x * scale, v.y * scale)));
#pragma unroll
    for (int card = 0; card < Cards; ++card) tell(reinterpret_cast<half2*>(to[card][row] + blockIdx.x * Share) + pair, word);
  }
  __syncthreads();
}

// The four cards' shares of a sum for a block's channels, the second filter, and the stream behind them.
template <int Eights>
__device__ __forceinline__ void join(Hall<Eights>& room, const draft_qwen_block_t& d, half (*const mine)[Most][Hidden], float gain, Page<Eights>& page, int half) {
  const int t = self(), row = t / 16, pair = t % 16;
  const bool there_is = row < d.rows;
  first_sign(mine[(d.rank + 1) % Cards][0] + blockIdx.x * Share);
  const auto word = [&](int card) { return reinterpret_cast<unsigned*>(mine[card][row] + blockIdx.x * Share) + pair; };
  unsigned got[Cards]{};
  await([&] {
    bool all = true;
    if (there_is)
#pragma unroll
      for (int card = 0; card < Cards; ++card)
        if (!there(got[card])) got[card] = look(word(card)), all = all && there(got[card]);
    return all;
  }, d.state);
  if (there_is) {
    const float2 a = as_floats(got[0]), b = as_floats(got[1]), c = as_floats(got[2]), e = as_floats(got[3]);
    room.sums[row][pair] = as_floats(as_bits(__floats2half2_rn((a.x + b.x) + (c.x + e.x), (a.y + b.y) + (c.y + e.y))));
#pragma unroll
    for (int card = 0; card < Cards; ++card) *word(card) = 0;
  }
  __syncthreads();
  float2 v{};
  if (there_is) {
    v = filtered(room, d, half, 2, row, pair, [&](int row) { return room.sums[row][pair]; });
    const float2 past = room.past[row][pair];
    v = make_float2(fmaf(v.x, gain, past.x), fmaf(v.y, gain, past.y));
  }
  __syncthreads();
  keep(room, d, row, pair, v, page, half + 1);
}

template <int Eights>
__global__ __launch_bounds__(Threads, 1) void block(draft_qwen_block_t d) {
  extern __shared__ __align__(16) char hall[];
  auto& room = *reinterpret_cast<Hall<Eights>*>(hall);
  const bool keeps = blockIdx.x < Team;
  const Layer* const layers = as<Layer>(d.layers);
  Work& work = *static_cast<Work*>(d.work);
  Post* const posts[Cards] = {static_cast<Post*>(d.post0), static_cast<Post*>(d.post1), static_cast<Post*>(d.post2), static_cast<Post*>(d.post3)};
  Post& mine = *static_cast<Post*>(d.rank < 2 ? d.rank ? d.post1 : d.post0 : d.rank == 2 ? d.post2 : d.post3);
  const unsigned turn = work.turn;
  {
    const int old = ~turn & 1;
    const unsigned left = work.left[old] / 16;
#pragma unroll 1
    for (unsigned i = blockIdx.x * Threads + self(); i < left; i += Blocks * Threads) reinterpret_cast<uint4*>(&work.pages[old])[i] = {};
  }
  const auto this_page = [&]() -> Page<Eights>& { return *reinterpret_cast<Page<Eights>*>(&work.pages[here(turn) & 1]); };
  // The eight rows of a half layer's first matrix that a block multiplies with.
  Strip side;
  const auto ask = [&](int half) {
    if (keeps && half < Halves) side.ask(Strip::at(layers[half / 2].filters[half % 2].side[here(blockIdx.x) * 8], Hidden, 0, (self() >> 5) * Part));
  };
  // Which rows of a layer's matrices give eight queries, keys or values.
  const auto asked = [&](const Layer& w, int part) {
    return part < Own / 8 ? w.queries[part * 8] : part < (Own + Narrow) / 8 ? w.keys[d.rank / 2 * Narrow + part * 8 - Own] : w.values[d.rank / 2 * Narrow + part * 8 - Own - Narrow];
  };
  ask(0);
  if (keeps) seed(room, d, layers, this_page());
#pragma unroll 1
  for (int step = 0;; ++step) {
    const int half = here(step);
    Page<Eights>& page = this_page();
    if (half < Halves) {
      const Layer& w = layers[half / 2];
      const int b = here(blockIdx.x), place = (self() >> 5) * Part;
      Strip::soon(half % 2 ? w.gate[b * 8] : asked(w, b), Hidden, 0, place);
      if (!keeps) Strip::soon(half % 2 ? w.up[b * 8] : asked(w, b + Blocks - Team), Hidden, 0, place);
    }
    if (keeps) measure(room, d, page.squares[half]);
    if (half == Halves) break;
    const Layer& w = layers[half / 2];
    const int second = half % 2, t = self(), warp = t >> 5, b = here(blockIdx.x);
    Step<Eights>& own = page.steps[half / 2];
    if (keeps) {
      hear<Hidden / 8>(room, d, page.streams[half]);
      if (second) Strip::soon(w.up[b * 8], Hidden, 0, warp * Part);
      const float whole = 1.f / told_as(half);
      strip(room, side, d.rows, own.deltas[second][b][0], 8, [&](int row) { return room.factors[row] * whole; });
    }
    Strip first, other;
    if (keeps) filter(room, d, own.deltas[second], page.filtered[half], half, second ? 1.f / 32 : 1.f);
    first.ask(Strip::at(second ? w.gate[b * 8] : asked(w, b), Hidden, 0, warp * Part));
    if (second || !keeps) other.ask(Strip::at(second ? w.up[b * 8] : asked(w, b + Blocks - Team), Hidden, 0, warp * Part));
    if (second) Strip::soon(w.gate[(b + Blocks) * 8], Hidden, 0, warp * Part);
    hear<Hidden / 8>(room, d, page.filtered[half]);
    if (second) Strip::soon(w.up[(b + Blocks) * 8], Hidden, 0, warp * Part);
    if (second) {
      gated(room, d, w, first, other, own.product, keeps);
    } else {
      const auto one = [](int) { return 1.f; };
      strip(room, first, d.rows, own.asked[0] + b * 8, Asked, one);
      if (!keeps) strip(room, other, d.rows, own.asked[0] + (b + Blocks - Team) * 8, Asked, one);
#pragma unroll 1
      for (int job = b; job < d.rows / d.block * (Shares + 1); job += Blocks) read(room.reading, d, w, half / 2, own.asked, work.found, job / (Shares + 1), job % (Shares + 1));
      if (b < d.rows * Heads) gather<Eights>(room.gathering, d, work.found, own.seen, b / Heads, b % Heads);
    }
    if (keeps) {
      const int b = here(blockIdx.x);
      const Down down{second ? w.down[0] : w.output[0], second ? Inner : Own};
      if (second) {
        down.soon(2);
        hear<Inner / 8>(room, d, own.product);
      } else {
        first.ask(down.at(0));
        hear<Own / 8>(room, d, own.seen);
      }
      ::half(*const to[Cards])[Hidden] = {posts[0]->sums[half][d.rank], posts[1]->sums[half][d.rank], posts[2]->sums[half][d.rank], posts[3]->sums[half][d.rank]};
      // One channel gets more from the attention than a half can hold: 70,663 in the fourth layer of one of eight real chats. So a quarter of it goes from card to card.
      send(room, d, first, other, down, second ? 1.f : .25f, to);
      join(room, d, mine.sums[half], second ? 256.f : 4.f, page, half);
    }
    ask(half + 1);
  }
  if (const int t = self(), row = t / 16, pair = t % 16; keeps && row < d.rows) {
    const float2 x = room.past[row][pair], w = pair_of(room.norms[Halves][pair]);
    const float by = room.factors[row];
    reinterpret_cast<unsigned*>(static_cast<half*>(d.output) + row * Hidden + blockIdx.x * Share)[pair] = as_bits(__floats2half2_rn(x.x * w.x * by, x.y * w.y * by));
  }
  __syncthreads();
  if (!self() && count_up(&work.through) == Blocks - 1) work.through = 0, work.left[turn & 1] = sizeof(Page<Eights>), work.left[~turn & 1] = 0, work.turn = turn + 1;
}

const Kernels few(int(sizeof(Hall<1>)), block<1>), many(int(sizeof(Hall<2>)), block<2>);
}  // namespace
}  // namespace honeypot::drafting

int32_t draft_qwen_block(const draft_qwen_block_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::drafting;
  constexpr char Door[] = "draft_qwen_block";
  if (d->rows % d->block || d->rows / d->block > 8) return refuse(Door, "expected whole blocks of up to eight chats");
  if ((d->stride | d->turns | d->ring) % 16 || (d->root | d->extra | d->anchor | d->answered) % 4) return refuse(Door, "a place in the sheets that is not a multiple of what lies there");
  for (int i = 0; i < d->rows / d->block; ++i) {
    if (d->which[i] >= d->slots) return refuse(Door, "a chat that is not there");
    for (int j = 0; j < i; ++j)
      if (d->which[i] == d->which[j]) return refuse(Door, "a chat stands here twice");
  }
  const void* posts[] = {d->post0, d->post1, d->post2, d->post3};
  for (int i = 0; i < Cards; ++i)
    for (int j = 0; j < i; ++j)
      if (posts[i] == posts[j]) return refuse(Door, "two cards share a post");
  return launch_together(Door, d->rows > Rows ? block<2> : block<1>, Blocks, Threads, *d, queue);
}
