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
#include "qwen_strip.cuh"
#include "silu.cuh"

namespace honeypot::drafting {
namespace {
constexpr int Halves = 2 * Layers;               // half layers
constexpr int Team = 64, Share = Hidden / Team;  // blocks that keep channels of the streams, and how many
constexpr int Asked = Own + 2 * Narrow;
constexpr int Keys = 32, Shares = Window / Keys;  // of the ring's words; the last share is the block's own rows
constexpr int Masked = 248077;

// At bind the packed matrices take the place of the gate and up halves.
// The original keys and values stay where the history launch reads them.
template <int C = Cards>
struct FeedT {
  static constexpr int In = LayerT<C>::Inner;
  Codes gate[In / 8][Warps], up[In / 8][Warps];
  Codes down[Hidden / 8 * (In / Part)];
};
template <int C = Cards, int Kv = 2>
struct DirectionsT {
  static constexpr int O = LayerT<C, Kv>::Own;
  Codes side[2][Deltas / 8][Warps], queries[O / 8][Warps];
  Codes keys[Kv * Narrow / 8][Warps], values[Kv * Narrow / 8][Warps];
  Codes output[Hidden / 8 * (O / Part)];
};
using Feed = FeedT<Cards>;
using Directions = DirectionsT<Cards, 2>;
static_assert(sizeof(Feed) <= sizeof(Layer::gate) && sizeof(Directions) <= sizeof(Layer::up));
static_assert(sizeof(FeedT<1>) <= sizeof(LayerT<1, 2>::gate) && sizeof(DirectionsT<1, 2>) <= sizeof(LayerT<1, 2>::up));
static_assert(sizeof(Feed) <= sizeof(LayerT<Cards, 4>::gate) && sizeof(DirectionsT<Cards, 4>) <= sizeof(LayerT<Cards, 4>::up));
static_assert(sizeof(FeedT<1>) <= sizeof(LayerT<1, 4>::gate) && sizeof(DirectionsT<1, 4>) <= sizeof(LayerT<1, 4>::up));
template <int C, int Kv>
__device__ __forceinline__ const FeedT<C>& feed(const LayerT<C, Kv>& w) { return *as<FeedT<C>>(w.gate); }
template <int C, int Kv>
__device__ __forceinline__ const DirectionsT<C, Kv>& directions(const LayerT<C, Kv>& w) { return *as<DirectionsT<C, Kv>>(w.up); }

// What a card's blocks tell each other in a layer.
template <int Eights, int C = Cards, int Kv = 2>
struct StepT {
  static constexpr int O = LayerT<C, Kv>::Own, In = LayerT<C, Kv>::Inner, Ask = O + (C == 1 ? 2 * Kv : 2) * Narrow;
  Places<Eights> deltas[2][Deltas / 8];
  half asked[Rows * Eights][Ask];  // queries, then keys, then values
  Places<Eights> seen[O / 8];      // what the heads have found
  Places<Eights> product[In / 8];
};
// And in a launch. Each clears what the one before it has left.
template <int Eights, int C = Cards, int Kv = 2>
struct PageT {
  StepT<Eights, C, Kv> steps[Halves / 2];
  Places<Eights> streams[Halves][Hidden / 8];   // in front of every half layer: each number times the weight that its norm has for it, but not yet by the row's length
  Places<Eights> filtered[Halves][Hidden / 8];  // what the half layer's products take
  float squares[Halves + 1][Rows * Eights][Team];
};
// What the shares of the words before a row have found for its heads. Whoever reads it makes it 0 again.
template <int C = Cards>
struct FoundT {
  static constexpr int H = LayerT<C>::Heads;
  float sums[Most][H][Shares + 1][Narrow];
  float2 about[Most][H][Shares + 1];  // the highest score, and the sum of the weights, each in relation to that word's
};
template <int C = Cards, int Kv = 2>
struct WorkT {
  unsigned turn, through;
  unsigned left[2];  // bytes of each page that a launch has written
  unsigned spare[60];
  PageT<2, C, Kv> pages[2];
  FoundT<C> found;
};
using Work = WorkT<Cards, 2>;
static_assert(sizeof(Work) == 6103808 && sizeof(WorkT<1, 2>) == 15132928);
static_assert(sizeof(WorkT<Cards, 4>) == 6103808 && sizeof(WorkT<1, 4>) == 15296768);

// What the cards send each other: their shares of a half layer's sum. The block that reads them makes them 0 again; the same words come once a launch.
struct Post {
  half sums[Halves][Cards][Most][Hidden];
};
static_assert(sizeof(Post) == 2621440);

// A look back at the words of one chat, for all of its rows and four Q heads (one KV head).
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

template <class D>
struct ChatT {
  const char* sheet;
  int root, extra;
  __device__ __forceinline__ ChatT(const D& d, int chat)
      : sheet(as<char>(d.sheets) + size_t(d.which[chat]) * d.stride), root(*as<int>(sheet + d.root)), extra(d.guessed[chat] ? *as<int>(sheet + d.extra) : 0) {}
  __device__ __forceinline__ int end() const { return root + extra; }
  __device__ __forceinline__ int word(const D& d, int chat) const {
    return *as<int>(d.guessed[chat] ? sheet + d.anchor : as<char>(d.answers) + size_t(d.which[chat]) * d.answered);
  }
};

// Eight columns of all rows with all their places, by the whole block. They go out as halves, each row's times `by(row)`, to `to[row * apart]`.
template <int Eights, class By>
__device__ __forceinline__ void strip(Hall<Eights>& room, Packed& s, int rows, half* to, int apart, const By& by, const Codes* next = nullptr) {
  const int t = self();
  Tile sum[Eights];
  clear(sum);
  multiply(sum, room.x + (t >> 5) * (Part / 8), s, next);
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
template <int Eights, int C, int Kv, class D>
__device__ __forceinline__ void keep(Hall<Eights>& room, const D& d, int row, int pair, float2 v, PageT<Eights, C, Kv>& page, int half) {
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
template <int Eights, int C, int Kv, class D>
__device__ __forceinline__ void seed(Hall<Eights>& room, const D& d, const LayerT<C, Kv>* layers, PageT<Eights, C, Kv>& page) {
  constexpr int Of = 1 + Taps, Lots = (Halves * Of + 1) * (Share / 2);
  const int t = self(), row = t / 16, pair = t % 16;
#pragma unroll
  for (int i = t; i < Lots; i += Threads)
    if (i < Lots) {
      const int half = i / (Share / 2) / Of, what = i / (Share / 2) % Of;  // the norm, or one of the filters
      const LayerT<C, Kv>& w = layers[half / 2];
      const half2 v = as<half2>((what ? w.filters[half % 2].base[what - 1] : w.norms[half % 2]) + blockIdx.x * Share)[pair];
      (what ? room.base[half][what - 1] : room.norms[half])[pair] = v;
    }
  half2 v{};
  if (row < d.rows) {
    const int id = row % d.block ? Masked : ChatT(d, row / d.block).word(d, row / d.block);
    if (unsigned(id) <= Masked) v = as<half2>(as<half>(d.embed) + size_t(id) * Hidden + blockIdx.x * Share)[pair];
  }
  __syncthreads();
  keep(room, d, row, pair, pair_of(v), page, 0);
}

// By what the rows as they are now get a mean square of 1.
template <int Eights, class D>
__device__ __forceinline__ void measure(Hall<Eights>& room, const D& d, const float (*squares)[Team]) {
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
template <int Eights, class D, class Line>
__device__ __forceinline__ float2 filtered(const Hall<Eights>& room, const D& d, int half, int tap, int row, int pair, const Line& line) {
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
template <int Eights, class D>
__device__ __forceinline__ void filter(Hall<Eights>& room, const D& d, const Places<Eights>* deltas, Places<Eights>* to, int half, float scale) {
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

// Where a word of the ring lies, of those of a share: the one of the last 2,048 that has this place in them. Its share does not hang on who else is in the launch.
__device__ __forceinline__ int word_of(int end, int share, int i) {
  const int back = (end - 1 - (share * Keys + i)) & (Window - 1);
  return end - 1 - back;
}

// A share of a chat's words for all of its rows: 32 of those before the block, or the block's own.
// `group`: which four-head Q group (0 on four cards, 0..3 on one card); `kv`: its KV head.
template <int C, int Kv, int Ask, class D>
__device__ __forceinline__ void read(Reading& in, const D& d, const LayerT<C, Kv>& w, int layer, const half (*asked)[Ask], FoundT<C>& found, int chat, int share, int group, int kv) {
  constexpr int Queries = Reading::Queries, O = LayerT<C, Kv>::Own, KOff = O, VOff = O + (C == 1 ? Kv : 1) * Narrow;
  const int t = self(), lane = t & 31, warp = t >> 5, first = chat * d.block, queries = d.block * Heads, h0 = group * Heads;
  const Seat seat(lane);
  const ChatT c(d, chat);
  const bool own = share == Shares;
  {
    // Those of the ring have been there since the last round.
    const int word = own ? -1 : word_of(c.end(), share, t / 16);
    uint4 key{}, value{};
    if (word >= 0) {
      const half* const at = as<half>(c.sheet + d.ring) + (size_t(layer) * 2 * Slots + word % Slots) * Kv * Narrow + kv * Narrow + t % 16 * 8;
      key = __ldcg(as<uint4>(at)), value = __ldcg(as<uint4>(at + size_t(Slots) * Kv * Narrow));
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
    const int col = key ? KOff + (C == 1 ? kv * Narrow : 0) : (h0 + line % Heads) * Narrow;
    const uint2 v = settled(wait(asked[first + row] + col), key ? w.key_norm : w.query_norm, as<float>(c.sheet + d.turns) + (c.extra + row) * Narrow);
    reinterpret_cast<uint2*>(key ? in.keys[row] + turned_place(lane / 2, row) : in.queries[lane / 2] + turned(line, lane / 2))[lane % 2] = v;
  }
  if (own && warp < d.block) reinterpret_cast<uint2*>(in.values[warp] + turned_place(lane / 2, warp))[lane % 2] = wait(asked[first + warp] + VOff + (C == 1 ? kv * Narrow : 0));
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
    // Kv == 2 is sliding_window=2048; Kv == 4 is full_attention over all min(end, 2048) words held in the ring.
    const bool sees = own ? word <= query / Heads : (Kv == 4 ? word >= 0 : word >= 0 && word > c.end() + query / Heads - Window);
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
    tell(found.sums[first + query / Heads][h0 + query % Heads][share] + four * 4, shown(reinterpret_cast<const uint4*>(in.sums[query])[four]));
  }
  if (t < queries) tell(&found.about[first + t / Heads][h0 + t % Heads][share], make_uint2(shown(in.about[t].x), shown(in.about[t].y)));
  __syncthreads();
}

// What all shares have found for one head of a row.
template <int Eights, int C, class D>
__device__ __forceinline__ void gather(Gathering& room, const D& d, FoundT<C>& found, Places<Eights>* seen, int row, int head, int active = Shares) {
  constexpr int Each = Shares / Warps;
  const int t = self(), lane = t & 31, warp = t >> 5;
  float(*const sums)[Narrow] = found.sums[row][head];
  float2* const about = found.about[row][head];
  const auto has = [&](int share) { return share == Shares || share < active; };
  // A warp adds up four shares, the first one the block's own rows as well; and every warp has the scores and the weights of all.
  uint4 got[Each + 1]{};
  uint2 what[3]{};
  const auto share_of = [&](int i) { return i < Each ? warp + i * Warps : Shares; };
  await([&] {
    bool all = seen_all(got, [&](int i) {
      const int share = share_of(i);
      return (i < Each || !warp) && has(share) ? sums[share] + 4 * lane : nullptr;
    });
#pragma unroll
    for (int i = 0; i < 3; ++i)
      if (const int share = lane + 32 * i; share <= Shares && has(share) && !there(what[i])) what[i] = look2(about + share), all = all && there(what[i]);
    return all;
  }, d.state);
  float high = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < 3; ++i)
    if (const int share = lane + 32 * i; share <= Shares && has(share)) high = fmaxf(high, __uint_as_float(what[i].x));
  high = warp_max(high);
  float by[3], mass = 0.f;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int share = lane + 32 * i;
    const bool ok = share <= Shares && has(share);
    by[i] = ok ? expf(__uint_as_float(what[i].x) - high) : 0.f;
    if (ok) mass = fmaf(by[i], __uint_as_float(what[i].y), mass);
  }
  const float scale = 1.f / warp_sum(mass);
  float4 sum{};
#pragma unroll
  for (int i = 0; i <= Each; ++i) {
    const int share = share_of(i);
    if (!has(share)) continue;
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
    if (const int share = share_of(i); (i < Each || !warp) && has(share)) *reinterpret_cast<uint4*>(sums[share] + 4 * lane) = {};
  if (!warp)
#pragma unroll
    for (int i = 0; i < 3; ++i)
      if (const int share = lane + 32 * i; share <= Shares && has(share)) about[share] = {};
  __syncthreads();
}

// Which eight gated columns a block has: every block two eights, and those that keep no channels and sixteen others a third.
// On one card (C == 1), 768 eights are distributed evenly across 80 blocks.
template <int C = Cards>
__device__ __forceinline__ int next_job(int job) {
  if constexpr (C == 1) {
    return job + Blocks < LayerT<1>::Inner / 8 ? job + Blocks : -1;
  } else {
    constexpr int Third = 2 * Blocks - (Inner / 8 - 2 * Blocks);  // from this job on somebody has one more
    return job < Blocks ? job + Blocks : job >= Third && job < 2 * Blocks ? job + 2 * Blocks - Third : -1;
  }
}

// 32 columns of a matrix behind this card's part of the rows: a warp has eight of them and, in a turn, every fourth 128 places.
struct Down {
  const Codes* matrix;
  int width;
  __device__ __forceinline__ int column() const { return here(blockIdx.x) * (Share / 8) + (self() >> 7); }
  __device__ __forceinline__ static int part(int turn) { return (self() >> 5) % 4 + 4 * turn; }
  __device__ __forceinline__ const Codes* at(int turn) const { return matrix + column() * (width / Part) + part(turn); }
  __device__ __forceinline__ void soon(int turn) const { Packed::soon(at(turn)); }
};

// Eight gated columns: the gate's and the other matrix' together, so that their product can go out. Behind a block's last ones its share of the next matrix is asked for.
template <int Eights, int C, int Kv, class D>
__device__ __forceinline__ void gated(Hall<Eights>& room, const D& d, const LayerT<C, Kv>& w, Packed& gate, Packed& up, Places<Eights>* product, bool keeps) {
  const int t = self(), warp = t >> 5;
  const FeedT<C>& f = feed(w);
  const Down down{f.down, LayerT<C, Kv>::Inner};
#pragma unroll 1
  for (int job = blockIdx.x; job >= 0;) {
    const int next = next_job<C>(job);
    const auto of = [&](const Codes (*matrix)[Warps], int turn) { return next >= 0 ? &matrix[next][warp] : keeps ? down.at(turn) : nullptr; };
    Tile open[Eights], wide[Eights];
    clear(open);
    multiply(open, room.x + warp * (Part / 8), gate, of(f.gate, 0));
    put(room, open);
    clear(wide);
    multiply(wide, room.x + warp * (Part / 8), up, of(f.up, 1));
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
template <int Eights, class D>
__device__ __forceinline__ void send(Hall<Eights>& room, const D& d, Packed& first, Packed& other, const Down& down, float scale, half (*const (&to)[Cards])[Hidden]) {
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
template <int Eights, int Kv, class D>
__device__ __forceinline__ void join(Hall<Eights>& room, const D& d, half (*const mine)[Most][Hidden], float gain, PageT<Eights, Cards, Kv>& page, int half) {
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

// On one card, each channel-owner block computes all chunks of o_proj (2048 = 1 chunk) or down_proj (6144 = 3 chunks) directly into room.sums and runs the second filter + residual locally with no Post.
template <int Eights, int Kv, class D>
__device__ __forceinline__ void finish_one(Hall<Eights>& room, const D& d, Packed& first, Packed& other, const Down& down, const Places<Eights>* src, float gain, PageT<Eights, 1, Kv>& page, int half) {
  const int t = self(), row = t / 16, pair = t % 16;
  const int chunks = down.width / Hidden;
  Tile sum[Eights];
  clear(sum);
#pragma unroll 1
  for (int chunk = 0; chunk < chunks; ++chunk) {
    hear<Hidden / 8>(room, d, src + chunk * (Hidden / 8));
    const int base = chunk * 4;
    multiply(sum, room.x + down.part(0) * (Narrow / 8), first, down.at(base + 2));
    multiply(sum, room.x + down.part(1) * (Narrow / 8), other, down.at(base + 3));
    multiply(sum, room.x + down.part(2) * (Narrow / 8), first, chunk + 1 < chunks ? down.at(base + 4) : nullptr);
    multiply(sum, room.x + down.part(3) * (Narrow / 8), other, chunk + 1 < chunks ? down.at(base + 5) : nullptr);
    if (chunk + 1 < chunks) __syncthreads();
  }
  put(room, sum);
  __syncthreads();
  const bool there_is = row < d.rows;
  if (there_is) room.sums[row][pair] = total<4>(room, pair / 4 * 4, 0, row, pair % 4);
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

template <int Eights, int Kv = 2, class D = draft_qwen_block_t>
__global__ __launch_bounds__(Threads, 1) void block(D d) {
  extern __shared__ __align__(16) char hall[];
  auto& room = *reinterpret_cast<Hall<Eights>*>(hall);
  const bool keeps = blockIdx.x < Team;
  const LayerT<Cards, Kv>* const layers = as<LayerT<Cards, Kv>>(d.layers);
  WorkT<Cards, Kv>& work = *static_cast<WorkT<Cards, Kv>*>(d.work);
  Post* const posts[Cards] = {static_cast<Post*>(d.post0), static_cast<Post*>(d.post1), static_cast<Post*>(d.post2), static_cast<Post*>(d.post3)};
  Post& mine = *static_cast<Post*>(d.rank < 2 ? d.rank ? d.post1 : d.post0 : d.rank == 2 ? d.post2 : d.post3);
  const int kv = Kv == 4 ? d.rank : d.rank / 2;
  const unsigned turn = work.turn;
  {
    const int old = ~turn & 1;
    const unsigned left = work.left[old] / 16;
#pragma unroll 1
    for (unsigned i = blockIdx.x * Threads + self(); i < left; i += Blocks * Threads) reinterpret_cast<uint4*>(&work.pages[old])[i] = {};
  }
  const auto this_page = [&]() -> PageT<Eights, Cards, Kv>& { return *reinterpret_cast<PageT<Eights, Cards, Kv>*>(&work.pages[here(turn) & 1]); };
  // The eight rows of a half layer's first matrix that a block multiplies with.
  Packed side;
  const auto ask = [&](int half) {
    if (keeps && half < Halves) side.ask(&directions(layers[half / 2]).side[half % 2][here(blockIdx.x)][self() >> 5]);
  };
  // Which rows of a layer's matrices give eight queries, keys or values.
  const auto asked = [&](const LayerT<Cards, Kv>& w, int part) {
    const DirectionsT<Cards, Kv>& a = directions(w);
    const int head = kv * (Narrow / 8) + part - Own / 8;
    return part < Own / 8 ? a.queries[part] : part < (Own + Narrow) / 8 ? a.keys[head] : a.values[head - Narrow / 8];
  };
  ask(0);
  if (keeps) seed(room, d, layers, this_page());
#pragma unroll 1
  for (int step = 0;; ++step) {
    const int half = here(step);
    PageT<Eights, Cards, Kv>& page = this_page();
    if (half < Halves) {
      const LayerT<Cards, Kv>& w = layers[half / 2];
      const int b = here(blockIdx.x), warp = self() >> 5;
      Packed::soon((half % 2 ? feed(w).gate[b] : asked(w, b)) + warp);
      if (!keeps) Packed::soon((half % 2 ? feed(w).up[b] : asked(w, b + Blocks - Team)) + warp);
    }
    if (keeps) measure(room, d, page.squares[half]);
    if (half == Halves) break;
    const LayerT<Cards, Kv>& w = layers[half / 2];
    const int second = half % 2, t = self(), warp = t >> 5, b = here(blockIdx.x);
    StepT<Eights, Cards, Kv>& own = page.steps[half / 2];
    if (keeps) {
      hear<Hidden / 8>(room, d, page.streams[half]);
      if (second) Packed::soon(&feed(w).up[b][warp]);
      const float whole = 1.f / told_as(half);
      strip(room, side, d.rows, own.deltas[second][b][0], 8, [&](int row) { return room.factors[row] * whole; });
    }
    Packed first, other;
    if (keeps) filter(room, d, own.deltas[second], page.filtered[half], half, second ? 1.f / 32 : 1.f);
    first.ask((second ? feed(w).gate[b] : asked(w, b)) + warp);
    if (second || !keeps) other.ask((second ? feed(w).up[b] : asked(w, b + Blocks - Team)) + warp);
    if (second) Packed::soon(&feed(w).gate[b + Blocks][warp]);
    hear<Hidden / 8>(room, d, page.filtered[half]);
    if (second) Packed::soon(&feed(w).up[b + Blocks][warp]);
    if (second) {
      gated(room, d, w, first, other, own.product, keeps);
    } else {
      const auto one = [](int) { return 1.f; };
      strip(room, first, d.rows, own.asked[0] + b * 8, Asked, one);
      if (!keeps) strip(room, other, d.rows, own.asked[0] + (b + Blocks - Team) * 8, Asked, one);
#pragma unroll 1
      for (int job = b; job < d.rows / d.block * (Shares + 1); job += Blocks)
        read<Cards, Kv>(room.reading, d, w, half / 2, own.asked, work.found, job / (Shares + 1), job % (Shares + 1), 0, kv);
      if (b < d.rows * Heads) gather<Eights>(room.gathering, d, work.found, own.seen, b / Heads, b % Heads);
    }
    if (keeps) {
      const int b = here(blockIdx.x);
      const Down down{second ? feed(w).down : directions(w).output, second ? Inner : Own};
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
  if (!self() && count_up(&work.through) == Blocks - 1) work.through = 0, work.left[turn & 1] = sizeof(PageT<Eights, Cards, Kv>), work.left[~turn & 1] = 0, work.turn = turn + 1;
}

template <int Eights, int Kv = 2, class D = draft_qwen_block_one_t>
__global__ __launch_bounds__(Threads, 1) void block_one(D d) {
  extern __shared__ __align__(16) char hall[];
  auto& room = *reinterpret_cast<Hall<Eights>*>(hall);
  const bool keeps = blockIdx.x < Team;
  const LayerT<1, Kv>* const layers = as<LayerT<1, Kv>>(d.layers);
  WorkT<1, Kv>& work = *static_cast<WorkT<1, Kv>*>(d.work);
  const unsigned turn = work.turn;
  {
    const int old = ~turn & 1;
    const unsigned left = work.left[old] / 16;
#pragma unroll 1
    for (unsigned i = blockIdx.x * Threads + self(); i < left; i += Blocks * Threads) reinterpret_cast<uint4*>(&work.pages[old])[i] = {};
  }
  const auto this_page = [&]() -> PageT<Eights, 1, Kv>& { return *reinterpret_cast<PageT<Eights, 1, Kv>*>(&work.pages[here(turn) & 1]); };
  Packed side;
  const auto ask = [&](int half) {
    if (keeps && half < Halves) side.ask(&directions(layers[half / 2]).side[half % 2][here(blockIdx.x)][self() >> 5]);
  };
  constexpr int O1 = LayerT<1, Kv>::Own, In1 = LayerT<1, Kv>::Inner, Ask1 = StepT<Eights, 1, Kv>::Ask;
  const auto asked = [&](const LayerT<1, Kv>& w, int part) {
    const DirectionsT<1, Kv>& a = directions(w);
    return part < O1 / 8 ? a.queries[part] : part < (O1 + Kv * Narrow) / 8 ? a.keys[part - O1 / 8] : a.values[part - (O1 + Kv * Narrow) / 8];
  };
  ask(0);
  if (keeps) seed(room, d, layers, this_page());
#pragma unroll 1
  for (int step = 0;; ++step) {
    const int half = here(step);
    PageT<Eights, 1, Kv>& page = this_page();
    if (half < Halves) {
      const LayerT<1, Kv>& w = layers[half / 2];
      const int b = here(blockIdx.x), warp = self() >> 5;
      Packed::soon((half % 2 ? feed(w).gate[b] : asked(w, b)) + warp);
      if (half % 2) Packed::soon(&feed(w).up[b][warp]);
    }
    if (keeps) measure(room, d, page.squares[half]);
    if (half == Halves) break;
    const LayerT<1, Kv>& w = layers[half / 2];
    const int second = half % 2, t = self(), warp = t >> 5, b = here(blockIdx.x);
    StepT<Eights, 1, Kv>& own = page.steps[half / 2];
    if (keeps) {
      hear<Hidden / 8>(room, d, page.streams[half]);
      if (second) Packed::soon(&feed(w).up[b][warp]);
      const float whole = 1.f / told_as(half);
      strip(room, side, d.rows, own.deltas[second][b][0], 8, [&](int row) { return room.factors[row] * whole; });
    }
    Packed first, other;
    if (keeps) filter(room, d, own.deltas[second], page.filtered[half], half, second ? 1.f / 32 : 1.f);
    first.ask((second ? feed(w).gate[b] : asked(w, b)) + warp);
    if (second) other.ask(&feed(w).up[b][warp]);
    if (second) Packed::soon(&feed(w).gate[b + Blocks][warp]);
    hear<Hidden / 8>(room, d, page.filtered[half]);
    if (second) Packed::soon(&feed(w).up[b + Blocks][warp]);
    if (second) {
      gated(room, d, w, first, other, own.product, keeps);
    } else {
      const auto one = [](int) { return 1.f; };
#pragma unroll 1
      for (int p = b; p < Ask1 / 8; p += Blocks) {
        const int next = p + Blocks;
        strip(room, first, d.rows, own.asked[0] + p * 8, Ask1, one, next < Ask1 / 8 ? asked(w, next) + warp : nullptr);
      }
      const int chats = d.rows / d.block, span = chats * (Shares + 1);
#pragma unroll 1
      for (int job = b; job < span * 4; job += Blocks) {
        const int group = chats == 1 ? job / (Shares + 1) : (job & 3);
        const int rest = chats == 1 ? job % (Shares + 1) : (job >> 2);
        const int chat = rest / (Shares + 1), share = rest % (Shares + 1);
        if (share < Shares && share * Keys >= ChatT(d, chat).end()) continue;
        const int kv = Kv == 4 ? group : (group >> 1);
        read<1, Kv>(room.reading, d, w, half / 2, own.asked, work.found, chat, share, group, kv);
      }
#pragma unroll 1
      for (int job = b; job < d.rows * LayerT<1, Kv>::Heads; job += Blocks) {
        const int h = job / d.rows, r = job % d.rows;
        const int end = ChatT(d, r / d.block).end();
        const int active = min(Shares, (max(0, end) + Keys - 1) / Keys);
        gather<Eights>(room.gathering, d, work.found, own.seen, r, h, active);
      }
    }
    if (keeps) {
      const Down down{second ? feed(w).down : directions(w).output, second ? In1 : O1};
      if (!second) first.ask(down.at(0)), other.ask(down.at(1));
      finish_one(room, d, first, other, down, second ? own.product : own.seen, second ? 256.f : 1.f, page, half);
    }
    ask(half + 1);
  }
  if (const int t = self(), row = t / 16, pair = t % 16; keeps && row < d.rows) {
    const float2 x = room.past[row][pair], w = pair_of(room.norms[Halves][pair]);
    const float by = room.factors[row];
    reinterpret_cast<unsigned*>(static_cast<half*>(d.output) + row * Hidden + blockIdx.x * Share)[pair] = as_bits(__floats2half2_rn(x.x * w.x * by, x.y * w.y * by));
  }
  __syncthreads();
  if (!self() && count_up(&work.through) == Blocks - 1) work.through = 0, work.left[turn & 1] = sizeof(PageT<Eights, 1, Kv>), work.left[~turn & 1] = 0, work.turn = turn + 1;
}

const Kernels few(int(sizeof(Hall<1>)), block<1>), many(int(sizeof(Hall<2>)), block<2>),
    few_one(int(sizeof(Hall<1>)), block_one<1>), many_one(int(sizeof(Hall<2>)), block_one<2>),
    few_four(int(sizeof(Hall<1>)), block<1, 4, draft_qwen_block_four_t>), many_four(int(sizeof(Hall<2>)), block<2, 4, draft_qwen_block_four_t>),
    few_four_one(int(sizeof(Hall<1>)), block_one<1, 4, draft_qwen_block_four_one_t>), many_four_one(int(sizeof(Hall<2>)), block_one<2, 4, draft_qwen_block_four_one_t>);
}  // namespace
}  // namespace honeypot::drafting

int32_t draft_qwen_block(const draft_qwen_block_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::drafting;
  constexpr char Door[] = "draft_qwen_block";
  if (d->rank < 0 || d->rank >= Cards || d->block < 2 || d->block > Rows || d->rows < 2 || d->rows > Most || d->slots < 1 || d->slots > 64 ||
      d->rows % d->block || d->rows / d->block > 8)
    return refuse(Door, "expected whole blocks of up to eight chats");
  if (d->stride < 16 || d->turns < 0 || d->ring < 0 || d->root < 0 || d->extra < 0 || d->anchor < 0 || d->answered < 4 ||
      (d->stride | d->turns | d->ring) % 16 || (d->root | d->extra | d->anchor | d->answered) % 4)
    return refuse(Door, "a place in the sheets that is not a multiple of what lies there");
  if (bad_ptrs(d->state, d->post0, d->post1, d->post2, d->post3, d->work, d->embed, d->layers, d->sheets, d->answers, d->output))
    return refuse(Door, "null or misaligned pointer");
  for (int i = 0; i < d->rows / d->block; ++i) {
    if (d->which[i] < 0 || d->which[i] >= d->slots) return refuse(Door, "a chat that is not there");
    for (int j = 0; j < i; ++j)
      if (d->which[i] == d->which[j]) return refuse(Door, "a chat stands here twice");
  }
  const void* posts[] = {d->post0, d->post1, d->post2, d->post3};
  for (int i = 0; i < Cards; ++i)
    for (int j = 0; j < i; ++j)
      if (posts[i] == posts[j]) return refuse(Door, "two cards share a post");
  return launch_together(Door, d->rows > Rows ? block<2> : block<1>, Blocks, Threads, *d, queue);
}

int32_t draft_qwen_block_one(const draft_qwen_block_one_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::drafting;
  constexpr char Door[] = "draft_qwen_block_one";
  if (d->block < 2 || d->block > Rows || d->rows < 2 || d->rows > Most || d->slots < 1 || d->slots > 64 || d->rows % d->block || d->rows / d->block > 8)
    return refuse(Door, "expected whole blocks of up to eight chats");
  if (d->stride < 16 || d->turns < 0 || d->ring < 0 || d->root < 0 || d->extra < 0 || d->anchor < 0 || d->answered < 4 ||
      (d->stride | d->turns | d->ring) % 16 || (d->root | d->extra | d->anchor | d->answered) % 4)
    return refuse(Door, "a place in the sheets that is not a multiple of what lies there");
  if (bad_ptrs(d->state, d->work, d->embed, d->layers, d->sheets, d->answers, d->output))
    return refuse(Door, "null or misaligned pointer");
  for (int i = 0; i < d->rows / d->block; ++i) {
    if (d->which[i] < 0 || d->which[i] >= d->slots) return refuse(Door, "a chat that is not there");
    for (int j = 0; j < i; ++j)
      if (d->which[i] == d->which[j]) return refuse(Door, "a chat stands here twice");
  }
  return launch_together(Door, d->rows > Rows ? block_one<2> : block_one<1>, Blocks, Threads, *d, queue);
}

int32_t draft_qwen_block_four(const draft_qwen_block_four_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::drafting;
  constexpr char Door[] = "draft_qwen_block_four";
  if (d->rank < 0 || d->rank >= Cards || d->block < 2 || d->block > Rows || d->rows < 2 || d->rows > Most || d->slots < 1 || d->slots > 64 ||
      d->rows % d->block || d->rows / d->block > 8)
    return refuse(Door, "expected whole blocks of up to eight chats");
  if (d->stride < 16 || d->turns < 0 || d->ring < 0 || d->root < 0 || d->extra < 0 || d->anchor < 0 || d->answered < 4 ||
      (d->stride | d->turns | d->ring) % 16 || (d->root | d->extra | d->anchor | d->answered) % 4)
    return refuse(Door, "a place in the sheets that is not a multiple of what lies there");
  if (bad_ptrs(d->state, d->post0, d->post1, d->post2, d->post3, d->work, d->embed, d->layers, d->sheets, d->answers, d->output))
    return refuse(Door, "null or misaligned pointer");
  for (int i = 0; i < d->rows / d->block; ++i) {
    if (d->which[i] < 0 || d->which[i] >= d->slots) return refuse(Door, "a chat that is not there");
    for (int j = 0; j < i; ++j)
      if (d->which[i] == d->which[j]) return refuse(Door, "a chat stands here twice");
  }
  const void* posts[] = {d->post0, d->post1, d->post2, d->post3};
  for (int i = 0; i < Cards; ++i)
    for (int j = 0; j < i; ++j)
      if (posts[i] == posts[j]) return refuse(Door, "two cards share a post");
  return launch_together(Door, d->rows > Rows ? block<2, 4, draft_qwen_block_four_t> : block<1, 4, draft_qwen_block_four_t>, Blocks, Threads, *d, queue);
}

int32_t draft_qwen_block_four_one(const draft_qwen_block_four_one_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::drafting;
  constexpr char Door[] = "draft_qwen_block_four_one";
  if (d->block < 2 || d->block > Rows || d->rows < 2 || d->rows > Most || d->slots < 1 || d->slots > 64 || d->rows % d->block || d->rows / d->block > 8)
    return refuse(Door, "expected whole blocks of up to eight chats");
  if (d->stride < 16 || d->turns < 0 || d->ring < 0 || d->root < 0 || d->extra < 0 || d->anchor < 0 || d->answered < 4 ||
      (d->stride | d->turns | d->ring) % 16 || (d->root | d->extra | d->anchor | d->answered) % 4)
    return refuse(Door, "a place in the sheets that is not a multiple of what lies there");
  if (bad_ptrs(d->state, d->work, d->embed, d->layers, d->sheets, d->answers, d->output))
    return refuse(Door, "null or misaligned pointer");
  for (int i = 0; i < d->rows / d->block; ++i) {
    if (d->which[i] < 0 || d->which[i] >= d->slots) return refuse(Door, "a chat that is not there");
    for (int j = 0; j < i; ++j)
      if (d->which[i] == d->which[j]) return refuse(Door, "a chat stands here twice");
  }
  return launch_together(Door, d->rows > Rows ? block_one<2, 4, draft_qwen_block_four_one_t> : block_one<1, 4, draft_qwen_block_four_one_t>, Blocks, Threads, *d, queue);
}
