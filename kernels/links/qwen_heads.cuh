// SPDX-License-Identifier: Apache-2.0
// The first half of a layer of heads for the rows of up to eight chats, on one of four cards: the projection, what goes into the cache, the
// reading of the cache by this card's four heads, and the layer's last matrix.
//
// Up to 512 groups of four words a row reads all words before it. Far into a chat it reads those of 512 groups, which it chooses by an index of them, and
// those behind the last whole group (qwen_choice.cuh).
//
// The projection is most of what a layer reads. Every side of a block begins with a part of it, and those that then have more of it wait for
// nobody. All else goes by numbers:
//   read     a share of a chat's words for all of its rows. It has the rows' new words from the projection, not from the cache
//   gather   a head of a row: what the shares have found, and the gate
//   out 64   32 columns of the last matrix, this card's share, for all cards; the mixer's parts behind it (qwen_mixer.cuh)
//   keep     a row's key and value into the cache, its part of an index key, and what the next round has to know of these. Nothing here waits for it
// As in the other launches what a block wants says itself that it is there.
//
// A row is to have the same bits in whatever round it comes and whoever stands beside it. So the place of a word alone says which share it belongs
// to, and in which order a share adds it up; a word that a row does not see counts with a weight of 0.
#pragma once
#include <math_constants.h>

#include "qwen_launch.cuh"

namespace honeypot::qwen::heads {

constexpr int Wide = 256, Heads = 16 / Cards, Values = Heads * Wide;  // four heads of queries share one of keys and values
constexpr int Narrow = 128, Asks = 4;                                 // of the index: how wide a key is, and how many queries a row has
// Where this card's columns of the projection stand, in the order in which they are carried.
constexpr int Key = Values, Value = Key + Wide, Sign = Value + Wide, Gate = Sign + Narrow, Ask = Gate + Values, Columns = Ask + Asks * Narrow;
constexpr int Leaf = 16, Group = 4, Fours = Leaf / Group;  // words of a page of the cache; words that have an index key together; groups of a page
constexpr int Chosen = 512;                                // groups that a row reads at most
constexpr int Shares = 32, FarShares = 64;                 // of a chat's words: every 32nd page; for a row that chooses every 64th
constexpr int MostPages = (1 << 20) / Leaf;                // of the cache of four cards, as the door has it, and so of a chat
// One card has room for half as much at most, and so has its door. Chats with one beginning share its pages: together those of a launch can have far more pages than the
// cache has (MEASURED 2027-01-01, one V100: eight chats over one text of 140,000 words have 70,000, and the card stood still when there was room for 65,544).
template <int C>
constexpr int ChatPages = C == 1 ? MostPages / 2 : MostPages;
static_assert(Values == mixer::Seen && Columns == 3200);

template <int C = Cards>
struct Dims {
  static constexpr int KvHeads = C == 1 ? 2 : 1, Heads = 16 / C, Values = Heads * Wide, GroupsPerShare = 4 / C;
  static constexpr int Key = Values, Value = Key + KvHeads * Wide, Sign = Value + KvHeads * Wide;
  static constexpr int Gate = Sign + Narrow, Ask = Gate + Values, Columns = Ask + Asks * Narrow;
  static constexpr int All = Columns / 8;
};

// Between this card's own blocks, in words that announce themselves. Two pages in turn: a launch clears the one of the launch before.
template <int C = Cards>
struct PageT {
  using D = Dims<C>;
  float lines[Most][D::Columns];  // what the projection gives; of a gate, how far it is open
  half output[Most][D::Values];   // what the last matrix takes
};
using Page = PageT<Cards>;
// What a share has for a head of a row. Whoever reads it makes it 0 again.
template <int C = Cards>
struct FoundT {
  using D = Dims<C>;
  float sums[Most][D::Heads][FarShares][Wide];
  float2 about[Most][D::Heads][FarShares];  // its highest score, and the sum of its weights, each in relation to that word's
};
using Found = FoundT<Cards>;
constexpr int Bins = 256;
template <int C = Cards>
struct WorkT {
  unsigned page, next, through;
  unsigned choice, counted;  // which page of the choice is this turn's; blocks that have counted
  unsigned spare[59];
  PageT<C> pages[2];
  FoundT<C> found;
  // For rows that choose: of this card's groups so many have a score in each range, over all of its blocks; so many it has told of; and the scores
  // of its pages, for each row of the launch: those of a chat's rows stand together, page by page.
  unsigned counts[Most][Bins], close[Most], more[48];
  float scores[Most * (ChatPages<C> / C + 1)][Fours];
};
using Work = WorkT<Cards>;
static_assert(sizeof(Work) == 8913664 && sizeof(WorkT<1>) == 26837760);

// What the cards tell each other of the choice.
constexpr int Levels = 7, Close = 256;
template <int C = Cards>
struct BallotT {
  uint4 counts[Levels][C][Most][Bins / 8];  // 16 bits a range: so many of the card's groups have a score in it, the highest bit always set
  uint2 close[Most][C][Close];              // the groups in the range in which the 512th stands
  uint2 least[Most];                        // this card's own: the last that a row takes
  unsigned spare[32];
};
using Ballot = BallotT<Cards>;
// On one card (C == 1), four Q-head-group read blocks share each page's choice concurrently, so `pages` is double-buffered and cleared by score() instead of read().
template <int C = Cards>
struct ChoiceT {
  BallotT<C> ballots[2];                   // in turn, as the pages
  uint2 pages[C == 1 ? 2 : 1][Chats * ChatPages<C>];  // of each of the launch's chats: a byte a row, its highest bit set, the four lowest say which groups of the page the row reads
};
using Choice = ChoiceT<Cards>;
static_assert(sizeof(Ballot) == 360704 && sizeof(Choice) == 4915712 && sizeof(BallotT<1>) == 90368 && sizeof(ChoiceT<1>) == 4375040);

template <int C = Cards>
struct RoundT {
  static constexpr int Ranks = C;
  using D = Dims<C>;
  int rank, rows;
  Groups chats;
  void* state;
  const half *hidden, *matrix, *qnorm, *knorm, *iqnorm, *iknorm, *last;
  WorkT<C>* work;
  ChoiceT<C> *zero, *one, *two, *three;
  half *keys, *values, *index;  // the cache
  // A slot's letters, `stride` bytes from one slot's to the next one's, and where in them they lie.
  const char* letters;
  size_t stride;
  int first, places, angles, table;
  const half* past;  // of all slots: the raw index keys of the words behind the last whole group
  half* history;     // the same behind each row of a round

  template <class T>
  __device__ __forceinline__ const T* letter(int chat, int at) const { return reinterpret_cast<const T*>(letters + chats.slot(chat) * stride + at); }
  __device__ __forceinline__ ChoiceT<C>& choice(int card) const {
    if constexpr (C == 1) return *zero;
    else return *(card < 2 ? (card ? one : zero) : (card == 2 ? two : three));
  }
  __device__ __forceinline__ half* kv_at(half* base, int place, int kv) const { return base + (size_t(place) * D::KvHeads + kv) * Wide; }
  __device__ __forceinline__ const half* kv_at(const half* base, int place, int kv) const { return base + (size_t(place) * D::KvHeads + kv) * Wide; }
};
using Round = RoundT<Cards>;

// The pages that are this launch's and the last one's.
template <int C = Cards>
struct NowT {
  PageT<C> &own, &old;
  FoundT<C>& found;
  int choice;
  __device__ __forceinline__ explicit NowT(const RoundT<C>& a, uint4 head) : own(a.work->pages[head.x & 1]), old(a.work->pages[~head.x & 1]), found(a.work->found), choice(head.w & 1) {}
};
using Now = NowT<Cards>;

// A chat's rows: the first one's number in the launch, and its place in the chat.
struct Lines {
  int chat, row, rows, first;
  __device__ __forceinline__ Lines(const Groups& g, int chat, int first) : chat(chat), row(g.first(chat)), rows(g.first(chat + 1) - g.first(chat)), first(first) {}
  __device__ __forceinline__ int end() const { return first + rows; }
  __device__ __forceinline__ int pages() const { return (end() - 1) / Leaf + 1; }
  // Groups that are whole behind a row.
  __device__ __forceinline__ int whole(int row) const { return (first + row + 1) / Group; }
  // Its first rows, those that read all words before them.
  __device__ __forceinline__ int near() const { return min(rows, max(0, (Chosen + 1) * Group - 1 - first)); }
  // A row's shares, as many as have a word that is not behind it.
  __device__ __forceinline__ static int shares_at(int place) { return place < (Chosen + 1) * Group - 1 ? min(Shares, place / Leaf + 1) : FarShares; }
  __device__ __forceinline__ int near_shares() const { return near() ? shares_at(first + near() - 1) : 0; }
  // Blocks that read for them.
  __device__ __forceinline__ int shares() const { return near_shares() + (near() < rows ? FarShares : 0); }
};

// Where eight columns of this card's begin in the whole matrix: each of sixteen heads has 256 columns of queries and 256 gates; then come two heads
// of keys, two of values, the four queries and the key of the index, which all cards have.
template <int C = Cards>
__device__ __forceinline__ int source(int rank, int c) {
  using D = Dims<C>;
  constexpr int All = 16 * 2 * Wide;
  const auto of_heads = [&](int c) { return ((C == 1 ? 0 : rank * D::Heads) + c / Wide) * 2 * Wide + c % Wide; };
  if (c < D::Key) return of_heads(c);
  if (c < D::Value) return All + (C == 1 ? 0 : rank / 2 * Wide) + c - D::Key;
  if (c < D::Sign) return All + (C == 1 ? 2 * Wide : (2 + rank / 2) * Wide) + c - D::Value;
  if (c < D::Gate) return All + 4 * Wide + Asks * Narrow + c - D::Sign;
  if (c < D::Ask) return of_heads(c - D::Gate) + Wide;
  return All + 4 * Wide + c - D::Ask;
}

// The projection, and its columns for this card's blocks: a part for every side, then two more for some of them (on one card, 7-8 passes of 160 parts). Without rows that choose, nobody
// asks for the queries of the index; with some, these and the index' keys come first, and between the parts the blocks do what the choice
// takes (`between`): so what the cards tell each other for it is on its way while the memory brings the next part.
constexpr int First = (Asks + 1) * Narrow / 8, All = Columns / 8, Again = (Ask / 8 - Crew) / 2, FarAgain = (All - Crew) / 2;
static_assert(Crew + 2 * Again == Ask / 8 && Again % Sides == 0 && Crew + 2 * FarAgain == All && FarAgain % Sides == 0);
template <int Eights, class Loader = weights::Half, int Carriers = Crew / Sides, int C, class Ask_, class Between>
__device__ __forceinline__ void carry_with(const RoundT<C>& a, typename Loader::Source matrix, Product<Eights>& hall, const NowT<C>& now, int part, bool far, const Ask_& ask, const Between& between) {
  using D = Dims<C>;
  const int t = in_side(), lane = t & 31, warp = t >> 5;
  const auto column_of = [&](int part) {
    if (!far) {
      if constexpr (C == 1 && Loader::Scaled) {
        // K0(32), V0(32), Q0+Q1(256), K1(32), V1(32), Q2+Q3(256), Sign(16), Gate0..3(512)
        if (part < 32) return D::Key + part * 8;
        if (part < 64) return D::Value + (part - 32) * 8;
        if (part < 320) return (part - 64) * 8;
        if (part < 352) return D::Key + Wide + (part - 320) * 8;
        if (part < 384) return D::Value + Wide + (part - 352) * 8;
        if (part < 640) return 2048 + (part - 384) * 8;
      }
      return part * 8;
    }
    if (part < First) return part < First - Narrow / 8 ? D::Ask + part * 8 : D::Sign + part * 8 - Asks * Narrow;
    part -= First;
    return part * 8 < D::Sign ? part * 8 : D::Gate - D::Sign + part * 8;
  };
  const auto then = [&](int part) {
    if constexpr (C == 1) {
      const int step = far ? Crew : Carriers * Sides;
      const int limit = far ? D::All : D::Ask / 8;
      return part + step < limit ? part + step : End;
    } else {
      const int again = far ? FarAgain : Again;
      if (part == Idle) return End;
      if (part < Crew) return part < again ? part + Crew : far ? Idle : End;
      return part < Crew + again ? part + again : End;
    }
  };
  project<Eights, Loader>(mixer::Plain{a.hidden}, a.rows, hall, part, [&](int part) { return Loader::strip(matrix, source<C>(a.rank, column_of(part))); }, then, [] {},
          [&](int, bool more) { if (!more && !far) ask(); },
          [&](int part, const float2(&v)[Eights]) {
            const int column = column_of(part);
            // The columns of the index' queries are cleared by others too, for a launch without them.
            if (t < 2 * Most) *reinterpret_cast<uint4*>(now.old.lines[t / 2] + column + t % 2 * 4) = {};
            else if (t < 4 * Most && column < Asks * Narrow) *reinterpret_cast<uint4*>(now.old.lines[t / 2 - Most] + D::Ask + column + t % 2 * 4) = {};
            else if (t >= 4 * Most && t < 5 * Most && column < D::Values) *reinterpret_cast<uint4*>(now.old.output[t - 4 * Most] + column) = {};
            const bool gates = column >= D::Gate && column < D::Ask;
#pragma unroll
            for (int e = 0; e < Eights; ++e) {
              const int row = e * Rows + warp;
              if (row >= a.rows || lane % 8) continue;
              const float2 x = gates ? make_float2(sigmoid(v[e].x), sigmoid(v[e].y)) : v[e];
              tell(reinterpret_cast<uint2*>(now.own.lines[row] + column) + lane / 8, make_uint2(shown(x.x), shown(x.y)));
            }
          }, between, Loader::scale_of(matrix));
}
template <int Eights, int C, class Ask_, class Between>
__device__ __forceinline__ void carry(const RoundT<C>& a, Product<Eights>& hall, const NowT<C>& now, int part, bool far, const Ask_& ask, const Between& between) {
  carry_with<Eights, weights::Half>(a, a.matrix, hall, now, part, far, ask, between);
}

// A warp's vector of 128 or 256 numbers, four of each 128 a lane, brought to a mean square of 1 and weighed; then its first 64 are turned by the place
// of its word. Whoever needs a word's key works it out with this: so no step is left to the compiler, which could join them in two ways.
template <int Parts>
__device__ __forceinline__ void settle(float4 (&x)[Parts], const half* weights, const float* angles) {
  const int lane = self() & 31;
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < Parts; ++i) sum = fmaf(x[i].x, x[i].x, fmaf(x[i].y, x[i].y, fmaf(x[i].z, x[i].z, fmaf(x[i].w, x[i].w, sum))));
  const float by = rsqrtf(fmaf(warp_sum(sum), 1.f / (Parts * 128), 1e-6f));
#pragma unroll
  for (int i = 0; i < Parts; ++i) {
    const uint2 w = as<uint2>(weights + 128 * i)[lane];
    const float2 low = as_floats(w.x), high = as_floats(w.y);
    x[i] = times(x[i], by);
    x[i] = make_float4(fmaf(x[i].x, low.x, x[i].x), fmaf(x[i].y, low.y, x[i].y), fmaf(x[i].z, high.x, x[i].z), fmaf(x[i].w, high.y, x[i].w));
  }
  const auto other = [](float v) { return __shfl_xor_sync(~0u, v, 8); };
  const float4 pair = make_float4(other(x[0].x), other(x[0].y), other(x[0].z), other(x[0].w));
  if (lane >= 16) return;
  const float4 cosine = as<float4>(angles)[lane % 8], sine = times(as<float4>(angles + 32)[lane % 8], lane < 8 ? -1.f : 1.f);
  const auto turn = [](float x, float y, float c, float s) { const float part = s * y; return fmaf(c, x, part); };
  x[0] = make_float4(turn(x[0].x, pair.x, cosine.x, sine.x), turn(x[0].y, pair.y, cosine.y, sine.y), turn(x[0].z, pair.z, cosine.z, sine.z), turn(x[0].w, pair.w, cosine.w, sine.w));
}
__device__ __forceinline__ uint4 as_words(float4 v) { return make_uint4(__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z), __float_as_uint(v.w)); }
__device__ __forceinline__ uint2 halves(float4 v) { return make_uint2(as_bits(__floats2half2_rn(v.x, v.y)), as_bits(__floats2half2_rn(v.z, v.w))); }

// Columns of a row that the projection gives, for a warp in such parts.
template <int Parts, int C>
__device__ __forceinline__ void hear(const RoundT<C>& a, const float* line, float4 (&x)[Parts]) {
  uint4 got[Parts]{};
  await([&] { return seen_all(got, [&](int i) { return line + 128 * i + 4 * (self() & 31); }); }, a.state);
#pragma unroll
  for (int i = 0; i < Parts; ++i) x[i] = floats(got[i]);
}

// A row's key as the cache gets it: for the block that keeps it, and for those that read it at once.
template <int C>
__device__ __forceinline__ void key_of(const RoundT<C>& a, const NowT<C>& now, const Lines& c, int row, int kv, uint2 (&key)[2]) {
  float4 x[2];
  hear(a, now.own.lines[c.row + row] + Dims<C>::Key + kv * Wide, x);
  settle(x, a.knorm, a.template letter<float>(c.chat, a.angles) + row * 128);
  key[0] = halves(x[0]), key[1] = halves(x[1]);
}
template <int C>
__device__ __forceinline__ void value_of(const RoundT<C>& a, const NowT<C>& now, const Lines& c, int row, int kv, uint2 (&value)[2]) {
  float4 x[2];
  hear(a, now.own.lines[c.row + row] + Dims<C>::Value + kv * Wide, x);
  value[0] = halves(x[0]), value[1] = halves(x[1]);
}

// A warp's raw index key of the word `back` words before a row's: from the projection or, if that word came in an earlier round, from what was kept
// of it.
template <int C>
__device__ __forceinline__ uint2 raw_key(const RoundT<C>& a, const NowT<C>& now, const Lines& c, int row, int back) {
  const int word = c.first + row;
  if (back <= row) {
    float4 x[1];
    hear(a, now.own.lines[c.row + row - back] + Dims<C>::Sign, x);
    return halves(x[0]);
  }
  return back <= word % Group ? as<uint2>(a.past + (a.chats.slot(c.chat) * (Group - 1) + word % Group - back) * Narrow)[self() & 31] : uint2{};
}
// The index' key of the group that ends with a row's word, from the raw ones of its four.
template <int C, class Raw>
__device__ __forceinline__ uint2 index_key(const RoundT<C>& a, const Lines& c, int row, const Raw& raw) {
  float4 x[1]{};
#pragma unroll
  for (int back = Group - 1; back >= 0; --back) {
    const uint2 of = raw(back);
    const float2 low = as_floats(of.x), high = as_floats(of.y);
    x[0] = make_float4(x[0].x + low.x, x[0].y + low.y, x[0].z + high.x, x[0].w + high.y);
  }
  x[0] = times(x[0], .25f);
  settle(x, a.iknorm, a.template letter<float>(c.chat, a.angles) + row * 128 + 64);
  return halves(x[0]);
}

// A block that reads a share of a chat's words for those of its rows that read all of them, or for those that choose. It takes the groups that any of
// these rows reads, in their order, 32 at a time; what a row does not read counts with a weight of 0, which changes no bit of its sums.
//
// Where a warp has another row of an array in each lane, the rows must not begin a multiple of 128 bytes apart: all lanes would ask the same bank of the
// shared memory, one after the other. So these rows have 16 bytes more than they need.
struct Reading {
  static constexpr int Queries = Rows * Heads, Lists = 32, Words = Lists * Group, Own = 3 * Group, Pages = MostPages / FarShares;
  uint4 queries[Wide / 8][Queries];  // turned() at every other place
  float scores[Queries][Words + 4];
  half weights[Queries][Words + 8];  // each by the highest of the share
  float sums[Queries][Wide + 4];
  uint2 own[Own][Wide / 4];  // the keys, then the values of the groups of four that have words of this round
  uint2 taken[Pages];        // which groups of each page are read, a byte a row as in Choice
  uint16_t before[Pages];    // groups of the pages in front
  // Of the 32 groups at a time: where they are in the cache, or -1, -2, -3 for those in `own`; which they are; and which rows read them, a bit each.
  int place[Lists], group[Lists];
  unsigned readers[Lists];
  float high[Queries];
  unsigned long long mass[Queries];
  int counts[2 * Rows], own_too;
};
static_assert(sizeof(Reading) < 95000);
__device__ __forceinline__ unsigned any_row(uint2 taken) {
  const unsigned four = taken.x | taken.y, two = four | four >> 16;
  return (two | two >> 8) & 15;
}
// Which rows read group `which` of a page.
__device__ __forceinline__ unsigned rows_of(uint2 taken, int which) {
  const auto four = [&](unsigned v) { return (v >> which & 0x01010101u) * 0x01020408u >> 24 & 15; };
  return four(taken.x) | four(taken.y) << 4;
}
// A line for the second cache. A prefetch brings half of one: MEASURED on a V100.
__device__ __forceinline__ void ask_for(const half* line) {
  asm volatile("prefetch.global.L2 [%0];" :: "l"(line));
  asm volatile("prefetch.global.L2 [%0];" :: "l"(line + 32));
}

// `part`: of the chat's, first those for the rows that read all; `group`: which four-head Q group (0 on four cards, 0..3 on one card); `told`: where the chat's pages begin in what the cards have told of the choice.
template <int C, class Ask_>
__device__ __forceinline__ void read(const RoundT<C>& a, Reading& in, const NowT<C>& now, const Lines& c, int part, int group, int told, const Ask_& ask) {
  const int t = self(), lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  constexpr int Lists = Reading::Lists, Threads = 256 * Sides;
  const int kv = C == 1 ? group / 2 : 0, h0 = C == 1 ? group * Heads : 0;
  const bool far = part >= c.near_shares();
  const int share = far ? part - c.near_shares() : part, every = far ? FarShares : Shares;
  const int from = far ? c.near() : 0, rows = far ? c.rows - from : c.near(), queries = rows * Heads, eights = (queries + 7) / 8;
  const int last = c.first + from + rows - 1, pages = (last / Leaf + every - share) / every;  // of this share
  const auto cached = [&](int word) { return a.template letter<int>(c.chat, a.table)[word / Leaf] * Leaf + word % Leaf; };
  // What the cache has of a share of a short chat is asked for now, a line a thread, and is in the second cache when the queries are there: behind the
  // weights that all others are reading by then it would come 6 us later. To take it from there right now would be no better: the questions for
  // the queries would stand behind it.
  if (const int leaf = share + every * (t / 128); !far && leaf * Leaf < c.first)
    ask_for(a.kv_at(t / 64 % 2 ? a.values : a.keys, cached(leaf * Leaf) + (t % 64) / 4, kv) + (t % 4) * 64);
  // Which groups of its pages are read, and how many stand in front of each page's.
  int groups = 0;
#pragma unroll 1
  for (int first = 0; first < pages; first += Threads) {
    const int own = first + t, page = share + every * own;
    uint2 taken{};
    if (far) {
      uint2* const word = a.choice(a.rank).pages[C == 1 ? now.choice : 0] + told + page;
      await([&] { return own >= pages || there(taken = look2(word)); }, a.state);
      if constexpr (C == 4) {
        if (own < pages) *word = {};
      }
    } else if (own < pages) {
      const auto four = [&](int row) {
        unsigned all = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
          if (row + i < rows) all |= ((1u << min(4, max(0, (c.first + row + i - page * Leaf + Group) / Group))) - 1u) << 8 * i;
        return all;
      };
      taken = make_uint2(four(0), four(4));
    }
    const int many = __popc(any_row(taken));
    int sum = many;
#pragma unroll
    for (int far = 1; far < 32; far *= 2) {
      const int more = __shfl_up_sync(~0u, sum, far);
      if (lane >= far) sum += more;
    }
    if (lane == 31) in.counts[warp] = sum;
    __syncthreads();
    int before = groups + sum - many;
#pragma unroll
    for (int i = 0; i < 2 * Rows; ++i) {
      const int n = in.counts[i];
      groups += n, before += i < warp ? n : 0;
    }
    if (own < pages) in.taken[own] = taken, in.before[own] = uint16_t(before);
    __syncthreads();
  }
  if (t < Reading::Queries) in.high[t] = -CUDART_INF_F, in.mass[t] = 0;
  // Two heads of a row a warp, four numbers of each 128 a lane.
  first_sign(now.own.lines[c.row + from + share % rows] + h0 * Wide + share % 32 * 32);
  const int row = warp % Rows;
  if (row < rows) {
#pragma unroll 1
    for (int i = 0; i < 2; ++i) {
      const int head = warp / Rows * 2 + i;
      float4 x[2];
      hear(a, now.own.lines[c.row + from + row] + (h0 + head) * Wide, x);
      settle(x, a.qnorm, a.template letter<float>(c.chat, a.angles) + (from + row) * 128);
#pragma unroll
      for (int k = 0; k < 2; ++k) reinterpret_cast<uint2*>(&in.queries[lane / 2 + 16 * k][turned(row * Heads + head, lane / 2)])[lane % 2] = halves(x[k]);
    }
  }
  // The round's own words; in front of them what the cache has of their first group, and behind them nothing.
  const auto own_words = [&](bool value) {
    const int before = c.first % Group, word = warp - before;  // of the round
    if (warp >= Reading::Own) return;
    uint2 x[2]{};
    if (word < 0 || word < c.rows && a.template letter<int>(c.chat, a.places)[word] == -1) {  // the cache has this word already, and what it has there counts
      const uint2* const there = as<uint2>(a.kv_at(value ? a.values : a.keys, cached(c.first + word), kv));
      x[0] = there[lane], x[1] = there[32 + lane];
    } else if (word < c.rows) {
      if (value) value_of(a, now, c, word, kv, x);
      else key_of(a, now, c, word, kv, x);
    }
    in.own[warp][lane] = x[0], in.own[warp][32 + lane] = x[1];
  };
  // With more than 32 groups all are looked at twice: a weight wants the highest score of all. Mostly there are fewer.
  const int turns = (groups + Lists - 1) / Lists;
#pragma unroll 1
  for (int turn = turns > 1 ? -turns : 0; turn < turns; ++turn) {
    const int begin = (turn < 0 ? turn + turns : turn) * Lists, many = min(groups - begin, Lists);
    if (!t) in.own_too = 0;
    __syncthreads();
#pragma unroll 1
    for (int own = t; own < pages; own += Threads) {
      const uint2 taken = in.taken[own];
      const unsigned any = any_row(taken);
      const int before = in.before[own] - begin;
#pragma unroll
      for (int i = 0; i < Fours; ++i) {
        const int at = before + __popc(any & ((1u << i) - 1u)), group_id = (share + every * own) * Fours + i, late = group_id - c.first / Group;
        if (!(any >> i & 1) || at < 0 || at >= Lists) continue;
        in.group[at] = group_id, in.readers[at] = rows_of(taken, i), in.place[at] = late < 0 ? cached(group_id * Group) : -1 - late;
        if (late >= 0) in.own_too = 1;
      }
    }
    __syncthreads();
    const bool own = in.own_too;
    if (own) own_words(false);
    __syncthreads();
    if (turn == turns - 1) ask();
    const auto word_at = [&](int list, int offset, bool value) {
      const int place = in.place[min(list, many - 1)];
      return place < 0 ? as<half>(in.own[(-1 - place) * Group + offset]) : a.kv_at(value ? a.values : a.keys, place + offset, kv);
    };
    // Eight words of keys a warp, a group of lanes every fourth eight of their columns.
    if (2 * warp < many) {
      constexpr int Quarter = Wide / 8 / 4;
      const uint4* const from = as<uint4>(word_at(2 * warp + seat.line / Group, seat.line % Group, false)) + seat.group;
      uint4 key[Quarter];
#pragma unroll
      for (int i = 0; i < Quarter; ++i) key[i] = from[4 * i];
#pragma unroll 1
      for (int e = 0; e < Reading::Queries / 8; ++e) {
        if (e >= eights) break;
        Tile sum;
        sum.clear();
#pragma unroll
        for (int i = 0; i < Quarter; ++i) eight(sum, in.queries[seat.group + 4 * i][e * 8 + turned(seat.line, seat.group)], key[i]);
        add_groups(sum);
        if (!(lane & 12)) {
          float2* const upper = reinterpret_cast<float2*>(in.scores[e * 8 + seat.row] + warp * 8) + (lane & 2) / 2;
          float2* const lower = upper + sizeof(in.scores[0]) / 4;  // two rows of pairs
          upper[0] = make_float2(sum.v0, sum.v1), upper[2] = make_float2(sum.v4, sum.v5);
          lower[0] = make_float2(sum.v2, sum.v3), lower[2] = make_float2(sum.v6, sum.v7);
        }
        __syncwarp();  // the tensor cores want the whole warp
      }
    }
    __syncthreads();
    // A query a warp with all words, a group of four a lane.
#pragma unroll
    for (int query = warp; query < Reading::Queries; query += 2 * Rows) {
      if (query >= queries) break;
      const int row = from + query / Heads, seen = lane < many && in.readers[lane] >> row & 1 ? c.first + row - in.group[lane] * Group : -1;  // of the four words those up to this one
      const float4 v = as<float4>(in.scores[query])[lane];
      const auto of = [&](int i, float v) { return i <= seen ? v * (1.f / 16) : -CUDART_INF_F; };
      const float4 score = make_float4(of(0, v.x), of(1, v.y), of(2, v.z), of(3, v.w));
      const float high = fmaxf(in.high[query], warp_max(fmaxf(fmaxf(score.x, score.y), fmaxf(score.z, score.w))));
      const auto by = [&](float v) { return v == -CUDART_INF_F ? 0.f : expf(v - high); };
      const uint2 weight = halves(make_float4(by(score.x), by(score.y), by(score.z), by(score.w)));
      reinterpret_cast<uint2*>(in.weights[query])[lane] = weight;
      // A half that is no larger than 1 is a whole number of times 2^-24: so these are added without an error, in any order.
      const float2 low = as_floats(weight.x), rest = as_floats(weight.y);
      unsigned mass = unsigned(low.x * 0x1p24f) + unsigned(low.y * 0x1p24f) + unsigned(rest.x * 0x1p24f) + unsigned(rest.y * 0x1p24f);
#pragma unroll
      for (int far = 1; far < 32; far *= 2) mass += __shfl_xor_sync(~0u, mass, far);
      if (!lane) in.high[query] = high, in.mass[query] += turn < 0 ? 0 : mass;
    }
    if (turn < 0) continue;
    if (own) own_words(true);  // these come later, and nobody has waited for them before
    __syncthreads();
    // Four words a step with all queries, sixteen columns a warp: two groups of lanes have eight each for eight queries, the other two for the next
    // eight. A lane has four of them of one word. The sums go on from eight steps to the next eight. Behind the last group stands this one again,
    // which then has no weight.
    constexpr int Ahead = 8, Each = Wide / (2 * Rows);
#pragma unroll 1
    for (int first = 0; first < many; first += Ahead) {
      const int column = warp * Each + seat.group % 2 * 8;
      uint2 value[Ahead];
#pragma unroll
      for (int i = 0; i < Ahead; ++i) value[i] = as<uint2>(word_at(first + i, seat.line % Group, true) + column)[seat.line / Group];
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        if (2 * pair >= eights) break;
        const int e = 2 * pair + seat.group / 2;
        float2* const upper = reinterpret_cast<float2*>(in.sums[e * 8 + seat.row] + column) + (lane & 2) / 2;
        float2* const lower = upper + sizeof(in.sums[0]) / 4;  // two rows of pairs
        Tile sum;
        sum.clear();
        if (begin + first) sum = {upper[0].x, upper[0].y, lower[0].x, lower[0].y, upper[2].x, upper[2].y, lower[2].x, lower[2].y};
#pragma unroll
        for (int i = 0; i < Ahead; ++i) sum.add_row_row(as<uint2>(in.weights[e * 8 + seat.line])[first + i], value[i]);
        upper[0] = make_float2(sum.v0, sum.v1), upper[2] = make_float2(sum.v4, sum.v5);
        lower[0] = make_float2(sum.v2, sum.v3), lower[2] = make_float2(sum.v6, sum.v7);
      }
    }
    __syncthreads();
  }
  if (!turns) ask();
#pragma unroll
  for (int i = t; i < Reading::Queries * Wide / 4; i += Threads) {
    const int query = i / (Wide / 4), quad = i % (Wide / 4), row = from + query / Heads;
    if (query >= queries || share >= Lines::shares_at(c.first + row)) continue;
    const float4 x = turns ? as<float4>(in.sums[query])[quad] : float4{};
    tell(now.found.sums[c.row + row][h0 + query % Heads][share] + quad * 4, shown(as_words(x)));
  }
  // Last, as the sign for whoever gathers.
  if (t < queries && share < Lines::shares_at(c.first + from + t / Heads))
    tell(reinterpret_cast<uint2*>(&now.found.about[c.row + from + t / Heads][h0 + t % Heads][share]), make_uint2(shown(in.high[t]), shown(float(in.mass[t]) * 0x1p-24f)));
}

// A head of a row for a side, whose word is at `place` in its chat: what the shares have found, each by its highest score, and the gate. A lane has four
// columns and two warps have all of them, so that a look asks for whole lines; four such pairs have a quarter of the shares each, 32 at a time.
struct Gathering {
  float4 values[4][Wide / 4];
  uint2 out[Wide / 4];
};
template <int C, class Ask_>
__device__ __forceinline__ void gather(const RoundT<C>& a, Gathering& room, const NowT<C>& now, int row, int head, int place, const Ask_& ask) {
  using D = Dims<C>;
  const int t = in_side(), lane = t & 31, warp = t >> 5, shares = Lines::shares_at(place), quad = warp % 2 * 32 + lane;
  constexpr int Each = Shares / 4;
  float(*const sums)[Wide] = now.found.sums[row][head];
  float2* const about = now.found.about[row][head];
  first_sign(about + (row * D::Heads + head) % shares);
  uint2 what[2]{};
  uint4 open{};
  float by[2], scale = 0.f;
  float4 sum{};
#pragma unroll 1
  for (int turn = 0; turn < 2; ++turn) {
    const int first = turn * Shares + warp / 2 * Each;
    if (turn * Shares >= shares) break;
    // The gates are asked for at once: behind the words that clear the sums they would come 2 us later. So these go last.
    uint4 got[Each]{};
    await([&] {
      bool all = seen_all(got, [&](int i) { return first + i < shares ? sums[first + i] + 4 * quad : nullptr; });
      if (turn) return all;
#pragma unroll
      for (int i = 0; i < 2; ++i)
        if (i * Shares + lane < shares && !there(what[i])) what[i] = look2(about + i * Shares + lane), all = all && there(what[i]);
      if (warp < 2 && !there(open)) open = look4(now.own.lines[row] + D::Gate + head * Wide + 4 * quad), all = all && there(open);
      return all;
    }, a.state);
    if (!turn) {
      const auto high = [&](int i) { return i * Shares + lane < shares ? __uint_as_float(what[i].x) : -CUDART_INF_F; };
      const float highest = warp_max(fmaxf(high(0), high(1)));
#pragma unroll
      for (int i = 0; i < 2; ++i) by[i] = i * Shares + lane < shares ? expf(high(i) - highest) : 0.f;
      scale = 1.f / warp_sum(fmaf(by[0], __uint_as_float(what[0].y), by[1] * __uint_as_float(what[1].y)));
    }
    const float own = turn ? by[1] : by[0];
#pragma unroll
    for (int i = 0; i < Each; ++i) {
      const float weight = __shfl_sync(~0u, own, warp / 2 * Each + i);
      const float4 v = floats(got[i]);
      sum = make_float4(fmaf(weight, v.x, sum.x), fmaf(weight, v.y, sum.y), fmaf(weight, v.z, sum.z), fmaf(weight, v.w, sum.w));
    }
  }
  room.values[warp / 2][quad] = sum;
  __syncthreads();
  ask();
  if (warp < 2) {
    const float4 gate = times(floats(open), scale), p = room.values[0][quad], q = room.values[1][quad], r = room.values[2][quad], s = room.values[3][quad];
    const auto all = [](float p, float q, float r, float s, float by) { return ((p + q) + (r + s)) * by; };
    room.out[quad] = halves(make_float4(all(p.x, q.x, r.x, s.x, gate.x), all(p.y, q.y, r.y, s.y, gate.y), all(p.z, q.z, r.z, s.z, gate.z), all(p.w, q.w, r.w, s.w, gate.w)));
    __syncwarp();
    if (lane < 16) tell(now.own.output[row] + head * Wide + (warp * 16 + lane) * 8, shown(as<uint4>(room.out)[warp * 16 + lane]));
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2 * Each; ++i) {
    const int own = i / Each * Shares + warp / 2 * Each + i % Each;
    if (own < shares) *reinterpret_cast<uint4*>(sums[own] + 4 * quad) = {};
  }
  if (t < shares) about[t] = {};
}

// A row's key and value into the cache; what of its group of four is not whole yet, for the next round; and the index' key, if it is.
// On one card (C == 1), warps 6 and 7 write the second KV head (K1 and V1) in parallel with warps 0..5.
struct Keeping {
  uint2 raw[Group][32];  // the raw index keys of the last four words, this row's first
};
template <int C>
__device__ __forceinline__ void keep(const RoundT<C>& a, Keeping& room, const NowT<C>& now, const Lines& c, int row) {
  const int t = in_side(), lane = t & 31, warp = t >> 5, word = c.first + row, open = (word + 1) % Group;
  const bool mine = row < c.rows;
  const int place = mine ? a.template letter<int>(c.chat, a.places)[row] : -1;  // -1: the cache has it and keeps it; -2: a round that only warms up
  if (mine && (warp < 2 || (C == 1 && warp >= 2 + Group))) {
    const int kv = warp >= 2 + Group ? 1 : 0, is_v = warp & 1;
    uint2 x[2];
    if (is_v) value_of(a, now, c, row, kv, x);
    else key_of(a, now, c, row, kv, x);
    if (place >= 0) {
      uint2* const to = reinterpret_cast<uint2*>(a.kv_at(is_v ? a.values : a.keys, place, kv));
      to[lane] = x[0], to[32 + lane] = x[1];
    }
  } else if (mine && warp < 2 + Group) {
    room.raw[warp - 2][lane] = raw_key(a, now, c, row, warp - 2);
  }
  __syncthreads();
  if (!mine) return;
  if (warp < Group - 1) {
    uint2* const to = reinterpret_cast<uint2*>(a.history + ((a.chats.slot(c.chat) * Rows + row) * (Group - 1) + warp) * Narrow);
    to[lane] = warp < open && place != -2 ? room.raw[open - 1 - warp][lane] : uint2{};
  } else if (warp == Group - 1 && !open && place >= 0) {
    reinterpret_cast<uint2*>(a.index + size_t(place / Group) * Narrow)[lane] = index_key(a, c, row, [&](int back) { return room.raw[back][lane]; });
  }
}

}  // namespace honeypot::qwen::heads
