// SPDX-License-Identifier: Apache-2.0
// The mixer of the four residual streams over four cards: each has a quarter of the narrow side and of the channels, so it reads 2 MB of weights
// and not 8.5. `Eights`: it takes up to eight rows, or up to sixteen, which cost one more product and no more weights.
//
// Three kinds of parts, a block or a side of one each. None waits for all of the others, and no count of blocks stands between one kind and the next: what a
// block wants says itself that it is there (qwen_letters.cuh), also what other blocks of this card write.
//   down   64: 128 columns of one stream. Adds what the four cards sent, multiplies with this card's 64 lines of `down`
//   inner  four a row: 16 of these lines. Adds up the 64 parts, knows each stream's size by then, and tells all cards
//   up     64: eight of this card's channels in all four streams. Takes the narrow side from all cards, multiplies with `up`, weighs the
//          streams with it, tells all cards and writes down what they tell
// `out`, the last matrix of a half layer, belongs in front: the blocks of the third kind have time for it.
//
// The size of a stream is only known when all its columns have been seen, and the halves that go into the tensor cores must be near 1. So
// each block of the first kind brings its columns near 1 with a power of two of its own, takes that back from the product, and the third
// number, the true one, comes in when the parts are added. No bit is lost by that, and a step from card to card is saved.
#pragma once
#include "../common/count.cuh"
#include "qwen_letters.cuh"
#include "qwen_tiles.cuh"

namespace honeypot::qwen::mixer {

constexpr int Streams = 4, Inner = 256, Own = Inner / Cards, Channels = Hidden / Cards;
constexpr int Downs = 64, Columns = Streams * Hidden / Downs, Quarters = 4, Ups = Channels / 8;
static_assert(Columns == 128 && Ups == 64);

// Between this card's own blocks; all 0 between two launches but for `size`, which has a page for each turn as the letters have.
struct Sheet {
  uint4 parts[Most][Quarters][4 * Downs];  // 16 lines of each block's product
  float2 about[Most][Quarters][Downs];     // the squares of its columns, and its part of a gain
};
struct Work {
  Sheet sheets[2];               // the second only for walks: a turn of theirs begins to write while the one before may still clear
  float size[3][Most][Streams];  // what a stream is multiplied with
  unsigned ready[3], spare[13];  // how many parts of the first kind are done in each turn
};
static_assert(sizeof(Work) == 590656);

template <int Eights>
struct alignas(256) Hall {  // Turned pieces and the two halves of a row differ by known low address bits.
  Piece sums[32 * Eights];
  union {
    uint4 in[Rows * Eights][Columns / 8];  // these two as turned_place() has them
    uint4 inner[Rows * Eights][Inner / 8];
    half hidden[Rows * Eights][8];
    struct {
      uint4 lines[Streams][16][4];
      float2 about[16][Streams];
      float sums[16][Streams], size[Streams], gain[Streams];
      half out[16];
    } row;
  };
};

// What a mixer takes and gives as a launch's last part. As the last part of a turn of a walk: qwen_walk.cuh, which has its own answers to the questions below.
struct Round {
  int rank, rows, incoming;
  void* state;
  Post *zero, *one, *two, *three;
  float* wide;
  const half *norm, *down, *up, *inject;  // inject: maybe none
  half* hidden;
  float* gains;
  Work* work;

  __host__ __device__ __forceinline__ Post* at(int card) const { return card < 2 ? (card ? one : zero) : (card == 2 ? two : three); }
  __device__ __forceinline__ Post& own() const { return *at(rank); }

  __device__ __forceinline__ unsigned page() const { return look(&own().page); }
  __device__ __forceinline__ Sheet& sheet() const { return work->sheets[0]; }
  __device__ __forceinline__ void await_streams() const {}                                                   // before they are read
  __device__ __forceinline__ float gain(int row, int stream) const { return gains[row * Streams + stream]; }  // of what comes in
  __device__ __forceinline__ bool ends() const { return true; }                                              // rows and gains are wanted as numbers, not only as letters
  __device__ __forceinline__ half* tap() const { return nullptr; }                                           // the rows are wanted here as well, `Tapped` halves from one to the next

  // Something that the streams get besides the sums, before the mixer takes them (qwen_lexed.cuh): a part of the first kind has it for its columns, `v` of a lane's four.
  static constexpr bool Renews = false;
  template <int Eights>
  __device__ __forceinline__ void renew(int stream, int first, float4 (&v)[Eights]) const {}
  __device__ __forceinline__ void keep(int stream, int first) const {}    // when that part has said all that others wait for
  __device__ __forceinline__ void clear_behind(int number) const {}       // of a part of the third kind, when all of the first are done
};
constexpr int Tapped = 5 * Hidden;

template <class T, class U>
__device__ __forceinline__ const T* as(const U* p) {
  return reinterpret_cast<const T*>(p);
}

// The rows that a half layer takes, one behind the other in this card's memory, eight places in a word. In a walk they come another way (qwen_walk.cuh).
struct Plain {
  const half* rows;
  static constexpr bool Waits = false;
  __device__ __forceinline__ const uint4* at(int row, int eight) const { return as<uint4>(rows) + row * (Hidden / 8) + eight; }
  __device__ __forceinline__ void sign(int) const {}
  template <int N, class At>
  __device__ __forceinline__ void bring(uint4 (&got)[N], const At& at) const {
#pragma unroll
    for (int i = 0; i < N; ++i) got[i] = *at(i);
  }
  // Of one row the words `first`, `first` + Step and so on; `first` is less than Step.
  template <int Step, int N>
  __device__ __forceinline__ void every(uint4 (&got)[N], int row, int first) const {
    const uint4* const from = at(row, first);
#pragma unroll
    for (int i = 0; i < N; ++i) got[i] = from[i * Step];
  }
};

// What 32 columns of a half layer's last matrix come to on this card, part `number` of them, for all four cards: `own` has them for all rows. A warp a card, four lanes a row.
template <class Round>
__device__ __forceinline__ void send(const Round& a, unsigned page, int number, const half (*own)[Told], int warp) {
  const int lane = self() & 31, card = warp % Cards, row = warp / Cards * Rows + lane / 4, place = lane % 4 * 8;
  if (row < a.rows) tell(a.at(card)->pages[page].from[a.rank].sums[number][row] + place, shown(*as<uint4>(own[row] + place)));
}

// What the four cards say that a half layer adds to four places of a row's stream, by its gain and on top of `v`. `from`: where the first card's words for them stand.
template <class Round>
__device__ __forceinline__ float4 added(const Round& a, const half* from, float by, float4 v) {
  uint2 got[Cards];
  await([&] {
#pragma unroll
    for (int k = 0; k < Cards; ++k) got[k] = look2(from + k * (sizeof(Letter) / sizeof(half)));
    return there(got[0]) && there(got[1]) && there(got[2]) && there(got[3]);
  }, a.state);
  const auto total = [&](auto word) {
    const float2 p = as_floats(word(got[0])), q = as_floats(word(got[1])), r = as_floats(word(got[2])), s = as_floats(word(got[3]));
    return make_float2((p.x + q.x) + (r.x + s.x), (p.y + q.y) + (r.y + s.y));
  };
  const float2 front = total([](uint2 g) { return g.x; }), rest = total([](uint2 g) { return g.y; });
  return make_float4(fmaf(by, front.x, v.x), fmaf(by, front.y, v.y), fmaf(by, rest.x, v.z), fmaf(by, rest.y, v.w));
}

// A single use, in the index projection.
template <class Round>
__device__ __forceinline__ float4 added(const Round& a, const Page& page, int row, int stream, int first, float4 v) {
  const int lane = self() & 31;
  return added(a, page.from[0].sums[(first + 4 * lane) / Told][row] + 4 * lane % Told, a.gain(row, stream), v);
}

// Always 0, which the compiler does not know: what is asked for behind it goes out when the answer `v` is there.
__device__ __forceinline__ int after(unsigned v) {
  int none;
  asm volatile("popc.b32 %0, %1;\n\tshr.u32 %0, %0, 6;" : "=&r"(none) : "r"(v));
  return none;
}

// Every part calls `ask` once, when its weights have come and little is left to do: then its block asks which part is next. Not before: a
// number that a busy block holds is work that no free block can take.

// 32 columns of the last matrix of a half layer of heads: this card has a quarter of its places. `seen` waits for the rows that the matrix takes, once this block's
// weights are on their way, and says where a group of lanes finds every fourth place of a half of a row's.
constexpr int Outs = Hidden / Told, Seen = 4096 / Cards;
template <int Eights>
struct Outcome {
  Piece sums[32 * Eights];
  half own[Rows * Eights][Told];
};
template <int Eights, class Round, class From, class Ask>
__device__ __forceinline__ void out(const Round& a, Outcome<Eights>& hall, int number, const half* matrix, const From& seen, const Ask& ask) {
  auto& sums = hall.sums;
  const int t = in_side(), lane = t & 31, warp = t >> 5;
  constexpr int Steps = Seen / 8 / 8;
  const Seat seat(lane);
  // Two warps for eight columns, each half of the places; a group of lanes every fourth eight of them.
  const uint4* w = as<uint4>(matrix + size_t(number * 32 + warp / 2 * 8 + seat.line) * 4096 + a.rank * Seen + warp % 2 * (Seen / 2)) + seat.group;
  // All of its weights before its rows are there, but four loads at a time: others wait for small answers behind them.
  const unsigned page = a.page();
  uint4 weights[Steps];
#pragma unroll
  for (int i = 0; i < Steps; ++i) weights[i] = __ldcs(w + 4 * i + (i < 4 ? 0 : after(weights[i - 4].x)));
  const auto rows = seen();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = min(e * Rows + seat.line, a.rows - 1);
    const auto x = rows(row, warp % 2, seat.group);
    Tile sum;
    sum.clear();
#pragma unroll
    for (int i = 0; i < Steps; ++i) eight(sum, x[i], weights[i]);
    put_piece(sums + e * 32, warp * 4 + seat.group, sum);
  }
  __syncthreads();
  ask();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const float2 pair = all_of<8>(sums + e * 32, lane / 8 * 8, warp, lane % 8 / 2);
    hall.own[e * Rows + warp][lane] = __float2half_rn(lane % 2 ? pair.y : pair.x);
  }
  __syncthreads();
  send(a, page, number, hall.own, warp);
}

// From here on everything waits for the slowest part of a kind: what a part does between the last word that it waits for and its own is therefore kept short (qwen_tiles.cuh, spot).
template <int Eights, class Round, class Ask>
__device__ __forceinline__ void down(const Round& a, Hall<Eights>& hall, int number, const Ask& ask) {
  const int t = in_side(), lane = t & 31, warp = t >> 5, stream = number / 16, first = number % 16 * Columns, at = stream * Hidden + first;
  const Seat seat(lane);
  // A warp has eight lines, a group of its lanes every fourth eight of the columns: so a load takes 64 bytes of each line.
  const uint4* w = as<uint4>(a.down + size_t(a.rank * Own + warp * 8 + seat.line) * (Streams * Hidden) + at) + seat.group;
  uint4 weights[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) weights[i] = __ldcs(w + 4 * i);
  const Page& page = a.own().pages[a.page()];
  a.await_streams();
  float4* const wide = set(reinterpret_cast<float4*>(a.wide + (warp * Streams + stream) * Hidden + first) + lane);
  constexpr int Eight = Rows * Streams * Hidden / 4;  // from a row to the one eight behind it
  float4 v[Eights]{};  // here and wherever a number has its value only under a condition: without one from the start it would keep its register through all of a walk
#pragma unroll
  for (int e = 0; e < Eights; ++e)
    if (e * Rows + warp < a.rows) v[e] = __ldcg(wide + e * Eight);
  const uint2 norm = as<uint2>(a.norm + at)[lane], to_gain = a.inject ? as<uint2>(a.inject + size_t(a.rank) * (Streams * Hidden) + at)[lane] : uint2{};
  // All that does not hang on the sums.
  float by[Eights]{};
#pragma unroll
  for (int e = 0; e < Eights; ++e)
    if (a.incoming && e * Rows + warp < a.rows) by[e] = here(a.gain(e * Rows + warp, stream));
  const auto lifted = [](float2 p, float2 q) { return make_float4(here(p.x + 1.f), here(p.y + 1.f), here(q.x + 1.f), here(q.y + 1.f)); };
  const float4 lift = lifted(as_floats(norm.x), as_floats(norm.y));
  const float4 into = make_float4(here(as_floats(to_gain.x).x), here(as_floats(to_gain.x).y), here(as_floats(to_gain.y).x), here(as_floats(to_gain.y).y));
  const half* const told = set(page.from[0].sums[(first + 4 * lane) / Told][warp] + 4 * lane % Told);
  const int in = spot(reinterpret_cast<uint2*>(hall.in[warp] + turned_place(lane / 2, warp)) + lane % 2);  // the turn of a row is that of the one eight behind it
  int even[Eights], odd[Eights];
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = min(e * Rows + seat.line, a.rows - 1);
    even[e] = spot(Fourths(hall.in[row], row, seat.group).even), odd[e] = here(even[e] ^ 64);
  }
  const Four piece(hall.sums, warp * 4 + seat.group);
  const Added<4> lines(hall.sums, lane / 4 * 4, warp, lane % 4);  // two lines a thread. The next kind reads sixteen lines of one row from all blocks
  Sheet& sheet = a.sheet();
  uint2* const parts = set(reinterpret_cast<uint2*>(sheet.parts[warp][lane / 8] + 4 * number) + lane % 8);
  float2* const about = set(&sheet.about[warp][lane % Quarters][number]);
  if (a.incoming) first_sign(page.from[number % Cards].sums[first / Told + number / 16 % (Columns / Told)][number / Cards % a.rows]);
  if (Round::Renews) {
#pragma unroll
    for (int e = 0; e < Eights; ++e)
      if (e * Rows + warp < a.rows) v[e] = added(a, told + e * Rows * Told, by[e], v[e]);
    a.renew(stream, first, v);
  }
  float back[Eights], squares[Eights], gain[Eights];
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    back[e] = squares[e] = gain[e] = 0.f;
    if (e * Rows + warp >= a.rows) continue;
    if (a.incoming && !Round::Renews) v[e] = added(a, told + e * Rows * Told, by[e], v[e]);
    squares[e] = warp_sum(dot(v[e], v[e]));
    const int power = (int(__float_as_uint(squares[e]) >> 23) - 127 - 7) >> 1;  // two to it: about the root of their mean
    const float near = __uint_as_float(unsigned(127 - power) << 23);
    back[e] = __uint_as_float(unsigned(127 + power) << 23);
    const half2 x = __floats2half2_rn(v[e].x * near * lift.x, v[e].y * near * lift.y), y = __floats2half2_rn(v[e].z * near * lift.z, v[e].w * near * lift.w);
    at_spot<uint2>(in + e * Rows * int(sizeof(hall.in[0]))) = make_uint2(as_bits(x), as_bits(y));
    const float2 p = __half22float2(x), q = __half22float2(y);
    gain[e] = warp_sum(dot(make_float4(p.x, p.y, q.x, q.y), into)) * back[e];
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    Tile sum;
    sum.clear();
#pragma unroll
    for (int i = 0; i < 4; ++i) eight(sum, at_spot<uint4>((i & 1 ? odd : even)[e] + 4 * (i & ~1) * 16), weights[i]);
    piece.put(sum, e * 32);
  }
  __syncthreads();
  ask();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    if (e * Rows + warp >= a.rows) continue;
    const float2 y = lines.sum(e * 32);
    tell(parts + e * Rows * (sizeof(sheet.parts[0]) / sizeof(uint2)), make_uint2(shown(y.x * back[e]), shown(y.y * back[e])));
    if (lane < Quarters) tell(about + e * Rows * (sizeof(sheet.about[0]) / sizeof(float2)), make_uint2(shown(squares[e]), shown(gain[e])));
    if (a.incoming) wide[e * Eight] = v[e];
  }
  __syncthreads();
  if (!t) add_after(&a.work->ready[a.page()]);
  a.keep(stream, first);
}

// The sum of sixteen numbers in the order of a tree: every part of a stream comes in after four additions.
template <class T>
__device__ __forceinline__ float tree(const float2 (&v)[16], const T& of) {
  const auto eight = [&](int i) { return ((of(v[i]) + of(v[i + 1])) + (of(v[i + 2]) + of(v[i + 3]))) + ((of(v[i + 4]) + of(v[i + 5])) + (of(v[i + 6]) + of(v[i + 7]))); };
  return eight(0) + eight(8);
}

template <int Eights, class Round, class Ask>
__device__ __forceinline__ void inner(const Round& a, Hall<Eights>& hall, int row, int quarter, const Ask& ask) {
  const int t = in_side(), lane = t & 31, warp = t >> 5, part = t / 4 % 16, whose = t / 64;
  auto& in = hall.row;
  const unsigned number = a.page();
  Sheet& sheet = a.sheet();
  uint4* const parts = set(sheet.parts[row][quarter] + t);
  float2* const abouts = set(sheet.about[row][quarter] + t / 4);
  // A thread puts four lines of a part into the hall. Then two warps add up the sixteen parts of a stream, a line of a stream each lane, and four lanes of a third one what the parts know of the
  // streams' sizes and gains. Two streams lie turned so that those who add do not meet in a bank.
  const int line_at = spot(in.lines[whose][part ^ (whose & 1)] + t % 4), about_at = spot(&in.about[part][whose]);
  const int stream = warp % 2 * 2 + lane / 16, line = lane % 16;
  const int even = spot(reinterpret_cast<const float*>(in.lines[stream][stream & 1]) + line), odd = spot(reinterpret_cast<const float*>(in.lines[stream][1 - (stream & 1)]) + line);
  const int of_parts = spot(&in.about[0][lane % Streams]), sum_at = spot(&in.sums[line][stream]);
  uint4* const told = set(reinterpret_cast<uint4*>(a.at(lane / 2 % Cards)->pages[number].from[a.rank].inner[row] + quarter * 16 + lane % 2 * 8));
  float* const gains = a.inject ? set(&a.at(lane % Cards)->pages[number].from[a.rank].gains[row]) : nullptr;
  float* const sizes = set(&a.work->size[number][row][lane % Streams]);
  uint4 four;
  uint2 about;
  first_sign(sheet.about[row][quarter] + (row * Quarters + quarter) % Downs);
  await([&] {
    four = look4(parts), about = look2(abouts);
    return there(four) && there(about);
  }, a.state);
  at_spot<uint4>(line_at) = four;
  if (t % 4 == 0) at_spot<uint2>(about_at) = about;
  __syncthreads();
  ask();
  if (warp < 2) {
    float2 v[16]{};
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i].x = at_spot<float>((i & 1 ? odd : even) + (i & ~1) * 64);
    at_spot<float>(sum_at) = tree(v, [](float2 f) { return f.x; });
  } else if (warp == 2 && lane < Streams) {
    float2 v[16]{};
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = at_spot<float2>(of_parts + i * int(sizeof(in.about[0])));
    in.size[lane] = rsqrtf(tree(v, [](float2 f) { return f.x; }) / Hidden + 1e-6f), in.gain[lane] = tree(v, [](float2 f) { return f.y; });
  }
  __syncthreads();
  if (!warp) {
    const auto over_streams = [&](float4 of) {
      const float4 size = *reinterpret_cast<const float4*>(in.size);
      return fmaf(size.w, of.w, fmaf(size.z, of.z, fmaf(size.y, of.y, fmaf(size.x, of.x, 0.f))));
    };
    if (lane < 16) {
      const float y = .25f * over_streams(*reinterpret_cast<const float4*>(in.sums[lane]));
      in.out[lane] = __float2half_rn(y / (1.f + expf(-y)));
    }
    __syncwarp();
    if (lane < 2 * Cards) tell(told, shown(as<uint4>(in.out)[lane % 2]));
    if (!quarter && lane < Streams) {
      tell(sizes, __float_as_uint(in.size[lane]));
      if (gains) tell(gains, shown(over_streams(*reinterpret_cast<const float4*>(in.gain))));
    }
  }
  *parts = {};
  if (t % 4 == 0) *abouts = {};
}

template <int Eights, class Round, class Ask>
__device__ __forceinline__ void up(const Round& a, Hall<Eights>& hall, int number, const Ask& ask) {
  const int t = in_side(), lane = t & 31, warp = t >> 5, first = a.rank * Channels + number * 8;
  const Seat seat(lane);
  const unsigned turn = a.page();
  Page& page = a.own().pages[turn];
  // Two warps a stream, each half of the narrow side.
  const uint4* w = as<uint4>(a.up + size_t(warp / 2 * Hidden + first + seat.line) * Inner + warp % 2 * (Inner / 2)) + seat.group;
  uint4 weights[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) weights[i] = __ldcs(w + 4 * i);
  if (!t) until(&a.work->ready[turn], Downs, a.state, Silence);  // the streams with what was added are there
  __syncthreads();
  // A warp a row of each eight, eight lanes a stream.
  const int stream = lane / 8, channel = lane % 8;
  float own[Eights];
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = e * Rows + warp;
    own[e] = 0.f;
    if (row < a.rows) own[e] = __ldcg(&a.wide[(row * Streams + stream) * Hidden + first + channel]) * (1.f + __half2float(a.norm[stream * Hidden + first + channel]));
  }
  // All blocks of the first kind have read the sums. What goes back to 0 here does so for sixteen rows: the turn before may have had more.
  if (a.incoming) *reinterpret_cast<uint4*>(page.from[t / 64].sums[number][t / 4 % Most] + t % 4 * 8) = {};
  a.clear_behind(number);
  Page& old = a.own().pages[(turn + 2) % 3];
  if (t < 8) {
    const int eight = number * 8 + t;
    *reinterpret_cast<uint4*>(old.from[eight / 128].inner[eight / 8 % Most] + eight % 8 * 8) = {};
  }
  if (!number && t < Most * Streams) a.work->size[(turn + 2) % 3][t / Streams][t % Streams] = 0.f;
  // All that does not hang on the narrow side.
  const uint4* const narrow = set(as<uint4>(page.from[lane / 8].inner[warp] + lane % 8 * 8));
  const float* const sizes = set(&a.work->size[turn][warp][stream]);
  const int in = spot(hall.inner[warp] + turned_place(lane, warp)), hidden = spot(&hall.hidden[warp][channel]);
  int even[Eights], odd[Eights];
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = min(e * Rows + seat.line, a.rows - 1);
    even[e] = spot(Fourths(hall.inner[row] + warp % 2 * (Inner / 16), row, seat.group).even), odd[e] = here(even[e] ^ 64);
  }
  const Four piece(hall.sums, warp * 4 + seat.group);
  const Added<8> gates(hall.sums, stream * 8, warp, channel / 2);
  // In the end a warp tells the cards eight rows.
  const int card = lane / 8, row = warp % Eights * Rows + lane % 8, whole = spot(hall.hidden[row]);
  half* const told = set(a.at(card)->pages[turn].from[a.rank].hidden[number][row]);
  first_sign(page.from[number % Cards].inner[number / Cards % a.rows] + number / 16 * 16);
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    if (e * Rows + warp >= a.rows) continue;
    uint4 got;
    unsigned size;
    await([&] {
      got = look4(narrow + e * Rows * (sizeof(page.from[0].inner[0]) / 16)), size = look(sizes + e * Rows * Streams);
      return there(got) && there(size);
    }, a.state);
    at_spot<uint4>(in + e * Rows * int(sizeof(hall.inner[0]))) = got;
    own[e] *= __uint_as_float(size);
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    Tile sum;
    sum.clear();
#pragma unroll
    for (int i = 0; i < 4; ++i) eight(sum, at_spot<uint4>((i & 1 ? odd : even)[e] + 4 * (i & ~1) * 16), weights[i]);
    piece.put(sum, e * 32);
  }
  __syncthreads();
  ask();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    if (e * Rows + warp >= a.rows) continue;
    const float2 pair = gates.sum(e * 32);
    float v = own[e] / (1.f + expf(-(channel % 2 ? pair.y : pair.x)));
    v += __shfl_xor_sync(~0u, v, 8);
    v += __shfl_xor_sync(~0u, v, 16);
    if (lane < 8) at_spot<half>(hidden + e * Rows * int(sizeof(hall.hidden[0]))) = __float2half_rn(.25f * v);
  }
  __syncthreads();
  if (warp < Eights && row < a.rows) tell(told, shown(at_spot<uint4>(whole)));
  const bool ends = a.ends();
  half* const tap = a.tap();
  if (!ends && !tap) return;
  first_sign(page.from[number % Cards].hidden[number][number / Cards % a.rows]);
  if (warp >= Eights) return;
  uint4 got{};
  uint4* const from = reinterpret_cast<uint4*>(page.from[card].hidden[number][row]);
  float gain = 0.f;
  const bool gains = !number && ends && a.inject;
  float* const of_card = page.from[card].gains + row;
  await([&] {
    if (row >= a.rows) return true;
    got = look4(from);
    if (gains) gain = __uint_as_float(look(of_card));
    return there(got) && (!gains || there(__float_as_uint(gain)));
  }, a.state);
  if (row >= a.rows) return;
  if (tap) *reinterpret_cast<uint4*>(tap + row * Tapped + card * Channels + number * 8) = got;
  if (!ends) return;
  *reinterpret_cast<uint4*>(a.hidden + row * Hidden + card * Channels + number * 8) = got;
  *from = {};
  if (gains) *of_card = 0.f;
  if (!number) a.gains[row * Streams + card] = gains ? 2.f / (1.f + expf(-.25f * gain)) : 0.f;
}

// The parts in the order in which blocks may take them: none waits for one behind it, on this card or another. None if the half layer has no mixer behind it.
template <class Round>
__device__ __forceinline__ int parts(const Round& a) {
  return a.down ? Downs + Quarters * a.rows + Ups : 0;
}
template <int Eights, class Round, class Ask>
__device__ __forceinline__ void part(const Round& a, Hall<Eights>& hall, int number, const Ask& ask) {
  const int inners = number - Downs, ups = inners - Quarters * a.rows;
  if (inners < 0) down(a, hall, number, ask);
  else if (ups < 0) inner(a, hall, inners / Quarters, inners % Quarters, ask);
  else up(a, hall, ups, ask);
}

// The parts by number, a pair for each: a block has two sides. It has taken `number`; the mixer's first one is `base`.
struct Number {
  int number, base;
};
template <int Eights, class Round, class Take>
__device__ __forceinline__ void all_parts(const Round& a, Hall<Eights> (&halls)[2], int& shared, Number at, const Take& take) {
  unsigned next = 0;
  // Whoever asks early gets a number that he is late for, and nobody else can take it: so each asks when only little is left to do.
  const auto ask = [&] {
    if (!self()) next = take();
  };
#pragma unroll 1
  for (int pair = at.number - at.base; 2 * pair < parts(a); pair = shared - at.base) {
    part(a, halls[side()], 2 * pair + side(), ask);
    __syncthreads();
    if (!self()) shared = next;
    __syncthreads();
  }
}

// Of one thread, when all blocks are through.
__device__ __forceinline__ void turn_page(const Round& a) {
  Post& own = a.own();
  a.work->ready[own.page] = 0;
  own.page = (own.page + 1) % 3;
}

}  // namespace honeypot::qwen::mixer
