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
#include "qwen_twelve.cuh"

namespace honeypot::qwen::mixer {

constexpr int Streams = 4, Inner = 256, Own = Inner / Cards, Channels = Hidden / Cards;
constexpr int Downs = 64, Columns = Streams * Hidden / Downs, Quarters = 4, Ups = Channels / 8;
static_assert(Columns == 128 && Ups == 64);

// Between this card's own blocks; all 0 between two launches but for `size`, which has a page for each turn as the letters have.
template <int C = Cards>
struct SheetT {
  static constexpr int Q = 4 * (4 / C);
  uint4 parts[Most][Q][4 * Downs];  // 16 lines of each block's product
  float2 about[Most][Q][Downs];     // the squares of its columns, and its part of a gain
};
using Sheet = SheetT<Cards>;

template <int C = Cards>
struct WorkT {
  SheetT<C> sheets[2];           // the second only for walks: a turn of theirs begins to write while the one before may still clear
  float size[3][Most][Streams];  // what a stream is multiplied with
  unsigned ready[3], spare[13];  // how many parts of the first kind are done in each turn
};
using Work = WorkT<Cards>;
static_assert(sizeof(Work) == 590656 && sizeof(WorkT<1>) == 2360128);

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
template <int C = Cards, class Loader = weights::Half>
struct RoundT {
  static constexpr int Ranks = C;
  using WeightLoader = Loader;
  int rank, rows, incoming;
  void* state;
  PostT<C> *zero, *one, *two, *three;
  float* wide;
  const half* norm;
  typename Loader::Source down, up;
  const half* inject;  // inject: maybe none
  half* hidden;
  float* gains;
  WorkT<C>* work;

  __host__ __device__ __forceinline__ PostT<C>* at(int card) const {
    if constexpr (C == 1) return zero;
    else return card < 2 ? (card ? one : zero) : (card == 2 ? two : three);
  }
  __device__ __forceinline__ PostT<C>& own() const { return *at(C == 1 ? 0 : rank); }

  __device__ __forceinline__ unsigned page() const { return look(&own().page); }
  __device__ __forceinline__ SheetT<C>& sheet() const { return work->sheets[0]; }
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
using Round = RoundT<Cards>;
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

// What 32 columns of a half layer's last matrix come to on this card, part `number` of them, for all cards: `own` has them for all rows. A warp a card, four lanes a row.
template <class Round>
__device__ __forceinline__ void send(const Round& a, unsigned page, int number, const half (*own)[Told], int warp) {
  constexpr int C = Round::Ranks;
  const int lane = self() & 31, card = warp % C, row = warp / C * Rows + lane / 4, place = lane % 4 * 8;
  if (row < a.rows) tell(a.at(card)->pages[page].from[C == 1 ? 0 : a.rank].sums[number][row] + place, shown(*as<uint4>(own[row] + place)));
}

// What the cards say that a half layer adds to four places of a row's stream, by its gain and on top of `v`. `from`: where the first card's words for them stand.
template <class Round>
__device__ __forceinline__ float4 added(const Round& a, const half* from, float by, float4 v) {
  constexpr int C = Round::Ranks;
  if constexpr (C == 1) {
    uint2 got;
    await([&] {
      got = look2(from);
      return there(got);
    }, a.state);
    const float2 front = as_floats(got.x), rest = as_floats(got.y);
    return make_float4(fmaf(by, front.x, v.x), fmaf(by, front.y, v.y), fmaf(by, rest.x, v.z), fmaf(by, rest.y, v.w));
  } else {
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
}

// A single use, in the index projection.
template <class Round, int C>
__device__ __forceinline__ float4 added(const Round& a, const PageT<C>& page, int row, int stream, int first, float4 v) {
  const int lane = self() & 31;
  return added(a, page.from[0].sums[(first + 4 * lane) / Told][row] + 4 * lane % Told, a.gain(row, stream), v);
}

// Every part calls `ask` once, when its weights have come and little is left to do: then its block asks which part is next. Not before: a
// number that a busy block holds is work that no free block can take.

// 32 columns of the last matrix of a half layer of heads: this card has its share of places (1,024 per chunk). `seen(chunk)` waits for chunk's
// rows once this block's weights are on their way, and says where a group of lanes finds every fourth place of a half of a row's.
constexpr int Outs = Hidden / Told, Seen = 4096 / Cards;
template <int Eights>
struct Outcome {
  Piece sums[32 * Eights];
  half own[Rows * Eights][Told];
};
template <int Eights, class Loader = weights::Half, class Round, class From, class Ask>
__device__ __forceinline__ void out(const Round& a, Outcome<Eights>& hall, int number, typename Loader::Source matrix, const From& seen, const Ask& ask) {
  constexpr int C = Round::Ranks;
  auto& sums = hall.sums;
  const int t = in_side(), lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  const unsigned page = a.page();
  Loader::template out_mul<Eights, C>(a.rank, a.rows, sums, number, matrix, seen, warp, lane, seat);
  __syncthreads();
  ask();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    float2 pair = all_of<8>(sums + e * 32, lane / 8 * 8, warp, lane % 8 / 2);
    if constexpr (Loader::Scaled) pair.x *= Loader::scale_of(matrix), pair.y *= Loader::scale_of(matrix);
    hall.own[e * Rows + warp][lane] = __float2half_rn(lane % 2 ? pair.y : pair.x);
  }
  __syncthreads();
  send(a, page, number, hall.own, warp);
}

// From here on everything waits for the slowest part of a kind: what a part does between the last word that it waits for and its own is therefore kept short (qwen_tiles.cuh, spot).
template <int Eights, class Round, class Ask>
__device__ __forceinline__ void down(const Round& a, Hall<Eights>& hall, int number, const Ask& ask) {
  using Loader = typename Round::WeightLoader;
  constexpr int C = Round::Ranks, Stripes = 4 / C;
  const int t = in_side(), lane = t & 31, warp = t >> 5, stream = number / 16, first = number % 16 * Columns, at = stream * Hidden + first;
  const Seat seat(lane);
  // A warp has eight lines, a group of its lanes every fourth eight of the columns: so a load takes 64 bytes of each line.
  const auto w_of = [&](int s) { return Loader::template down_ptr<C>(a.down, a.rank, s, warp, lane, seat, at, number); };
  typename Loader::ProjectHeld held;
  Loader::load_unit(held, w_of(0));
  if constexpr (!Loader::Scaled && C == 1 && Eights == 1) {
    // Ask ahead for stripes 1..2 of down into L2 (32 KB/side, 2.0 MiB across 64 sides) while waiting for sums (Eights == 1 only, see answers/24.log).
    // Bit-exact by construction: 1 prefetch per thread per stripe, no change to values or reduction order.
#pragma unroll
    for (int s = 1; s < 3; ++s) {
      const char* p = as<char>(a.down + size_t(s * Own + (t >> 2)) * (Streams * Hidden) + at) + (t & 3) * 64;
      asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
    }
  } else if constexpr (Loader::Scaled && C == 1 && Eights == 1) {
    // Ask ahead for 12-bit stripes 1..3 of down into L2 (2.36 MiB across 64 sides) while waiting for last sums.
    Loader::prefetch_down_stripes(a.down, warp, lane, number);
  }
  const PageT<C>& page = a.own().pages[a.page()];
  a.await_streams();
  float4* const wide = set(reinterpret_cast<float4*>(a.wide + (warp * Streams + stream) * Hidden + first) + lane);
  constexpr int Eight = Rows * Streams * Hidden / 4;  // from a row to the one eight behind it
  float4 v[Eights]{};  // here and wherever a number has its value only under a condition: without one from the start it would keep its register through all of a walk
#pragma unroll
  for (int e = 0; e < Eights; ++e)
    if (e * Rows + warp < a.rows) v[e] = __ldcg(wide + e * Eight);
  const uint2 norm = as<uint2>(a.norm + at)[lane];
  const auto inject_of = [&](int s) {
    return a.inject ? as<uint2>(a.inject + size_t(C == 4 ? a.rank : s) * (Streams * Hidden) + at)[lane] : uint2{};
  };
  uint2 to_gain = inject_of(0);
  // All that does not hang on the sums.
  float by[Eights]{};
#pragma unroll
  for (int e = 0; e < Eights; ++e)
    if (a.incoming && e * Rows + warp < a.rows) by[e] = here(a.gain(e * Rows + warp, stream));
  const auto lifted = [](float2 p, float2 q) { return make_float4(here(p.x + 1.f), here(p.y + 1.f), here(q.x + 1.f), here(q.y + 1.f)); };
  const float4 lift = lifted(as_floats(norm.x), as_floats(norm.y));
  const auto unpack4 = [](uint2 g) {
    return make_float4(here(as_floats(g.x).x), here(as_floats(g.x).y), here(as_floats(g.y).x), here(as_floats(g.y).y));
  };
  float4 into = unpack4(to_gain);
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
  SheetT<C>& sheet = a.sheet();
  uint2* const parts = set(reinterpret_cast<uint2*>(sheet.parts[warp][lane / 8] + 4 * number) + lane % 8);
  float2* const about = set(&sheet.about[warp][lane % Quarters][number]);
  if (a.incoming) first_sign(page.from[number % C].sums[first / Told + number / 16 % (Columns / Told)][number / C % a.rows]);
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
    if constexpr (C == 1) {
      if (a.incoming) wide[e * Eight] = v[e];
    }
  }
  __syncthreads();
  // On 1-card twelve-bit without Renews, wide is already written and sums are already read before the 4-stripe loop,
  // so signal ready now to let mixer::up load wide/norm/weights in parallel with down's GEMM stripes.
  constexpr bool EarlyReady = C == 1 && Loader::Scaled && !Round::Renews;
  if constexpr (EarlyReady) {
    if (!t) add_after(&a.work->ready[a.page()]);
  }
#pragma unroll 1
  for (int s = 0; s < Stripes; ++s) {
    const uint4* const wn = s + 1 < Stripes ? w_of(s + 1) : nullptr;
    if constexpr (C == 1) {
      if (s) {
        into = unpack4(inject_of(s));
#pragma unroll
        for (int e = 0; e < Eights; ++e) {
          gain[e] = 0.f;
          if (e * Rows + warp >= a.rows) continue;
          const uint2 xy = at_spot<uint2>(in + e * Rows * int(sizeof(hall.in[0])));
          const float2 p = as_floats(xy.x), q = as_floats(xy.y);
          gain[e] = warp_sum(dot(make_float4(p.x, p.y, q.x, q.y), into)) * back[e];
        }
      }
    }
    Loader::down_mul(held, wn, even, odd, piece);
    __syncthreads();
    if (s + 1 == Stripes) ask();
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      if (e * Rows + warp >= a.rows) continue;
      const float2 y = lines.sum(e * 32);
      const float sb = Loader::Scaled ? back[e] * Loader::scale_of(a.down) : back[e];
      tell(parts + (s * Quarters * (sizeof(sheet.parts[0][0]) / sizeof(uint2))) + e * Rows * (sizeof(sheet.parts[0]) / sizeof(uint2)), make_uint2(shown(y.x * sb), shown(y.y * sb)));
      if (lane < Quarters) tell(about + (s * Quarters * (sizeof(sheet.about[0][0]) / sizeof(float2))) + e * Rows * (sizeof(sheet.about[0]) / sizeof(float2)), make_uint2(shown(squares[e]), shown(gain[e])));
      if constexpr (C == 4) {
        if (a.incoming) wide[e * Eight] = v[e];
      }
    }
    if (s + 1 < Stripes) __syncthreads();
  }
  if constexpr (!EarlyReady) {
    __syncthreads();
    if (!t) add_after(&a.work->ready[a.page()]);
  }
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
  constexpr int C = Round::Ranks, Q = Quarters * (4 / C);
  const int t = in_side(), lane = t & 31, warp = t >> 5, part = t / 4 % 16, whose = t / 64;
  auto& in = hall.row;
  const unsigned number = a.page();
  SheetT<C>& sheet = a.sheet();
  uint4* const parts = set(sheet.parts[row][quarter] + t);
  float2* const abouts = set(sheet.about[row][quarter] + t / 4);
  // A thread puts four lines of a part into the hall. Then two warps add up the sixteen parts of a stream, a line of a stream each lane, and four lanes of a third one what the parts know of the
  // streams' sizes and gains. Two streams lie turned so that those who add do not meet in a bank.
  const int line_at = spot(in.lines[whose][part ^ (whose & 1)] + t % 4), about_at = spot(&in.about[part][whose]);
  const int stream = warp % 2 * 2 + lane / 16, line = lane % 16;
  const int even = spot(reinterpret_cast<const float*>(in.lines[stream][stream & 1]) + line), odd = spot(reinterpret_cast<const float*>(in.lines[stream][1 - (stream & 1)]) + line);
  const int of_parts = spot(&in.about[0][lane % Streams]), sum_at = spot(&in.sums[line][stream]);
  uint4* const told = set(reinterpret_cast<uint4*>(a.at(lane / 2 % C)->pages[number].from[C == 1 ? 0 : a.rank].inner[row] + quarter * 16 + lane % 2 * 8));
  float* const gains = a.inject ? set(C == 4 ? &a.at(lane % Cards)->pages[number].from[a.rank].gains[0][row] : &a.own().pages[number].from[0].gains[quarter / Quarters][row]) : nullptr;
  float* const sizes = set(&a.work->size[number][row][lane % Streams]);
  uint4 four;
  uint2 about;
  first_sign(sheet.about[row][quarter] + (row * Q + quarter) % Downs);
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
    if (lane < 2 * C) tell(told, shown(as<uint4>(in.out)[lane % 2]));
    if (!quarter && lane < Streams) tell(sizes, __float_as_uint(in.size[lane]));
    if (gains) {
      if constexpr (C == 4) {
        if (!quarter && lane < Streams) tell(gains, shown(over_streams(*reinterpret_cast<const float4*>(in.gain))));
      } else {
        if (quarter % Quarters == 0 && !lane) tell(gains, shown(over_streams(*reinterpret_cast<const float4*>(in.gain))));
      }
    }
  }
  *parts = {};
  if (t % 4 == 0) *abouts = {};
}

template <int Eights, class Round, class Ask>
__device__ __forceinline__ void up(const Round& a, Hall<Eights>& hall, int number, const Ask& ask) {
  using Loader = typename Round::WeightLoader;
  constexpr int C = Round::Ranks, Ch = Hidden / C;
  const int t = in_side(), lane = t & 31, warp = t >> 5, first = (C == 1 ? 0 : a.rank * Ch) + number * 8;
  const Seat seat(lane);
  const unsigned turn = a.page();
  PageT<C>& page = a.own().pages[turn];
  // Two warps a stream, each half of the narrow side.
  typename Loader::ProjectHeld held;
  Loader::load_unit(held, Loader::up_ptr(a.up, first, warp, lane, seat));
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
  if (a.incoming && number < Outs) {
    if constexpr (C == 4) *reinterpret_cast<uint4*>(page.from[t / 64].sums[number][t / 4 % Most] + t % 4 * 8) = {};
    else if (t < 64) *reinterpret_cast<uint4*>(page.from[0].sums[number][t / 4] + t % 4 * 8) = {};
  }
  a.clear_behind(number);
  PageT<C>& old = a.own().pages[(turn + 2) % 3];
  if constexpr (C == 4) {
    if (t < 8) {
      const int eight = number * 8 + t;
      *reinterpret_cast<uint4*>(old.from[eight / 128].inner[eight / 8 % Most] + eight % 8 * 8) = {};
    }
  } else {
    if (t < 2) {
      const int eight = number * 2 + t;
      *reinterpret_cast<uint4*>(old.from[0].inner[eight / 32] + eight % 32 * 8) = {};
    }
  }
  if (!number && t < Most * Streams) a.work->size[(turn + 2) % 3][t / Streams][t % Streams] = 0.f;
  // All that does not hang on the narrow side.
  const uint4* const narrow = set(C == 4 ? as<uint4>(page.from[lane / 8].inner[warp] + lane % 8 * 8) : as<uint4>(page.from[0].inner[warp]) + lane);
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
  half* const told = set(C == 4 ? a.at(card)->pages[turn].from[a.rank].hidden[number][row] : page.from[0].hidden[number][row]);
  first_sign(C == 4 ? page.from[number % Cards].inner[number / Cards % a.rows] + number / 16 * 16 : page.from[0].inner[number % a.rows] + (number / 16 % 16) * 16);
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
  Loader::up_mul(held, even, odd, piece);
  __syncthreads();
  ask();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    if (e * Rows + warp >= a.rows) continue;
    const float2 pair = gates.sum(e * 32);
    float g = channel % 2 ? pair.y : pair.x;
    if constexpr (Loader::Scaled) g *= Loader::scale_of(a.up);
    float v = own[e] / (1.f + expf(-g));
    v += __shfl_xor_sync(~0u, v, 8);
    v += __shfl_xor_sync(~0u, v, 16);
    if (lane < 8) at_spot<half>(hidden + e * Rows * int(sizeof(hall.hidden[0]))) = __float2half_rn(.25f * v);
  }
  __syncthreads();
  const bool ends = a.ends();
  half* const tap = a.tap();
  if constexpr (C == 1) {
    if (warp < Eights && lane < Rows && row < a.rows) {
      const uint4 v = at_spot<uint4>(whole);
      if (!ends) tell(told, shown(v));
      if (tap) *reinterpret_cast<uint4*>(tap + row * Tapped + number * 8) = v;
      if (ends) *reinterpret_cast<uint4*>(a.hidden + row * Hidden + number * 8) = v;
    }
    if (!number && ends && warp < Eights) {
      const bool gains = a.inject != nullptr;
      float* const of_stream = &page.from[0].gains[card][row];
      float gain = 0.f;
      if (gains) {
        await([&] {
          if (row >= a.rows) return true;
          gain = __uint_as_float(look(of_stream));
          return there(__float_as_uint(gain));
        }, a.state);
      }
      if (row < a.rows) {
        if (gains) *of_stream = 0.f;
        a.gains[row * Streams + card] = gains ? 2.f / (1.f + expf(-.25f * gain)) : 0.f;
      }
    }
  } else {
    if (warp < Eights && row < a.rows) tell(told, shown(at_spot<uint4>(whole)));
    if (!ends && !tap) return;
    first_sign(page.from[number % Cards].hidden[number][number / Cards % a.rows]);
    if (warp >= Eights) return;
    uint4 got{};
    uint4* const from = reinterpret_cast<uint4*>(page.from[card].hidden[number][row]);
    float gain = 0.f;
    const bool gains = !number && ends && a.inject;
    float* const of_card = &page.from[card].gains[0][row];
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
}

// One-card twelve-bit up: 128 sides (64 blocks = 1 wave, zero Wave-2 tail), each handling 2 adjacent 8-channel groups (16 channels),
// reading hall.inner once and pipelining the second group's weights during the first group's HMMA. Bit-exact to up().
template <int Eights, class Round, class Ask>
__device__ __forceinline__ void up_pair(const Round& a, Hall<Eights>& hall, int number, const Ask& ask) {
  using Loader = typename Round::WeightLoader;
  const int t = in_side(), lane = t & 31, warp = t >> 5, base_n = number * 2, first0 = base_n * 8;
  const Seat seat(lane);
  const unsigned turn = a.page();
  PageT<1>& page = a.own().pages[turn];
  typename Loader::ProjectHeld held;
  Loader::load_unit(held, Loader::up_ptr(a.up, first0, warp, lane, seat));
  if constexpr (Eights == 1) Loader::prefetch_up_unit(a.up, first0 + 8, warp, lane);
  if (!t) until(&a.work->ready[turn], Downs, a.state, Silence);
  __syncthreads();
  const int stream = lane / 8, channel = lane % 8;
  float own[Eights], sz[Eights];
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = e * Rows + warp;
    own[e] = sz[e] = 0.f;
    if (row < a.rows) own[e] = __ldcg(&a.wide[(row * Streams + stream) * Hidden + first0 + channel]) * (1.f + __half2float(a.norm[stream * Hidden + first0 + channel]));
  }
  if (a.incoming && number < Outs && t < 64) *reinterpret_cast<uint4*>(page.from[0].sums[number][t / 4] + t % 4 * 8) = {};
  a.clear_behind(base_n);
  a.clear_behind(base_n + 1);
  PageT<1>& old = a.own().pages[(turn + 2) % 3];
  if (t < 4) {
    const int eight = number * 4 + t;
    *reinterpret_cast<uint4*>(old.from[0].inner[eight / 32] + eight % 32 * 8) = {};
  }
  if (!number && t < Most * Streams) a.work->size[(turn + 2) % 3][t / Streams][t % Streams] = 0.f;
  const uint4* const narrow = set(as<uint4>(page.from[0].inner[warp]) + lane);
  const float* const sizes = set(&a.work->size[turn][warp][stream]);
  const int in = spot(hall.inner[warp] + turned_place(lane, warp));
  int even[Eights], odd[Eights];
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = min(e * Rows + seat.line, a.rows - 1);
    even[e] = spot(Fourths(hall.inner[row] + warp % 2 * (Inner / 16), row, seat.group).even), odd[e] = here(even[e] ^ 64);
  }
  const Four piece(hall.sums, warp * 4 + seat.group);
  const Added<8> gates(hall.sums, stream * 8, warp, channel / 2);
  first_sign(page.from[0].inner[number % a.rows] + (number / 8 % 16) * 16);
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
    sz[e] = __uint_as_float(size);
    own[e] *= sz[e];
  }
  __syncthreads();
  const bool ends = a.ends();
  half* const tap = a.tap();
  const auto emit = [&](int n_idx) {
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      const int row = e * Rows + warp;
      if (row >= a.rows) continue;
      const float2 pair = gates.sum(e * 32);
      const float g = (channel % 2 ? pair.y : pair.x) * Loader::scale_of(a.up);
      float v = own[e] / (1.f + expf(-g));
      v += __shfl_xor_sync(~0u, v, 8);
      v += __shfl_xor_sync(~0u, v, 16);
      const unsigned h = __half_as_ushort(__float2half_rn(.25f * v));
      const unsigned p = h | (__shfl_down_sync(~0u, h, 1) << 16);
      const uint4 out = make_uint4(__shfl_sync(~0u, p, 0), __shfl_sync(~0u, p, 2), __shfl_sync(~0u, p, 4), __shfl_sync(~0u, p, 6));
      if (!lane) {
        if (!ends) tell(page.from[0].hidden[n_idx][row], shown(out));
        if (tap) *reinterpret_cast<uint4*>(tap + row * Tapped + n_idx * 8) = out;
        if (ends) *reinterpret_cast<uint4*>(a.hidden + row * Hidden + n_idx * 8) = out;
      }
    }
  };
  // Pass 0: compute base_n and pipeline-load base_n + 1 weights into held.
  Loader::up_mul_next(held, Loader::up_ptr(a.up, first0 + 8, warp, lane, seat), even, odd, piece);
  __syncthreads();
  emit(base_n);
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = e * Rows + warp;
    if (row < a.rows) own[e] = __ldcg(&a.wide[(row * Streams + stream) * Hidden + first0 + 8 + channel]) * (1.f + __half2float(a.norm[stream * Hidden + first0 + 8 + channel])) * sz[e];
  }
  __syncthreads();
  // Pass 1: compute base_n + 1 reusing hall.inner in shared memory.
  Loader::up_mul_next(held, nullptr, even, odd, piece);
  __syncthreads();
  ask();
  emit(base_n + 1);
  if (!number && ends && warp < Eights) {
    const int card = lane / 8, row = warp * Rows + lane % 8;
    const bool gains = a.inject != nullptr;
    float* const of_stream = &page.from[0].gains[card][row];
    float gain = 0.f;
    if (gains) {
      await([&] {
        if (row >= a.rows) return true;
        gain = __uint_as_float(look(of_stream));
        return there(__float_as_uint(gain));
      }, a.state);
    }
    if (row < a.rows) {
      if (gains) *of_stream = 0.f;
      a.gains[row * Streams + card] = gains ? 2.f / (1.f + expf(-.25f * gain)) : 0.f;
    }
  }
}

// One-card twelve-bit wide down (64 blocks, 1 part per block): Side 0 loads wide/sums once into halls[0].in, writes wide, signals ready,
// and runs stripes 0..1 while Side 1 runs stripes 2..3 in parallel from the same halls[0].in. Bit-exact to down().
template <int Eights, class Round, class Ask>
__device__ __forceinline__ void down_wide(const Round& a, Hall<Eights> (&halls)[2], int number, const Ask& ask) {
  using Loader = typename Round::WeightLoader;
  const int t = in_side(), lane = t & 31, warp = t >> 5, s_off = side() * 2;
  const int stream = number / 16, first = number % 16 * Columns, at = stream * Hidden + first;
  const Seat seat(lane);
  const auto w_of = [&](int s) { return Loader::template down_ptr<1>(a.down, 0, s, warp, lane, seat, at, number); };
  typename Loader::ProjectHeld held;
  Loader::load_unit(held, w_of(s_off));
  if constexpr (Eights == 1) Loader::prefetch_down_stripe(a.down, s_off + 1, warp, lane, number);
  const PageT<1>& page = a.own().pages[a.page()];
  const auto inject_of = [&](int s) {
    return a.inject ? as<uint2>(a.inject + size_t(s) * (Streams * Hidden) + at)[lane] : uint2{};
  };
  const auto unpack4 = [](uint2 g) {
    return make_float4(here(as_floats(g.x).x), here(as_floats(g.x).y), here(as_floats(g.y).x), here(as_floats(g.y).y));
  };
  uint2 to_gain = inject_of(s_off);
  const int in = spot(reinterpret_cast<uint2*>(halls[0].in[warp] + turned_place(lane / 2, warp)) + lane % 2);
  int even[Eights], odd[Eights];
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = min(e * Rows + seat.line, a.rows - 1);
    even[e] = spot(Fourths(halls[0].in[row], row, seat.group).even), odd[e] = here(even[e] ^ 64);
  }
  const Four piece(halls[side()].sums, warp * 4 + seat.group);
  const Added<4> lines(halls[side()].sums, lane / 4 * 4, warp, lane % 4);
  SheetT<1>& sheet = a.sheet();
  uint2* const parts = set(reinterpret_cast<uint2*>(sheet.parts[warp][lane / 8] + 4 * number) + lane % 8);
  float2* const about = set(&sheet.about[warp][lane % Quarters][number]);
  float back[Eights], squares[Eights], gain[Eights];
  a.await_streams();
  if (a.incoming) first_sign(page.from[0].sums[first / Told + number / 16 % (Columns / Told)][number % a.rows]);
  if (!side()) {
    float4* const wide = set(reinterpret_cast<float4*>(a.wide + (warp * Streams + stream) * Hidden + first) + lane);
    constexpr int Eight = Rows * Streams * Hidden / 4;
    float4 v[Eights]{};
#pragma unroll
    for (int e = 0; e < Eights; ++e)
      if (e * Rows + warp < a.rows) v[e] = __ldcg(wide + e * Eight);
    const uint2 norm = as<uint2>(a.norm + at)[lane];
    float by[Eights]{};
#pragma unroll
    for (int e = 0; e < Eights; ++e)
      if (a.incoming && e * Rows + warp < a.rows) by[e] = here(a.gain(e * Rows + warp, stream));
    const auto lifted = [](float2 p, float2 q) { return make_float4(here(p.x + 1.f), here(p.y + 1.f), here(q.x + 1.f), here(q.y + 1.f)); };
    const float4 lift = lifted(as_floats(norm.x), as_floats(norm.y));
    const float4 into = unpack4(to_gain);
    const half* const told = set(page.from[0].sums[(first + 4 * lane) / Told][warp] + 4 * lane % Told);
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      back[e] = squares[e] = gain[e] = 0.f;
      if (e * Rows + warp >= a.rows) continue;
      if (a.incoming) v[e] = added(a, told + e * Rows * Told, by[e], v[e]);
      squares[e] = warp_sum(dot(v[e], v[e]));
      const int power = (int(__float_as_uint(squares[e]) >> 23) - 127 - 7) >> 1;
      const float near = __uint_as_float(unsigned(127 - power) << 23);
      back[e] = __uint_as_float(unsigned(127 + power) << 23);
      const half2 x = __floats2half2_rn(v[e].x * near * lift.x, v[e].y * near * lift.y), y = __floats2half2_rn(v[e].z * near * lift.z, v[e].w * near * lift.w);
      at_spot<uint2>(in + e * Rows * int(sizeof(halls[0].in[0]))) = make_uint2(as_bits(x), as_bits(y));
      const float2 p = __half22float2(x), q = __half22float2(y);
      gain[e] = warp_sum(dot(make_float4(p.x, p.y, q.x, q.y), into)) * back[e];
      if (!lane) reinterpret_cast<float2*>(halls[1].in)[e * Rows + warp] = make_float2(squares[e], back[e]);
      if (a.incoming) wide[e * Eight] = v[e];
    }
  }
  __syncthreads();
  if (!self()) add_after(&a.work->ready[a.page()]);
  if (side()) {
    const float4 into = unpack4(to_gain);
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      back[e] = squares[e] = gain[e] = 0.f;
      if (e * Rows + warp >= a.rows) continue;
      const float2 sb = reinterpret_cast<const float2*>(halls[1].in)[e * Rows + warp];
      squares[e] = sb.x, back[e] = sb.y;
      const uint2 xy = at_spot<uint2>(in + e * Rows * int(sizeof(halls[0].in[0])));
      const float2 p = as_floats(xy.x), q = as_floats(xy.y);
      gain[e] = warp_sum(dot(make_float4(p.x, p.y, q.x, q.y), into)) * back[e];
    }
  }
#pragma unroll 1
  for (int ds = 0; ds < 2; ++ds) {
    const int s = s_off + ds;
    const uint4* const wn = ds == 0 ? w_of(s + 1) : nullptr;
    if (ds) {
      const float4 into = unpack4(inject_of(s));
#pragma unroll
      for (int e = 0; e < Eights; ++e) {
        gain[e] = 0.f;
        if (e * Rows + warp >= a.rows) continue;
        const uint2 xy = at_spot<uint2>(in + e * Rows * int(sizeof(halls[0].in[0])));
        const float2 p = as_floats(xy.x), q = as_floats(xy.y);
        gain[e] = warp_sum(dot(make_float4(p.x, p.y, q.x, q.y), into)) * back[e];
      }
    }
    Loader::down_mul(held, wn, even, odd, piece);
    __syncthreads();
    if (ds == 1) ask();
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      if (e * Rows + warp >= a.rows) continue;
      const float2 y = lines.sum(e * 32);
      const float sb = back[e] * Loader::scale_of(a.down);
      tell(parts + (s * Quarters * (sizeof(sheet.parts[0][0]) / sizeof(uint2))) + e * Rows * (sizeof(sheet.parts[0]) / sizeof(uint2)), make_uint2(shown(y.x * sb), shown(y.y * sb)));
      if (lane < Quarters) tell(about + (s * Quarters * (sizeof(sheet.about[0][0]) / sizeof(float2))) + e * Rows * (sizeof(sheet.about[0]) / sizeof(float2)), make_uint2(shown(squares[e]), shown(gain[e])));
    }
    if (ds == 0) __syncthreads();
  }
}

// The parts in the order in which blocks may take them: none waits for one behind it, on this card or another. None if the half layer has no mixer behind it.
template <class Round>
__device__ __forceinline__ int parts(const Round& a) {
  constexpr int C = Round::Ranks, Q = Quarters * (4 / C);
  constexpr int U = (C == 1 && Round::WeightLoader::Scaled) ? (Hidden / 16) : (Hidden / C / 8);
  return Round::WeightLoader::present(a.down) ? Downs + Q * a.rows + U : 0;
}
template <int Eights, class Round>
__device__ __forceinline__ int block_parts(const Round& a) {
  constexpr int C = Round::Ranks, Q = Quarters * (4 / C);
  constexpr int D = (Eights == 1 && C == 1 && Round::WeightLoader::Scaled && !Round::Renews) ? 2 * Downs : Downs;
  constexpr int U = (C == 1 && Round::WeightLoader::Scaled) ? (Hidden / 16) : (Hidden / C / 8);
  return Round::WeightLoader::present(a.down) ? D + Q * a.rows + U : 0;
}
template <int Eights, class Round, class Ask>
__device__ __forceinline__ void part(const Round& a, Hall<Eights>& hall, int number, const Ask& ask) {
  constexpr int C = Round::Ranks, Q = Quarters * (4 / C);
  const int inners = number - Downs, ups = inners - Q * a.rows;
  if (inners < 0) down(a, hall, number, ask);
  else if (ups < 0) inner(a, hall, inners / Q, inners % Q, ask);
  else if constexpr (C == 1 && Round::WeightLoader::Scaled) up_pair(a, hall, ups, ask);
  else up(a, hall, ups, ask);
}
template <int Eights, class Round, class Ask>
__device__ __forceinline__ void block_part(const Round& a, Hall<Eights> (&halls)[2], int pair, const Ask& ask) {
  constexpr int C = Round::Ranks, Q = Quarters * (4 / C);
  if constexpr (Eights == 1 && C == 1 && Round::WeightLoader::Scaled && !Round::Renews) {
    if (pair < Downs) {
      down_wide(a, halls, pair, ask);
    } else {
      const int inners = (pair - Downs) * 2 + side(), ups = inners - Q * a.rows;
      if (ups < 0) inner(a, halls[side()], inners / Q, inners % Q, ask);
      else up_pair(a, halls[side()], ups, ask);
    }
  } else {
    part(a, halls[side()], 2 * pair + side(), ask);
  }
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
  for (int pair = at.number - at.base; 2 * pair < block_parts<Eights>(a); pair = shared - at.base) {
    block_part(a, halls, pair, ask);
    __syncthreads();
    if (!self()) shared = next;
    __syncthreads();
  }
}

// Of one thread, when all blocks are through.
template <int C, class Loader>
__device__ __forceinline__ void turn_page(const RoundT<C, Loader>& a) {
  PostT<C>& own = a.own();
  a.work->ready[own.page] = 0;
  own.page = (own.page + 1) % 3;
}

}  // namespace honeypot::qwen::mixer
