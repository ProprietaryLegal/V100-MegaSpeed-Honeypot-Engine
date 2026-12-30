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
struct Hall {
  Piece sums[32 * Eights];
  union {
    uint4 in[Rows * Eights][Columns / 8];  // these two as turned_place() has them
    uint4 inner[Rows * Eights][Inner / 8];
    half hidden[Rows * Eights][8];
    struct {
      float parts[8][16], squares[8], gains[8], size[Streams];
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
  float back[Eights], squares[Eights], gain[Eights];
  float4* const wide = reinterpret_cast<float4*>(a.wide + (warp * Streams + stream) * Hidden + first) + lane;
  constexpr int Eight = Rows * Streams * Hidden / 4;  // from a row to the one eight behind it
  float4 v[Eights]{};  // here and wherever a number has its value only under a condition: without one from the start it would keep its register through all of a walk
#pragma unroll
  for (int e = 0; e < Eights; ++e)
    if (e * Rows + warp < a.rows) v[e] = __ldcg(wide + e * Eight);
  const float2 low = as_floats(as<uint2>(a.norm + at)[lane].x), high = as_floats(as<uint2>(a.norm + at)[lane].y);
  const uint2 to_gain = a.inject ? as<uint2>(a.inject + size_t(a.rank) * (Streams * Hidden) + at)[lane] : uint2{};
  if (a.incoming) first_sign(page.from[number % Cards].sums[first / Told + number / 16 % (Columns / Told)][number / Cards % a.rows]);
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = e * Rows + warp;
    back[e] = squares[e] = gain[e] = 0.f;
    if (row >= a.rows) continue;
    if (a.incoming) {
      const float by = a.gain(row, stream);
      uint2 got[Cards];
      await([&] {
#pragma unroll
        for (int k = 0; k < Cards; ++k) got[k] = look2(page.from[k].sums[(first + 4 * lane) / Told][row] + 4 * lane % Told);
        return there(got[0]) && there(got[1]) && there(got[2]) && there(got[3]);
      }, a.state);
      const auto total = [&](auto word) {
        const float2 p = as_floats(word(got[0])), q = as_floats(word(got[1])), r = as_floats(word(got[2])), s = as_floats(word(got[3]));
        return make_float2((p.x + q.x) + (r.x + s.x), (p.y + q.y) + (r.y + s.y));
      };
      const float2 front = total([](uint2 g) { return g.x; }), rest = total([](uint2 g) { return g.y; });
      v[e] = make_float4(fmaf(by, front.x, v[e].x), fmaf(by, front.y, v[e].y), fmaf(by, rest.x, v[e].z), fmaf(by, rest.y, v[e].w));
      wide[e * Eight] = v[e];
    }
    squares[e] = warp_sum(dot(v[e], v[e]));
    const int power = (int(__float_as_uint(squares[e]) >> 23) - 127 - 7) >> 1;  // two to it: about the root of their mean
    const float near = __uint_as_float(unsigned(127 - power) << 23);
    back[e] = __uint_as_float(unsigned(127 + power) << 23);
    const half2 x = __floats2half2_rn(v[e].x * near * (1.f + low.x), v[e].y * near * (1.f + low.y));
    const half2 y = __floats2half2_rn(v[e].z * near * (1.f + high.x), v[e].w * near * (1.f + high.y));
    const float2 p = __half22float2(x), q = __half22float2(y), g = as_floats(to_gain.x), h = as_floats(to_gain.y);
    gain[e] = warp_sum(dot(make_float4(p.x, p.y, q.x, q.y), make_float4(g.x, g.y, h.x, h.y))) * back[e];
    reinterpret_cast<uint2*>(hall.in[row] + turned_place(lane / 2, row))[lane % 2] = make_uint2(as_bits(x), as_bits(y));
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    Tile sum;
    sum.clear();
    const int row = min(e * Rows + seat.line, a.rows - 1);
    const Fourths x(hall.in[row], row, seat.group);
#pragma unroll
    for (int i = 0; i < 4; ++i) eight(sum, x[i], weights[i]);
    put_piece(hall.sums + e * 32, warp * 4 + seat.group, sum);
  }
  __syncthreads();
  ask();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = e * Rows + warp;
    if (row >= a.rows) continue;
    // Two lines a thread. The next kind reads sixteen lines of one row from all blocks.
    const float2 y = all_of<4>(hall.sums + e * 32, lane / 4 * 4, warp, lane % 4);
    Sheet& sheet = a.sheet();
    tell(reinterpret_cast<uint2*>(sheet.parts[row][lane / 8] + 4 * number) + lane % 8, make_uint2(shown(y.x * back[e]), shown(y.y * back[e])));
    if (lane < Quarters) tell(&sheet.about[row][lane][number], make_uint2(shown(squares[e]), shown(gain[e])));
  }
  __syncthreads();
  if (!t) add_after(&a.work->ready[a.page()]);
}

template <int Eights, class Round, class Ask>
__device__ __forceinline__ void inner(const Round& a, Hall<Eights>& hall, int row, int quarter, const Ask& ask) {
  const int t = in_side(), lane = t & 31, warp = t >> 5, block = t / 4;
  auto& in = hall.row;
  const unsigned number = a.page();
  uint4 part;
  uint2 about;
  Sheet& sheet = a.sheet();
  uint4* const parts = sheet.parts[row][quarter] + t;
  float2* const abouts = sheet.about[row][quarter] + block;
  first_sign(sheet.about[row][quarter] + (row * Quarters + quarter) % Downs);
  await([&] {
    part = look4(parts), about = look2(abouts);
    return there(part) && there(about);
  }, a.state);
  ask();
  *parts = {};
  if (t % 4 == 0) *abouts = {};
  // Sixteen blocks have a stream, two warps of threads: first the eight of a warp.
  float v[6] = {__uint_as_float(part.x), __uint_as_float(part.y), __uint_as_float(part.z), __uint_as_float(part.w), __uint_as_float(about.x), __uint_as_float(about.y)};
#pragma unroll
  for (int i = 0; i < 6; ++i) {
#pragma unroll
    for (int far = 4; far < 32; far *= 2) v[i] += __shfl_xor_sync(~0u, v[i], far);
  }
  if (lane < 4) *reinterpret_cast<float4*>(in.parts[warp] + 4 * lane) = make_float4(v[0], v[1], v[2], v[3]);
  if (!lane) in.squares[warp] = v[4], in.gains[warp] = v[5];
  __syncthreads();
  if (warp) return;
  if (lane < Streams) in.size[lane] = rsqrtf((in.squares[2 * lane] + in.squares[2 * lane + 1]) / Hidden + 1e-6f);
  __syncwarp();
  const auto over_streams = [&](auto of) {
    float y = 0.f;
#pragma unroll
    for (int s = 0; s < Streams; ++s) y = fmaf(in.size[s], of(2 * s) + of(2 * s + 1), y);
    return y;
  };
  if (lane < 16) {
    const float y = .25f * over_streams([&](int half_a_stream) { return in.parts[half_a_stream][lane]; });
    in.out[lane] = __float2half_rn(y / (1.f + expf(-y)));
  }
  __syncwarp();
  const int card = lane / 2;
  if (card < Cards) tell(a.at(card)->pages[number].from[a.rank].inner[row] + quarter * 16 + lane % 2 * 8, shown(as<uint4>(in.out)[lane % 2]));
  if (quarter) return;
  if (lane < Streams) {
    tell(&a.work->size[number][row][lane], __float_as_uint(in.size[lane]));
    if (a.inject) tell(&a.at(lane)->pages[number].from[a.rank].gains[row], shown(over_streams([&](int half_a_stream) { return in.gains[half_a_stream]; })));
  }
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
  Page& old = a.own().pages[(turn + 2) % 3];
  if (t < 8) {
    const int eight = number * 8 + t;
    *reinterpret_cast<uint4*>(old.from[eight / 128].inner[eight / 8 % Most] + eight % 8 * 8) = {};
  }
  if (!number && t < Most * Streams) a.work->size[(turn + 2) % 3][t / Streams][t % Streams] = 0.f;
  first_sign(page.from[number % Cards].inner[number / Cards % a.rows] + number / 16 * 16);
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = e * Rows + warp;
    if (row >= a.rows) continue;
    uint4 got;
    unsigned size;
    await([&] {
      got = look4(page.from[lane / 8].inner[row] + lane % 8 * 8), size = look(&a.work->size[turn][row][stream]);
      return there(got) && there(size);
    }, a.state);
    hall.inner[row][turned_place(lane, row)] = got;
    own[e] *= __uint_as_float(size);
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    Tile sum;
    sum.clear();
    const int row = min(e * Rows + seat.line, a.rows - 1);
    const Fourths x(hall.inner[row] + warp % 2 * (Inner / 16), row, seat.group);
#pragma unroll
    for (int i = 0; i < 4; ++i) eight(sum, x[i], weights[i]);
    put_piece(hall.sums + e * 32, warp * 4 + seat.group, sum);
  }
  __syncthreads();
  ask();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = e * Rows + warp;
    if (row >= a.rows) continue;
    const float2 pair = all_of<8>(hall.sums + e * 32, stream * 8, warp, channel / 2);
    float v = own[e] / (1.f + expf(-(channel % 2 ? pair.y : pair.x)));
    v += __shfl_xor_sync(~0u, v, 8);
    v += __shfl_xor_sync(~0u, v, 16);
    if (lane < 8) hall.hidden[row][lane] = __float2half_rn(.25f * v);
  }
  __syncthreads();
  const int card = lane / 8, row = t / 32 * Rows + lane % 8;
  if (warp < Eights && row < a.rows) tell(a.at(card)->pages[turn].from[a.rank].hidden[number][row], shown(as<uint4>(hall.hidden[row])[0]));
  const bool ends = a.ends();
  half* const tap = a.tap();
  if (!ends && !tap) return;
  first_sign(page.from[number % Cards].hidden[number][number / Cards % a.rows]);
  if (warp >= Eights) return;
  uint4 got{};
  uint4* const from = reinterpret_cast<uint4*>(page.from[card].hidden[number][row]);
  float gain = 0.f;
  const bool gains = !number && ends && a.inject;
  float* const told = page.from[card].gains + row;
  await([&] {
    if (row >= a.rows) return true;
    got = look4(from);
    if (gains) gain = __uint_as_float(look(told));
    return there(got) && (!gains || there(__float_as_uint(gain)));
  }, a.state);
  if (row >= a.rows) return;
  if (tap) *reinterpret_cast<uint4*>(tap + row * Tapped + card * Channels + number * 8) = got;
  if (!ends) return;
  *reinterpret_cast<uint4*>(a.hidden + row * Hidden + card * Channels + number * 8) = got;
  *from = {};
  if (gains) *told = 0.f;
  if (!number) a.gains[row * Streams + card] = gains ? 2.f / (1.f + expf(-.25f * gain)) : 0.f;
}

// The parts in the order in which blocks may take them: none waits for one behind it, on this card or another.
template <class Round>
__device__ __forceinline__ int parts(const Round& a) {
  return Downs + Quarters * a.rows + Ups;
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
