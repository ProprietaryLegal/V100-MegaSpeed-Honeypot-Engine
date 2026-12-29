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
struct Work {
  uint4 parts[Most][Quarters][4 * Downs];  // 16 lines of each block's product
  float2 about[Most][Quarters][Downs];     // the squares of its columns, and its part of a gain
  float size[3][Most][Streams];            // what a stream is multiplied with
};
static_assert(sizeof(Work) == 295680);

template <int Eights>
struct Hall {
  Piece sums[32 * Eights];
  union {
    half in[Rows * Eights][Columns];
    half inner[Rows * Eights][Inner];
    half hidden[Rows * Eights][8];
    struct {
      float parts[8][16], squares[8], gains[8], size[Streams];
      half out[16];
    } row;
  };
};

struct Round {
  int rank, rows, incoming;
  void* state;
  Post *zero, *one, *two, *three;
  float* wide;
  const half *norm, *down, *up, *inject;  // inject: maybe none
  half* hidden;
  float* gains;
  Work* work;

  __device__ __forceinline__ Post* at(int card) const { return card < 2 ? (card ? one : zero) : (card == 2 ? two : three); }
  __device__ __forceinline__ Post& own() const { return *at(rank); }
};

template <class T, class U>
__device__ __forceinline__ const T* as(const U* p) {
  return reinterpret_cast<const T*>(p);
}

// What the halves of a half layer come to on this card, 32 columns of it, for all four cards: a warp a row, a lane a column.
__device__ __forceinline__ void send(const Round& a, unsigned page, int row, int first, float sum) {
  const int lane = self() & 31;
  const half own = __float2half_rn(sum);
  const unsigned pair = shown(__half_as_ushort(own) | __shfl_xor_sync(~0u, unsigned(__half_as_ushort(own)), 1) << 16);
  if (lane & 1) return;
#pragma unroll
  for (int k = 0; k < Cards; ++k) tell(a.at(k)->pages[page].from[a.rank].sums[row] + first + lane, pair);
}

// Always 0, which the compiler does not know: what is asked for behind it goes out when the answer `v` is there.
__device__ __forceinline__ int after(unsigned v) {
  int none;
  asm volatile("popc.b32 %0, %1;\n\tshr.u32 %0, %0, 6;" : "=&r"(none) : "r"(v));
  return none;
}

// Every part calls `ask` once, when its weights have come and little is left to do: then its block asks which part is next. Not before: a
// number that a busy block holds is work that no free block can take.

// 32 columns of the last matrix of a half layer of heads: this card has a quarter of its places. `seen`: gives the rows that the matrix takes,
// one behind the other, once this block's weights are on their way.
constexpr int Outs = Hidden / 32, Seen = 4096 / Cards;
template <int Eights, class From, class Ask>
__device__ __forceinline__ void out(const Round& a, Piece (&sums)[32 * Eights], int number, const half* matrix, const From& seen, const Ask& ask) {
  const int t = in_side(), lane = t & 31, warp = t >> 5;
  constexpr int Steps = Seen / 8 / 8;
  const Seat seat(lane);
  // Two warps for eight columns, each half of the places; a group of lanes every fourth eight of them.
  const uint4* w = as<uint4>(matrix + size_t(number * 32 + warp / 2 * 8 + seat.line) * 4096 + a.rank * Seen + warp % 2 * (Seen / 2)) + seat.group;
  // All of its weights before its rows are there, but four loads at a time: others wait for small answers behind them.
  const unsigned page = look(&a.own().page);
  uint4 weights[Steps];
#pragma unroll
  for (int i = 0; i < Steps; ++i) weights[i] = __ldcs(w + 4 * i + (i < 4 ? 0 : after(weights[i - 4].x)));
  const uint4* const rows = seen();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const uint4* x = rows + (min(e * Rows + seat.line, a.rows - 1) * 2 + warp % 2) * (Seen / 16) + seat.group;
    Tile sum;
    sum.clear();
#pragma unroll
    for (int i = 0; i < Steps; ++i) eight(sum, x[4 * i], weights[i]);
    put_group(sums + e * 32, warp * 4 + seat.group, sum);
  }
  __syncthreads();
  ask();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = e * Rows + warp;
    if (row >= a.rows) return;
    const float2 pair = all_of<8>(sums + e * 32, lane / 8 * 8, warp, lane % 8 / 2);
    send(a, page, row, number * 32, lane % 2 ? pair.y : pair.x);
  }
}

template <int Eights, class Ask>
__device__ __forceinline__ void down(const Round& a, Hall<Eights>& hall, int number, const Ask& ask) {
  const int t = in_side(), lane = t & 31, warp = t >> 5, stream = number / 16, first = number % 16 * Columns, at = stream * Hidden + first;
  const Seat seat(lane);
  // A warp has eight lines, a group of its lanes every fourth eight of the columns: so a load takes 64 bytes of each line.
  const uint4* w = as<uint4>(a.down + size_t(a.rank * Own + warp * 8 + seat.line) * (Streams * Hidden) + at) + seat.group;
  uint4 weights[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) weights[i] = __ldcs(w + 4 * i);
  const Page& page = a.own().pages[look(&a.own().page)];
  float back[Eights], squares[Eights], gain[Eights];
  float4* const wide = reinterpret_cast<float4*>(a.wide + (warp * Streams + stream) * Hidden + first) + lane;
  constexpr int Eight = Rows * Streams * Hidden / 4;  // from a row to the one eight behind it
  float4 v[Eights];
#pragma unroll
  for (int e = 0; e < Eights; ++e)
    if (e * Rows + warp < a.rows) v[e] = wide[e * Eight];
  const float2 low = as_floats(as<uint2>(a.norm + at)[lane].x), high = as_floats(as<uint2>(a.norm + at)[lane].y);
  const uint2 to_gain = a.inject ? as<uint2>(a.inject + size_t(a.rank) * (Streams * Hidden) + at)[lane] : uint2{};
  if (a.incoming) first_sign(page.from[number % Cards].sums[number / Cards % a.rows] + first);
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = e * Rows + warp;
    back[e] = squares[e] = gain[e] = 0.f;
    if (row >= a.rows) continue;
    if (a.incoming) {
      const float by = a.gains[row * Streams + stream];
      uint2 got[Cards];
      await([&] {
#pragma unroll
        for (int k = 0; k < Cards; ++k) got[k] = look2(page.from[k].sums[row] + first + 4 * lane);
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
    squares[e] = warp_sum(v[e].x * v[e].x + v[e].y * v[e].y + (v[e].z * v[e].z + v[e].w * v[e].w));
    const int power = (int(__float_as_uint(squares[e]) >> 23) - 127 - 7) >> 1;  // two to it: about the root of their mean
    const float near = __uint_as_float(unsigned(127 - power) << 23);
    back[e] = __uint_as_float(unsigned(127 + power) << 23);
    const half2 x = __floats2half2_rn(v[e].x * near * (1.f + low.x), v[e].y * near * (1.f + low.y));
    const half2 y = __floats2half2_rn(v[e].z * near * (1.f + high.x), v[e].w * near * (1.f + high.y));
    const float2 p = __half22float2(x), q = __half22float2(y), g = as_floats(to_gain.x), h = as_floats(to_gain.y);
    gain[e] = warp_sum(p.x * g.x + p.y * g.y + (q.x * h.x + q.y * h.y)) * back[e];
    reinterpret_cast<uint2*>(hall.in[row])[lane] = make_uint2(as_bits(x), as_bits(y));
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    Tile sum;
    sum.clear();
    const uint4* x = as<uint4>(hall.in[min(e * Rows + seat.line, a.rows - 1)]) + seat.group;
#pragma unroll
    for (int i = 0; i < 4; ++i) eight(sum, x[4 * i], weights[i]);
    put_group(hall.sums + e * 32, warp * 4 + seat.group, sum);
  }
  __syncthreads();
  ask();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = e * Rows + warp;
    if (row >= a.rows) continue;
    // Two lines a thread. The next kind reads sixteen lines of one row from all blocks.
    const float2 y = all_of<4>(hall.sums + e * 32, lane / 4 * 4, warp, lane % 4);
    tell(reinterpret_cast<uint2*>(a.work->parts[row][lane / 8] + 4 * number) + lane % 8, make_uint2(shown(y.x * back[e]), shown(y.y * back[e])));
    if (lane < Quarters) tell(&a.work->about[row][lane][number], make_uint2(shown(squares[e]), shown(gain[e])));
  }
  __syncthreads();
  if (!t) add_after(&a.own().ready);
}

template <int Eights, class Ask>
__device__ __forceinline__ void inner(const Round& a, Hall<Eights>& hall, int row, int quarter, const Ask& ask) {
  const int t = in_side(), lane = t & 31, warp = t >> 5, block = t / 4;
  auto& in = hall.row;
  const unsigned number = look(&a.own().page);
  uint4 part;
  uint2 about;
  uint4* const parts = a.work->parts[row][quarter] + t;
  float2* const abouts = a.work->about[row][quarter] + block;
  first_sign(a.work->about[row][quarter] + (row * Quarters + quarter) % Downs);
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

template <int Eights, class Ask>
__device__ __forceinline__ void up(const Round& a, Hall<Eights>& hall, int number, const Ask& ask) {
  const int t = in_side(), lane = t & 31, warp = t >> 5, first = a.rank * Channels + number * 8;
  const Seat seat(lane);
  const unsigned turn = look(&a.own().page);
  Page& page = a.own().pages[turn];
  // Two warps a stream, each half of the narrow side.
  const uint4* w = as<uint4>(a.up + size_t(warp / 2 * Hidden + first + seat.line) * Inner + warp % 2 * (Inner / 2)) + seat.group;
  uint4 weights[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) weights[i] = __ldcs(w + 4 * i);
  if (!t) until(&a.own().ready, Downs, a.state, Silence);  // the streams with what was added are there
  __syncthreads();
  // A warp a row of each eight, eight lanes a stream.
  const int stream = lane / 8, channel = lane % 8;
  float own[Eights];
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    const int row = e * Rows + warp;
    own[e] = 0.f;
    if (row < a.rows) own[e] = a.wide[(row * Streams + stream) * Hidden + first + channel] * (1.f + __half2float(a.norm[stream * Hidden + first + channel]));
  }
  // All blocks of the first kind have read the sums. What goes back to 0 here does so for sixteen rows: the turn before may have had more.
  if (a.incoming) *reinterpret_cast<uint4*>(page.from[t / 64].sums[t / 4 % Most] + number * 32 + t % 4 * 8) = {};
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
    reinterpret_cast<uint4*>(hall.inner[row])[lane] = got;
    own[e] *= __uint_as_float(size);
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    Tile sum;
    sum.clear();
    const uint4* x = as<uint4>(hall.inner[min(e * Rows + seat.line, a.rows - 1)] + warp % 2 * (Inner / 2)) + seat.group;
#pragma unroll
    for (int i = 0; i < 4; ++i) eight(sum, x[4 * i], weights[i]);
    put_group(hall.sums + e * 32, warp * 4 + seat.group, sum);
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
  if (warp < Eights && row < a.rows) tell(a.at(card)->pages[turn].from[a.rank].hidden[row] + number * 8, shown(as<uint4>(hall.hidden[row])[0]));
  first_sign(page.from[number % Cards].hidden[number / Cards % a.rows] + number * 8);
  if (warp >= Eights) return;
  uint4 got{};
  uint4* const from = reinterpret_cast<uint4*>(page.from[card].hidden[row] + number * 8);
  float gain = 0.f;
  const bool gains = !number && a.inject;
  float* const told = page.from[card].gains + row;
  await([&] {
    if (row >= a.rows) return true;
    got = look4(from);
    if (gains) gain = __uint_as_float(look(told));
    return there(got) && (!gains || there(__float_as_uint(gain)));
  }, a.state);
  if (row >= a.rows) return;
  *reinterpret_cast<uint4*>(a.hidden + row * Hidden + card * Channels + number * 8) = got;
  *from = {};
  if (gains) *told = 0.f;
  if (!number) a.gains[row * Streams + card] = gains ? 2.f / (1.f + expf(-.25f * gain)) : 0.f;
}

// The parts in the order in which blocks may take them: none waits for one behind it, on this card or another.
__device__ __forceinline__ int parts(const Round& a) { return Downs + Quarters * a.rows + Ups; }
template <int Eights, class Ask>
__device__ __forceinline__ void part(const Round& a, Hall<Eights>& hall, int number, const Ask& ask) {
  const int inners = number - Downs, ups = inners - Quarters * a.rows;
  if (inners < 0) down(a, hall, number, ask);
  else if (ups < 0) inner(a, hall, inners / Quarters, inners % Quarters, ask);
  else up(a, hall, ups, ask);
}

// Of one thread, when all blocks are through.
__device__ __forceinline__ void turn_page(const Round& a) {
  Post& own = a.own();
  own.through = own.ready = 0;
  own.page = (own.page + 1) % 3;
}

}  // namespace honeypot::qwen::mixer
