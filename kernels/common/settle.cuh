// SPDX-License-Identifier: Apache-2.0
// The end of a half of a DeepSeek layer and the start of the next one, for the rows of a round (links/six.cu) and for the drafter's
// guesses (draft/spark_settle.cu). PLI Labs' twelve-card build e1bc3acc3a2a355b: v41late6/settle.cu and v41draft5/settle.cu. Each of the two
// has its own arithmetic, a `Way`, and its sums keep their order. Changed: another cut, and nobody counts.
//
// Every card has made a part of each row's result. A part's words go to the other three cards, and the four are added in the order of the
// cards. With that and the coefficients of this half the four residual streams are updated, and the next half's normalized input is
// written. What the next half's own coefficients come from stays in this card's memory as partial sums: a block of the next launch makes them.
//
// The cut: 80 blocks, one on a unit, have 64 columns of every row. One warp takes a row all the way: it sends its words before it asks
// for anything else, since three cards wait for them, hears the others', mixes the streams, and knows the row's length as soon as the
// other blocks have told their squares. Twelve warps beside them make the products with the 24 rows of fn. A unit needs 25 KB of those.
//
// A mail has two banks of a slot a card. A word there says itself whether it has come: one NaN's bits mean that it has not, and whoever
// has read a word writes them again. Before a card can enter turn i + 2 it has read every word of i + 1, so every card has finished i.
// Of which launch a square is, its sign says: none is negative, so the sign is free, and it turns with every launch, for rows that are
// not there as well. The bank turns with it. All units ask for all squares at once, so these lie apart (apart.cuh).
#pragma once
#include "apart.cuh"
#include "balance.cuh"
#include "door.hpp"
#include "patience.cuh"
#include "warp.cuh"

namespace honeypot::settle {
using streams::add, streams::mul;
constexpr int Hidden = streams::Hidden, Strips = streams::Strips, Strip = streams::Strip, Sums = streams::Sums;
constexpr int Cards = 4, Pairs = Strip / 2;               // a lane has two columns
constexpr int F = 4, Groups = 6, Teams = 2, Products = 24;  // products a thread; warps for all 24; and those twice, for every other row
constexpr unsigned Empty = 0x7f7f7f7fu, Sign = 0x80000000u;
static_assert(F * Groups == Products && Products < Sums);

struct Take {
  unsigned* mail[Cards];  // each [2 banks][4 cards][Way::Slot]
  unsigned* fault;
  int rank, rows;
  const half2 *part, *routes;
  const float* weights;
  float* wide;
  const float *mix, *pre;
  const void* next;
  half* hidden;
  float *flat, *sums;
  unsigned* told;
  half* tap;
};

__device__ __forceinline__ void send(unsigned* to, unsigned value) { *const_cast<volatile unsigned*>(to) = value; }
__device__ __forceinline__ unsigned get(const unsigned* from) { return *const_cast<const volatile unsigned*>(from); }
__device__ __forceinline__ unsigned long long now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// How a word says that it has not come, and what goes in the place of one that would say so. Finite numbers and signed zeros go as they are.
struct Halves {
  __device__ __forceinline__ static unsigned empty(unsigned word) { return __vcmpeq2(word, Empty); }
  __device__ __forceinline__ static unsigned escape(unsigned word) { return word ^ (empty(word) & 0x017f017fu); }
};
struct Floats {
  __device__ __forceinline__ static unsigned empty(unsigned word) { return word == Empty; }
  __device__ __forceinline__ static unsigned escape(unsigned word) { return word ^ empty(word); }
};

// N words of this card's, from place `at` of its slot on, to the other three.
template <class Way, int N>
__device__ __forceinline__ void tell(const Take& a, unsigned bank, int at, const unsigned (&mine)[N]) {
#pragma unroll
  for (int r = 0; r < Cards; ++r)
#pragma unroll
    for (int i = 0; r != a.rank && i < N; ++i) send(a.mail[r] + (bank * Cards + a.rank) * Way::Slot + at + i, mine[i]);
}
template <class Way, int N>
__device__ __forceinline__ void hear(const Take& a, unsigned bank, int at, const unsigned (&mine)[N], unsigned (&w)[Cards][N]) {
  unsigned* const slot = a.mail[a.rank] + bank * Cards * Way::Slot + at;
  const unsigned long long until = now() + links::Patience;
  while (true) {
    unsigned missing = 0;
#pragma unroll
    for (int r = 0; r < Cards; ++r)
#pragma unroll
      for (int i = 0; i < N; ++i) w[r][i] = r == a.rank ? mine[i] : get(slot + r * Way::Slot + i), missing |= Way::Word::empty(w[r][i]);
    if (!missing) break;
    if (now() > until) {
#pragma unroll
      for (int r = 0; r < Cards; ++r)
#pragma unroll
        for (int i = 0; i < N; ++i)
          if (Way::Word::empty(w[r][i])) *a.fault = 4u + r;
      break;
    }
  }
#pragma unroll
  for (int r = 0; r < Cards; ++r)
#pragma unroll
    for (int i = 0; r != a.rank && i < N; ++i) send(slot + r * Way::Slot + i, Empty);
}

// The squares of a row's strips.
struct Told {
  unsigned *row, *own;
  unsigned bank, sign;  // the bank of this launch, and the sign of its squares: the other one than the last launch's
  __device__ __forceinline__ Told(unsigned* told, int which, int strip) : row(told + apart(which * Strips)), own(row + apart(strip)), bank(*own >> 31), sign((bank ^ 1) << 31) {}
  __device__ __forceinline__ void tell(float square) const { send(own, (__float_as_uint(square) & ~Sign) | sign); }
  // `ask` brings N of them, or leaves alone what this lane has none for. They are there when all of a warp's have the sign.
  template <int N, class Ask>
  __device__ __forceinline__ void hear(unsigned* fault, float (&square)[N], Ask&& ask) const {
    unsigned v[N];
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = sign;
    const unsigned long long until = now() + links::Patience;
    while (true) {
      ask(v);
      unsigned old = 0;
#pragma unroll
      for (int i = 0; i < N; ++i) old |= v[i] ^ sign;
      if (__all_sync(~0u, (old & Sign) == 0)) break;
      if (__any_sync(~0u, now() > until)) {
        *fault = 3;
        break;
      }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) square[i] = __uint_as_float(v[i] & ~Sign);
  }
};

// N sums over a warp, lanes 16 apart first, then 8, 4, 2, 1, each lane keeping half of them while more than one is left. Lane k * 32 / N ends with sum k.
template <int N>
__device__ __forceinline__ float fold(const float (&v)[N], int step = 16) {
  if constexpr (N == 1) {
    float s = v[0];
#pragma unroll
    for (int i = step; i; i >>= 1) s = add(s, __shfl_xor_sync(~0u, s, i));
    return s;
  } else {
    const bool upper = threadIdx.x & step;
    float kept[N / 2];
#pragma unroll
    for (int i = 0; i < N / 2; ++i) kept[i] = add(upper ? v[i + N / 2] : v[i], __shfl_xor_sync(~0u, upper ? v[i] : v[i + N / 2], step));
    return fold<N / 2>(kept, step >> 1);
  }
}

// The rows' warps go on where the others wait for them: behind their sends, and when a row's new streams lie in shared memory.
enum { Sent = 1, Mixed = 2 };
template <int Which, int Threads>
__device__ __forceinline__ void done() { asm volatile("bar.arrive %0, %1;" :: "n"(Which), "n"(Threads) : "memory"); }
template <int Which, int Threads>
__device__ __forceinline__ void wait() { asm volatile("bar.sync %0, %1;" :: "n"(Which), "n"(Threads) : "memory"); }
template <class Way>
constexpr int Threads = 32 * (Way::Rows + (Way::End ? 0 : Groups * Teams));
template <class Way>
using Streams = float2[Way::Rows][4][Pairs];

// A row of the block's columns, two for each lane.
template <class Way, class T>
__device__ __forceinline__ void row_of(const T& a, const streams::Half& next, Streams<Way>& mixed, int row) {
  const int lane = threadIdx.x & 31, strip = blockIdx.x, col = strip * Strip + 2 * lane, at = (row * (Hidden / 2) + strip * Pairs + lane) * Way::N;
  const Told told(a.told, row, strip);
  const bool there = row < a.rows;
  unsigned mine[Way::N] = {};
  if constexpr (requires { Way::first(a); }) Way::first(a);
  if (there) Way::part(a, row, mine), tell<Way>(a, told.bank, at, mine);
  if constexpr (!Way::End) done<Sent, Threads<Way>>();
  if (!there) {
    if constexpr (!Way::End) done<Mixed, Threads<Way>>();
    if (!lane) told.tell(0.f);
    return;
  }
  unsigned norm = 0;
  if constexpr (!Way::End) norm = __ldcs(reinterpret_cast<const unsigned*>(next.norm + col));  // asked for now: at the end it would be waited for
  float2* const wide = reinterpret_cast<float2*>(a.wide + row * 4 * Hidden + col);
  const float4* const mix = reinterpret_cast<const float4*>(a.mix + row * streams::Mix);
  const float4 gain = mix[0], reads = *reinterpret_cast<const float4*>(a.pre + row * 4);
  float2 n[4], old[4];
  float m[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    old[i] = __ldcs(wide + i * (Hidden / 2));
    const float4 v = mix[1 + i];
    m[0][i] = v.x, m[1][i] = v.y, m[2][i] = v.z, m[3][i] = v.w;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) n[j] = Way::linear(old, m[j]);
  unsigned w[Cards][Way::N];
  hear<Way>(a, told.bank, at, mine, w);
  const float2 u = Way::whole(w);
  const float by[4] = {gain.x, gain.y, gain.z, gain.w}, into[4] = {reads.x, reads.y, reads.z, reads.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) n[j] = make_float2(Way::more(n[j].x, by[j], u.x), Way::more(n[j].y, by[j], u.y));
  if constexpr (!Way::End) {
#pragma unroll
    for (int j = 0; j < 4; ++j) mixed[row][j][lane] = n[j];
    done<Mixed, Threads<Way>>();
  }
  const float2 c = Way::collapsed(n, into);
  if constexpr (Way::End) {  // nothing follows but the head: the streams stay as they were
    reinterpret_cast<float2*>(a.flat + row * Hidden + col)[0] = c;
    if (!lane) told.tell(0.f);
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) __stcs(wide + j * (Hidden / 2), n[j]);  // nothing reads them before the next half's exchange
    if (a.tap)
      reinterpret_cast<half2*>(a.tap + row * Hidden + col)[0] = __floats2half2_rn(
          (((n[0].x + n[1].x) + n[2].x) + n[3].x) * 0x1p-8f,
          (((n[0].y + n[1].y) + n[2].y) + n[3].y) * 0x1p-8f);
    const float squares[2] = {Way::squares(n), Way::square(c)};
    const float square = fold(squares);
    if (lane == 0) a.sums[(row * Strips + strip) * Sums + Products] = square;
    if (lane == 16) told.tell(square);
    const float by_length = streams::inverse_rms(Way::length(told, a.fault), Hidden);
    reinterpret_cast<half2*>(a.hidden + row * Hidden + col)[0] =
        __floats2half2_rn(mul(mul(c.x, by_length), __uint_as_float(norm << 16)), mul(mul(c.y, by_length), __uint_as_float(norm & 0xffff0000u)));
  }
}

// Four of the products with fn of every other row. The weights are asked for behind the rows' words, for a load is answered in its turn.
template <class Way>
__device__ __forceinline__ void products_of(const Take& a, const streams::Half& next, const Streams<Way>& mixed, int own) {
  const int lane = threadIdx.x & 31, strip = blockIdx.x, group = own % Groups;
  wait<Sent, Threads<Way>>();
  float2 weights[F][4];
  const float* fn = next.fn + group * (F * 4 * Hidden) + strip * Strip + 2 * lane;
#pragma unroll
  for (int f = 0; f < F; ++f)
#pragma unroll
    for (int i = 0; i < 4; ++i) weights[f][i] = __ldcs(reinterpret_cast<const float2*>(fn + (f * 4 + i) * Hidden));
  wait<Mixed, Threads<Way>>();
#pragma unroll 1
  for (int row = own / Groups; row < a.rows; row += Teams) {
    const float2 v[4] = {mixed[row][0][lane], mixed[row][1][lane], mixed[row][2][lane], mixed[row][3][lane]};
    float product[F];
#pragma unroll
    for (int f = 0; f < F; ++f) product[f] = Way::dot(v, weights[f]);
    const float sum = fold(product);
    if (lane % (32 / F) == 0) a.sums[(row * Strips + strip) * Sums + group * F + lane / (32 / F)] = sum;
  }
}

// Way: Rows, Slot, N words a lane and their kind Word; End, with no next half; part, whole, linear, more, collapsed, squares, square, dot, length. And first, if all the
// rows' warps have something to wait for before they send. `T`: `Take` and what the way needs beside it.
template <class Way, class T = Take>
__global__ void __launch_bounds__(Threads<Way>, 1) settle(const __grid_constant__ T a) {
  const streams::Half next(a.next);
  const int warp = threadIdx.x / 32;
  __shared__ Streams<Way> mixed;
  if (warp < Way::Rows)
    row_of<Way>(a, next, mixed, warp);
  else if constexpr (!Way::End)
    products_of<Way>(a, next, mixed, warp - Way::Rows);
}
template <class Way, class T = Take>
int32_t run(const char* door, const T& a, void* queue) { return launch_together(door, settle<Way, T>, Strips, Threads<Way>, a, queue); }
}  // namespace honeypot::settle
