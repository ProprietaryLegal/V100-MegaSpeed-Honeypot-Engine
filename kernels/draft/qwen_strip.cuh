// SPDX-License-Identifier: Apache-2.0
// What the launches of Qwen4's drafter on four cards have in common (qwen_past.cu, qwen_block.cu): its layers as they lie in the memory, and products of up to sixteen rows with eight
// rows of a matrix by a whole block of 512 threads. The history uses halves, the draft block four bits per weight and a half for every sixteen.
#pragma once
#include "../links/qwen_tiles.cuh"

namespace honeypot::drafting {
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

constexpr int Layers = 5, Blocks = 80, Warps = 16, Threads = 32 * Warps, Part = Hidden / Warps;  // a warp has so many places of a row
constexpr int Narrow = 128, Heads = 4, Own = Heads * Narrow;                                     // a head's width; heads of queries on a card
constexpr int Taps = 4, Fine = Hidden / 16, Deltas = Taps * Fine;                                // of the filters: two of the first, two of the second
constexpr int Inner = 6144 / Cards;
constexpr int Window = 2048, Slots = Window + 8;  // of the ring

// As the pack has it, but for the two matrices with this card's columns. What comes in twos is for the attention and for the gated product.
struct Filter {
  half base[Taps][Hidden], side[Deltas][Hidden];
};
template <int C = Cards, int Kv = 2>
struct LayerT {
  static constexpr int Heads = 16 / C, Own = Heads * Narrow, Inner = 6144 / C, KvHeads = Kv, KvWidth = Kv * Narrow;
  half norms[2][Hidden];
  Filter filters[2];
  half query_norm[Narrow], key_norm[Narrow];
  half keys[KvWidth][Hidden], values[KvWidth][Hidden], queries[Own][Hidden];
  half output[Hidden][Own];
  half gate[Inner][Hidden], up[Inner][Hidden];
  half down[Hidden][Inner];
};
using Layer = LayerT<Cards, 2>;
static_assert(sizeof(Layer) == 29401600 && sizeof(LayerT<1, 2>) == 98607616);
static_assert(sizeof(LayerT<Cards, 4>) == 31498752 && sizeof(LayerT<1, 4>) == 100704768);

// Eight places of all rows, together as a tile takes them: so the threads of a warp find what they bring side by side, in memory and in the block's own.
template <int Eights>
using Places = half[Rows * Eights][8];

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

// The rows' next `Count` times eight places, as soon as they are there. Every block begins at another place.
template <int Count, template <int> class Hall, int Eights, class D>
__device__ __forceinline__ void hear(Hall<Eights>& room, const D& d, const Places<Eights>* from) {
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
// Eight output rows by 128 input places in the order the tile consumes them.
// A lane has four groups of eight weights. Two neighbouring groups in a row
// share a scale. Lanes four apart bring two such pairs of scales between them.
struct Codes {
  uint4 words[32];
  unsigned scales[32];
};
static_assert(sizeof(Codes) == 640 && Part == 128);

struct Packed {
  uint4 words;
  unsigned scales;

  __device__ __forceinline__ static void soon(const Codes* at) {
    const int lane = self() & 31;
    if (lane < 10) asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(at) + lane * 64));
  }
  __device__ __forceinline__ void ask(const Codes* at) {
    const int lane = self() & 31;
    words = __ldcs(at->words + lane);
    scales = __ldcs(at->scales + lane);
  }
};

// Digits at 0, 2, 4, 6 are in the low sixteen bits and those at 1, 3, 5, 7
// in the high sixteen. In a half the steps from 1024 are whole units. Each
// digit is eight above its signed value. The multiply rounds once to a half.
__device__ __forceinline__ uint4 restored(unsigned w, half2 scale) {
  const auto low = [&](unsigned bits) {
    const half2 x = as_halves(0x64006400u | (bits & 0x000f000fu));
    return as_bits(__hmul2(__hsub2(x, __float2half2_rn(1032.f)), scale));
  };
  const auto high = [&](unsigned bits) {
    const half2 x = as_halves(0x64006400u | (bits & 0x00f000f0u));
    return as_bits(__hmul2(__hfma2(x, __float2half2_rn(1.f / 16), __float2half2_rn(-72.f)), scale));
  };
  return make_uint4(low(w), high(w), low(w >> 8), high(w >> 8));
}

template <int Eights>
__device__ __forceinline__ void multiply(Tile (&sum)[Eights], const uint4 (*x)[Rows * Eights], Packed& s, const Codes* next) {
  const Seat seat(self() & 31);
  const Packed now = s;
  if (next) s.ask(next);
  const unsigned other = __shfl_xor_sync(~0u, now.scales, 4);
  const unsigned a = (self() & 4) ? other : now.scales, b = (self() & 4) ? now.scales : other;
  const auto step = [&](int i, unsigned word, unsigned scale) {
    const uint4 w = restored(word, as_halves(scale));
#pragma unroll
    for (int e = 0; e < Eights; ++e) eight(sum[e], x[seat.group + 4 * i][e * Rows + turned(seat.line, seat.group)], w);
  };
  step(0, now.words.x, __byte_perm(a, a, 0x1010));
  step(1, now.words.y, __byte_perm(a, a, 0x3232));
  step(2, now.words.z, __byte_perm(b, b, 0x1010));
  step(3, now.words.w, __byte_perm(b, b, 0x3232));
}

template <int Eights>
__device__ __forceinline__ void clear(Tile (&sum)[Eights]) {
#pragma unroll
  for (int e = 0; e < Eights; ++e) sum[e].clear();
}
template <template <int> class Hall, int Eights>
__device__ __forceinline__ void put(Hall<Eights>& room, Tile (&sum)[Eights], int first = 0) {
  const int t = self();
#pragma unroll
  for (int e = 0; e < Eights; ++e) {
    add_groups(sum[e]);
    if (!(t & 12)) qwen::put_group(room.pieces[t >> 5][first + e], sum[e]);
  }
}
// A row's pair of columns, of `Many` warps from `from` on.
template <int Many, template <int> class Hall, int Eights>
__device__ __forceinline__ float2 total(const Hall<Eights>& room, int from, int piece, int row, int pair) {
  float2 v{};
#pragma unroll
  for (int i = 0; i < Many; ++i) {
    const float2 p = room.pieces[from + i][piece + row / Rows][row % Rows][pair];
    v.x += p.x, v.y += p.y;
  }
  return v;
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

}  // namespace honeypot::drafting
