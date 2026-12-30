// SPDX-License-Identifier: Apache-2.0
// Products of a launch's rows, eight in a tile, with a matrix of halves that lies in rows, on the tensor cores.
#pragma once
#include "../common/tensor.cuh"
#include "qwen_letters.cuh"

namespace honeypot::qwen {

// The thread's own number, read again: in a program of many parts what hangs on it is then worked out where it is used, and not kept in
// registers through all of them.
__device__ __forceinline__ int self() {
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}

// What hangs on this is worked out where it is wanted: the compiler would else do so once for all parts of a launch, and keep it in registers that it does not have.
template <class T>
__device__ __forceinline__ T here(T v) {
  asm volatile("" : "+r"(v));
  return v;
}

__device__ __forceinline__ float here(float v) {
  asm volatile("" : "+f"(v));
  return v;
}

// A block has one side of 256 threads, or two that do the same with other columns and share the rows: with sixteen rows these take 64 KB, so that
// a processor has room for them only once.
__device__ __forceinline__ int side() { return self() >> 8; }
__device__ __forceinline__ int in_side() { return self() & 255; }

// The sum of four products. It says itself which of them are rounded: left to the compiler, that would be another choice in every program that has this line, and
// a row is to have the same bits in all of them.
__device__ __forceinline__ float dot(float4 a, float4 b) { return fmaf(a.x, b.x, a.y * b.y) + fmaf(a.z, b.z, a.w * b.w); }

// What goes before a wait of many warps: one thread of a side asks for one word of what is wanted, and rests between two looks.
//
// Hundreds of warps that ask for everything again and again until it is there keep the second cache busy with their questions, and so stand in
// the way of the answer: what comes over the links has one door there and waits behind all of them. With eight rows the narrow side of a mixer
// took 5 to 18 us from card to card that way, where a word alone takes half a microsecond. After a thousandth of a second it is left to the
// wait behind it to say that nothing comes.
__device__ __forceinline__ void first_sign(const void* word) {
  if (!in_side()) {
#pragma unroll 1
    for (int looks = 0; looks < 2000 && !there(look(word)); ++looks) __nanosleep(50);
  }
  __syncthreads();
}

// Which line of a tile's left side, or of a group's right side, a lane feeds.
__device__ __forceinline__ int line_of(int lane) { return (lane & 3) + (lane >> 4) * 4; }

// Eight places for eight rows and eight columns: a group of eight lanes.
__device__ __forceinline__ void eight(Tile& sum, uint4 x, uint4 w) {
  sum.add_row_column(make_uint2(x.x, x.y), make_uint2(w.x, w.y));
  sum.add_row_column(make_uint2(x.z, x.w), make_uint2(w.z, w.w));
}

// Compute each address before the wait. All the mixer launches put their tiles in dynamic
// shared memory. Keep the byte offset so each later tile of the same shape needs just an addition.
template <class T>
__device__ __forceinline__ int spot(const T* what) {
  extern __shared__ __align__(256) char everything[];
  return here(int(reinterpret_cast<const char*>(what) - everything));
}
template <class T>
__device__ __forceinline__ T& at_spot(int at) {
  extern __shared__ __align__(256) char everything[];
  return *reinterpret_cast<T*>(everything + at);
}
// The same for a place in a card's memory.
template <class T>
__device__ __forceinline__ T* set(T* p) {
  asm volatile("" : "+l"(p));
  return p;
}

// The four groups' results of a warp in one: every group has the sum.
__device__ __forceinline__ void add_groups(Tile& t) {
  const auto all = [](float& v) { v += __shfl_xor_sync(~0u, v, 4), v += __shfl_xor_sync(~0u, v, 8); };
  all(t.v0), all(t.v1), all(t.v2), all(t.v3), all(t.v4), all(t.v5), all(t.v6), all(t.v7);
}

// Where numbers lie in shared memory so that lanes do not wait for each other. In a step of the clock this memory serves sixteen bytes for each of eight lanes, or
// eight for each of sixteen, if no two of them want different words of one bank; 128 bytes are one turn through all 32 banks. Eight lanes side by side are four
// lines of a tile in two groups. When each row lies a multiple of 128 bytes behind the one before, all four lines meet in one bank: a warp's load then takes sixteen
// steps and not four. MEASURED, four V100s, 2026-12-30: a half layer's last matrix took 4.2 us with eight rows and 1.4 with one, for the same products.
//
// A row's places, sixteen bytes each: turned by twice the row's number within each eight of them. So neither who writes a row nor who reads four rows side by side meets anybody.
__device__ __forceinline__ int turned_place(int place, int row) { return (place & ~7) | ((place + 2 * row) & 7); }
// Every fourth place of a row, from place `group` on: what a group of a warp's lanes takes. `line`: the row from a multiple of eight places on.
struct Fourths {
  const uint4 *even, *odd;
  __device__ __forceinline__ Fourths(const uint4* line, int row, int group) : even(line + ((group + 2 * row) & 7)), odd(line + (((group + 2 * row) & 7) ^ 4)) {}
  __device__ __forceinline__ uint4 operator[](int i) const { return (i & 1 ? odd : even)[4 * (i & ~1)]; }
};

// A group's 8 x 8 results, two columns in a number. Those that write together are four groups, those that read together two or four pieces of which each is four,
// eight or sixteen on from the one before: so what lies in a piece is turned by the piece's number.
using Piece = float2[8][4];
struct Turned {
  int row, pair;
  __device__ __forceinline__ explicit Turned(int number) : row((number & 2) ^ (number >> 2 & 3) ^ (number >> 4 & 3)), pair((number & 1) * 2) {}
  __device__ __forceinline__ Turned() : row(0), pair(0) {}
  template <class P>
  __device__ __forceinline__ auto& of(P& piece, int r, int p) const { return piece[r ^ row][p ^ pair]; }
};
__device__ __forceinline__ void put_group(Piece& piece, const Tile& t, const Turned& by = {}) {
  const Seat seat(self() & 31);
  const int c = (seat.column & 7) / 2;
  by.of(piece, seat.row, c) = make_float2(t.v0, t.v1);
  by.of(piece, seat.row + 2, c) = make_float2(t.v2, t.v3);
  by.of(piece, seat.row, c + 2) = make_float2(t.v4, t.v5);
  by.of(piece, seat.row + 2, c + 2) = make_float2(t.v6, t.v7);
}
// The same with its four places and those of the pieces that are added up worked out beforehand. `first`: a multiple of as many as are added up.
struct Four {
  static_assert(sizeof(Piece) == 256);
  int at[4];
  __device__ __forceinline__ Four(const Piece* pieces, int number) {
    const Seat seat(self() & 31);
    const Turned by(number);
    const int c = (seat.column & 7) / 2;
    const Piece& piece = pieces[number];
    // The pieces lie at multiples of 256 bytes: so two rows on and two pairs on are the same place with one bit changed, whatever the turn.
    at[0] = spot(&by.of(piece, seat.row, c)), at[1] = here(at[0] ^ 64), at[2] = here(at[0] ^ 16), at[3] = here(at[0] ^ 80);
  }
  // `on`: so many pieces behind these.
  __device__ __forceinline__ void put(const Tile& t, int on) const {
    at_spot<float2>(at[0] + on * int(sizeof(Piece))) = make_float2(t.v0, t.v1);
    at_spot<float2>(at[1] + on * int(sizeof(Piece))) = make_float2(t.v2, t.v3);
    at_spot<float2>(at[2] + on * int(sizeof(Piece))) = make_float2(t.v4, t.v5);
    at_spot<float2>(at[3] + on * int(sizeof(Piece))) = make_float2(t.v6, t.v7);
  }
};
template <int Pieces>
struct Added {
  static_assert(Pieces == 4 || Pieces == 8);
  int at[Pieces];
  __device__ __forceinline__ Added(const Piece* pieces, int first, int row, int pair) {
#pragma unroll
    for (int i = 0; i < Pieces; ++i) at[i] = i ? here(at[0] ^ (((i & 2) ^ (i >> 2 & 3)) * 32 + (i & 1) * 16)) : spot(&Turned(first).of(pieces[first], row, pair));
  }
  __device__ __forceinline__ float2 sum(int on) const {
    float2 v = at_spot<float2>(at[0] + on * int(sizeof(Piece)));
#pragma unroll
    for (int i = 1; i < Pieces; ++i) {
      const float2 p = at_spot<float2>(at[i] + (on + i) * int(sizeof(Piece)));
      v.x += p.x, v.y += p.y;
    }
    return v;
  }
};
// As piece `number` of many, turned by that.
__device__ __forceinline__ void put_piece(Piece* pieces, int number, const Tile& t) { put_group(pieces[number], t, Turned(number)); }
template <int Pieces>
__device__ __forceinline__ float2 all_of(const Piece* pieces, int first, int row, int pair) {
  float2 v = Turned(first).of(pieces[first], row, pair);
#pragma unroll
  for (int i = 1; i < Pieces; ++i) {
    const float2 p = Turned(first + i).of(pieces[first + i], row, pair);
    v.x += p.x, v.y += p.y;
  }
  return v;
}

}  // namespace honeypot::qwen
