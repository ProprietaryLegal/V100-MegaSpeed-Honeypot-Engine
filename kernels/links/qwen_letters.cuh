// SPDX-License-Identifier: Apache-2.0
// What four cards tell each other in a launch of up to sixteen rows.
//
// Nothing says that a word has come but the word itself: until then it is 0, and a sender writes a pair of zeros as a pair of minus zeros.
// So a value travels as a half, without a stamp, and whoever wants it reads one word instead of a count and then the word. Whoever has read
// a word makes it 0 again.
//
// There are three pages, taken in turn by the mixers of a round. A page is cleared at the latest in the turn after its own: no card can write
// into it before it has had this card's words of the turn between, and by then the launch that cleared it is over. In a program that goes through
// several turns (qwen_walk.cuh) every block waits for that before it begins with one.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/patience.cuh"
#include "../common/warp.cuh"

namespace honeypot::qwen {

constexpr int Cards = 4, Hidden = 2048;
constexpr int Rows = 8, Most = 16;  // the rows of a tile of the tensor cores; those of a launch, which takes one eight or two

// From one card. A block has some places of all rows at a time. So these stand together, the rows one behind the other, and it tells them with one store: what
// crosses the links in pieces of 64 bytes and less, a row each, takes several times as long.
constexpr int Told = 32;  // places of the sums that a side of a block has
template <int C = Cards>
struct LetterT {
  half sums[Hidden / Told][Most][Told];     // what a half layer adds to the streams: this card's share
  half hidden[Hidden / C / 8][Most][8];     // what the mixer gives: this card's share
  half inner[Most][256 / C];                // the mixer's narrow side: this card's share
  float gains[4 / C][Most];                 // for the next sums: this card's stream(s)
  unsigned spare[C == 4 ? 48 : 64];
};
using Letter = LetterT<Cards>;
static_assert(sizeof(Letter) == 84224 && sizeof(Letter) % 256 == 0);
static_assert(sizeof(LetterT<1>) == 139776 && sizeof(LetterT<1>) % 256 == 0);

template <int C = Cards>
struct PageT {
  LetterT<C> from[C];
};
using Page = PageT<Cards>;

template <int C = Cards>
struct PostT {
  unsigned page;  // which one is this turn's; all cards count the same
  unsigned spare[63];
  PageT<C> pages[3];
};
using Post = PostT<Cards>;
static_assert(sizeof(Post) == 1010944 && sizeof(PostT<1>) == 419584);

template <int C>
__device__ __forceinline__ float* gain_of(PageT<C>& page, int stream, int row) {
  return &page.from[C == 4 ? stream : 0].gains[C == 4 ? 0 : stream][row];
}
template <int C>
__device__ __forceinline__ const float* gain_of(const PageT<C>& page, int stream, int row) {
  return &page.from[C == 4 ? stream : 0].gains[C == 4 ? 0 : stream][row];
}

__device__ __forceinline__ unsigned shown(unsigned pair) { return pair ? pair : 0x80008000u; }
__device__ __forceinline__ uint4 shown(uint4 v) { return make_uint4(shown(v.x), shown(v.y), shown(v.z), shown(v.w)); }
__device__ __forceinline__ unsigned shown(float value) {
  const unsigned bits = __float_as_uint(value);
  return bits ? bits : 0x80000000u;
}
__device__ __forceinline__ uint4 shown(float4 v) { return make_uint4(shown(v.x), shown(v.y), shown(v.z), shown(v.w)); }
__device__ __forceinline__ bool there(unsigned v) { return v != 0; }
__device__ __forceinline__ bool there(uint2 v) { return v.x && v.y; }
__device__ __forceinline__ bool there(uint4 v) { return v.x && v.y && v.z && v.w; }

// A word that another card or another block may just be writing.
__device__ __forceinline__ unsigned look(const void* at) {
  unsigned v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(at) : "memory");
  return v;
}
__device__ __forceinline__ uint2 look2(const void* at) {
  uint2 v;
  asm volatile("ld.relaxed.sys.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(at) : "memory");
  return v;
}
__device__ __forceinline__ uint4 look4(const void* at) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(at) : "memory");
  return v;
}
__device__ __forceinline__ void tell(void* at, unsigned v) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(at), "r"(v) : "memory");
}
__device__ __forceinline__ void tell(void* at, uint2 v) {
  asm volatile("st.relaxed.sys.global.v2.u32 [%0], {%1,%2};" :: "l"(at), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ void tell(void* at, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(at), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// The warp looks until all its threads have what they want, and rests between two looks: MEASURED, 2026-12-29, four V100s, 64 blocks of eight
// warps that want the same 4 KB from all cards have it after 9.7 us if they ask without a rest and after 2.1 with one, for the words that
// come over the links wait behind the questions. A card that was in trouble keeps the others waiting: after `Patience`
// this card says so in its state, and once that is said no later wait is a long one, so that a round comes to its end. What it brings is
// then of no use to anybody.
constexpr unsigned Silence = 41;
template <class Look>
__device__ __forceinline__ void await(const Look& all_there, void* state) {
  uint64_t begun = 0;
  for (unsigned looks = 1; !__all_sync(~0u, all_there()); ++looks) {
    __nanosleep(50);
    if (looks & 63) continue;
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (!begun) begun = now;
    if (__all_sync(~0u, now - begun < links::Patience && !look(state))) continue;  // as one: whoever gave up alone would be waited for
    atomicCAS(static_cast<unsigned*>(state), 0u, Silence);
    return;
  }
}

// The same for a thread's words at `at(0)` ... `at(N - 1)`, of which it does not want those that are nowhere. A look asks only for what has not been seen: so
// the last words do not wait behind questions that were answered long ago.
template <int N, class At>
__device__ __forceinline__ bool seen_all(uint4 (&got)[N], const At& at) {
  bool all = true;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const void* const from = at(i);
    if (from && !there(got[i])) got[i] = look4(from), all = all && there(got[i]);
  }
  return all;
}

}  // namespace honeypot::qwen
