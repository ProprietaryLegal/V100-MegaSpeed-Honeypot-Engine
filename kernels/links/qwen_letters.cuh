// SPDX-License-Identifier: Apache-2.0
// What four cards tell each other in a round of up to eight rows.
//
// Nothing says that a word has come but the word itself: until then it is 0, and a sender writes a pair of zeros as a pair of minus zeros.
// So a value travels as a half, without a stamp, and whoever wants it reads one word instead of a count and then the word. Whoever has read
// a word makes it 0 again.
//
// There are three pages, taken in turn by the mixers of a round. A page is cleared at the latest in the turn after its own: no card can write
// into it before it has had this card's words of the turn between, and by then the launch that cleared it is over.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/warp.cuh"

namespace honeypot::qwen {

constexpr int Cards = 4, Rows = 8, Hidden = 2048;

struct Letter {  // from one card
  half sums[Rows][Hidden];            // what a half layer adds to the streams: this card's share
  half hidden[Rows][Hidden / Cards];  // what the mixer gives: its quarter
  half inner[Rows][256 / Cards];      // the mixer's narrow side: its quarter
  float gains[Rows];                  // for the next sums: one stream
  unsigned spare[56];
};
static_assert(sizeof(Letter) == 42240 && sizeof(Letter) % 256 == 0);

struct Page {
  Letter from[Cards];
};

struct Post {
  unsigned page;            // which one is this turn's; all cards count the same
  unsigned through, ready;  // counts of this card's own blocks, 0 between two launches
  unsigned spare[61];
  Page pages[3];
};
static_assert(sizeof(Post) == 507136);

__device__ __forceinline__ unsigned shown(unsigned pair) { return pair ? pair : 0x80008000u; }
__device__ __forceinline__ uint4 shown(uint4 v) { return make_uint4(shown(v.x), shown(v.y), shown(v.z), shown(v.w)); }
__device__ __forceinline__ unsigned shown(float value) {
  const unsigned bits = __float_as_uint(value);
  return bits ? bits : 0x80000000u;
}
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

// The warp looks until all its threads have what they want. A card that was in trouble keeps the others waiting: after a tenth of a second
// this card says so in its state, and once that is said no later wait is a long one, so that a round comes to its end. What it brings is
// then of no use to anybody.
constexpr unsigned Silence = 41;
template <class Look>
__device__ __forceinline__ void await(const Look& all_there, void* state) {
  uint64_t begun = 0;
  for (unsigned looks = 1; !__all_sync(~0u, all_there()); ++looks) {
    if (looks & 63) continue;
    uint64_t now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (!begun) begun = now;
    if (now - begun < 100'000'000 && !look(state)) continue;
    atomicCAS(static_cast<unsigned*>(state), 0u, Silence);
    return;
  }
}

}  // namespace honeypot::qwen
