// SPDX-License-Identifier: Apache-2.0
// The memory in which a board's cards and the processor give each other an expert layer's rows, routes and sums (crates/deepseek/src/processor/service.rs has the same
// numbers). After PLI Labs V-4, v41ram/mailbox.h and card.cu. In words of four bytes.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace honeypot::mailbox {
constexpr int Experts = 384, Pairs = 2560, Rows = 4092, Cards = 4, Routes = 36;
constexpr int Here = 4;    // four words, a card each: its own part of this layer is done
constexpr int Done = 16;   // the last request of a prompt that has its answer
constexpr int Failed = 17;
constexpr int Picks = 32, Input = Picks + Rows * 12, Output = Input + Rows * Pairs;
// Behind the rows, for four orders by turns, since three can be in line: the experts that every layer of a round chose, for whoever keeps them on the cards
// (crates/deepseek/src/keeper.rs), and what a part of a prompt leaves. The number of an order says which place is its own.
constexpr int Log = Output + Rows * Pairs, Left = Log + 4 * 40 * Routes;
// A round's request: 36 routes, then its head, eight bytes each and written at once. The processor empties them when it has read them. So each says itself that it has come,
// and no card waits for a fence before it. The bells say whose quarter of the rows lies in `Input`: all four cards write theirs, before anybody knows whether the layer asks.
constexpr int Asks = Left + 4 * 2 * 40 * Experts, Bells = Asks + 80;
// The last request of a round that has its answer, said to each block of a card that waits for it in 32 bytes of its own. Loads of one place in the host's memory are
// answered one after the other: MEASURED on a V100, 20 blocks that ask for one word have it after 1.3 to 26 us, and after 1.3 us where they ask 32 bytes apart.
constexpr int Answered = Asks + 96, Waiting = 20, Apart = 8;
static_assert(Asks % 16 == 0 && Answered + Waiting * Apart < 84 << 18);
constexpr unsigned There = 1u << 31;  // in the lower word of each of the 37

// An answer that never comes. No layer of a round has this number.
constexpr unsigned Broken = ~0u;
// A route's word in the log, which says whose it is: so somebody can read a round's choice before it has ended, and never takes another round's for it.
__device__ __forceinline__ int logged(int expert, unsigned turn) { return expert | int(turn << 9); }

// The number of a layer's request. `turn`: the round's own, from its letter.
__device__ __forceinline__ unsigned number(const void* turn, int layer) { return *static_cast<const unsigned*>(turn) * 64 + layer + 1; }

__device__ __forceinline__ unsigned acquire(const unsigned* p) {
  unsigned value;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(p) : "memory");
  return value;
}
__device__ __forceinline__ void release(unsigned* p, unsigned value) { asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(value) : "memory"); }
}  // namespace honeypot::mailbox
