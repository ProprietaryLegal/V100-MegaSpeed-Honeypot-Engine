// SPDX-License-Identifier: Apache-2.0
// What a walk goes through, and how its blocks keep each other's order.
//
// 160 blocks are on the card from the first step to the last, two on each of a V100's 80 processors. A block has a share in some steps and passes over the others.
// Whoever has done a share adds one to one of two counts, and a step says how far both counts must be before its shares may read what steps before it write. So
// nothing ends and begins between two steps, and a block can ask for the codes of its next matrix while others are still at the step before.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "list.h"

namespace honeypot::walk {

constexpr int Blocks = 160, BlockThreads = 256;
constexpr int MostRows = 16;  // of a walk on several cards; one card alone takes eight
constexpr int Apart = 32;  // from one count to the next: each has a line of the cache to itself
constexpr int Hands = 48;  // so many units of a matrix two blocks can share; for each a number behind the counts says for which exchange the first parts are there
static_assert(3 * Apart + Hands <= ROUND_COUNTS);
static_assert(3 * Apart <= ROUND_COUNTS);

// What a step is. From Turns to Within: only where several cards share a layer's matrices, shared.cuh, and there the head too, head.cuh. Between them: the drafter's layers on several
// cards, draft.cuh.
enum class Kind : int32_t { Matrix = 1, Look, Sums, Norms, Turns, Send, Take, Within, Deltas, First, Back, Heads, Second, Head, Twelve };

struct alignas(16) Step {
  Kind kind;
  int32_t first, blocks;  // the blocks first .. first + blocks - 1 have a share in it
  int32_t rows;
  uint32_t wants[2];  // how far the two counts must be
  int32_t tells;      // the count its shares are added to
  int32_t spare;
  alignas(16) unsigned char more[160];  // what its kind needs besides

  template <class T>
  __host__ __device__ __forceinline__ T& as() {
    static_assert(sizeof(T) <= sizeof more && alignof(T) <= 16);
    return reinterpret_cast<T&>(more);
  }
  template <class T>
  __host__ __device__ __forceinline__ const T& as() const {
    return const_cast<Step*>(this)->as<T>();
  }
};
static_assert(sizeof(Step) == ROUND_STEP_BYTES);

struct Walk {
  const Step* steps;
  uint32_t* counts;  // two, and how many blocks are through with the walk; `Apart` numbers from one to the next
  int count;         // of steps
  uint32_t* second = counts + Apart;  // handed over as well: worked out by a program it would take a register from the first step to the last
};

// A block's shared memory: room for whatever a step needs, its step and the one behind it. Two blocks on a processor may have 48 KB each in all.
#ifndef WALK_ROOM
#define WALK_ROOM 40960
#endif
struct Hall {
  alignas(16) float room[WALK_ROOM / 4];
  Step step, next;
  uint32_t turns[2 * MostRows];  // for shared.cuh: how often each row was sent before this walk; the second half for draft.cuh: the same by the filters' mail
  int share;                     // for look.cuh: which of its shares in a step a block is at
  uint32_t strips;               // for look.cuh: the rows where the strips of a round begin
  int chat, base;                // for look.cuh: the chat of a strip, and where in it the strip begins
  int number;                    // of the step behind this one, for on()
  uint32_t met;                  // for nano_seek.cuh: how many blocks have come to the meetings that this one was at
};

// A block at a step. The kinds of steps do their work through it: what they may read early they ask for first, then they wait, and when a share is done they tell.
class Here {
 public:
  // `from`: the step it begins with.
  __device__ __forceinline__ Here(const Walk& w, Hall& hall, int from = 0) : walk(w), hall_(hall) {
    if (threadIdx.x == 0) hall.number = from;
    ask(from);
  }

  const Walk& walk;
  __device__ __forceinline__ const Step& step() const { return hall_.step; }
  __device__ __forceinline__ float* room() const { return hall_.room; }
  __device__ __forceinline__ uint32_t (&turns() const)[2 * MostRows] { return hall_.turns; }
  __device__ __forceinline__ int& share() const { return hall_.share; }
  __device__ __forceinline__ uint32_t& strips() const { return hall_.strips; }
  __device__ __forceinline__ int& chat() const { return hall_.chat; }
  __device__ __forceinline__ int& base() const { return hall_.base; }
  __device__ __forceinline__ int block() const { return int(blockIdx.x) - step().first; }  // of those with a share in the step

  // Every thread goes on when the counts are where the step wants them, and may read what was written before.
  __device__ __forceinline__ void wait() {
    until(step().wants[0], step().wants[1]);
    put_down();
  }
  // And once more: until `shares` of this very step are done.
  __device__ __forceinline__ void wait_for_own(uint32_t shares) const {
    const Step& s = step();
    until(s.wants[0] + (s.tells ? 0 : shares), s.wants[1] + (s.tells ? shares : 0));
  }

  // A warp has done a share: all its threads have written. The same for a block.
  __device__ __forceinline__ void warp_tells() const {
    asm volatile("fence.acq_rel.gpu;");
    __syncwarp();
    if ((threadIdx.x & 31) == 0) atomicAdd(walk.counts + step().tells * Apart, 1u);
  }
  __device__ __forceinline__ void block_tells() const {
    asm volatile("fence.acq_rel.gpu;");
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(walk.counts + step().tells * Apart, 1u);
  }

  // Two blocks have parts of one unit. The first says that what it has added up lies there, for exchange number `exchange` of the walk; the second waits for that.
  __device__ __forceinline__ void hand_over(int unit, int exchange) const {
    asm volatile("fence.acq_rel.gpu;");
    __syncthreads();
    if (threadIdx.x == 0) __stcg(walk.counts + 3 * Apart + unit, uint32_t(exchange) + 1);
  }
  __device__ __forceinline__ void wait_for_hand(int unit, int exchange) const {
    if (threadIdx.x == 0) {
      uint32_t now;
      do asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(walk.counts + 3 * Apart + unit) : "memory");
      while (now < uint32_t(exchange) + 1);
    }
    __syncthreads();
  }

  // The step behind this one goes from registers to shared memory: when a block has waited, or before that where a step has no registers to spare.
  __device__ __forceinline__ void put_down() {
    if (!down_ && threadIdx.x < Quads) quads(hall_.next)[threadIdx.x] = coming_;
    coming_ = {};  // or the compiler keeps the registers: it does not see that nobody reads them again
    down_ = true;
  }

  // On to step number i; before that, step i + 1 is asked for.
  __device__ __forceinline__ void go_to(int i) {
    turn_over();
    ask(i + 1);
  }
  // On to the next step, for a walk whose steps have no register to spare for its number. False when there is none.
  __device__ __forceinline__ bool on() {
    const int number = turn_over();
    if (threadIdx.x == 0) hall_.number = number + 1;
    ask(number + 1);
    return number < walk.count;
  }

 protected:
  static constexpr int Quads = sizeof(Step) / 16;
  static __device__ __forceinline__ uint4* quads(Step& s) { return reinterpret_cast<uint4*>(&s); }

  __device__ __forceinline__ int turn_over() {
    put_down();
    __syncthreads();  // nobody reads the step before any more
    const int number = hall_.number;
    if (threadIdx.x < Quads) quads(hall_.step)[threadIdx.x] = quads(hall_.next)[threadIdx.x];
    __syncthreads();
    return number;
  }
  __device__ __forceinline__ void ask(int i) {
    coming_ = threadIdx.x < Quads && i < walk.count ? __ldg(reinterpret_cast<const uint4*>(walk.steps + i) + threadIdx.x) : uint4{};
    down_ = false;
  }
  // A plain load of a count could be answered by the processor's own cache for ever. One that acquires takes no longer than a relaxed one; with a
  // fence behind that a layer of eight waits took 2 us more (MEASURED).
  __device__ __forceinline__ void until(uint32_t first, uint32_t second) const {
    if (threadIdx.x == 0) {
      const auto reaches = [](const uint32_t* count, uint32_t wanted) {
        uint32_t now;
        do asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(count) : "memory");
        while (now < wanted);
      };
      reaches(walk.counts, first);
      if (second) reaches(walk.second, second);
    }
    __syncthreads();
  }

  Hall& hall_;
  uint4 coming_;
  bool down_;
};

}  // namespace honeypot::walk
