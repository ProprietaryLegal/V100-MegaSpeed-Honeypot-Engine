// SPDX-License-Identifier: Apache-2.0
// The attention of a round as two steps: attention/round.cuh, with the counts of a walk where the programs of their own end or have a meeting of all blocks.
#pragma once

#include "../attention/chats.cuh"
#include "../attention/four_rows.cuh"
#include "step.cuh"

namespace honeypot::walk {

static_assert(Blocks == honeypot::Blocks && BlockThreads == honeypot::Threads && sizeof Hall::room >= RoomFloats * sizeof(float));
static_assert(sizeof Hall::room == (32 + 2 * 64) * Head * sizeof(half) && BlockThreads == 2 * grouped::FourThreads);

struct LookStep {
  grouped::Rounds rounds;  // of one chat only what is in `all`
  int window;              // over the last 2,048 rows, not the whole chat
};

// The blocks that have nothing but one part of this to do: they ready the queries of a row and eight heads, or keep K and V of a head and eight rows, before anybody looks.
template <class F>
__host__ __device__ constexpr int readied(int rows) { return rows * F::Groups; }
template <class F>
__host__ __device__ constexpr int before_looking(int rows) { return readied<F>(rows) + (rows + 7) / 8 * F::KvHeads; }
// Blocks that look at one chat, and blocks that add up what was found.
template <class F>
constexpr int looks = F::Tiles * F::Groups;
// One chat's rows are shared by two such sets of blocks as long as each block has a processor to itself.
template <class F>
__host__ __device__ constexpr int sharing(int rows) { return rows > 1 && 2 * looks<F> <= Blocks / 2 ? 2 : 1; }
template <class F>
constexpr int added_up(int rows) { return rows * 8 * F::Groups / F::Teams; }

// What must be there before anybody looks: the first blocks have a part each of that, and then all wait until it is done. The rows of all chats lie behind each other, and nothing of this asks
// whose they are. In two halves for look(): what a processor asks for comes back in the order in which it asked, so a block does its part before it asks for keys.
template <class F>
struct Readying {
  Here& here;

  __device__ __forceinline__ void first() const {
    const auto round = [&]() -> const Round& { return here.step().as<LookStep>().rounds.all; };
    const int mine = here.block(), rows = here.step().rows, queries = readied<F>(rows);
    if (mine >= before_looking<F>(rows)) return;
    here.wait();
    if (mine < queries) ready_queries<F>(round(), mine % F::Groups, mine / F::Groups);
    else grouped::keep_part<F>(round(), mine - queries);
    here.block_tells();
  }
  __device__ __forceinline__ void operator()() const {
    const int before = before_looking<F>(here.step().rows);
    if (here.block() >= before) here.wait();
    here.wait_for_own(before);
  }
};
template <class F>
__device__ __forceinline__ void ready_rows(Here& here) {
  const Readying<F> ready{here};
  ready.first();
  ready();
}

// Where the strips of a round's chats begin: at the first row of each and at every `Rows`-th behind it, a bit a row.
template <int Rows>
__device__ __forceinline__ void mark_strips(Here& here, const grouped::Rounds& rounds) {
  static_assert(MostRows <= 16 && 16 % Rows == 0);
  constexpr uint32_t Every = ~0u / ((1u << Rows) - 1u);  // the bits 0, Rows, 2 Rows ...
  const int t = threadIdx.x;
  if (t == 0) here.strips() = 0;
  __syncthreads();
  if (t < rounds.chats) {
    const int first = __ldg(rounds.starts + t), end = __ldg(rounds.starts + t + 1);
    atomicOr(&here.strips(), Every << first & (1u << end) - 1u);
  }
  __syncthreads();
}

// A block finds what its tiles of the keys give for eight heads of every row of a chat, and goes on to its next chat. The first blocks do the work before that on
// the way, while their first keys come.
template <class F, bool Several>
__device__ __forceinline__ void look_step(Here& here) {
  // Asked again wherever it is needed, so that nothing of it takes up registers in between.
  const auto rounds = [&]() -> const grouped::Rounds& { return here.step().as<LookStep>().rounds; };
  if constexpr (!Several) {
    const auto where = [&]() __attribute__((always_inline)) {
      const int of = here.block() % looks<F>, sets = sharing<F>(here.step().rows), each = (here.step().rows + sets - 1) / sets;
      return Stand{of / F::Tiles, of % F::Tiles, here.block() / looks<F> * each, each};
    };
    look<F, true>([&] { return rounds().all; }, where, here.room(), Readying<F>{here});
  } else {
    // While the step behind this one is on its way to where it does not take registers through the loop, so is where this block's first chat begins.
    asm volatile("prefetch.global.L1 [%0];" ::"l"(rounds().starts + here.block() / looks<F>));
    here.put_down();
    if (threadIdx.x == 0) here.share() = here.block();
    // Of chats with few rows a block takes two tiles at once, each for a strip of up to four warps, if that way it comes back less often.
    constexpr int Strip = grouped::RowsPerStrip<F>, Half = F::Tiles / 2, Pairs = Half * F::KvHeads;
    const auto chats = [&] { return rounds().chats * looks<F>; };
    const auto strips = [&] { return __popc(here.strips()) * Pairs; };
    const auto often = [&](int shares) { return (shares + here.step().blocks - 1) / here.step().blocks; };
    const auto next = [&]() __attribute__((always_inline)) {
      __syncthreads();
      if (threadIdx.x == 0) here.share() += here.step().blocks;
      __syncthreads();
    };
    const auto meanwhile = [&]() __attribute__((always_inline)) {
      if (here.share() < here.step().blocks) ready_rows<F>(here);
    };
    mark_strips<Strip>(here, rounds());
    if (often(strips()) < often(chats())) {
      if (here.share() >= strips()) ready_rows<F>(here);  // without a strip, but nobody may tell of this step before the rows are ready
      while (here.share() < strips()) {
        {
          const int strip = here.share() / Pairs, lane = threadIdx.x & 31;
          const uint32_t begins = here.strips();
          const int row = __ffs(__ballot_sync(~0u, begins >> lane & 1u && __popc(begins & (1u << lane) - 1u) == strip)) - 1, chat = rounds().owner(row);
          if (threadIdx.x == 0) here.chat() = chat, here.base() = row - __ldg(rounds().starts + chat);
        }
        __syncthreads();
        const auto where = [&] {
          const int of = here.share() % Pairs;
          return grouped::Place{of / Half, of % Half * 2, here.base()};
        };
        grouped::four<F, 2, true>([&] { return rounds().template chat<F>(here.chat()); }, where, reinterpret_cast<half*>(here.room()), meanwhile, __ldg(rounds().starts + here.chat()));
        next();
      }
    } else {
      const auto chat = [&] { return here.share() / looks<F>; };
      const auto where = [&] {
        const int of = here.share() % looks<F>;
        return Stand{of / F::Tiles, of % F::Tiles};
      };
      while (here.share() < chats()) {
        look<F, true>([&] { return rounds().template chat<F>(chat()); }, where, here.room(), meanwhile, __ldg(rounds().starts + chat()));
        next();
      }
    }
  }
  here.block_tells();
}

// A block, or half of one, adds up a head of a row.
template <class F, bool Several>
__device__ __forceinline__ void sums_step(Here& here) {
  const int mine = here.block();
  const grouped::Rounds& rounds = here.step().as<LookStep>().rounds;
  if constexpr (!Several) {
    here.wait();
    add_up<F>(rounds.all, mine % F::Groups, mine / F::Groups, here.room());
  } else {
    constexpr int Each = 8 / F::Teams;  // blocks for eight heads of a row
    const int block = mine / F::Groups, chat = rounds.owner(block / Each), first = __ldg(rounds.starts + chat);
    const Round round = rounds.chat<F>(chat, first, __ldg(rounds.starts + chat + 1));
    here.wait();
    add_up<F>(round, mine % F::Groups, block - first * Each, here.room());
  }
  here.block_tells();
}

// Either of the two, with the form for a layer that looks at a window or for one that looks at the whole chat.
template <class InWindow, class InAll, bool Several>
__device__ __forceinline__ void look_or_sums(Here& here, Kind kind) {
  const bool window = here.step().as<LookStep>().window;
  if (kind == Kind::Look) {
    if (window) look_step<InWindow, Several>(here);
    else look_step<InAll, Several>(here);
  } else {
    if (window) sums_step<InWindow, Several>(here);
    else sums_step<InAll, Several>(here);
  }
}

}  // namespace honeypot::walk
