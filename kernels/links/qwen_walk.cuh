// SPDX-License-Identifier: Apache-2.0
// What is different for a half layer that is one turn of several in one program (round/qwen_layers.cu).
//
// Between two launches a card does nothing for a microsecond, and longer than that at half its strength: the last blocks of the one launch wait
// for small answers, the first ones of the next bring their text and ask for their first weights. In a walk a block that has nothing left to
// do in one turn begins with the next. What the turns give each other are the letters that the cards tell each other anyway (qwen_letters.cuh):
// so nobody waits until all of a turn's rows are written down as numbers. Whoever reads a word waits until it is there.
//
// Several turns are under way at once, but never three: a block begins with a turn when the one before the last is over, which is when all blocks
// have left it and the last of them has cleared what they left. So a turn may write where the one before the last has read, and all that it reads of
// it with plain loads is fresh, for the wait empties the processor's own cache. What two turns behind each other share needs more: they have
// their sums on two sheets, and what a turn reads of the streams, its rows and its gains comes past that cache.
#pragma once
#include "qwen_mixer.cuh"

namespace honeypot::qwen::walked {

using mixer::as;

// One for each turn of a walk, all 0 before it and behind it.
struct Count {
  unsigned next;     // the first number that no block has taken yet
  unsigned through;  // blocks that have left the turn, and one more when it is over
};

// A turn's mixer and all that it has to know of the walk. The host writes it but for the pages.
template <int C = Cards, class Loader = weights::Half>
struct TurnT : mixer::RoundT<C, Loader> {
  half* taps;               // where the drafter wants the rows that come out of this turn, or none
  int number, last;         // which one of the walk; which one the walk ends with
  unsigned now, before;     // the pages of this turn and of the one before it

  __device__ __forceinline__ void open(unsigned first) { now = (first + number) % 3, before = (first + number + 2) % 3; }

  __device__ __forceinline__ unsigned page() const { return now; }
  __device__ __forceinline__ mixer::SheetT<C>& sheet() const { return this->work->sheets[number & 1]; }
  // The turn before has written them down when its mixer's first parts are done.
  __device__ __forceinline__ void await_streams() const {
    if (!number) return;
    if (!in_side()) until(&this->work->ready[before], mixer::Downs, this->state, Silence);
    __syncthreads();
  }
  __device__ __forceinline__ float gain(int row, int stream) const {
    if (!number) return __ldcg(&this->gains[row * mixer::Streams + stream]);
    const float* const told = gain_of(this->own().pages[before], stream, row);
    unsigned got;
    await([&] { return there(got = look(told)); }, this->state);
    return 2.f / (1.f + expf(-.25f * __uint_as_float(got)));
  }
  __device__ __forceinline__ bool ends() const { return number == last; }
  __device__ __forceinline__ half* tap() const { return taps; }
};
using Turn = TurnT<Cards>;

// The rows that a turn takes: the first one those that lie in this card's memory, any other what the cards tell, each a share of the places.
template <int C = Cards, class Loader = weights::Half>
struct RowsT {
  const TurnT<C, Loader>& turn;
  __device__ __forceinline__ const uint4* at(int row, int eight) const {
    constexpr int Each = Hidden / 8 / C;
    if (!turn.number) return as<uint4>(turn.hidden) + row * (Hidden / 8) + eight;
    return as<uint4>(turn.own().pages[turn.before].from[eight / Each].hidden[eight % Each][row]);
  }
  // Of a block, before all its warps ask: a word of each card's is there. The parts of a card's mixer end at about the same time.
  __device__ __forceinline__ void sign(int some) const {
    constexpr int Each = Hidden / 8 / C;
    const int card = in_side();
    if (!turn.number) return;
    if (card < C) {
      some = here(some);
      const uint4* const word = at(some % turn.rows, card * Each + some * 29 % Each);
#pragma unroll 1
      for (int looks = 0; looks < 2000 && !there(look(word)); ++looks) __nanosleep(50);
    }
    __syncthreads();
  }
  template <int N, class At>
  __device__ __forceinline__ void bring(uint4 (&got)[N], const At& at) const {
#pragma unroll
    for (int i = 0; i < N; ++i) got[i] = {};
    if (turn.number) {
      await([&] { return seen_all(got, at); }, turn.state);
    } else {
#pragma unroll
      for (int i = 0; i < N; ++i) got[i] = __ldcg(at(i));
    }
  }
  // With one address for all of them: Step is a card's share or an even part of it.
  template <int Step, int N>
  __device__ __forceinline__ void every(uint4 (&got)[N], int row, int first) const {
    constexpr int Each = Hidden / 8 / C;
    static_assert(Each % Step == 0 && sizeof(LetterT<C>) % 16 == 0);
    const uint4* const from = at(row, first);
#pragma unroll
    for (int i = 0; i < N; ++i) got[i] = {};
    if (turn.number) {
      await([&] { return seen_all(got, [&](int i) { return from + i * Step / Each * int(sizeof(LetterT<C>) / 16) + i * Step % Each * Most; }); }, turn.state);
    } else {
#pragma unroll
      for (int i = 0; i < N; ++i) got[i] = __ldcg(from + i * Step);
    }
  }
  static constexpr bool Waits = true;
};
using Rows = RowsT<Cards>;

}  // namespace honeypot::qwen::walked
