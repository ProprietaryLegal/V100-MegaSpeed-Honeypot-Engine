// SPDX-License-Identifier: Apache-2.0
//
// A word for each row by every setting there is. A row has a team of blocks, and each of them a share of its words, so that all processors draw together. Every
// block of the launch goes through the same steps, for they wait for each other; one that has nothing to do in a step waits only.
//
// MEASURED on V100s, 2026-12-28: one block a row needed 0.8 ms for the 202,048 words of Muse, for 1 row as for 16, a ninth of a round of four cards.
#include "doors.cuh"
#include "chance.cuh"

#include <cooperative_groups.h>

namespace honeypot::draw {
namespace {

constexpr int Blocks = 160;  // of one launch: two on each of the V100's 80 processors

// What the blocks of a row tell each other through the card's memory.
struct Board {
  Key (*sums)[Threads];  // by turns: one is filled, one emptied for the next step, one still read
  Key* highs;            // of each block of the team its best key,
  Winner* winners;       // and its best draw
  int member, team, step = 0;

  __device__ Board(void* at, int rows, int row)
      : sums(static_cast<Key(*)[Threads]>(at) + 3 * row), member(blockIdx.x), team(gridDim.x) {
    Key* behind = static_cast<Key*>(at) + 3 * Threads * rows;
    highs = behind + row * team;
    winners = reinterpret_cast<Winner*>(behind + Blocks) + row * team;
  }

  __device__ static void wait() { cooperative_groups::this_grid().sync(); }

  // This thread's bin of a histogram, added up over the team.
  __device__ Key together(Key mine) {
    const int t = threadIdx.x;
    if (mine) atomicAdd(&sums[step % 3][t], mine);
    if (!member) sums[(step + 1) % 3][t] = 0;
    wait();
    return sums[step++ % 3][t];
  }
};

__device__ bool cuts(Dice dice, int words) { return !dice.greedy() && dice.k > 1 && dice.k < unsigned(words); }
__device__ bool filters(Dice dice) { return !dice.greedy() && dice.p < 1; }

__global__ void pick_kernel(draw_pick_t a) {
  __shared__ Scratch s;
  const int t = threadIdx.x, r = blockIdx.y;
  Board board(a.board, a.rows, r);
  const int from = int(int64_t(a.words) * board.member / board.team), to = int(int64_t(a.words) * (board.member + 1) / board.team);
  const Scores row = scores(a, r);
  const Dice dice = read(a.dice, r);
  // A step is taken by all blocks if any row needs it.
  const Dice one = read(a.dice, min(t, a.rows - 1));
  const bool any_cuts = __syncthreads_or(cuts(one, a.words)), any_filters = __syncthreads_or(filters(one));
  const auto each = [&](const auto& look) {
    for (int i = from + t; i < to; i += Threads) look(row(i));
  };

  const bool limited = dice.valid() && cuts(dice, a.words), filtered = dice.valid() && filters(dice);
  s.counts[t] = 0;
  if (!board.member) board.sums[0][t] = 0;
  __syncthreads();
  Key high = 0;
  each([&](Key key) {
    high = max(key, high);
    if (limited && key) count_at(s.counts, (rank(key) >> 8) & 255);
  });
  high = greatest(s, high);
  if (!t) board.highs[board.member] = high;
  board.wait();
  high = greatest(s, t < board.team ? board.highs[t] : 0);
  bool good = dice.valid() && high && high != Fault;
  Key least = 1;  // of what stays; an empty word is 0

  // Top k, as in select(): first the two bytes of the score, then, for equal scores at the border, those of the word's number.
  if (any_cuts) {
    bool going = good && limited;
    const Key count = board.together(going ? s.counts[255 - t] : 0);
    Crossing found{};
    if (going) {
      found = locate(s, count, dice.k);
      going = found.remaining;  // there may be fewer words than k
      if (going) least = Key(found.bin) << 40;
      going = going && !found.exact;
    }
    for (int shift = 32; shift >= 0; shift = shift == 32 ? 16 : shift - 8) {
      if (going && shift == 16) least |= 0xff000000ull;  // the skipped byte of every inverted number
      s.counts[t] = 0;
      __syncthreads();
      if (going) each([&](Key key) {
        if ((key >> (shift + 8)) == (least >> (shift + 8))) count_at(s.counts, (key >> shift) & 255);
      });
      __syncthreads();
      const Key more = board.together(going ? s.counts[255 - t] : 0);
      if (!going) continue;
      found = locate(s, more, found.remaining);
      least |= Key(found.bin) << shift;
      if (!found.remaining || (!shift && !found.exact)) good = false;
      going = good && !found.exact;
    }
  }

  // The nucleus, as in filter(): equal scores stay or go together.
  const Weights weight(high, dice);
  if (any_filters) {
    const bool going = good && filtered;
    Key need = 0;
    unsigned pivot = 0;
    for (int shift = 8; shift >= 0; shift -= 8) {
      s.mass[t] = 0;
      __syncthreads();
      if (going) each([&](Key key) {
        if (key < least || (rank(key) >> (shift + 8)) != (pivot >> (shift + 8))) return;
        const double w = weight(key);
        if (w >= weight.minimum) atomicAdd(s.mass + ((rank(key) >> shift) & 255), units(w));
      });
      __syncthreads();
      const Key mass = board.together(going ? s.mass[255 - t] : 0);
      if (!going) continue;
      const Crossing found = locate(s, mass, need, shift ? dice.p : 1.f);
      if (!found.remaining) good = false;
      pivot |= found.bin << shift;
      need = found.remaining;
    }
    if (going) least = max(least, Key(pivot) << 32);
  }

  Winner mine{-INFINITY, -1};
  if (good && !dice.greedy()) each([&](Key key) {
    if (key < least) return;
    const double w = weight(key);
    if (w >= weight.minimum) mine = better(mine, race(dice, key, w));
  });
  mine = finish(s, mine);
  if (!t) board.winners[board.member] = mine;
  board.wait();
  if (board.member) return;
  mine = finish(s, t < board.team ? board.winners[t] : Winner{-INFINITY, -1});
  if (!t) static_cast<int*>(a.drawn)[r] = !good ? -1 : dice.greedy() ? word(high) : mine.id;
}

const Kernels kernels(pick_kernel);

}  // namespace
}  // namespace honeypot::draw

using namespace honeypot;
using namespace honeypot::draw;

int32_t draw_pick(const draw_pick_t* d, void* queue) {
  if (!gathered(d) || !d->scores || !d->board) return refuse("draw_pick", "invalid scores, dice or output");
  return launch_together("draw_pick", pick_kernel, dim3(Blocks / d->rows, d->rows), Threads, *d, queue);
}
