// SPDX-License-Identifier: Apache-2.0
// The steps of a walk through the drafter's layers on two or four cards, for up to sixteen rows: what links/draft.cu and links/context.cu do in five launches a layer, to the same bits.
//
// Before a part, the attention or the MLP, stands the filter: all cards share the matrix that says how it mixes (Deltas), and take each other's words for its first side (First). O and
// down go to all cards as in shared.cuh, and who takes them gives the filter's second side, the residual and the norm (Second). Between them the look back (Back), which begins with
// the norms and turns of Q and K, and the sums of its heads (Heads).
#pragma once

#include "../draft/window.cuh"
#include "../links/filter.cuh"
#include "shared.cuh"

namespace honeypot::walk {

static_assert(links::filter::DeltaBlocks + 1 < Blocks);

struct DraftTurnsStep {
  Mail mail, filters;
};
struct DeltasStep {
  Mail mail;  // the filters'
  const uint4 *weight, *input;
  int rows, exchange;  // of the filters' mail
};
struct FirstStep {
  Mail mail;
  const uint4 *input, *base;
  uint32_t* delta;
  uint4* output;
  float scale;
  int block, exchange, raise;  // raise: as in TakeStep
};
struct SecondStep {
  Mail mail;
  const half* delta;
  const uint4 *base, *weight;
  float* past;
  uint4* hidden;
  int block, exchange, raise;
};
using BackStep = links_look_t;  // of Back and of Heads

__device__ __forceinline__ void draft_turns_step(Here& here) {
  const DraftTurnsStep& s = here.step().as<DraftTurnsStep>();
  const int row = threadIdx.x % MostRows;
  const Mail& mail = threadIdx.x < MostRows ? s.mail : s.filters;
  const bool mine = threadIdx.x < 2 * MostRows && row < mail.most;
  const unsigned turn = mine ? links::now_here(&mail.head(row).turn[0]) : 0;
  here.wait();
  if (threadIdx.x < 2 * MostRows) here.turns()[threadIdx.x] = turn;
  here.block_tells();
}

template <int Tall>
__device__ __forceinline__ void deltas_step(Here& here) {
  namespace filter = links::filter;
  const DeltasStep& s = here.step().as<DeltasStep>();
  filter::send_deltas(s, here.block(), *reinterpret_cast<float (*)[filter::Teams][filter::TeamWarps][Tall][64]>(here.room()),
                      [&](int row, int) { return here.turns()[MostRows + row] + unsigned(s.exchange); }, [&] { here.wait(); });
}

// The warps that take a piece of a row each, and a row's words from all cards.
template <class Do>
__device__ __forceinline__ void by_pieces(Here& here, const Do& take) {
  const int warp = here.block() + int(threadIdx.x >> 5) * here.step().blocks;
  if (warp >= here.step().rows * RowPieces) return here.wait();
  take(warp / RowPieces, warp % RowPieces);
  here.warp_tells();
}

template <int Cards>
__device__ __forceinline__ void first_step(Here& here) {
  const FirstStep& s = here.step().as<FirstStep>();
  by_pieces(here, [&](int row, int piece) {
    links::filter::first_side<Cards>(s, row, piece, here.turns()[MostRows + row] + unsigned(s.exchange), [&] { here.wait(); });
    if (s.raise && !(threadIdx.x & 31)) s.mail.head(row).turn[piece] += unsigned(s.raise);
  });
}

template <int Cards>
__device__ __forceinline__ void second_step(Here& here) {
  const SecondStep& s = here.step().as<SecondStep>();
  by_pieces(here, [&](int row, int piece) {
    const auto turn = [&](int row) { return here.turns()[row] + unsigned(s.exchange); };
    links::filter::second_side<Cards>(s, row, piece, turn(row), turn(row % s.block ? row - 1 : row), [&] { here.wait(); });
    if (s.raise && !(threadIdx.x & 31)) {
      MailHead& head = s.mail.head(row);
      head.again[piece] = head.turn[piece] += unsigned(s.raise);
    }
  });
}

// The heads of queries and keys that are normed and turned before anybody looks, a warp each; and the parts of a look back: tiles of a chat's window under one head of keys.
template <int KvHeads>
constexpr int TurnedHeads = 5 * KvHeads;  // of a row
template <int KvHeads>
constexpr int LooksBack = drafting::Pieces<KvHeads> * KvHeads;  // of a chat

template <int KvHeads>
__device__ __forceinline__ void back_step(Here& here) {
  static_assert(drafting::LookRoom * sizeof(half) <= sizeof Hall::room);
  const auto door = [&]() -> const BackStep& { return here.step().as<BackStep>(); };
  const auto shares = [&] { return door().chats * LooksBack<KvHeads>; };
  if (threadIdx.x == 0) here.share() = here.block();
  __syncthreads();
#pragma unroll 1
  while (here.share() < shares()) {
    const int of = here.share() % LooksBack<KvHeads>, piece = of % drafting::Pieces<KvHeads>;
    drafting::look_back<KvHeads>(door(), here.share() / LooksBack<KvHeads>, of / drafting::Pieces<KvHeads>, piece, reinterpret_cast<half*>(here.room()), [&]() __attribute__((always_inline)) {
      if (here.share() >= here.step().blocks) return;
      const int mine = here.block() + int(threadIdx.x >> 5) * here.step().blocks, heads = here.step().rows * TurnedHeads<KvHeads>;
      here.wait();
      if (mine < heads) {
        drafting::rotate<KvHeads>(door(), mine / TurnedHeads<KvHeads>, mine % TurnedHeads<KvHeads>);
        here.warp_tells();
      }
      here.wait_for_own(heads);
    });
    __syncthreads();
    if (threadIdx.x == 0) here.share() += here.step().blocks;
    __syncthreads();
  }
  here.block_tells();
}

template <int KvHeads>
__device__ __forceinline__ void heads_step(Here& here) {
  const int mine = here.block() * 2 + int(threadIdx.x / Head);
  here.wait();
  if (mine < here.step().rows * 4 * KvHeads) drafting::combine_head<KvHeads>(here.step().as<BackStep>(), mine);
  here.block_tells();
}

// Gate and up of the drafter; both are halves in between, as between two programs.
struct DraftedTimes {
  static __device__ __forceinline__ float of(float gate, float up) {
    using links::filter::once;
    return drafting::held(drafting::activation(once(gate), once(up)));
  }
};

}  // namespace honeypot::walk
