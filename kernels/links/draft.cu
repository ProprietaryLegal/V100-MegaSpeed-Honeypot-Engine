// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// The filter, the residual and the norm from 1CatRT 651a55f5cd csrc/sm70/kernels/norm_quant/hc_dflash2.cu, through draft/block.cu: filter.cuh.
//
// What stands before and behind each part of the drafter, over several cards; see round.cuh.
//
// inlet:   the filter's matrix, then its first side, and for up to sixteen rows what gets that: Q, K and V or gate and up, see next.cuh.
// outlet:  O or down, then the second side of the filter, the residual and the norm before the next part.
#include "../round/fresh.cuh"

#include "filter.cuh"

namespace honeypot::links {
namespace {
using namespace drafting;
using namespace filter;

// ---- inlet

struct Inlet {
  Mail mail;
  const uint4 *weight, *input, *base;
  uint32_t* delta;
  uint4* output;
  float scale;
  int rows, block, sending, waiting;
  Next next;
};

template <int Cards, int Eights, What what>
__global__ __launch_bounds__(BlockThreads, 2) void inlet(Inlet a) {
  using Parts = float[Teams][TeamWarps][Eights][64];
  using Rooms = Room<2, what == What::Nothing ? 1 : Eights>[BlockWarps];
  static_assert(what == What::Nothing || sizeof(Parts) <= sizeof(Rooms));
  __shared__ __align__(16) char room[what == What::Nothing ? sizeof(Parts) : sizeof(Rooms)];
  __shared__ int go;
  if (a.mail.box->fault) return;
  const int waiting = int(blockIdx.x) - a.sending, next = waiting - a.waiting;
  if (waiting < 0) {
    send_deltas(a, blockIdx.x, reinterpret_cast<Parts&>(room), [&](int row, int piece) { return a.mail.head(row).turn[piece]; }, [] {});
  } else if (what == What::Nothing || next < 0) {
    const int warp = waiting * BlockWarps + int(threadIdx.x >> 5);
    if (warp < a.rows * RowPieces) {
      const int row = warp / RowPieces, piece = warp % RowPieces;
      unsigned& sent = a.mail.head(row).turn[piece];
      const unsigned turn = sent;
      first_side<Cards>(a, row, piece, turn, [] {});
      if constexpr (what != What::Nothing) warp_done(a.mail.head(0).rows);
      if (!(threadIdx.x & 31)) sent = turn + 1;
    }
  } else if constexpr (what != What::Nothing) {
    multiply_next<what>(a.mail, a.next, next, reinterpret_cast<Rooms&>(room), go);
  }
}
template <int Cards>
constexpr void (*Inlets[])(Inlet) = {inlet<Cards, 1, What::Nothing>, inlet<Cards, 2, What::Nothing>, inlet<Cards, 4, What::Nothing>, inlet<Cards, 1, What::Split>,
                                     inlet<Cards, 2, What::Split>, inlet<Cards, 1, What::Drafted>, inlet<Cards, 2, What::Drafted>};
template <int Cards>
Kernels inlets() {
  const auto& all = Inlets<Cards>;
  return Kernels(all[0], all[1], all[2], all[3], all[4], all[5], all[6]);
}

// ---- outlet

struct Outlet {
  Mail mail;
  Share share;
  const half* delta;
  const uint4 *base, *weight;
  float* past;
  uint4* hidden;
  int block, sending;
};

template <int Cards, int Eights>
__global__ __launch_bounds__(BlockThreads, 2) void outlet(Outlet a) {
  __shared__ __align__(16) Room<2, Eights> room[BlockWarps];
  if (a.mail.box->fault) return;
  const int waiting = int(blockIdx.x) - a.sending;
  if (waiting < 0) {
    send(a.mail, a.share, room);
  } else if (const int warp = waiting * BlockWarps + int(threadIdx.x >> 5); warp < a.share.rows * RowPieces) {
    const int row = warp / RowPieces, piece = warp % RowPieces;
    const bool two = row % a.block, last = (row + 1) % a.block == 0 || row + 1 == a.share.rows;
    MailHead &head = a.mail.head(row), &before = a.mail.head(row - two);
    const unsigned turn = head.turn[piece], again = two ? before.again[piece] : 0;
    second_side<Cards>(a, row, piece, turn, again, [] {});
    if (!(threadIdx.x & 31)) {
      head.turn[piece] = turn + 1;
      if (two) before.again[piece] = again + 1;
      if (last) head.again[piece] = turn + 1;  // nobody else reads this row
    }
  }
}

template <int Cards>
constexpr void (*Outlets[])(Outlet) = {outlet<Cards, 1>, outlet<Cards, 2>};

const Kernels two = inlets<2>(), four = inlets<4>(), rest(Outlets<2>[0], Outlets<2>[1], Outlets<4>[0], Outlets<4>[1]);

}  // namespace
}  // namespace honeypot::links

using namespace honeypot;
using namespace honeypot::links;

int32_t links_inlet(const links_inlet_t* d, void* queue) {
  constexpr char Door[] = "links_inlet";
  if (const char* error = wrong_inlet(*d)) return refuse(Door, error);
  const int rows = d->chats * d->block, eights = rows <= 8 ? 1 : rows <= 16 ? 2 : 4;
  const What what = What(d->what);
  const int sending = (rows + eights * 8 - 1) / (eights * 8) * (Deltas / (8 * Teams));
  const Inlet a{mail_of(*d), read<uint4>(d->weight), read<uint4>(d->input), read<uint4>(d->base), write<uint32_t>(d->delta), write<uint4>(d->output),
                d->scale, rows, d->block, sending, waiting_blocks(rows), next_of(*d, d->output, rows)};
  const int which = (what == What::Split ? 3 : what == What::Drafted ? 5 : 0) + eights / 2;
  return launch(Door, (d->cards == 2 ? Inlets<2> : Inlets<4>)[which], sending + a.waiting + a.next.blocks, BlockThreads, a, queue);
}

int32_t links_outlet(const links_outlet_t* d, void* queue) {
  constexpr char Door[] = "links_outlet";
  if (const char* error = wrong_outlet(*d)) return refuse(Door, error);
  const int rows = d->chats * d->block;
  const Share share = share_of(*d, 1, rows, rows > Strip ? 2 : 1);
  const Outlet a{mail_of(*d), share, read<half>(d->delta), read<uint4>(d->base), read<uint4>(d->weight), write<float>(d->past), write<uint4>(d->hidden),
                 d->block, share.blocks};
  return launch(Door, (d->cards == 2 ? Outlets<2> : Outlets<4>)[rows > Strip], a.sending + waiting_blocks(rows), BlockThreads, a, queue);
}
