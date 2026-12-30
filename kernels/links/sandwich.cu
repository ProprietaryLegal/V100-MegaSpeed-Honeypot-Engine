// SPDX-License-Identifier: Apache-2.0
//
// O or down for the rows of a round, and what stands behind it, in one program: see round.cuh and take.cuh. For up to sixteen rows the next part's first matrix
// goes in the same program: joined.cu. For more of them the multiply is the one of multiply/gather.cuh, a program of its own: its blocks fill a processor each.
#include "../multiply/gather.cuh"
#include "../round/fresh.cuh"

#include "joined.hpp"
#include "../multiply/strips.cuh"

namespace honeypot::links {
namespace {

struct Round {
  Mail mail;
  Share share;
  int sending;  // the blocks that multiply, none if another program has done it; those behind them take
  Norms norms;  // the output is `hidden`; with one norm alone its weight is `next`
};

template <int Cards, Behind behind, int Eights>
__global__ __launch_bounds__(BlockThreads, 2) void round_of(Round a) {
  __shared__ __align__(16) Room<2, Eights> room[BlockWarps];
  if (a.mail.box->fault) return;
  const int warp = (int(blockIdx.x) - a.sending) * BlockWarps + int(threadIdx.x >> 5), row = warp / RowPieces, piece = warp % RowPieces;
  if (warp < 0) {
    send(a.mail, a.share, room);
  } else if (row < a.share.rows) {
    take<Cards, behind>(a.mail, a.norms, row, piece);
    count_turn(a.mail, row, piece);
  }
}

template <int Cards, int Eights>
constexpr void (*Rounds[])(Round) = {round_of<Cards, Behind::Nothing, Eights>, round_of<Cards, Behind::Norm, Eights>, round_of<Cards, Behind::Plain, Eights>,
                                     round_of<Cards, Behind::Gemma, Eights>};
template <int Cards, int Eights>
Kernels all() {
  return Kernels(Rounds<Cards, Eights>[0], Rounds<Cards, Eights>[1], Rounds<Cards, Eights>[2], Rounds<Cards, Eights>[3]);
}
const Kernels two_few = all<2, 1>(), two_more = all<2, 2>(), four_few = all<4, 1>(), four_more = all<4, 2>();

struct Exact {
  Mail mail;
  strips::Product product;
  float factor;
  int rows;
};

// The blocks stand in one row, those of the first rows before those of the next: round/fresh.cuh knows no blockIdx.y.
struct InOneRow {
  int all, tasks;
  __device__ __forceinline__ int rows() const { return all; }
  __device__ __forceinline__ int block() const { return int(blockIdx.x) % tasks; }
  __device__ __forceinline__ int blocks() const { return tasks; }
};

template<int Tall>
__global__ __launch_bounds__(BlockThreads, 2) void send_exact(Exact d) {
  __shared__ strips::Stage<Tall> stage;
  if (d.mail.box->fault) return;
  const int tasks = strips::tasks(d.product), first = int(blockIdx.x) / tasks * 8 * Tall;
  auto p = d.product;
  p.input += first * p.width;
  strips::run<Tall>(p, stage, InOneRow{d.rows - first, tasks}, [] {}, [&](int row, int col, float2 v) {
    row += first;
    const unsigned turn = d.mail.head(row).turn[col / PieceWidth];
    const unsigned word = pack(v.x * d.factor, v.y * d.factor) | mark(turn);
    for (int k = 0; k < d.mail.cards; ++k) d.mail.row(k, d.mail.rank, row, turn)[col / 2] = word;
  });
}
const Kernels exact(send_exact<1>, send_exact<2>);

struct Sending {
  Mail mail;
  gather::Task task;
  float factor;
};
extern __shared__ __align__(16) char hall[];

template <class F>
__global__ __launch_bounds__(F::Threads, 1) void send_rows(Sending a) {
  if (a.mail.box->fault) return;
  unsigned turn[gather::Turns<F, 1>];
  gather::multiply<F, 1>(
      a.task, blockIdx.x, *reinterpret_cast<gather::Hall<F>*>(hall),
      [&](int n, int row, int panel) { turn[n] = a.mail.head(row).turn[panel * Panel / PieceWidth]; },
      [&](int n, int row, int panel, int column, const float2 (&x)[1]) {
        const unsigned word = pack(x[0].x * a.factor, x[0].y * a.factor) | mark(turn[n]);
#pragma unroll
        for (int k = 0; k < 4; ++k)
          if (k < a.mail.cards) a.mail.row(k, a.mail.rank, row, turn[n])[(panel * Panel + column) / 2] = word;
      });
}
using Three = gather::Form<3, 3, 1, BlockWarps, 1>;  // times eight rows a strip
using Four = gather::Form<3, 4, 1, BlockWarps, 1>;
const Kernels three(int(sizeof(gather::Hall<Three>)), send_rows<Three>), fours(int(sizeof(gather::Hall<Four>)), send_rows<Four>);

template <class F>
int32_t send_rows_of(const char* door, Sending& a, void* queue) {
  gather::share_out<F>(a.task, 1);
  return launch(door, send_rows<F>, a.task.units * a.task.strips, F::Threads, a, queue);
}

template <class Door>
const char* wrong_round(const Door& d, int shares) {
  if (const char* error = wrong_mail(d, d.rows)) return error;
  if (const char* error = wrong(d.width, d.columns)) return error;
  if (d.width < BlockWarps * WindowValues) return "a share has at least 512 values";
  if (!(d.factor > 0)) return "bad scale";
  return shares != 1 && shares != d.cards ? "here lies this card's share, or all of them" : nullptr;
}

template <class Door>
int32_t go(const char* door, const Door& d, int shares, Behind behind, const Norms& norms, void* queue) {
  const Mail mail = mail_of(d);
  const int eights = (d.rows + Strip - 1) / Strip;
  Round a{mail, share_of(d, shares, d.rows, eights == 2 ? 2 : 1), 0, norms};
  if (eights <= 2) {
    a.sending = a.share.blocks;
  } else {
    Sending first{mail, {a.share.matrix, a.share.input, d.rows, RowWidth / Panel, BlockWarps}, a.share.factor};
    const bool threes = eights == 3 || eights == 5 || eights == 6;
    if (int32_t said = threes ? send_rows_of<Three>(door, first, queue) : send_rows_of<Four>(door, first, queue)) return said;
  }
  const auto programs = d.cards == 2 ? (eights == 2 ? Rounds<2, 2> : Rounds<2, 1>) : (eights == 2 ? Rounds<4, 2> : Rounds<4, 1>);
  return launch(door, programs[int(behind)], a.sending + waiting_blocks(d.rows), BlockThreads, a, queue);
}

}  // namespace
}  // namespace honeypot::links

using namespace honeypot;
using namespace honeypot::links;

int32_t links_twelve(const links_twelve_t* d, void* queue) {
  constexpr char door[] = "links_twelve";
  if (const char* why = wrong_round(*d, 1)) return refuse(door, why);
  if (!strips::valid(*d) || !(d->post_eps > 0) || !(d->next_eps > 0)) return refuse(door, "bad fp12 shape or epsilon");
  const Mail mail = mail_of(*d);
  const Exact args{mail, strips::product(*d, RowWidth), d->factor, d->rows};
  if (launch(door, d->rows <= 8 ? send_exact<1> : send_exact<2>, strips::tasks(args.product) * ((d->rows + 15) / 16), BlockThreads, args, queue)) return 1;
  Round a{};
  a.mail = mail;
  a.share.rows = d->rows;
  a.norms = {static_cast<uint4*>(d->hidden), static_cast<uint4*>(d->past), static_cast<const uint4*>(d->post),
             static_cast<const uint4*>(d->next), d->post_eps, d->next_eps};
  const auto programs = d->cards == 2 ? Rounds<2, 1> : Rounds<4, 1>;
  return launch(door, programs[int(d->next_gemma ? Behind::Gemma : Behind::Plain)], waiting_blocks(d->rows), BlockThreads, a, queue);
}

int32_t links_finish(const links_finish_t* d, void* queue) {
  constexpr char Door[] = "links_finish";
  if (const char* error = wrong_round(*d, d->shares)) return refuse(Door, error);
  if (d->weight && !(d->eps > 0)) return refuse(Door, "bad epsilon");
  const Norms norm{static_cast<uint4*>(d->output), nullptr, nullptr, static_cast<const uint4*>(d->weight), 0.f, d->eps};
  return go(Door, *d, d->shares, d->weight ? Behind::Norm : Behind::Nothing, norm, queue);
}

int32_t links_sandwich(const links_sandwich_t* d, void* queue) {
  constexpr char Door[] = "links_sandwich";
  if (const char* error = wrong_round(*d, 1)) return refuse(Door, error);
  if (!(d->post_eps > 0) || !(d->next_eps > 0)) return refuse(Door, "bad epsilon");
  if (d->what) return launch_joined(Door, *d, queue);
  const Norms norms{static_cast<uint4*>(d->hidden), static_cast<uint4*>(d->past), static_cast<const uint4*>(d->post),
                    static_cast<const uint4*>(d->next), d->post_eps, d->next_eps};
  return go(Door, *d, 1, d->next_gemma ? Behind::Gemma : Behind::Plain, norms, queue);
}
