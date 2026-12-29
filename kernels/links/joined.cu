// SPDX-License-Identifier: Apache-2.0
//
// O or down for up to sixteen rows, the norms and the residual behind it, and the first matrix of the next part: Q, gate, K and V, or gate and up.
// All of it is one program of 160 blocks, two on each of the V100's 80 processors, that stay on the card from its first step to its last. The first 104 each
// multiply a pair of panels of the first matrix, the others take the words of all cards. Then every block that has a unit of the second matrix asks for its first
// codes and waits for the rows.
//
// MEASURED on four V100s, 2026-12-28: a block that came for the second matrix alone found its place on a processor by chance. Of the 72 panels of Q, gate, K and V
// 40 lay by twos on 20 processors and 28 processors had nothing to do. Blocks that are there from the start lie on 72 different ones: a layer takes 119 us for
// these two programs and not 126.
#include "../round/fresh.cuh"

#include "joined.hpp"
#include "next.cuh"
#include "stamps.cuh"

namespace honeypot::links {
namespace {

constexpr int Hands = 160;

struct Joined {
  Mail mail;
  Share share;
  int sending;  // so many blocks have a pair of panels
  Norms norms;
  Next next;
};

template <int Cards, Behind behind, What what, int Eights>
__global__ __launch_bounds__(BlockThreads, 2) void joined(Joined a) {
  __shared__ __align__(16) Room<2, Eights> room[BlockWarps];
  __shared__ int go;
  if (a.mail.box->fault) return;
  const int block = blockIdx.x;
  [[maybe_unused]] const unsigned program = a.mail.head(0).turn[0];
  STAMP(program, 0);
  if (block < a.sending) {
    send(a.mail, a.share, room);
    STAMP(program, 1);
  } else {
    const int warp = block - a.sending + int(threadIdx.x >> 5) * (Hands - a.sending), row = warp / RowPieces, piece = warp % RowPieces;
    if (row < a.share.rows) {
      take<Cards, behind>(a.mail, a.norms, row, piece);
      warp_done(a.mail.head(0).rows);
      count_turn(a.mail, row, piece);
      STAMP(program, 2);
    }
    __syncthreads();
  }
  if (block >= a.next.blocks) return;
  multiply_next<what>(a.mail, a.next, block, room, go);
  STAMP(program, 3);
}

template <int Cards, int Eights>
constexpr void (*Programs[])(Joined) = {joined<Cards, Behind::Plain, What::Split, Eights>, joined<Cards, Behind::Plain, What::Silu, Eights>,
                                        joined<Cards, Behind::Gemma, What::Split, Eights>, joined<Cards, Behind::Gemma, What::Silu, Eights>};
template <int Cards, int Eights>
Kernels all() {
  return Kernels(Programs<Cards, Eights>[0], Programs<Cards, Eights>[1], Programs<Cards, Eights>[2], Programs<Cards, Eights>[3]);
}
const Kernels two_few = all<2, 1>(), two_more = all<2, 2>(), four_few = all<4, 1>(), four_more = all<4, 2>();

}  // namespace

int32_t launch_joined(const char* door, const links_sandwich_t& d, void* queue) {
  if (const char* error = wrong_next(d, d.rows, 2 * Strip)) return refuse(door, error);
  const What what = What(d.what);
  if (what == What::Drafted) return refuse(door, "the drafter's gate stands behind its filter");
  const int eights = d.rows > Strip ? 2 : 1;
  const Share share = share_of(d, 1, d.rows, eights);
  const Norms norms{static_cast<uint4*>(d.hidden), static_cast<uint4*>(d.past), static_cast<const uint4*>(d.post),
                    static_cast<const uint4*>(d.next), d.post_eps, d.next_eps};
  const Joined a{mail_of(d), share, share.blocks, norms, next_of(d, d.hidden, d.rows)};
  if (a.sending + waiting_blocks(d.rows) > Hands || a.next.blocks > Hands) return refuse(door, "more work than blocks");
  const auto programs = d.cards == 2 ? (eights == 1 ? Programs<2, 1> : Programs<2, 2>) : (eights == 1 ? Programs<4, 1> : Programs<4, 2>);
  return launch(door, programs[(d.next_gemma ? 2 : 0) + (what == What::Silu)], Hands, BlockThreads, a, queue);
}

}  // namespace honeypot::links
