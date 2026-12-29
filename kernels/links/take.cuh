// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// The parts of an RMS norm from 1CatRT 651a55f5cd csrc/sm70/kernels/norm_quant/rmsnorm.cu, through norm/eights.cuh.
//
// What a warp does with a piece of a row of O or down: it adds the words of all cards in the order of the ranks and rounds once; in a layer the norm behind that
// part, the residual and the norm before the next part follow. Every card does that for all rows, and gets the same bits as its neighbours.
#pragma once

#include "round.cuh"

namespace honeypot::links {

struct Norms {
  uint4 *hidden, *past;
  const uint4 *post, *next;
  float post_eps, next_eps;
};

// What stands behind O or down.
enum class Behind { Nothing, Norm, Plain, Gemma };

template <int Cards, Behind behind>
__device__ __forceinline__ void take(const Mail& mail, const Norms& n, int row, int piece) {
  MailHead& head = mail.head(row);
  const unsigned turn = head.turn[piece];
  uint4* out = n.hidden + size_t(row) * (RowWidth / 8);
  if constexpr (behind == Behind::Nothing) {
    put_fours(out, piece, row_of_all<Cards>(mail, row, piece, turn));
  } else if constexpr (behind == Behind::Norm) {
    take_normed<Cards>(mail, n.next, n.next_eps, n.hidden, row, piece);
  } else {
    uint4* here = n.past + size_t(row) * (RowWidth / 8);
    uint4 r = fours_of(here, piece);
    const uint4 post = fours_of(n.post, piece), next = fours_of(n.next, piece);
    const uint4 x = row_of_all<Cards>(mail, row, piece, turn);
    const float first = to_unit(row_sum(squares(x), piece, head.sum[0], turn, mail), RowWidth, n.post_eps);
    r = plus(times<true>(x, post, first), r);
    put_fours(here, piece, r);
    const float second = to_unit(row_sum(squares(r), piece, head.sum[1], turn, mail), RowWidth, n.next_eps);
    put_fours(out, piece, times<behind == Behind::Gemma>(r, next, second));
  }
}

// Who sends this piece has read the count, for its words are here.
__device__ __forceinline__ void count_turn(const Mail& mail, int row, int piece) {
  __syncwarp();
  if ((threadIdx.x & 31)) return;
  MailHead& head = mail.head(row);
  head.again[piece] = head.turn[piece] += 1;
}

}  // namespace honeypot::links
