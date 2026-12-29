// SPDX-License-Identifier: Apache-2.0
//
// The two halves of a program in which the cards share a matrix. Its first blocks multiply this card's share and put the sums into the mail
// of every card. The warps of its last blocks each have a piece of a row: they take the words of all cards as they come.
//
// Who waits stands behind those it waits for: a card hands out its blocks in order, so all that multiply have begun when the first waits.
#pragma once

#include "soon.cuh"
#include "../norm/eights.cuh"

namespace honeypot::links {

// What a warp has of its block's shared memory: a window of the rows, and in the same place its sums when it is through: [eight rows][panel][row][column].
template <int Panels, int Eights = 1>
union Room {
  Stages<Eights> stage;
  float sums[Eights][Panels][Strip][Panel];

  __device__ __forceinline__ void put(const Tile (&tile)[Eights][Panels]) {
    const Seat seat(threadIdx.x & 31);
#pragma unroll
    for (int k = 0; k < Eights * Panels; ++k) {
      const Tile& of = tile[k / Panels][k % Panels];
      float *upper = &sums[k / Panels][k % Panels][seat.row][seat.column], *lower = upper + 2 * Panel;
      *reinterpret_cast<float2*>(upper) = {of.v0, of.v1};
      *reinterpret_cast<float2*>(upper + 4) = {of.v4, of.v5};
      *reinterpret_cast<float2*>(lower) = {of.v2, of.v3};
      *reinterpret_cast<float2*>(lower + 4) = {of.v6, of.v7};
    }
  }
};
static_assert(sizeof(Room<1>) == 1024 && sizeof(Room<2, 2>) == 4096);

// This card's share of a matrix, and what it is multiplied with.
struct Share {
  Matrix matrix;
  const half* input;
  float factor;
  int rows, blocks, far;
};

// `shares`: how many of a row's shares lie here beside each other, this card's alone or those of all cards. `eights`: so many times eight rows a block takes.
template <class Door>
Share share_of(const Door& d, int shares, int rows, int eights = 1) {
  const int first = shares == 1 ? 0 : d.rank * d.width;
  Matrix matrix = honeypot::matrix(d.codes, d.scales, d.width);
  matrix.stride *= shares;
  matrix.codes += first * 2;  // sixteen values of 32 columns are 32 entries
  matrix.scales += first * 2;
  const int blocks = (rows + Strip * eights - 1) / (Strip * eights) * PairsAcross;
  return {matrix, static_cast<const half*>(d.input) + first, d.factor * Undone, rows, blocks, far_for(blocks * BlockWarps, 2)};
}

inline int waiting_blocks(int rows) { return (rows * RowPieces + BlockWarps - 1) / BlockWarps; }

// A pair of panels and eight rows, one warp an eighth of the share's width.
__device__ __forceinline__ void send(const Mail& mail, const Share& a, Room<2, 1> (&room)[BlockWarps]) {
  constexpr int Words = Panel / 2;
  const int t = threadIdx.x, warp = t >> 5, pair = blockIdx.x % PairsAcross;
  const int top = Strip * (blockIdx.x / PairsAcross), rows = min(Strip, a.rows - top);
  const int mine = t / Words % Strip;  // the row this thread sends two columns of
  const unsigned turn = mine < rows ? mail.head(top + mine).turn[pair * 2 * Panel / PieceWidth] : 0;
  const int first = border(a.matrix.width, warp, BlockWarps), windows = border(a.matrix.width, warp + 1, BlockWarps) - first;
  Stretch<2> stretch(a.matrix, 2 * pair, 1, first, windows, a.far);
  Tile tile[1][2];
  stretch.run(a.input + size_t(top) * a.matrix.stride + first * WindowValues, a.matrix.stride, rows, room[warp].stage, tile);
  room[warp].put(tile);
  __syncthreads();
  if (mine >= rows) return;
  float2 sum = {};
#pragma unroll
  for (int i = 0; i < BlockWarps; ++i) {
    const float2 two = reinterpret_cast<const float2*>(room[i].sums[0])[t];
    sum.x += two.x;
    sum.y += two.y;
  }
  const unsigned word = pack(sum.x * a.factor, sum.y * a.factor) | mark(turn);
#pragma unroll
  for (int k = 0; k < 4; ++k)
    if (k < mail.cards) mail.row(k, mail.rank, top + mine, turn)[(2 * pair + t / (Strip * Words)) * Words + t % Words] = word;
}

// The same for sixteen rows. What it needs again behind the multiply it asks for anew (round/fresh.cuh), so that it takes no registers in it.
__device__ __forceinline__ void send(const Mail& mail, const Share& a, Room<2, 2> (&room)[BlockWarps]) {
  constexpr int Words = Panel / 2, Eights = 2, Rows = Strip * Eights;
  const auto pair = [] { return int(blockIdx.x) % PairsAcross; };
  const auto top = [] { return Rows * (int(blockIdx.x) / PairsAcross); };
  const auto mine = [] { return int(threadIdx.x) / Words % Strip; };  // of every eight rows the one that this thread sends two columns of
  unsigned turn[Eights];
#pragma unroll
  for (int i = 0; i < Eights; ++i) {
    const int row = top() + i * Strip + mine();
    turn[i] = row < a.rows ? mail.head(row).turn[pair() * 2 * Panel / PieceWidth] : 0;
  }
  {
    const int warp = threadIdx.x >> 5, first = border(a.matrix.width, warp, BlockWarps), windows = border(a.matrix.width, warp + 1, BlockWarps) - first;
    Stretch<2, Eights> stretch(a.matrix, 2 * pair(), 1, first, windows, a.far);
    Tile tile[Eights][2];
    stretch.run(a.input + (top() * a.matrix.stride + first * WindowValues), a.matrix.stride, a.rows - top(), room[warp].stage, tile);
    room[warp].put(tile);
  }
  __syncthreads();
  const int t = threadIdx.x;
#pragma unroll
  for (int i = 0; i < Eights; ++i) {
    const int row = top() + i * Strip + mine();
    if (row >= a.rows) return;
    float2 sum = {};
#pragma unroll
    for (int k = 0; k < BlockWarps; ++k) {
      const float2 two = reinterpret_cast<const float2*>(room[k].sums[i])[t];
      sum.x += two.x;
      sum.y += two.y;
    }
    const unsigned word = pack(sum.x * a.factor, sum.y * a.factor) | mark(turn[i]);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (k < mail.cards) mail.row(k, mail.rank, row, turn[i])[(2 * pair() + t / (Strip * Words)) * Words + t % Words] = word;
  }
}

// The sum over a row, known to all threads that have a piece of it. They meet in the head of the mail: beside each sum stands the turn it
// belongs to, written in one go, so that nobody has to say that it is there.
__device__ __forceinline__ float row_sum(float value, int piece, Epoch* there, unsigned turn, const Mail& m) {
  const int lane = threadIdx.x & 31;
  value = warp_sum(value);
  if (lane == 0) {
    const Epoch word = Epoch(turn + 1) << 32 | __float_as_uint(value);
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(there + piece), "l"(word) : "memory");
  }
  float sum = 0.f;
  if (lane < RowPieces) {
    Epoch word, start = 0;
    while (true) {
      asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(word) : "l"(there + lane) : "memory");
      if (unsigned(word >> 32) == turn + 1) break;
      if (!start) start = nanos();
      const Epoch waited = nanos() - start;
      if (waited >= Patience) m.box->fault = 4u + m.rank;
      if (waited >= Patience || (waited >= Unease && now_here(&m.box->fault))) break;
    }
    sum = __uint_as_float(unsigned(word));
  }
  return warp_sum(sum);
}

// This thread's two fours of a row of halves.
__device__ __forceinline__ uint4 fours_of(const uint4* row, int piece) {
  const uint2* at = reinterpret_cast<const uint2*>(row) + first_four(piece);
  const uint2 a = at[0], b = at[NextFour];
  return make_uint4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void put_fours(uint4* row, int piece, uint4 x) {
  uint2* at = reinterpret_cast<uint2*>(row) + first_four(piece);
  at[0] = make_uint2(x.x, x.y);
  at[NextFour] = make_uint2(x.z, x.w);
}

// A piece of a row whose sum over all cards is normed and nothing else.
template <int Cards>
__device__ __forceinline__ void take_normed(const Mail& mail, const uint4* weight, float eps, uint4* out, int row, int piece) {
  MailHead& head = mail.head(row);
  const unsigned turn = head.turn[piece];
  const uint4 w = fours_of(weight, piece), x = row_of_all<Cards>(mail, row, piece, turn);
  const float by = to_unit(row_sum(squares(x), piece, head.sum[0], turn, mail), RowWidth, eps);
  put_fours(out + size_t(row) * (RowWidth / 8), piece, times<false>(x, w, by));
}

}  // namespace honeypot::links
