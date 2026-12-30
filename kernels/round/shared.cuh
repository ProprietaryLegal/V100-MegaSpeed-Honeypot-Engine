// SPDX-License-Identifier: Apache-2.0
// The steps of a walk on two or four cards that share the matrices of a layer: Q, the gates, K, V and up by their columns, O and down by their width.
//
// What O or down gives on one card goes to all of them, in words that say themselves that they have come (links/mail.cuh). So the cards never meet: some blocks send, others take
// the words of all cards as they come and make the norms, and what stands behind waits for those alone. The bits are those of the links' own programs (links/sandwich.cu,
// joined.cu): the width cut into 1, 2, 4 or 8 parts, each part from its first value to its last, the parts in their order, the cards in the order of their ranks.
#pragma once

#include "../links/next.cuh"
#include "../multiply/crew.cuh"
#include "matrix.cuh"
#include "norms.cuh"
#include "step.cuh"

namespace honeypot::walk {

using links::Epoch;
using links::Mail;
using links::MailHead;
using links::PieceWidth;
using links::RowPieces;
using links::RowWidth;
constexpr int Rows = 8, BlockWarps = BlockThreads / 32;  // Rows: that one tile of a warp has

// The first step of such a walk. Every row's count in this card's mail is read once; the words of the walk's first exchange carry it, those of the next one more, and so on. The
// last step that takes a row's words brings the count up to date.
struct TurnsStep {
  Mail mail;
};

__device__ __forceinline__ void turns_step(Here& here) {
  const Mail& mail = here.step().as<TurnsStep>().mail;
  const int row = threadIdx.x;
  const unsigned turn = row < min(MostRows, mail.most) ? links::now_here(&mail.head(row).turn[0]) : 0;
  here.wait();
  if (row < MostRows) here.turns()[row] = turn;
  here.block_tells();
}

// A matrix whose parts meet in the block. A unit is what a warp has beside each other, one panel or two; each warp has a part of the width and brings its rows for itself.
struct Joint {
  const uint2* codes;
  const uint8_t* scales;
  const uint8_t* bases;  // or null: see planes.cuh
  const half* input;
  int groups;       // of 16 values: the width
  int units, parts;
  int each, apart;  // panels from one unit to the next, and from the first panel of a unit to its second
};

// `put(row, unit, column, sums)` gets two neighbouring columns of each panel of a unit; `column` counts from the panel's first one. `Tall`: so many times eight rows at most.
//
// Hot, a card's time follows what it computes, and beside the weights themselves a loop is mostly unpacking and addresses. So the pointers run along with the windows, and every load
// has a fixed distance from one of them. The loop must also stay below 768 instructions: more than that a scheduler does not hold, and then each of them costs 3.6 cycles (MEASURED).
//
// `own` says which units a block has and which of their parts: all of them, or as SharedOut deals them.
struct Lot {
  int block, from, to;  // the units of this block, and of these the parts `from` to `to` - 1
};
struct Whole {
  static constexpr bool Handed = false;
  __device__ __forceinline__ Lot lot(const Here& here) const { return {here.block(), 0, BlockWarps}; }
};
template <class Form, int Panels, int Ahead, int Tall, class Put, class Own = Whole>
__device__ __forceinline__ void within(Here& here, const Joint& m, const Put& put, const Own& own = {}) {
  constexpr int Eights = Ahead * 2, Fours = Tall * 2, Loads = Eights / 8 * Fours;  // of a window of the rows
  union Stage {
    uint4 rows[Tall][Eights][Rows];  // where the eight values are odd the rows are swapped by fours, so that a store meets no bank twice
    float sums[Tall][Panels][Rows][Panel];
  };
  Stage(&stage)[BlockWarps] = reinterpret_cast<Stage(&)[BlockWarps]>(*here.room());
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rows = here.step().rows, parts = m.parts;
  const Lot lot = own.lot(here);
  const int unit = lot.block * (BlockWarps / parts) + warp / parts, part = lot.from + warp % parts, first = (m.groups / 4) * part / parts * 4;
  const int many = unit < m.units && part < lot.to ? (m.groups / 4) * (part + 1) / parts * 4 - first : 0;
  const Seat seat(lane);

  typename Form::template Reader<Ahead> weights[Panels];
#pragma unroll
  for (int p = 0; p < Panels; ++p) weights[p].begin(m, many ? unit * m.each + p * m.apart : 0, many ? first : 0, lane);
  // `at`: a window's first group in this part; `on`: the same from where the pointers stand.
  const auto ask = [&](int at, int on, int g) {
    if (at + g / 4 * 4 < many)
#pragma unroll
      for (int p = 0; p < Panels; ++p) weights[p].ask(on, g);
  };
  const auto ask_near = [&](int at, int on) {
    if (at < many)
#pragma unroll
      for (int p = 0; p < Panels; ++p) weights[p].near(on, lane);
  };
#pragma unroll
  for (int g = 0; g < Ahead; ++g) ask(0, 0, g);
  ask_near(Ahead, Ahead);

  // A load is 64 values of four rows. The warps of a block want the same ones, or a part of them each, so they ask through the processor's own cache; past it, sixteen rows took 1 to 5 % more
  // of a layer's time (MEASURED). Nothing old is in it: the load with which wait() finds the count empties it.
  const int line = m.groups * 2, eight = lane & 7;
  const uint4* from[Fours];
#pragma unroll
  for (int i = 0; i < Fours; ++i) from[i] = reinterpret_cast<const uint4*>(m.input) + first * 2 + eight + ((lane >> 3) + i * 4) * line;
  uint4 brought[Loads];
  const auto bring = [&](int at, int on) {
#pragma unroll
    for (int i = 0; i < Loads; ++i) {
      const int row = (lane >> 3) + i % Fours * 4, more = i / Fours * 4;
      brought[i] = row < rows && at + more < many ? from[i % Fours][(on + more) * 2] : uint4{};
    }
  };
  const auto lay_down = [&] {
    __syncwarp();
#pragma unroll
    for (int i = 0; i < Loads; ++i) stage[warp].rows[i % Fours / 2][eight + i / Fours * 8][((lane >> 3) + (i & 1) * 4) ^ (eight & 1) * 4] = brought[i];
    __syncwarp();
  };
  here.wait();
  bring(0, 0);
#pragma unroll
  for (int p = 0; p < Panels; ++p) weights[p].ready();
  lay_down();

  Tile sum[Tall][Panels];
#pragma unroll
  for (int k = 0; k < Tall * Panels; ++k) sum[k / Panels][k % Panels].clear();
#pragma unroll 1
  for (int at = 0; at < many; at += Ahead) {
    bring(at + Ahead, Ahead);
    if constexpr (Panels == 1) ask_near(at + 2 * Ahead, 2 * Ahead);  // one panel a warp is little on its way; with two this would drive codes out of the cache before their turn
#pragma unroll
    for (int g = 0; g < Ahead; ++g)
      if (g < 4 || at + g / 4 * 4 < many) {
        uint4 b[Panels][2];
#pragma unroll
        for (int p = 0; p < Panels; ++p) weights[p].values(g, b[p][0], b[p][1]);
        ask(at + Ahead, Ahead, g);
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
          for (int k = 0; k < Tall; ++k) {
            const uint4 x = stage[warp].rows[k][g * 2 + e][seat.line ^ e * 4];
#pragma unroll
            for (int p = 0; p < Panels; ++p) sum[k][p].add_row_column(crew::low(x), crew::low(b[p][e]));
#pragma unroll
            for (int p = 0; p < Panels; ++p) sum[k][p].add_row_column(crew::high(x), crew::high(b[p][e]));
          }
      }
#pragma unroll
    for (int p = 0; p < Panels; ++p) weights[p].on();
#pragma unroll
    for (int i = 0; i < Fours; ++i) from[i] += Ahead * 2;
    if (at + Ahead < many) lay_down();
  }
  __syncwarp();
#pragma unroll
  for (int k = 0; k < Tall * Panels; ++k) {
    const Tile& of = sum[k / Panels][k % Panels];
    float *upper = &stage[warp].sums[k / Panels][k % Panels][seat.row][seat.column], *lower = upper + 2 * Panel;
    *reinterpret_cast<float2*>(upper) = {of.v0, of.v1};
    *reinterpret_cast<float2*>(upper + 4) = {of.v4, of.v5};
    *reinterpret_cast<float2*>(lower) = {of.v2, of.v3};
    *reinterpret_cast<float2*>(lower + 4) = {of.v6, of.v7};
  }
  __syncthreads();

  constexpr int Twos = Rows * Panel / 2;  // pairs of columns of a panel, eight rows
  const Lot mine = own.lot(here);  // asked again: registers are short in the loop
  const int each = min(m.parts, mine.to) - mine.from, across = BlockWarps / m.parts, top = mine.block * across;
  if constexpr (Own::Handed)
    if (mine.from) own.wait(here, mine);
#pragma unroll 1
  for (int i = threadIdx.x; i < across * Tall * Twos; i += BlockThreads) {
    const int of = i / (Tall * Twos), k = i / Twos % Tall, two = i % Twos, row = k * Rows + two / (Panel / 2);
    if (row >= here.step().rows || top + of >= m.units) continue;
    float2 x[Panels] = {};
    if constexpr (Own::Handed)
      if (mine.from) own.take(mine, row, two % (Panel / 2), x);
#pragma unroll 1
    for (int q = 0; q < each; ++q)
#pragma unroll
      for (int p = 0; p < Panels; ++p) {
        const float2 more = reinterpret_cast<const float2*>(stage[of * each + q].sums[k][p])[two];
        x[p].x += more.x;
        x[p].y += more.y;
      }
    if constexpr (Own::Handed)
      if (mine.to < BlockWarps) {
        own.give(mine, row, two % (Panel / 2), x);
        continue;
      }
    put(row, top + of, two % (Panel / 2) * 2, x);
  }
  if constexpr (Own::Handed)
    if (mine.to < BlockWarps) own.tell(here, mine);
}

// This card's share of O or down; a unit is two neighbouring panels.
struct SendStep {
  Joint of;
  Mail mail;
  float factor;
  int exchange;   // of the walk, from 0
  int doubled;    // so many processors have two blocks that send, and both give their first parts away: to the blocks behind those that send
  uint4* handed;  // [rows][6656 / 8]: room for what the first parts add up to
};

// 104 units on 80 processors: where two blocks send, sixteen warps need 3,200 cycles for a window, eight on the other processors the 2,000 in which the memory brings it (MEASURED). So each of
// those blocks keeps five of its eight parts, and a block on another processor has the first three. The sum goes on from what those give, so it is the same to the last bit.
struct SharedOut {
  static constexpr bool Handed = true;
  static constexpr int Given = 3;
  const SendStep& s;

  __device__ __forceinline__ Lot lot(const Here& here) const {
    const int block = here.block(), behind = block - s.of.units;
    if (behind >= 0) return {behind < s.doubled ? behind : behind - s.doubled + Blocks / 2, 0, Given};
    return {block, block % (Blocks / 2) < s.doubled ? Given : 0, BlockWarps};
  }
  // The shared units by numbers, and where such a one has its room.
  __device__ __forceinline__ int number(const Lot& of) const { return of.block < Blocks / 2 ? of.block : of.block - Blocks / 2 + s.doubled; }
  __device__ __forceinline__ uint4* place(const Lot& of, int row, int two) const { return s.handed + size_t(row) * (RowWidth / 8) + number(of) * (Panel / 2) + two; }
  __device__ __forceinline__ void wait(const Here& here, const Lot& of) const { here.wait_for_hand(number(of), s.exchange); }
  __device__ __forceinline__ void take(const Lot& of, int row, int two, float2 (&x)[2]) const {
    const uint4 there = __ldcg(place(of, row, two));
    x[0] = {__uint_as_float(there.x), __uint_as_float(there.y)};
    x[1] = {__uint_as_float(there.z), __uint_as_float(there.w)};
  }
  __device__ __forceinline__ void give(const Lot& of, int row, int two, const float2 (&x)[2]) const {
    *place(of, row, two) = {__float_as_uint(x[0].x), __float_as_uint(x[0].y), __float_as_uint(x[1].x), __float_as_uint(x[1].y)};
  }
  __device__ __forceinline__ void tell(const Here& here, const Lot& of) const { here.hand_over(number(of), s.exchange); }
};
constexpr int Senders = RowWidth / (2 * Panel), Doubled = Senders - Blocks / 2;  // of a walk's blocks, and of the card's processors
static_assert(2 * Doubled <= Hands && 2 * Doubled * (Panel / 2) <= RowWidth / 8 && Senders + 2 * Doubled <= Blocks);

template <int Tall, class Form>
__device__ __forceinline__ void send_step(Here& here, Form) {
  const SendStep& s = here.step().as<SendStep>();
  within<Form, 2, 4, Tall>(here, s.of, [&](int row, int pair, int column, const float2 (&x)[2]) {
    const Mail& mail = s.mail;
    const unsigned turn = here.turns()[row] + unsigned(s.exchange);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const unsigned word = links::pack(x[p].x * s.factor, x[p].y * s.factor) | links::mark(turn);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        if (k < mail.cards) mail.row(k, mail.rank, row, turn)[((2 * pair + p) * Panel + column) / 2] = word;
    }
  }, SharedOut{s});
}
template <int Tall>
__device__ __forceinline__ void send_step(Here& here) {
  if (here.step().as<SendStep>().of.bases) send_step<Tall>(here, Bases{});
  else send_step<Tall>(here, Scales{});
}

// A warp takes a piece of a row from all cards; then the norm behind the part, the residual and the norm before the next part. Every card does that for all rows and gets the same.
struct TakeStep {
  Mail mail;
  uint4 *hidden, *past;
  const uint4 *post, *next;
  uint4* tap;  // the drafter reads `past` here: [rows][5] rows; null if it does not
  float post_eps, next_eps;
  int exchange;
  int raise;  // so many exchanges are over for these rows with this one; 0 if it is not their last
  int next_gemma;
};
constexpr int taking(int rows) { return rows * RowPieces; }  // warps

// This thread's two fours of a row that the walk itself writes.
__device__ __forceinline__ uint4 fours_now(const uint4* row, int piece) {
  const uint2* at = reinterpret_cast<const uint2*>(row) + links::first_four(piece);
  const uint2 a = __ldcg(at), b = __ldcg(at + links::NextFour);
  return make_uint4(a.x, a.y, b.x, b.y);
}

template <int Cards>
__device__ __forceinline__ void take_step(Here& here) {
  const TakeStep& s = here.step().as<TakeStep>();
  const int lane = threadIdx.x & 31, warp = here.block() + int(threadIdx.x >> 5) * here.step().blocks, row = warp / RowPieces, piece = warp % RowPieces;
  const bool idle = row >= here.step().rows;
  const size_t line = size_t(row) * (RowWidth / 8);
  const uint4 post = idle ? uint4{} : links::fours_of(s.post, piece), next = idle ? uint4{} : links::fours_of(s.next, piece);
  here.wait();  // for all that stood before the sending blocks: so `past` is as the last norm left it
  if (idle) return;
  uint4 r = fours_now(s.past + line, piece);
  const Mail& mail = s.mail;
  MailHead& head = mail.head(row);
  const unsigned turn = here.turns()[row] + unsigned(s.exchange);
  const uint4 x = links::row_of_all<Cards>(mail, row, piece, turn);
  const float first = to_unit(links::row_sum(squares(x), piece, head.sum[0], turn, mail), RowWidth, s.post_eps);
  r = plus(times<true>(x, post, first), r);
  links::put_fours(s.past + line, piece, r);
  const float second = to_unit(links::row_sum(squares(r), piece, head.sum[1], turn, mail), RowWidth, s.next_eps);
  links::put_fours(s.hidden + line, piece, s.next_gemma ? times<true>(r, next, second) : times<false>(r, next, second));
  if (s.tap) links::put_fours(s.tap + line * Taps, piece, r);
  here.warp_tells();
  if (s.raise && lane == 0) head.again[piece] = head.turn[piece] += unsigned(s.raise);
}

// A matrix that every card has its columns of: what it gives stays on the card.
struct WithinStep {
  Joint of;
  Places places;
};

// What the model makes of gate and up.
struct SiluTimes {
  static __device__ __forceinline__ float of(float gate, float up) { return silu(gate) * up; }
};
template <int Tall, class Gate, class Form>
__device__ __forceinline__ void within_step(Here& here, Form) {
  const WithinStep& s = here.step().as<WithinStep>();
  if (s.of.apart) {
    within<Form, 2, 4, Tall>(here, s.of, [&](int row, int unit, int column, const float2 (&x)[2]) {
      const float gate = s.places.scale[0], up = s.places.up;
      *reinterpret_cast<half2*>(s.places.to[0] + size_t(row) * s.places.columns[0] + unit * Panel + column) =
          __floats2half2_rn(Gate::of(x[0].x * gate, x[1].x * up), Gate::of(x[0].y * gate, x[1].y * up));
    });
  } else {
    within<Form, 1, Tall == 1 ? 8 : 4, Tall>(here, s.of, [&](int row, int unit, int column, const float2 (&x)[1]) {
      const int k = place_of(s.places, unit);
      const float by = s.places.scale[k];
      *reinterpret_cast<half2*>(s.places.to[k] + size_t(row) * s.places.columns[k] + (unit - s.places.first[k]) * Panel + column) = __floats2half2_rn(x[0].x * by, x[0].y * by);
    });
  }
  here.block_tells();
}
template <int Tall, class Gate = SiluTimes>
__device__ __forceinline__ void within_step(Here& here) {
  if (here.step().as<WithinStep>().of.bases) within_step<Tall, Gate>(here, Bases{});
  else within_step<Tall, Gate>(here, Scales{});
}

}  // namespace honeypot::walk
