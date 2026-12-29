// SPDX-License-Identifier: Apache-2.0
//
// The matrix behind rows that all cards have just made together, multiplied in the program that makes them: Q, gate, K and V, or gate and up. Its blocks stand
// behind those that take the words of all cards. They ask for the first codes while the words are still on their way, and no program ends and begins in between.
//
// The width is cut into 1, 2, 4 or 8 parts, a warp each, and what they give meets in the block. The bits are those of the round's multiplies with as many
// parts (multiply/crew.cu).
#pragma once

#include "round.cuh"
#include "../draft/silu.cuh"

namespace honeypot::links {

enum class What { Nothing, Split, Silu, Drafted };  // Drafted: gate and up of the drafter, see draft/silu.cuh
template <What what>
constexpr int PanelsOf = what <= What::Split ? 1 : 2;  // of a warp: one, or one of the gate and one of up

struct Next {
  Matrix matrix;
  const half* input;  // the rows
  Parts to;           // of gate and up only q: its scale is the gate's
  float up;
  int rows, parts, units, blocks, far;  // a unit: the panels of a warp
  Soon soon;
};

template <class Door>
const char* wrong_next(const Door& d, int rows, int most = Strip) {
  if (!d.what) return nullptr;
  if (rows > most) return "too many rows for a matrix behind";
  if (d.parts != 1 && d.parts != 2 && d.parts != 4 && d.parts != 8) return "the parts of a matrix behind meet in a block: 1, 2, 4 or 8";
  if (!d.next_codes || !d.next_scales || !d.q) return "a matrix behind needs its codes, its scales and a place for what it gives";
  const bool split = What(d.what) == What::Split;
  if (split != (d.k && d.v) || (d.gate && !split)) return "K and V go with Q, and with nothing else";
  if (d.next_columns != (split ? (d.gate ? 2 : 1) * d.more_columns + 2 * d.kv_columns : 2 * d.more_columns)) return "the matrix behind has other columns than its places";
  if (d.more_columns < Panel || (split && d.kv_columns < Panel)) return "a place has at least 32 columns";
  if (const char* error = wrong_soon(d)) return error;
  return wrong(RowWidth, d.more_columns, d.kv_columns);
}

template <class Door>
Next next_of(const Door& d, const void* input, int rows) {
  if (!d.what) return {};
  const int each = What(d.what) == What::Split ? 1 : 2, units = d.next_columns / Panel / each;
  const int across = BlockWarps / d.parts, blocks = (units + across - 1) / across;
  const auto place = [&](void* p, int columns, int k) { return Part{static_cast<half*>(p), p ? columns : 0, d.next_scale[k] * Undone}; };
  return {matrix(d.next_codes, d.next_scales, RowWidth), static_cast<const half*>(input),
          {place(d.q, d.more_columns, 0), place(d.gate, d.more_columns, 1), place(d.k, d.kv_columns, 2), place(d.v, d.kv_columns, 3)},
          d.next_scale[1] * Undone, rows, d.parts, units, blocks, far_for(units * d.parts, each), soon_of(d)};
}

// A warp that has written a piece of the rows says so; every thread calls it. The same for a block.
__device__ __forceinline__ void warp_done(Meeting& meeting) {
  asm volatile("fence.acq_rel.gpu;");
  __syncwarp();
  if ((threadIdx.x & 31) == 0) atomicAdd(&meeting.done, 1);
}
__device__ __forceinline__ void block_done(Meeting& meeting) {
  asm volatile("fence.acq_rel.gpu;");
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd(&meeting.done, 1);
}

__device__ __forceinline__ unsigned of_this_card(const unsigned* at) {
  unsigned v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(at) : "memory");
  return v;
}

// One thread waits until all `parts` are written; so many `waiting` do that. False if something has gone wrong: then nobody may touch them.
__device__ __forceinline__ bool all_done(const Mail& m, Meeting& meeting, int parts, int waiting) {
  Epoch start = 0;
  while (of_this_card(&meeting.done) != unsigned(parts)) {
    if (of_this_card(&m.box->fault)) return false;
    if (!start) start = nanos();
    if (nanos() - start >= 2 * Patience) {  // who takes words gives up earlier, and says so
      m.box->fault = 4u + m.rank;
      return false;
    }
  }
  if (atomicAdd(&meeting.seen, 1) == unsigned(waiting - 1)) meeting.done = meeting.seen = 0;  // the last one leaves the counts as they were
  return true;
}

// A block of what is multiplied behind: `parts` warps for each of its units. `where(unit)` is the unit's first panel as a matrix of its own, `apart` how many panels
// from there its second one lies, `put(row, unit, column, sums)` gets two neighbouring columns of each panel of a unit.
template <int Panels, int Eights, class Where, class Put>
__device__ __forceinline__ bool multiply_behind(const Mail& mail, const Next& n, int block, Room<2, Eights> (&room)[BlockWarps], int& go, const Where& where, const Put& put) {
  const auto mine = [&](int warp) -> Room<Panels, Eights>& { return reinterpret_cast<Room<Panels, Eights>&>(room[warp]); };
  const int t = threadIdx.x, warp = t >> 5, across = BlockWarps / n.parts, top = block * across;
  const int unit = top + warp / n.parts, part = warp % n.parts;
  const bool idle = unit >= n.units;
  const int first = border(RowWidth, part, n.parts), windows = border(RowWidth, part + 1, n.parts) - first;
  Stretch<Panels, Eights> stretch(where(idle ? 0 : unit), 0, n.units, first, windows, n.far);
  if (t == 0) go = all_done(mail, mail.head(0).rows, n.rows * RowPieces, n.blocks);
  __syncthreads();
  if (!go) return false;
  asm volatile("fence.acq_rel.gpu;");
  if (!idle) {
    Tile sum[Eights][Panels];
    stretch.run(n.input + first * WindowValues, RowWidth, n.rows, mine(warp).stage, sum);
    mine(warp).put(sum);
  }
  n.soon.ask(block, n.blocks);
  __syncthreads();
  constexpr int Twos = Strip * Panel / 2;  // pairs of columns, eight rows of a unit
  for (int i = t; i < across * Eights * Twos; i += BlockThreads) {
    const int here = i / (Eights * Twos), eight = i / Twos % Eights, two = i % Twos, row = eight * Strip + two / (Panel / 2);
    if (row >= n.rows || top + here >= n.units) continue;
    float2 x[Panels] = {};
    for (int q = 0; q < n.parts; ++q)
#pragma unroll
      for (int p = 0; p < Panels; ++p) {
        const float2 more = reinterpret_cast<const float2*>(mine(here * n.parts + q).sums[eight][p])[two];
        x[p].x += more.x;
        x[p].y += more.y;
      }
    put(row, top + here, two % (Panel / 2) * 2, x);
  }
  return true;
}

// Two neighbouring columns of a unit, to their place.
template <What what>
__device__ __forceinline__ void write_next(const Next& n, int row, int unit, int two, const float2 (&x)[PanelsOf<what>]) {
  int column = unit * Panel + two;
  if constexpr (PanelsOf<what> == 2) {
    const auto one = [&](float gate, float up) {
      if constexpr (what == What::Silu) return silu(gate * n.to.q.scale) * (up * n.up);
      const auto once = [](float v) { return __half2float(__float2half_rn(v)); };  // between two programs both are halves
      return drafting::held(drafting::activation(once(gate * n.to.q.scale), once(up * n.up)));
    };
    *reinterpret_cast<half2*>(n.to.q.output + size_t(row) * n.to.q.columns + column) = __floats2half2_rn(one(x[0].x, x[1].x), one(x[0].y, x[1].y));
  } else {
    const Part to = part_of(n.to, column);
    *reinterpret_cast<half2*>(to.output + size_t(row) * to.columns + column) = __floats2half2_rn(x[0].x * to.scale, x[0].y * to.scale);
  }
}

template <What what, int Eights>
__device__ __forceinline__ void multiply_next(const Mail& mail, const Next& n, int block, Room<2, Eights> (&room)[BlockWarps], int& go) {
  multiply_behind<PanelsOf<what>, Eights>(
      mail, n, block, room, go, [&](int unit) { return n.matrix.from(unit); },
      [&](int row, int unit, int two, const float2 (&x)[PanelsOf<what>]) { write_next<what>(n, row, unit, two, x); });
}

}  // namespace honeypot::links
