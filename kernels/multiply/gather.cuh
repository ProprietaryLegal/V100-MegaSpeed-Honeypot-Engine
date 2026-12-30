// SPDX-License-Identifier: Apache-2.0
// The core of a multiply for 17 to 64 rows whose width is cut into 4 or 8 parts: all parts of some panels are in one block, and what they give meets in its
// shared memory. crew.cu makes programs of it that write the sums down, links/sandwich.cu one that sends them to other cards.
//
// A warp has some panels, one part of the width and all rows of its strip.
//
// MEASURED on a V100, 2026-12-28, and what follows from it here:
// - In crew.cuh the parts meet in the card's memory. With eight parts and 64 rows those sums are 20 MB written and 20 MB read, the matrix itself is 37 MB
//   (Muse's gate and up on four cards), and every eight rows more cost 18 us where their tensor steps cost 10.
// - Eight warps on a processor do not hide a wait: rows that are asked for right before their tensor steps leave those at 78 % of the peak, asked for one step
//   ahead at 96 %, with 3.7 pJ a product in place of 4.9. So everything here is asked for one step before.
// - At the power limit a launch takes as long as its joules: gate and up for 64 rows 197 us and 37 mJ in crew.cuh, 158 us and 31 mJ here.
#pragma once

#include "panels.cuh"

#include <type_traits>

namespace honeypot::gather {

constexpr int WindowGroups = 4;  // of 16 values: so much of eight rows is brought at a time

// `Panels` of a warp, times `Eights` eight rows. A block: `Across` warps beside each other, 1 or 2, share the rows of a part; `Depth` parts are done at a time.
// Codes are asked for `Ahead` groups before they are multiplied, 1, 2 or 4.
template <int PanelsOfWarp, int EightsOfRows, int WarpsAcross, int PartsAtOnce, int GroupsAhead>
struct Form {
  static constexpr int Panels = PanelsOfWarp, Eights = EightsOfRows, Across = WarpsAcross, Depth = PartsAtOnce, Ahead = GroupsAhead;
  static constexpr int Warps = Across * Depth, Threads = Warps * 32, Tiles = Panels * Eights;
  // So many tiles of a warp meet at a time: no more than 64 KB of a block.
  static constexpr int Half = Tiles <= 64 / Warps ? Tiles : 64 / Warps / Panels * Panels;
  static constexpr int Bring = (Eights + WindowGroups * Across - 1) / (WindowGroups * Across);  // eight rows that a warp brings while it multiplies a group
  static constexpr bool Full = Eights % (WindowGroups * Across) == 0;  // each of a window's four groups has eight rows to bring
  static_assert(Half % Panels == 0 && (Across == 1 || Across == 2));
};

struct Eight {
  uint4 at[WindowGroups * 2][8];  // [eight values][row]; where the eight values are odd the rows are swapped by fours, so that a store meets no bank twice
};

template <class F, bool Rounds>
struct Totals {
  float totals[F::Across][F::Tiles][8][Panel];
};
template <class F>
struct Totals<F, false> {};
template <class F>
struct Hall : Totals<F, (F::Depth < 8)> {
  union {
    Eight rows[F::Depth][F::Eights][2];  // [part][eight rows][this window and the next]
    float sums[F::Warps][F::Half][8][Panel];
  };
};

// A matrix without its bases: nothing here reads them, and a launch does not carry them.
struct Planes {
  const uint2* codes;
  const uint8_t* scales;
  int width, stride;

  Planes() = default;
  __host__ __device__ Planes(const Matrix& m) : codes(m.codes), scales(m.scales), width(m.width), stride(m.stride) {}
};
struct Task {
  Planes matrix;
  const half* input;  // the rows lie as far apart as the columns of the matrix
  int rows, panels, parts;
  int units = 0, strips = 0;  // of warps beside each other, and of rows: share_out() says how many
};

namespace loads {
// They stay where they are written.
__device__ __forceinline__ uint4 shared(unsigned at) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(at));
  return v;
}
__device__ __forceinline__ uint2 codes(const uint2* at) {
  uint2 v;
  asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(at));
  return v;
}
__device__ __forceinline__ uint32_t scale(const uint8_t* at) {
  uint32_t v;
  asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(at));
  return v;
}
__device__ __forceinline__ uint4 rows(const uint4* at) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(at));
  return v;
}
__device__ __forceinline__ void lay_down(unsigned at, uint4 x) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(at), "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w) : "memory");
}
}  // namespace loads

// What is worked out before a loop stays in its register: the compiler would work it out again in every turn.
template <class T>
__device__ __forceinline__ T kept(T x) {
  if constexpr (sizeof(T) == 8) asm volatile("" : "+l"(x));
  else asm volatile("" : "+r"(x));
  return x;
}

__device__ __forceinline__ uint2 low(uint4 v) { return make_uint2(v.x, v.y); }
__device__ __forceinline__ uint2 high(uint4 v) { return make_uint2(v.z, v.w); }

// `Together` panels, 1 or 2, go into one value of the output: panel p of the matrix and panel p of its second half. `put(n, row, panel, column, sums)` gets
// two neighbouring columns of them; `column` counts from the panel's first one, `n` a thread's calls between two meetings, fewer than Turns<F, Together>. What
// a call needs from the card's memory can be asked for in `ask(n, row, panel)`, which comes before the parts meet; without such a thing `ask` is null.
template <class F, int Together>
constexpr int Turns = (F::Half / Together * 4 + F::Depth - 1) / F::Depth;
template <class F, int Together, class Ask, class Put>
__device__ __forceinline__ void multiply(const Task& a, int block, Hall<F>& hall, const Ask& ask, const Put& put) {
  constexpr int Panels = F::Panels, Eights = F::Eights, Across = F::Across, Depth = F::Depth, Beside = Panels / Together, Bring = F::Bring, Ahead = F::Ahead;
  unsigned thread;  // asked once: the compiler would ask again in the loop, and that takes longer than a register is worth
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(thread));
  const int lane = thread & 31, warp = thread >> 5, beside = warp / Depth, slot = warp % Depth;
  const int strip = block % a.strips, across = block / a.strips * Across, top = strip * Eights * 8;
  const Seat seat(lane);
  const int half_of_panels = a.panels / Together;
  const auto sync = [] {
    if constexpr (Across > 1) __syncthreads();
    else __syncwarp();
  };

  const uint2* codes[Panels];
  const uint8_t* scales[Panels];
  uint2 code[Ahead][Panels];
  uint32_t scale[Ahead][Panels];
  int first, many;
  // Asks for the first codes of this warp's part.
  const auto begin = [&](int round) {
    const int groups = a.matrix.width >> 4, windows = groups / WindowGroups, part = round * Depth + slot, unit = across + beside;
    first = windows * part / a.parts * WindowGroups, many = windows * (part + 1) / a.parts * WindowGroups - first;
#pragma unroll
    for (int p = 0; p < Panels; ++p) {
      // Panels that are not there are the last one once more, and nobody asks for what they give.
      const int panel = min(unit * Beside + p % Beside, half_of_panels - 1) + p / Beside * half_of_panels;
      const size_t at = (size_t(panel) * (a.matrix.stride >> 4) + first) * 32 + lane;
      codes[p] = a.matrix.codes + at;
      scales[p] = a.matrix.scales + at;
#pragma unroll
      for (int g = 0; g < Ahead; ++g) {
        code[g][p] = loads::codes(codes[p] + g * 32);
        scale[g][p] = loads::scale(scales[p] + g * 32);
      }
    }
  };
  begin(0);

  // A load is 64 values of four rows, two loads eight rows. `there`: for which loads this thread has a row, 2 * Bring bits for each of a window's four groups.
  const int line = a.matrix.stride >> 3, piece = lane & 7, row4 = lane >> 3;
  unsigned there = 0, taken = 0;  // `taken`: the same for whether the strip has such rows at all
#pragma unroll
  for (int k = 0; k < 2 * Bring * WindowGroups; ++k) {
    const int eight = (k / (2 * Bring) + k / 2 % Bring * WindowGroups) * Across + beside;
    if (eight < Eights) taken |= 1u << k;
    if (eight < Eights && top + eight * 8 + k % 2 * 4 + row4 < a.rows) there |= 1u << k;
  }
  there = kept(there);
  if (!F::Full) taken = kept(taken);
  const size_t eight_on = kept(size_t(line) * 8 * Across), four_on = kept(size_t(line) * 4);
  // Shared memory: this part's rows, where a thread reads and where it lays down.
  const unsigned stage = unsigned(__cvta_generic_to_shared(&hall.rows[slot][0]));
  const unsigned read = kept(stage + seat.line * 16), other_eight = kept(128 + ((seat.line ^ 4) - seat.line) * 16);
  const unsigned lay = kept(unsigned(stage + beside * sizeof(Eight[2]) + piece * 128 + (row4 ^ (piece & 1) * 4) * 16));
  const unsigned other_four = kept((piece & 1) ? -64 : 64);

  const int rounds = a.parts / Depth;
#pragma unroll 1
  for (int round = 0; round < rounds; ++round) {
    const uint4* from = reinterpret_cast<const uint4*>(a.input) + size_t(top + beside * 8 + row4) * line + first * 2 + piece;
    Tile sum[Eights][Panels];
    {
      constexpr int Own = Bring * WindowGroups;
      uint4 x[Own][2];
#pragma unroll
      for (int k = 0; k < 2 * Own; ++k) {
        const int bit = k / 2 % WindowGroups * 2 * Bring + k / 2 / WindowGroups * 2 + k % 2;
        x[k / 2][k % 2] = there >> bit & 1 ? loads::rows(from + k / 2 * eight_on + k % 2 * four_on) : uint4{};
      }
#pragma unroll
      for (int k = 0; k < 2 * Own; ++k)
        if (k / 2 * Across + beside < Eights) loads::lay_down(lay + k / 2 * Across * sizeof(Eight[2]) + k % 2 * other_four, x[k / 2][k % 2]);
      sync();
      from += 8;
    }
#pragma unroll
    for (int k = 0; k < Eights * Panels; ++k) sum[k / Panels][k % Panels].clear();

    uint4 x[Bring][2] = {};  // where a row is not there, something stays that nobody asks for
#pragma unroll 1
    for (int turn = 0; turn < many; turn += Ahead) {
      const int on = turn + Ahead < many ? Ahead * 32 : 0;  // behind the last groups those come once more
#pragma unroll
      for (int p = 0; p < Panels; ++p) codes[p] += on, scales[p] += on;
#pragma unroll
      for (int g = 0; g < Ahead; ++g) {
        const int at = turn + g;
        const unsigned here = read + (at & 7) * 256, there_other = here + other_eight;
        uint4 coming = loads::shared(here);
        uint2 now[Panels];
        half2 by[Panels];
#pragma unroll
        for (int p = 0; p < Panels; ++p) {
          now[p] = code[g][p];
          by[p] = pack_scale_pair(scale[g][p]);
          code[g][p] = loads::codes(codes[p] + g * 32);
          scale[g][p] = loads::scale(scales[p] + g * 32);
        }
        const bool more = at + WindowGroups < many;
        if (more)
#pragma unroll
          for (int k = 0; k < 2 * Bring; ++k)
            if (there >> (at & 3) * (2 * Bring) & 1u << k) x[k / 2][k % 2] = loads::rows(from + k / 2 * WindowGroups * eight_on + k % 2 * four_on);
        __syncwarp();  // without this the compiler puts the loads behind the tensor steps, right before they are needed
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint4 b[Panels];
#pragma unroll
          for (int p = 0; p < Panels; ++p) b[p] = eight_of_panel(e ? now[p].y : now[p].x, by[p]);
#pragma unroll
          for (int i = 0; i < Eights; ++i) {
            const uint4 v = coming;
            if (i + 1 < Eights) coming = loads::shared((e ? there_other : here) + (i + 1) * sizeof(Eight[2]));
            else if (!e) coming = loads::shared(there_other);
#pragma unroll
            for (int p = 0; p < Panels; ++p) sum[i][p].add_row_column(low(v), low(b[p]));
#pragma unroll
            for (int p = 0; p < Panels; ++p) sum[i][p].add_row_column(high(v), high(b[p]));
          }
        }
        if (more)
#pragma unroll
          for (int k = 0; k < 2 * Bring; ++k)
            if (F::Full || taken >> (at & 3) * (2 * Bring) & 1u << k)
              loads::lay_down(lay + (~at & 4) * 256 + ((at & 3) + k / 2 * WindowGroups) * (Across * sizeof(Eight[2])) + k % 2 * other_four, x[k / 2][k % 2]);
        from += eight_on;
        if (Ahead == 4 ? g == 3 : (at & 3) == 3) {
          from += 8 - WindowGroups * eight_on;
          sync();
        }
      }
    }

    if (round + 1 < rounds) begin(round + 1);
    // The parts in their order, on top of what the rounds before gave.
    __syncthreads();
#pragma unroll 1
    for (int from = 0; from < F::Tiles; from += F::Half) {
      // Every thread adds up some pairs of columns of these tiles.
      constexpr bool Asks = !std::is_same_v<Ask, std::nullptr_t>;
      constexpr int Twos = 8 * Panel / 2;
      const auto places = [&](const auto& with) {
        const int each = min(F::Half, F::Tiles - from) / Together * Twos;  // of one warp's tiles
#pragma unroll(Asks ? Turns<F, Together> : 1)
        for (int n = 0; n < Turns<F, Together>; ++n) {
          int i = threadIdx.x + n * F::Threads;
          if (i >= Across * each) continue;
          const int of = i >= each;
          i -= of * each;
          const int k = i / Twos, two = i % Twos, eight = from / Panels + k / Beside, p = k % Beside;
          const int row = top + eight * 8 + two / (Panel / 2), panel = (across + of) * Beside + p;
          if (row < a.rows && panel < half_of_panels) with(n, of, k, two, eight, p, row, panel);
        }
      };
      if constexpr (Asks) places([&](int n, int, int, int, int, int, int row, int panel) { ask(n, row, panel); });
#pragma unroll
      for (int k = 0; k < F::Tiles; ++k)
        if (k / F::Half * F::Half == from) {
          const Tile& of = sum[k / Panels][k % Panels];
          float *upper = &hall.sums[warp][k % F::Half][seat.row][seat.column], *lower = upper + 2 * Panel;
          *reinterpret_cast<float2*>(upper) = {of.v0, of.v1};
          *reinterpret_cast<float2*>(upper + 4) = {of.v4, of.v5};
          *reinterpret_cast<float2*>(lower) = {of.v2, of.v3};
          *reinterpret_cast<float2*>(lower + 4) = {of.v6, of.v7};
        }
      __syncthreads();
      places([&](int n, int of, int k, int two, int eight, int p, int row, int panel) {
        float2 x[Together] = {};
        const auto total = [&](int t) -> float2& {
          if constexpr (Depth < 8) return reinterpret_cast<float2*>(hall.totals[of][eight * Panels + t * Beside + p])[two];
          else return x[t];
        };
        if (Depth < 8 && round)
#pragma unroll
          for (int t = 0; t < Together; ++t) x[t] = total(t);
        const float2* const parts = reinterpret_cast<const float2*>(hall.sums[of * Depth][k / Beside * Panels + p]) + two;
#pragma unroll
        for (int q = 0; q < Depth; ++q)
#pragma unroll
          for (int t = 0; t < Together; ++t) {
            const float2 more = parts[(q * F::Half + t * Beside) * Twos];
            x[t].x += more.x;
            x[t].y += more.y;
          }
        if (round + 1 == rounds) {
          put(n, row, panel, two % (Panel / 2) * 2, x);
        } else {
#pragma unroll
          for (int t = 0; t < Together; ++t) total(t) = x[t];
        }
      });
      __syncthreads();
    }
  }
}

// Whether form F can cut a matrix like that. Warps that share their rows wait for the whole block, so there all parts have the same length.
template <class F>
bool fits(const Task& a) {
  return a.parts % F::Depth == 0 && (a.parts == F::Depth || F::Depth < 8) && (F::Across == 1 || a.matrix.width / 64 % a.parts == 0);
}

template <class F>
void share_out(Task& a, int together) {
  const int across = F::Panels / together * F::Across;
  a.strips = (a.rows + F::Eights * 8 - 1) / (F::Eights * 8);
  a.units = (a.panels / together + across - 1) / across;
}

// How long a launch takes, counted in tiles of a warp one after another: with one block on a processor at a time, and each as long as 3.5 tiles more to begin
// and to add up. MEASURED on a V100, 2026-12-28, with Muse's matrices on four cards and 24 to 64 rows: the form that costs least by this was the fastest.
template <class F>
float cost(Task a, int together) {
  constexpr int Processors = 80;
  share_out<F>(a, together);
  return float((a.units * a.strips + Processors - 1) / Processors) * (float(a.parts / F::Depth * F::Tiles) + 3.5f);
}

}  // namespace honeypot::gather
