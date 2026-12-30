// SPDX-License-Identifier: Apache-2.0
// The core of a multiply for the rows of a round: a matrix in NVFP4 panels times 1 to 64 rows in one strip, more in several. It ends with the finished
// sums in the hands of a warp. crew.cu makes programs of it that write them down; whoever wants to do something else with them, or to put other blocks
// behind these in the same program, takes it from here.
//
// A warp takes a pair of panels (for up to eight rows one of them), a share of the width and all rows of its strip, so every code is brought and unpacked
// once a strip. The warps of a block are a crew: panels of their own, the same share of the width. They lay its rows down in shared memory together, a
// window at a time. What the shares of a pair give meets in the card's memory; the warp that comes last adds it in order.
//
// MEASURED on V100s, 2026-12-28, and what follows from it here:
// - A chain of dependent tensor steps runs at 97 to 99 % of the peak: one sum a tile is enough.
// - Eight threads that read 16 bytes each from eight cache lines keep the loads busy four times as long as from one line: so the rows go through
//   shared memory, 64 values of a row at a time.
// - 104 pairs of panels (O and down of Muse) on 80 processors leave a third of them idle, 624 shares of them do not.
// - A round trip to the card's memory takes about 700 steps of the clock: all loads of the last addition are under way before one is waited for.
// - Up to eight rows wait for the matrix. It comes 5 to 7 % faster if a warp asks for 2 KB in one go and not for 1 KB, and 20 % slower with 512 bytes: so
//   there a warp has one panel only and room for the codes of eight groups.
// - What the program before has written lies in the card's second cache until something drives it out. Loads of the kind "let go of it first" do not: behind
//   4 MB that were written gate and up of Muse take 230 us for eight rows with them, 202 with ordinary ones, 196 behind nothing. But what they do not drive
//   out is also the rows and the parts' sums that are needed again. A whole round of Muse: 8 rows 28.8 ms with ordinary loads of the matrix and 30.4 with the
//   others, 16 rows 35.9 and 34.4, 40 rows 60.9 and 59.6, 64 rows 81.4 and 82.1. So it hangs on the form.
// - A loop of more than about 768 instructions falls out of a processor's first cache for them.
#pragma once

#include "panels.cuh"

#include <tuple>
#include <utility>

namespace honeypot::crew {

constexpr int Pair = 2;        // panels, side by side; for gate and up one of the gate and the same of up
constexpr int Window = 8;      // groups of 16 values that lie in shared memory at a time
constexpr int Units = 80;      // processors of a V100
constexpr int Strip = 64;      // rows
constexpr int Most = 8, Fewest = 7;  // warps of a crew

struct Task {
  Matrix matrix;
  const half* input;  // the rows lie as far apart as the columns of the matrix
  uint4* sums;        // [pair][part][eight rows][4][32]
  uint32_t* met;      // [strip][pair]
  int rows, panels, parts;
  // shape_of() says the rest.
  int pairs = 0, shares = 0, crews = 0;  // crews: that have the same share and strip
  int one = 1;                           // the compiler does not know it, so what hangs on it stays a block of its own
};

// How a warp goes through a group of 16 values. Which way is fastest hangs on how many rows there are.
enum class Way {
  Slices,  // the rows are read for eight values; four of them times all rows, then the other four
  Eights,  // eight rows are read and multiplied, then the next eight: the fewest registers
  Block,   // rows for all sixteen values first, then the tensor steps in one go
};

// How the matrix is read: as anything else, or so that the card's second cache lets go of it before all else.
enum class Read { Plainly, InPassing };

// `Eights` times eight rows a strip. A warp has `Each` panels: a pair, or one of it, and the next warp the other. Codes are brought `Ahead` groups at a time. `FromCodes`: the matrix has
// bases, and its scales are told from its codes, those of four groups at once (docs/formats.md).
template <int EightsOfRows, int PanelsEach, int GroupsAhead, Way Which, Read Reads, bool FromCodes = false>
struct Form {
  static constexpr int Eights = EightsOfRows, Each = PanelsEach, Ahead = GroupsAhead;
  static constexpr bool Bases = FromCodes;
  static_assert(!Bases || Ahead % 4 == 0);
  static constexpr Way How = Which;
  static constexpr int Threads = Most * 32, Blocks = Pair / Each;  // of a block, and on a processor, for __launch_bounds__

  template <class T>
  static __device__ __forceinline__ T of_matrix(const T* from) {
    if constexpr (Reads == Read::Plainly) return __ldg(from);
    else return __ldcs(from);
  }
};
// The fastest for 1 to 8 times eight rows. MEASURED on a V100, 2026-12-28.
using Forms = std::tuple<Form<1, 1, 8, Way::Block, Read::Plainly>, Form<2, 2, 4, Way::Block, Read::InPassing>, Form<3, 2, 2, Way::Slices, Read::InPassing>,
                         Form<4, 2, 2, Way::Slices, Read::InPassing>, Form<5, 2, 2, Way::Eights, Read::InPassing>, Form<6, 2, 2, Way::Eights, Read::InPassing>,
                         Form<7, 2, 2, Way::Eights, Read::InPassing>, Form<8, 2, 1, Way::Eights, Read::Plainly>>;
constexpr int FormCount = std::tuple_size_v<Forms>;
// The same for a matrix with bases, as far as they pay. Up to 16 rows wait for the matrix, and it is shorter by its scales; for 17 to 24 rows there are fewer of them to unpack as well. For
// 25 to 32 rows the loop would be 904 instructions long, too many for that cache, and with two groups a turn, 439 long, it is no faster than with scales. MEASURED on a V100, 2026-12-30.
using FormsWithBases = std::tuple<Form<1, 1, 8, Way::Block, Read::Plainly, true>, Form<2, 2, 4, Way::Block, Read::InPassing, true>,
                                  Form<3, 2, 4, Way::Block, Read::InPassing, true>>;

// A block's shared memory. `Meet`: a pair's two warps bring their panels together.
template <bool Meet, int Eights>
struct Firsts {
  uint4 firsts[Most / 2][Eights][2][32];
};
template <int Eights>
struct Firsts<false, Eights> {};
template <class F, bool Together>
struct Stage : Firsts<Together && F::Each == 1, F::Eights> {
  // [half][eight values][eight rows][row]; where the eight values are odd the rows are swapped by fours, so that a store meets no bank twice.
  uint4 rows[2][Window * 2][F::Eights][8];
};

// What a warp has in its hands at the end.
template <int Eights>
struct Found {
  Tile sums[Eights][Pair];
  bool has[Pair];  // which panels of the pair; of an odd number of panels the last pair has one
  int panel[Pair];
  int top;  // the first row

  // Calls put(row, column, first, second) for every two columns beside each other that this thread has: `column` counts from the panel's first one,
  // `first` and `second` are the sums of the two panels of the pair.
  template <class Put>
  __device__ __forceinline__ void each_two(const Seat& seat, int rows, const Put& put) const {
#pragma unroll
    for (int i = 0; i < Eights; ++i) {
      const int row = top + i * 8 + seat.row;
      const Tile &one = sums[i][0], &two = sums[i][1];
      if (row < rows) {
        put(row, seat.column, make_float2(one.v0, one.v1), make_float2(two.v0, two.v1));
        put(row, seat.column + 4, make_float2(one.v4, one.v5), make_float2(two.v4, two.v5));
      }
      if (row + 2 < rows) {
        put(row + 2, seat.column, make_float2(one.v2, one.v3), make_float2(two.v2, two.v3));
        put(row + 2, seat.column + 4, make_float2(one.v6, one.v7), make_float2(two.v6, two.v7));
      }
    }
  }
};

// values_of_panel in 13 steps instead of 15. The codes' bits of two pairs are put side by side first.
__device__ __forceinline__ uint4 eight_values(uint32_t codes, half2 scale) {
  const uint32_t by3 = codes << 3, even = (codes & 0x07070707u) | (by3 & 0x40404040u), odd = (codes & 0x00700070u) | (by3 & 0x04000400u);
  const auto times = [&](uint32_t bits) { return as_bits(__hmul2(as_halves(bits), scale)); };
  return make_uint4(times((even << 9) & 0x8e008e00u), times(odd << 5), times((even << 1) & 0x8e008e00u),
                    times((codes & 0x80008000u) | (codes >> 3 & 0x0e000e00u)));
}
__device__ __forceinline__ uint2 low(uint4 v) { return make_uint2(v.x, v.y); }
__device__ __forceinline__ uint2 high(uint4 v) { return make_uint2(v.z, v.w); }

// Block number `block` of a task, all its warps. True for a warp that has finished sums. `Together`: panel p of the matrix and panel p of its second half
// are a pair, and one warp gets the sums of both. `rows_there` is called by all threads while the first codes are on their way; when it returns, the rows
// may be read.
template <class F, bool Together, class Wait>
__device__ __forceinline__ bool multiply(const Task& a, int block, Stage<F, Together>& stage, Found<F::Eights>& found, const Wait& rows_there) {
  constexpr int Eights = F::Eights, Each = F::Each, Ahead = F::Ahead;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5, strip = block / (a.shares * a.crews);
  const Seat seat(lane);
  const int share = block % a.shares, mine = warp * Each / Pair, pair = block / a.shares % a.crews * (warps * Each / Pair) + mine;
  const int other = Each == Pair ? 0 : warp & 1;  // 1: this warp has the second panel of its pair
  const bool idle = pair >= a.pairs;  // the last crew may have fewer pairs; its other warps still bring rows
  const int groups = a.matrix.width >> 4, apart = a.matrix.stride >> 4, each = a.parts / a.shares;
  const auto border = [&](int part) { return (groups / 4) * part / a.parts * 4; };
  const int first = border(share * each), many = border((share + 1) * each) - first;

  // Of an odd number of panels the last one is multiplied twice and given out once.
  const auto panel = [&](int of_pair) { return Together ? pair + of_pair * a.pairs : min(2 * pair + of_pair, a.panels - 1); };
  const uint2* codes[Each];
  const uint8_t* scales[Each] = {};
  uint32_t base[Each] = {};
#pragma unroll
  for (int p = 0; p < Each; ++p) {
    const size_t at = idle ? 0 : (size_t(panel(p + other)) * apart + first) * 32 + lane;
    codes[p] = a.matrix.codes + at;
    if constexpr (F::Bases) base[p] = __ldg(a.matrix.bases + (idle ? 0 : size_t(panel(p + other))) * 32 + lane);
    else scales[p] = a.matrix.scales + at;
  }

  // The rows of a window: a load is 64 values of four rows, `Loads` of them are shared out among the warps.
  constexpr int Fours = Eights * 2, Loads = Fours * Window / 4, Mine = Each == 1 ? (Loads + 3) / 4 : (Loads + Fewest - 1) / Fewest;
  const int top = strip * Eights * 8, line = a.matrix.stride >> 3, piece = lane & 7;
  const uint4* rows = reinterpret_cast<const uint4*>(a.input) + size_t(top) * line + first * 2 + piece;
  uint4 brought[Mine];
  const auto bring = [&](int at) {
#pragma unroll
    for (int j = 0; j < Mine; ++j) {
      const int load = warp + j * warps, row = load % Fours * 4 + (lane >> 3), from = at + load / Fours * 4;
      if (load < Loads) brought[j] = top + row < a.rows && from < many ? __ldg(rows + size_t(row) * line + from * 2) : uint4{};
    }
  };
  const auto lay_down = [&](int half_of_stage) {
#pragma unroll
    for (int j = 0; j < Mine; ++j) {
      const int load = warp + j * warps, row = load % Fours * 4 + (lane >> 3);
      if (load < Loads) stage.rows[half_of_stage][load / Fours * 8 + piece][row >> 3][(row & 7) ^ (piece & 1) * 4] = brought[j];
    }
  };

  Tile sum[Eights][Each];
  const auto clear = [&] {
#pragma unroll
    for (int i = 0; i < Eights; ++i)
#pragma unroll
      for (int p = 0; p < Each; ++p) sum[i][p].clear();
  };
  clear();

  // What a part of the width gave goes to its place in the card's memory.
  const int eights = (a.rows + 7) >> 3;
  uint4* const place = a.sums + (size_t(pair) * a.parts * eights + strip * Eights) * (4 * 32) + lane;
  const auto leave = [&](int part) {
    uint4* to = place + size_t(part) * eights * (4 * 32);
#pragma unroll
    for (int i = 0; i < Eights; ++i)
      if (strip * Eights + i < eights)
#pragma unroll
        for (int p = 0; p < Each; ++p) sum[i][p].store(to[(i * Pair + p + other) * 64], to[(i * Pair + p + other) * 64 + 32]);
  };

  uint2 code[Ahead][Each];
  uint8_t scale[Ahead][Each] = {};
  // Asks for the next groups, by fours: a part may end in the middle of a window. `at` is where they stand from the first one, `on` from where the pointers are.
  const auto ask = [&](int at, int on) {
#pragma unroll
    for (int g = 0; g < Ahead; ++g)
#pragma unroll
      for (int p = 0; p < Each; ++p)
        if (at + g / 4 * 4 < many) {
          code[g][p] = F::of_matrix(codes[p] + (on + g) * 32);
          if constexpr (!F::Bases) scale[g][p] = F::of_matrix(scales[p] + (on + g) * 32);
        }
  };
  ask(0, 0);
  rows_there();
  bring(0);
  lay_down(0);
  if constexpr (F::Bases)
#pragma unroll
    for (int p = 0; p < Each; ++p) base[p] = ready_base(base[p]);
  int at = 0, now = 0;  // groups that are done, and the half of the stage that is read
#pragma unroll 1
  for (int part = share * each; part < (share + 1) * each; ++part) {
    const int until = border(part + 1) - first;
#pragma unroll 1
    while (at < until) {
      const int next = min(at + Window, until);  // the last window of a part may be a short one
      __syncthreads();
      if (next < many) bring(next);
      if (!idle)
#pragma unroll 1
        for (int from = 0; from < Window && at + from < until; from += Ahead) {
          uint2 c[Ahead][Each];
          uint8_t s[Ahead][Each];
#pragma unroll
          for (int g = 0; g < Ahead; ++g)
#pragma unroll
            for (int p = 0; p < Each; ++p) {
              c[g][p] = code[g][p];
              s[g][p] = scale[g][p];
            }
          ask(at + from + Ahead, Ahead);
          uint32_t mix[Each] = {};
#pragma unroll
          for (int g = 0; g < Ahead; ++g) {
            if (g >= 4 && at + from + 4 >= until) continue;  // the last window of a part may be half a one
            uint4 b[Each][2];  // sixteen values of a column
#pragma unroll
            for (int p = 0; p < Each; ++p) {
              if constexpr (F::Bases)
                if (g % 4 == 0) mix[p] = mix_of_four(c[g][p], c[g + 1][p], c[g + 2][p], c[g + 3][p]);
              const half2 by = F::Bases ? scale_of_mix(mix[p], g % 4, base[p]) : scale_pair(s[g][p]);
              b[p][0] = eight_values(c[g][p].x, by);
              b[p][1] = eight_values(c[g][p].y, by);
            }
            const auto row = [&](int e, int i) { return stage.rows[now][(from + g) * 2 + e][i][seat.line ^ e * 4]; };
            const auto step = [&](int e, int i, uint2 x, bool upper) {
#pragma unroll
              for (int p = 0; p < Each; ++p) sum[i][p].add_row_column(x, upper ? high(b[p][e]) : low(b[p][e]));
            };
            uint4 x[2][Eights];
            const auto all_rows = [&](int e) {
#pragma unroll
              for (int i = 0; i < Eights; ++i) step(e, i, low(x[e][i]), false);
#pragma unroll
              for (int i = 0; i < Eights; ++i) step(e, i, high(x[e][i]), true);
            };
            if constexpr (F::How == Way::Block) {
#pragma unroll
              for (int k = 0; k < 2 * Eights; ++k) x[k / Eights][k % Eights] = row(k / Eights, k % Eights);
              if (a.one) all_rows(0), all_rows(1);
            } else if constexpr (F::How == Way::Slices) {
#pragma unroll
              for (int e = 0; e < 2; ++e) {
#pragma unroll
                for (int i = 0; i < Eights; ++i) x[e][i] = row(e, i);
                all_rows(e);
              }
            } else {
#pragma unroll
              for (int k = 0; k < 2 * Eights; ++k) {
                const uint4 eight = row(k / Eights, k % Eights);
                step(k / Eights, k % Eights, low(eight), false);
                step(k / Eights, k % Eights, high(eight), true);
              }
            }
          }
#pragma unroll
          for (int p = 0; p < Each; ++p) {
            codes[p] += Ahead * 32;
            scales[p] += Ahead * 32;
          }
        }
      at = next;
      now ^= 1;
      if (next < many) lay_down(now);
    }
    if (a.parts > 1 && !idle) {
      leave(part);
      clear();
    }
  }
  if (idle) return false;

  // Both panels are this warp's, unless every warp ends with its own.
  bool first_too = true, second_too = true;
#pragma unroll
  for (int i = 0; i < Eights; ++i)
#pragma unroll
    for (int p = 0; p < Pair; ++p) found.sums[i][p] = sum[i][min(p, Each - 1)];
  if (a.parts > 1) {
    // Every thread has written; then one of them counts, and who finds all others there adds.
    asm volatile("fence.acq_rel.gpu;");
    __syncwarp();
    uint32_t* const count = a.met + size_t(strip) * a.pairs + pair;
    uint32_t others = 0;
    if (lane == 0) others = atomicAdd(count, 1);
    others = __shfl_sync(~0u, others, 0);
    if (others != uint32_t(a.shares * (Pair / Each) - 1)) return false;
    if (lane == 0) *count = 0;
    asm volatile("fence.acq_rel.gpu;");
#pragma unroll
    for (int i = 0; i < Eights; ++i)
#pragma unroll
      for (int p = 0; p < Pair; ++p) found.sums[i][p].clear();
    // At most 128 registers full at a time: several parts of few rows, or one part of 32 rows.
    constexpr int Once = Eights < 5 ? 4 * Each / Eights : 1, Some = Eights < 5 ? Eights : 4;
#pragma unroll 1
    for (int low8 = 0; low8 < Eights; low8 += Some)
#pragma unroll 1
      for (int part = 0; part < a.parts; part += Once) {
        uint4 got[Once][Some][Pair][2];
        const auto there = [&](int q, int i) { return part + q < a.parts && strip * Eights + low8 + i < eights && low8 + i < Eights; };
#pragma unroll
        for (int k = 0; k < Once * Some; ++k)
          if (const int q = k / Some, i = k % Some; there(q, i))
#pragma unroll
            for (int p = 0; p < Pair; ++p) {
              const uint4* from = place + size_t(part + q) * eights * (4 * 32) + ((low8 + i) * Pair + p) * 64;
              got[q][i][p][0] = __ldcv(from);
              got[q][i][p][1] = __ldcv(from + 32);
            }
#pragma unroll
        for (int k = 0; k < Once * Eights; ++k)
          if (const int q = k / Eights, i = k % Eights; i >= low8 && i < low8 + Some && there(q, i - low8))
#pragma unroll
            for (int p = 0; p < Pair; ++p) found.sums[i][p].add(Tile::load(got[q][i % Some][p][0], got[q][i % Some][p][1]));
      }
  } else if constexpr (Together && Each == 1) {
    if (!other)
#pragma unroll
      for (int i = 0; i < Eights; ++i) sum[i][0].store(stage.firsts[mine][i][0][lane], stage.firsts[mine][i][1][lane]);
    __syncthreads();
    if (!other) return false;
#pragma unroll
    for (int i = 0; i < Eights; ++i) found.sums[i][0] = Tile::load(stage.firsts[mine][i][0][lane], stage.firsts[mine][i][1][lane]);
  } else if constexpr (Each == 1) {
    first_too = !other;
    second_too = other;
  }
  found.top = top;
  found.panel[0] = panel(0);
  found.panel[1] = panel(1);
  found.has[0] = first_too;
  found.has[1] = second_too && (Together || panel(0) != panel(1));
  return true;
}

template <class F, bool Together>
__device__ __forceinline__ bool multiply(const Task& a, int block, Stage<F, Together>& stage, Found<F::Eights>& found) {
  return multiply<F, Together>(a, block, stage, found, [] {});
}

constexpr int over(int a, int b) { return (a + b - 1) / b; }

// How the parts of a pair are shared out, and how many pairs a crew has.
struct Cut {
  int shares, pairs;
};
// So that the processor with the most to do has the least; if that is the same, fewer shares, for fewer sums go through the card's memory then.
constexpr Cut cut(int pairs, int parts, int strips) {
  Cut best{};
  int least = 0;
  for (int shares = 1; shares <= parts; ++shares)
    for (int warps = Most; parts % shares == 0 && warps >= Fewest; --warps) {
      const int work = over(shares * over(pairs, warps) * strips, Units) * warps * (parts / shares);
      if (!least || work < least) best = {shares, warps}, least = work;
    }
  return best;
}
static_assert(cut(624, 1, 1).pairs == 8 && cut(104, 6, 1).shares == 6 && cut(136, 4, 1).pairs == 7 && cut(312, 8, 1).shares == 2);

// Up to eight rows: every warp has a panel and a part, a processor has room for sixteen warps. If four pairs a crew leave more than a tenth of the room
// empty, two are faster.
constexpr Cut cut_few(int pairs, int parts) {
  const int crews = parts * over(pairs, 4);
  return {parts, crews * 10 < over(crews, Units) * Units * 9 ? 2 : 4};
}
static_assert(cut_few(624, 1).pairs == 4 && cut_few(104, 6).pairs == 4 && cut_few(104, 5).pairs == 2 && cut_few(136, 4).pairs == 2);

// The launch a task wants: the program of form `form`, for its first `blocks` blocks of `threads` threads each.
struct Shape {
  const char* wrong;  // why it cannot be; null if it can
  int form, blocks, threads;
};
inline Shape shape_of(Task& a, bool together) {
  if (a.parts < 1 || a.parts > a.matrix.width / 64) return {"more parts than 64 values of the width", 0, 0, 0};
  if (a.parts > 1 && (!a.sums || !a.met)) return {"more than one part needs sums and met", 0, 0, 0};
  const int strips = over(a.rows, Strip), eights = over(a.rows, 8 * strips);
  a.pairs = together ? a.panels / 2 : over(a.panels, 2);
  const auto [shares, pairs] = eights == 1 ? cut_few(a.pairs, a.parts) : cut(a.pairs, a.parts, strips);
  a.shares = shares;
  a.crews = over(a.pairs, pairs);
  return {nullptr, eights - 1, a.shares * a.crews * strips, pairs * (eights == 1 ? Pair : 1) * 32};
}

}  // namespace honeypot::crew
