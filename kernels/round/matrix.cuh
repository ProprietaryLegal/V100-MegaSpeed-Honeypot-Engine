// SPDX-License-Identifier: Apache-2.0
// A step that multiplies: an NVFP4 matrix in panels times the up to eight rows of one chat. The sums are those of multiply/crew.cuh, to the last bit: each part of
// the width from its first value to its last, then the parts in their order.
//
// A warp takes one panel and one part of the width. The warps of a block have the same part, because they bring its rows into shared memory together. The parts of
// a panel meet in the card's memory, and the warp that comes last adds them.
//
// MEASURED on V100s, 2026-12-28, eight rows, and what follows from it here:
// - The matrix comes as fast as the memory gives it if 1,000 to 1,280 warps have 2 KB each on their way.
// - Behind the codes that all ask for, even what lies in the second cache is two to three times as long on its way. So rows are brought four windows at a time and
//   four to eight windows before they are needed, and a block meets only once in four windows: in between every warp goes on when its own codes are there.
// - The first codes are asked for before the step may begin: they are there, or in the second cache, when the rows are.
#pragma once

#include "../multiply/crew.cuh"
#include "step.cuh"

namespace honeypot::walk {

// Codes and scales are read once a round. The cache of all processors throws lines out first that were asked for like this, so what the steps write stays there until it is written again:
// otherwise each written line goes back to the card's memory while the codes come, and half a megabyte of them costs a fifth of the flow (MEASURED on a V100, 72 blocks).
template <class T>
__device__ __forceinline__ T read_once(const T* p) {
#ifdef HONEYPOT_CODES_STAY
  return __ldg(p);
#else
  return __ldcs(p);
#endif
}

constexpr int Window = crew::Window;  // groups of 16 values that a warp has on their way
constexpr int Chunk = 4, Chunks = 3;  // windows of rows that are brought at a time, and how many times that lies in shared memory
constexpr int Near = 2;               // windows that are asked for before the step may begin

struct Product {
  const uint2* codes;     // [panel][groups][32], docs/formats.md
  const uint8_t* scales;  // [panel][groups][32]
  const half* input;      // [rows][16 * groups]
  uint4* sums;            // [pair of panels][parts][2][2][32]
  uint32_t* met;          // [pair of panels]: how many parts of either are there. Zero before and after
  int groups, panels, parts;
  int together;  // gate and up: a panel of the first half of the matrix and the same one of the second half end in one warp
};

// Which panel and which groups a warp has. All blocks get as many panels as the next one, give or take one: the memory is shared by whoever still asks, and
// a block with less to do ends early.
struct Share {
  int panel, first, many;
  int number;  // of the panel, in the order in which they are dealt: gate and up by turns
  bool idle;   // no panel; such a warp brings rows for the others

  __device__ __forceinline__ Share(const Step& s, const Product& m, int block, int warp) {
    const int part = block % m.parts, crew = block / m.parts, crews = s.blocks / m.parts, unit = m.together ? 2 : 1, units = m.panels / unit;
    // The two blocks of a processor are half of all blocks apart: where one has a panel less, the other has one more.
    const auto border = [&](int c) { return (units * c + (c >= crews / 2 ? crews / 2 : 0)) / crews * unit; };
    number = border(crew) + warp;
    idle = number >= border(crew + 1);
    panel = m.together ? (number >> 1) + (number & 1) * units : number;
    first = (m.groups / 4) * part / m.parts * 4;
    many = (m.groups / 4) * (part + 1) / m.parts * 4 - first;
  }
};
// So many blocks have a share: as many as there is room for, and never more than eight panels each. 0 if that is too many.
constexpr int blocks_for(int panels, int parts) {
  const int least = crew::over(panels, 8), room = Blocks / parts;
  return least > room ? 0 : room * parts;
}

// A warp has so many groups of its panel brought to the cache of all processors, and does not wait for them. A thread asks for 32 bytes at a time.
template <int Groups>
__device__ __forceinline__ void bring_near(const uint2* codes, const uint8_t* scales) {
  const int lane = threadIdx.x & 31;
  const char *c = reinterpret_cast<const char*>(codes) + lane * 32, *s = reinterpret_cast<const char*>(scales) + lane * 32;
#pragma unroll
  for (int i = 0; i < Groups / 4; ++i) asm volatile("prefetch.global.L2 [%0];" ::"l"(c + i * 1024));
  if (lane < Groups) asm volatile("prefetch.global.L2 [%0];" ::"l"(s));
}

// `put(panel, seat, sum, gate)` is called by the threads of a warp that has a panel's finished sums. Of gate and up it gets both, and `panel` counts in their halves.
template <class Put>
__device__ __forceinline__ void multiply(Here& here, const Product& m, const Put& put) {
  const Step& s = here.step();
  uint4 (*const stage)[Window * 2][8] = reinterpret_cast<uint4 (*)[Window * 2][8]>(here.room());  // [window][eight values][row]
  uint4 (*const gates)[2][32] = reinterpret_cast<uint4 (*)[2][32]>(here.room());                  // when all windows are through
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, block = here.block();
  const Seat seat(lane);
  const int parts = m.parts, part = block % parts;
  const Share share(s, m, block, warp);
  const int many = share.many, number = share.number;
  const bool idle = share.idle, together = m.together;

  const size_t begin = idle ? 0 : (size_t(share.panel) * m.groups + share.first) * 32;
  const uint2* codes = m.codes + begin + lane;
  const uint8_t* scales = m.scales + begin + lane;
  uint2 code[Window] = {};  // with a value in every case: otherwise they count as in use through all other steps
  uint32_t scale[Window] = {};
  // Asks for a group, by fours: a part may end in the middle of a window. `at` is where the window stands in the part, `on` from where the pointers are.
  const auto ask = [&](int at, int on, int g) {
    if (at + g / 4 * 4 < many) {
      code[g] = read_once(codes + (on + g) * 32);
      scale[g] = read_once(scales + (on + g) * 32);
    }
  };
  if (!idle) {
#pragma unroll
    for (int g = 0; g < Window; ++g) ask(0, 0, g);
#pragma unroll 1
    for (int k = 1; k < Near; ++k)
      if (k * Window < many) bring_near<Window>(codes - lane + k * Window * 32, scales - lane + k * Window * 32);
  }

  // A load is 64 values of four rows. A chunk has sixteen of them; a warp does two, for the first and the last four rows.
  const int line = m.groups * 2, piece = lane & 7, row = lane >> 3;
  const uint4* rows = reinterpret_cast<const uint4*>(m.input) + share.first * 2 + piece + size_t(row) * line + warp * 8;
  struct Two {
    uint4 upper, lower;
  };
  const auto bring = [&](int chunk) {
    const int on = chunk * Chunk * Window, at = on + warp * 4;
    Two x;
    x.upper = row < s.rows && at < many ? __ldcg(rows + on * 2) : uint4{};
    x.lower = row + 4 < s.rows && at < many ? __ldcg(rows + on * 2 + 4 * line) : uint4{};
    return x;
  };
  // Where the eight values are odd the rows are swapped by fours, so that a store meets no bank twice.
  const auto lay_down = [&](int chunk, const Two& x) {
    uint4* to = stage[chunk % Chunks * Chunk + (warp >> 1)][(warp & 1) * 8 + piece];
    to[row ^ (piece & 1) * 4] = x.upper;
    to[(row + 4) ^ (piece & 1) * 4] = x.lower;
  };
  here.wait();
  {
    const Two first = bring(0), second = bring(1);
    lay_down(0, first);
    lay_down(1, second);
  }

  Tile sum;
  sum.clear();
  Two brought{};
#pragma unroll 1
  for (int at = 0; at < many; at += Window) {
    const int window = at / Window, chunk = window / Chunk;
    if (window % Chunk == 0) {
      __syncthreads();  // all are through with the chunk before this one, and this one lies there
      brought = bring(chunk + 2);
    }
    if (!idle) {
      const uint4 (*const laid)[8] = stage[window % (Chunks * Chunk)];
#pragma unroll
      for (int four = 0; four < Window; four += 4)
        if (four == 0 || at + four < many)
#pragma unroll
          for (int g = four; g < four + 4; ++g) {
            const half2 factor = pack_scale_pair(scale[g]);
            const uint4 b0 = eight_of_panel(code[g].x, factor), b1 = eight_of_panel(code[g].y, factor);
            ask(at + Window, Window, g);  // into the registers that have just been read
            const uint4 x0 = laid[g * 2][seat.line], x1 = laid[g * 2 + 1][seat.line ^ 4];
            if (here.walk.count > 0) {  // always; the compiler does not know it, and so all tensor steps of a group stay together
              sum.add_row_column(crew::low(x0), crew::low(b0));
              sum.add_row_column(crew::high(x0), crew::high(b0));
              sum.add_row_column(crew::low(x1), crew::low(b1));
              sum.add_row_column(crew::high(x1), crew::high(b1));
            }
          }
      codes += Window * 32;
      scales += Window * 32;
    }
    if (window % Chunk == 1) lay_down(chunk + 2, brought);  // where the chunk before this one lay
  }
  __syncthreads();

  Tile gate{};
  if (parts > 1) {
    if (idle) return;
    // Two panels have a place and a count together: neighbours, a half of the count each, or a gate and its up.
    const int pair = (together ? number : share.panel) >> 1, side = (together ? number : share.panel) & 1, bits = together ? 0 : side * 16;
    uint4* const there = m.sums + size_t(pair) * parts * 4 * 32 + lane;
    sum.store(there[(part * 2 + side) * 64], there[(part * 2 + side) * 64 + 32]);
    asm volatile("fence.acq_rel.gpu;");
    __syncwarp();
    uint32_t others = 0;
    if (lane == 0) others = atomicAdd(m.met + pair, 1u << bits) >> bits & 0xffffu;
    others = __shfl_sync(~0u, others, 0);
    if (others != uint32_t(together ? 2 * parts : parts) - 1) return;
    if (lane == 0) reinterpret_cast<uint16_t*>(m.met + pair)[bits / 16] = 0;
    asm volatile("fence.acq_rel.gpu;");
#pragma unroll 1
    for (int of = together ? 0 : side; of <= (together ? 1 : side); ++of) {
      gate = sum;
      sum.clear();
      constexpr int Once = 4;
#pragma unroll 1
      for (int from = 0; from < parts; from += Once) {
        uint4 got[Once][2] = {};
#pragma unroll
        for (int k = 0; k < Once; ++k)
          if (from + k < parts) {
            const uint4* at = there + ((from + k) * 2 + of) * 64;
            got[k][0] = __ldcv(at);
            got[k][1] = __ldcv(at + 32);
          }
#pragma unroll
        for (int k = 0; k < Once; ++k)
          if (from + k < parts) sum.add(Tile::load(got[k][0], got[k][1]));
      }
    }
  } else if (together) {
    if (!(number & 1)) sum.store(gates[warp >> 1][0][lane], gates[warp >> 1][1][lane]);
    __syncthreads();
    if (idle || !(number & 1)) return;
    gate = Tile::load(gates[warp >> 1][0][lane], gates[warp >> 1][1][lane]);
  } else if (idle) {
    return;
  }
  put(together ? number >> 1 : share.panel, seat, sum, gate);
  here.warp_tells();
}

// Where a layer wants the numbers of a matrix: Q, gate, K and V, or all of it in one place.
struct Places {
  half* to[4];
  int first[4], columns[4];  // the panel each begins with, and how long its rows are
  float scale[4];
  float up;  // of gate and up scale[0] is the gate's
};
struct MatrixStep {
  Product of;
  Places places;
};
__device__ __forceinline__ int place_of(const Places& p, int panel) { return int(panel >= p.first[1]) + int(panel >= p.first[2]) + int(panel >= p.first[3]); }

__device__ __forceinline__ void matrix_step(Here& here) {
  const Step& s = here.step();
  const Product& m = s.as<MatrixStep>().of;
  multiply(here, m, [&](int panel, const Seat& seat, const Tile& sum, const Tile& gate) {
    const Places& p = s.as<MatrixStep>().places;
    const int k = m.together ? 0 : place_of(p, panel), columns = p.columns[k];
    half* const to = p.to[k] + size_t(seat.row) * columns + (panel - p.first[k]) * Panel + seat.column;
    const float times = p.scale[k];
    const auto two = [&](int below, int beside, float x0, float x1) {
      if (seat.row + below < s.rows) *reinterpret_cast<half2*>(to + below * columns + beside) = __floats2half2_rn(x0, x1);
    };
    if (m.together) {
      const float up = p.up;
      const auto one = [&](float g, float u) { return silu(g * times) * (u * up); };
      two(0, 0, one(gate.v0, sum.v0), one(gate.v1, sum.v1));
      two(0, 4, one(gate.v4, sum.v4), one(gate.v5, sum.v5));
      two(2, 0, one(gate.v2, sum.v2), one(gate.v3, sum.v3));
      two(2, 4, one(gate.v6, sum.v6), one(gate.v7, sum.v7));
    } else {
      two(0, 0, sum.v0 * times, sum.v1 * times);
      two(0, 4, sum.v4 * times, sum.v5 * times);
      two(2, 0, sum.v2 * times, sum.v3 * times);
      two(2, 4, sum.v6 * times, sum.v7 * times);
    }
  });
}

}  // namespace honeypot::walk
