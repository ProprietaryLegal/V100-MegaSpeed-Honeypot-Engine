// SPDX-License-Identifier: Apache-2.0
// One warp alone: a stretch of the width times one or two panels, for up to eight or sixteen rows.
//
// The warp lays its stretch of the rows down in shared memory, 64 values of each row at a time: eight threads that read from eight cache lines keep the
// loads busy four times as long as from one. It needs no other warp for that and begins as soon as its codes and its rows are there. A stretch is one chain of
// sums from its first value to its last, so its bits are those of a part of the round's multiplies (crew.cu).
#pragma once

#include "panels.cuh"

namespace honeypot {

constexpr int WindowGroups = 4, WindowValues = 16 * WindowGroups;

// A window of eight rows: [eight values][row]. Where the eight values are odd the rows are swapped by fours, so that a store meets no bank twice.
struct Stage {
  uint4 at[WindowValues / 8][8];
};

// What a warp has of shared memory for `Eights` times eight rows: one window of eight, or two of sixteen.
template <int Eights>
using Stages = Stage[Eights][Eights];  // [window, odd or even][eight rows]

namespace stretches {

// The rows may have been written by the same program a moment ago: no promise to the compiler that they never change.
__device__ __forceinline__ uint4 load(const uint4* from) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(from) : "memory");
  return v;
}
__device__ __forceinline__ uint4 eight_of(uint32_t codes, half2 scale) {
  half2 v01, v23, v45, v67;
  values_of_panel(codes, scale, v01, v23, v45, v67);
  return make_uint4(as_bits(v01), as_bits(v23), as_bits(v45), as_bits(v67));
}
// Brings a window of a panel, 1,024 bytes of codes and 128 of scales, from the card's memory into the cache of all processors: a thread asks for 32 bytes.
__device__ __forceinline__ void ask(const uint2* codes, const uint8_t* scales) {
  const int lane = threadIdx.x & 31;
  const char* c = reinterpret_cast<const char*>(codes) + lane * 32;
  asm volatile("prefetch.global.L2 [%0];" ::"l"(c));
  if (lane < 4) {
    const uint8_t* s = scales + lane * 32;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(s));
  }
}

}  // namespace stretches

template <int Panels, int Eights = 1>
struct Stretch {
  static_assert(Eights == 1);
  const uint2* codes[Panels];
  const uint8_t* scales[Panels];
  int windows, far;
  uint2 code[WindowGroups][Panels];  // on their way while the window before is multiplied
  uint8_t scale[WindowGroups][Panels];

  // Asks for the codes of the first window. Those of the next ones, up to `far` windows ahead of what is multiplied, are only brought into the cache of all
  // processors, which costs no register: for a time in which the card's memory would be idle. 1: none. `apart`: from one panel of the warp to the next.
  __device__ __forceinline__ Stretch(const Matrix& m, int panel, int apart, int first, int windows, int far) : windows(windows), far(far) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int p = 0; p < Panels; ++p) {
      const size_t at = (size_t(panel + p * apart) * (m.stride >> 4) + first * WindowGroups) * 32 + lane;
      codes[p] = m.codes + at;
      scales[p] = m.scales + at;
    }
    bring(0);
    for (int w = 1; w < far; ++w) ask(w);
  }

  // `input`: the warp's stretch of the first row. The others lie `stride` values apart.
  __device__ __forceinline__ void run(const half* input, int stride, int rows, Stages<1>& stages, Tile (&sums)[1][Panels]) {
    const int lane = threadIdx.x & 31, row = lane >> 3, eight = lane & 7, line = stride >> 3, swap = (eight & 1) * 4;
    const Seat seat(lane);
    const uint4* const from = reinterpret_cast<const uint4*>(input) + eight;
    Stage& stage = stages[0][0];
    Tile(&sum)[Panels] = sums[0];
#pragma unroll
    for (int p = 0; p < Panels; ++p) sum[p].clear();
    uint4 upper, lower;
    const auto fetch = [&](int w) {
      upper = row < rows ? stretches::load(from + size_t(row) * line + w * 8) : uint4{};
      lower = row + 4 < rows ? stretches::load(from + size_t(row + 4) * line + w * 8) : uint4{};
    };
    const auto lay_down = [&] {
      stage.at[eight][row ^ swap] = upper;
      stage.at[eight][(row + 4) ^ swap] = lower;
      __syncwarp();
    };
    fetch(0);
    lay_down();
#pragma unroll 1
    for (int w = 0; w < windows; ++w) {
      const bool more = w + 1 < windows;
      if (more) fetch(w + 1);
      if (far > 1) ask(w + far);
#pragma unroll
      for (int g = 0; g < WindowGroups; ++g) {
        uint4 b[Panels][2];  // sixteen values of a column
#pragma unroll
        for (int p = 0; p < Panels; ++p) {
          const half2 by = scale_pair(scale[g][p]);
          b[p][0] = stretches::eight_of(code[g][p].x, by);
          b[p][1] = stretches::eight_of(code[g][p].y, by);
        }
        if (more) bring(w + 1, g);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const uint4 x = stage.at[g * 2 + e][seat.line ^ e * 4];
#pragma unroll
          for (int p = 0; p < Panels; ++p) sum[p].add_row_column(make_uint2(x.x, x.y), make_uint2(b[p][e].x, b[p][e].y));
#pragma unroll
          for (int p = 0; p < Panels; ++p) sum[p].add_row_column(make_uint2(x.z, x.w), make_uint2(b[p][e].z, b[p][e].w));
        }
      }
      __syncwarp();
      if (more) lay_down();
    }
  }

 private:
  // What a round reads once is read so that the card's cache lets go of it first: the programs themselves lie there too.
  __device__ __forceinline__ void bring(int w, int g) {
#pragma unroll
    for (int p = 0; p < Panels; ++p) {
      code[g][p] = __ldcs(codes[p] + (w * WindowGroups + g) * 32);
      scale[g][p] = __ldcs(scales[p] + (w * WindowGroups + g) * 32);
    }
  }
  __device__ __forceinline__ void bring(int w) {
#pragma unroll
    for (int g = 0; g < WindowGroups; ++g) bring(w, g);
  }
  __device__ __forceinline__ void ask(int w) const {
    if (w >= windows) return;
    const int back = threadIdx.x & 31;
#pragma unroll
    for (int p = 0; p < Panels; ++p) stretches::ask(codes[p] - back + w * WindowGroups * 32, scales[p] - back + w * WindowGroups * 32);
  }
};

// Sixteen rows. A thread has no registers for the sums of twice as many rows and for all that the form above keeps on its way, so here the places are numbers and not
// addresses, eight values of a column are unpacked at a time, and half of the next window's rows is laid down before the other half is asked for: it has two windows in
// shared memory. MEASURED on four V100s, 2026-12-28: for eight rows this form takes 4 % longer than the one above, so each has its own.
template <int Panels>
struct Stretch<Panels, 2> {
  static constexpr int Eights = 2;
  const uint2* codes;
  const uint8_t* scales;
  int at[Panels];  // where this thread's first codes stand
  int windows, far;
  uint2 code[WindowGroups][Panels];
  uint32_t scale[WindowGroups][Panels];

  __device__ __forceinline__ Stretch(const Matrix& m, int panel, int apart, int first, int windows, int far) : codes(m.codes), scales(m.scales), windows(windows), far(far) {
#pragma unroll
    for (int p = 0; p < Panels; ++p) at[p] = ((panel + p * apart) * (m.stride >> 4) + first * WindowGroups) * 32 + (threadIdx.x & 31);
    bring(0);
    for (int w = 1; w < far; ++w) ask(w);
  }

  __device__ __forceinline__ void run(const half* input, int stride, int rows, Stages<2>& stages, Tile (&sum)[2][Panels]) {
    const int lane = threadIdx.x & 31, row = lane >> 3, eight = lane & 7, line = stride >> 3, swap = (eight & 1) * 4, from = eight + row * line;
    const Seat seat(lane);
#pragma unroll
    for (int k = 0; k < Eights * Panels; ++k) sum[k / Panels][k % Panels].clear();
    uint4 upper, lower;
    const auto fetch = [&](int w, int i) {
      const uint4* const eights = reinterpret_cast<const uint4*>(input);
      upper = i * 8 + row < rows ? stretches::load(eights + (from + i * 8 * line + w * 8)) : uint4{};
      lower = i * 8 + row + 4 < rows ? stretches::load(eights + (from + (i * 8 + 4) * line + w * 8)) : uint4{};
    };
    const auto lay_down = [&](int w, int i) {
      Stage& to = stages[w % Eights][i];
      to.at[eight][row ^ swap] = upper;
      to.at[eight][(row + 4) ^ swap] = lower;
    };
#pragma unroll
    for (int i = 0; i < Eights; ++i) fetch(0, i), lay_down(0, i);
    __syncwarp();
#pragma unroll 1
    for (int w = 0; w < windows; ++w) {
      const bool more = w + 1 < windows;
      if (more) fetch(w + 1, 0);
      if (far > 1) ask(w + far);
#pragma unroll
      for (int g = 0; g < WindowGroups; ++g) {
        if (g == WindowGroups / 2 && more) lay_down(w + 1, 0), fetch(w + 1, 1);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint4 b[Panels], x[Eights];
#pragma unroll
          for (int p = 0; p < Panels; ++p) b[p] = stretches::eight_of(e ? code[g][p].y : code[g][p].x, scale_pair(scale[g][p]));
          if (e && more) bring(w + 1, g);
#pragma unroll
          for (int i = 0; i < Eights; ++i) x[i] = stages[w % Eights][i].at[g * 2 + e][seat.line ^ e * 4];
#pragma unroll
          for (int k = 0; k < Eights * Panels; ++k) sum[k / Panels][k % Panels].add_row_column(make_uint2(x[k / Panels].x, x[k / Panels].y), make_uint2(b[k % Panels].x, b[k % Panels].y));
#pragma unroll
          for (int k = 0; k < Eights * Panels; ++k) sum[k / Panels][k % Panels].add_row_column(make_uint2(x[k / Panels].z, x[k / Panels].w), make_uint2(b[k % Panels].z, b[k % Panels].w));
        }
      }
      if (more) lay_down(w + 1, 1);
      __syncwarp();
    }
  }

 private:
  // The loads stay where they are written: the compiler would bring them all forward, and find no registers for them.
  __device__ __forceinline__ void bring(int w, int g) {
#pragma unroll
    for (int p = 0; p < Panels; ++p) {
      const int from = at[p] + (w * WindowGroups + g) * 32;
      uint2 c;
      uint32_t s;
      asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(c.x), "=r"(c.y) : "l"(codes + from));
      asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(s) : "l"(scales + from));
      code[g][p] = c;
      scale[g][p] = s;
    }
  }
  __device__ __forceinline__ void bring(int w) {
#pragma unroll
    for (int g = 0; g < WindowGroups; ++g) bring(w, g);
  }
  __device__ __forceinline__ void ask(int w) const {
    if (w >= windows) return;
    const int back = threadIdx.x & 31;
#pragma unroll
    for (int p = 0; p < Panels; ++p) stretches::ask(codes + (at[p] - back + w * WindowGroups * 32), scales + (at[p] - back + w * WindowGroups * 32));
  }
};

// Where a part of the width begins, in windows.
__device__ __forceinline__ int border(int width, int part, int parts) { return width / WindowValues * part / parts; }

// A matrix that the next program multiplies, an eighth of the width a warp. The first windows of each eighth are asked for while this program leaves the card's
// memory idle, so that they lie in the cache of all processors when it begins.
struct Soon {
  Matrix matrix;
  int panels, windows;  // of an eighth, so many

  // The part of one block out of so many.
  __device__ __forceinline__ void ask(int block, int blocks) const {
    const int lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    for (int i = block * warps + int(threadIdx.x >> 5); i < panels * 8 * windows; i += blocks * warps) {
      const int panel = i % panels, part = i / panels % 8, at = border(matrix.width, part, 8) + i / panels / 8;
      if (at >= border(matrix.width, part + 1, 8)) continue;
      const size_t from = (size_t(panel) * (matrix.stride >> 4) + at * WindowGroups) * 32;
      const char *c = reinterpret_cast<const char*>(matrix.codes + from) + lane * 32, *s = reinterpret_cast<const char*>(matrix.scales + from) + lane * 32;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(c));
      if (lane < 4) asm volatile("prefetch.global.L2 [%0];" ::"l"(s));
    }
  }
};

}  // namespace honeypot
