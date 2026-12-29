// SPDX-License-Identifier: Apache-2.0
// A matrix in NVFP4 panels times the many rows of a prompt, straight from the codes.
//
// One block makes 128 rows by 256 columns and has a processor to itself. It walks along the width in steps of 32
// values. For each step its threads bring 128 rows of the input and unpack eight panels into shared memory, for the
// step after next while they multiply: two buffers, one barrier a step. A warp keeps its 64 rows by 64 columns in
// registers from the first step to the last, so each value brought is used 256 and 128 times.
#pragma once
#include "panels.cuh"
#include <type_traits>

namespace honeypot {
namespace {

constexpr int Threads = 256;
constexpr int Rows = 128, Panels = 8;  // of a block
constexpr int Step = 32;               // values of the width
constexpr int WarpRows = Rows / 2, WarpPanels = Panels / 4;
constexpr int TileRows = WarpRows / 16, TileColumns = WarpPanels * Panel / 16;

struct Tall {
  Matrix matrix;
  const uint4* input;
  Parts parts;  // of a gate and up only q (the output, with the gate's scale) and gate.scale (up's)
  int rows, panels;
  int down, across;  // blocks
};

// Which block of the matrix this is. Neighbours in the queue share columns of the matrix or rows of the input: they go
// in strips of eight side by side, the last strip as wide as what is left.
struct Spot {
  int down, across;
  __device__ __forceinline__ explicit Spot(const Tall& a) {
    constexpr int Strip = 8;
    const int strip = blockIdx.x / (Strip * a.down), rest = blockIdx.x % (Strip * a.down);
    const int wide = min(Strip, a.across - strip * Strip);
    down = rest / wide;
    across = strip * Strip + rest % wide;
  }
};

// Rows of 32 halves in shared memory, eight at a time. Staggered, so that eight threads that work together find their
// rows in different banks.
__device__ __forceinline__ int stagger(int row) { return (row >> 1 & 1) | (row >> 3 & 1) << 1; }

struct Buffer {
  uint4 left[Rows][Step / 8];             // of the input
  uint4 right[Panels * Panel][Step / 8];  // columns of the matrix, unpacked
};

// What one thread brings for one step: two times eight values of the input, 32 codes of one column.
template <bool Pad = false>
struct Load {
  const uint4* upper;  // null: no such row
  const uint4* lower;
  const uint2* codes;  // null: no such panel
  const uint8_t* scales;
  uint4 a0, a1;
  uint2 c0, c1;
  uint8_t s0, s1;

  __device__ __forceinline__ Load(const Tall& a, int top, int panel, bool wide = false) {
    const int t = threadIdx.x, row = top + (t >> 2), eights = a.matrix.width / 8;
    // The gate never writes missing rows or panels. Repeat the last real one into the
    // unused lanes so that unpacking needs no bounds checks once the loop starts.
    const auto input = [&](int r) -> const uint4* {
      if constexpr (Pad) r = min(r, a.rows - 1);
      else if (r >= a.rows) return nullptr;
      return a.input + size_t(r) * eights + (t & 3);
    };
    upper = input(row);
    // A wide step puts the next 32 values of the same rows and panels in the second half of each array.
    if (wide) lower = upper ? upper + Step / 8 : nullptr;
    else lower = input(row + Rows / 2);
    if constexpr (Pad) panel = min(panel, a.panels - 1);
    const size_t start = size_t(panel) * (a.matrix.width / 16) * 32 + (t & 31) + (wide ? (t >> 7) * 64 : 0);
    codes = (Pad || panel < a.panels) ? a.matrix.codes + start : nullptr;
    scales = a.matrix.scales + start;
  }

  __device__ __forceinline__ void bring(int step, bool needed = true) {
    if constexpr (Pad) {
      if (!needed) return;  // The final lookahead is never used.
    }
    a0 = (Pad || (needed && upper)) ? __ldcs(upper + step * (Step / 8)) : uint4{};
    a1 = (Pad || (needed && lower)) ? __ldcs(lower + step * (Step / 8)) : uint4{};
    if (Pad || (needed && codes)) {
      c0 = __ldcs(codes + step * 64);
      c1 = __ldcs(codes + step * 64 + 32);
      s0 = __ldcs(scales + step * 64);
      s1 = __ldcs(scales + step * 64 + 32);
    } else {
      c0 = c1 = uint2{};
      s0 = s1 = 0;
    }
  }

  __device__ __forceinline__ void put_down(Buffer& to) const {
    const int t = threadIdx.x, row = t >> 2;
    to.left[row][(t & 3) ^ stagger(row)] = a0;
    to.left[row + Rows / 2][(t & 3) ^ stagger(row)] = a1;
    const Seat seat(t & 31);
    const int column = (t >> 5) * Panel + seat.group * 8 + seat.line, at = stagger(column);
    const half2 first = scale_pair(s0), second = scale_pair(s1);
    to.right[column][0 ^ at] = eight_of_panel(c0.x, first);
    to.right[column][1 ^ at] = eight_of_panel(c0.y, first);
    to.right[column][2 ^ at] = eight_of_panel(c1.x, second);
    to.right[column][3 ^ at] = eight_of_panel(c1.y, second);
  }
};

// Issue a whole eight before the products that use it, including across the buffer change.
__device__ __forceinline__ uint4 ahead(const uint4* at) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(unsigned(__cvta_generic_to_shared(at))) : "memory");
  return v;
}

// The ordinary three doors use Tall itself. A prompt exchange may
// select a different set of blocks or route the final stores.
template <bool Silu, class Output = Tall>
__global__ __launch_bounds__(Threads, 1) void tall_kernel(Output a) {
  __shared__ Buffer buffer[2];
  const int t = threadIdx.x, warp = t >> 5;
  const Seat seat(t & 31);
  Spot spot(a);
  if constexpr (requires { a.choose(spot); }) {
    if (!a.choose(spot)) return;
  }
  const int top = spot.down * Rows;
  // The panels of a block are the next eight, or the next four of the gate and the same four of up by turns.
  const int panels_of_gate = a.panels / 2;
  const auto panel_of = [&](int place) {
    if constexpr (Silu) {
      const int panel = spot.across * (Panels / 2) + place / 2;
      return panel < panels_of_gate ? panel + (place & 1) * panels_of_gate : a.panels;
    } else {
      return spot.across * Panels + place;
    }
  };

  Load<Silu && std::is_same_v<Output, Tall>> next(a, top, panel_of(warp));
  next.bring(0);
  next.put_down(buffer[0]);
  const int steps = a.matrix.width / Step;
  next.bring(1);  // a width is at least four steps
  // The four groups in one instruction cover a 16 by 16 square. Each pair shares a row or column
  // fragment, so eight shared loads feed 32 products instead of ten.
  const int row_base = (warp >> 2) * WarpRows + (seat.group >> 1) * 8;
  const int column_base = (warp & 3) * WarpPanels * Panel + (seat.group & 1) * 8;
  const int row = row_base + seat.line, column = column_base + seat.line;
  const int row_at = stagger(row), column_at = stagger(column);
  Tile sums[TileRows][TileColumns];
#pragma unroll
  for (int i = 0; i < TileRows; ++i)
#pragma unroll
    for (int p = 0; p < TileColumns; ++p) sums[i][p].clear();
  __syncthreads();

  struct Pair {
    uint4 left[TileRows], right[TileColumns];
  };
  const auto read = [&](const Buffer& from, int k) {
    Pair pair;
#pragma unroll
    for (int p = 0; p < TileColumns; ++p) pair.right[p] = ahead(&from.right[column + p * 16][k ^ column_at]);
#pragma unroll
    for (int i = 0; i < TileRows; ++i) pair.left[i] = ahead(&from.left[row + i * 16][k ^ row_at]);
    return pair;
  };
  Pair coming = read(buffer[0], 0);
#pragma unroll 1
  for (int step = 0; step < steps; ++step) {
    const Buffer& now = buffer[step & 1];
    Buffer& other = buffer[(step + 1) & 1];
#pragma unroll
    for (int k = 0; k < Step / 8; ++k) {
      const Pair use = coming;
      if (k + 1 == Step / 8) {
        // All reads of now have issued. Cross to the other buffer before the last products.
        __syncthreads();
        coming = read(other, 0);
      } else {
        coming = read(now, k + 1);
      }
      if (k == 0) {
        next.put_down(other);
        next.bring(step + 2, step + 2 < steps);
      }
      const auto& left = use.left;
      const auto& right = use.right;
#pragma unroll
      for (int i = 0; i < TileRows; ++i)
#pragma unroll
        for (int p = 0; p < TileColumns; ++p)
          sums[i][p].add_row_column(make_uint2(left[i].x, left[i].y), make_uint2(right[p].x, right[p].y));
#pragma unroll
      for (int i = 0; i < TileRows; ++i)
#pragma unroll
        for (int p = 0; p < TileColumns; ++p)
          sums[i][p].add_row_column(make_uint2(left[i].z, left[i].w), make_uint2(right[p].z, right[p].w));
    }
  }

  const int first_row = top + row_base + seat.row;
  const int first_column = (seat.group & 1) * 8 + (seat.column & 7);
  const auto write = [&](const Part& part, int row, int column, float x0, float x1, float x4, float x5) {
    if (row >= a.rows) return;
    half* to = part.output + size_t(row) * part.columns + column;
    *reinterpret_cast<half2*>(to) = __floats2half2_rn(x0, x1);
    *reinterpret_cast<half2*>(to + 4) = __floats2half2_rn(x4, x5);
  };
  if constexpr (requires { a.store(spot, sums, buffer); }) {
    a.store(spot, sums, buffer);
  } else if constexpr (Silu) {
    const int panel = panel_of((warp & 3) * 2);
    if (panel >= a.panels) return;
    const auto times = [&](float gate, float up) { return silu(gate * a.parts.q.scale) * (up * a.parts.gate.scale); };
#pragma unroll
    for (int p = 0; p < TileColumns / 2; ++p) {
      const int column = panel * Panel + p * 16 + first_column;
#pragma unroll
      for (int i = 0; i < TileRows; ++i) {
        const Tile &g = sums[i][p], &u = sums[i][p + TileColumns / 2];
        write(a.parts.q, first_row + i * 16, column, times(g.v0, u.v0), times(g.v1, u.v1), times(g.v4, u.v4), times(g.v5, u.v5));
        write(a.parts.q, first_row + i * 16 + 2, column, times(g.v2, u.v2), times(g.v3, u.v3), times(g.v6, u.v6), times(g.v7, u.v7));
      }
    }
  } else {
#pragma unroll
    for (int p = 0; p < TileColumns; ++p) {
      const int panel = panel_of((warp & 3) * WarpPanels + p / 2);
      if (panel >= a.panels) return;
      int column = panel * Panel + (p & 1) * 16;
      const Part part = part_of(a.parts, column);
      const float by = part.scale;
#pragma unroll
      for (int i = 0; i < TileRows; ++i) {
        const Tile& x = sums[i][p];
        write(part, first_row + i * 16, column + first_column, x.v0 * by, x.v1 * by, x.v4 * by, x.v5 * by);
        write(part, first_row + i * 16 + 2, column + first_column, x.v2 * by, x.v3 * by, x.v6 * by, x.v7 * by);
      }
    }
  }
}

} // namespace
} // namespace honeypot
