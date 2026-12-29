// SPDX-License-Identifier: Apache-2.0
// A quarter of the usual tile. Give short grids more blocks, or make room for the
// three sets of sums that preserve draft_features' order. A warp covers 32 x 32.
#pragma once
#include "tall.cuh"

namespace honeypot {
namespace {

constexpr int TapRows = Rows / 2, TapPanels = Panels / 2, TapStep = Step * 2;

template<bool Taps>
__global__ __launch_bounds__(Threads, 1) void quarter_kernel(Tall a) {
  constexpr int Piece = 4160 / TapStep;  // 33,280 values in eight equal pieces
  static_assert(Piece * TapStep * 8 == 33280);
  __shared__ Buffer buffer[2];
  const Spot spot(a);
  const int warp = threadIdx.x >> 5, top = spot.down * TapRows;
  const Seat seat(threadIdx.x & 31);
  const int first = (warp >> 2) * 32 + (seat.group >> 1) * 8;
  const int base = (warp & 3) * 32 + (seat.group & 1) * 8;
  const int row = first + seat.line, column = base + seat.line;
  const int steps = Taps ? Piece * 8 : a.matrix.width / TapStep;
  const int length = Taps ? Piece : steps;
  Load next(a, top, spot.across * TapPanels + (warp & 3), true);
  next.bring(0);
  next.put_down(buffer[0]);
  next.bring(2);
  struct Pair {
    uint4 left[2], right[2];
  };
  const auto read = [&](const Buffer& from, int k) {
    Pair pair;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      pair.left[i] = ahead(&from.left[row + i * 16 + (k / 4) * TapRows][(k & 3) ^ stagger(row)]);
      pair.right[i] = ahead(&from.right[column + i * 16 + (k / 4) * TapPanels * Panel][(k & 3) ^ stagger(column)]);
    }
    return pair;
  };
  Tile sums[2][2]{};
  __syncthreads();
  Pair coming = read(buffer[0], 0);
#pragma unroll 1
  for (int piece = 0; piece < (Taps ? 8 : 1); ++piece) {
    Tile even[2][2]{}, odd[2][2]{};
#pragma unroll 1
    for (int step = piece * length; step < (piece + 1) * length; ++step) {
      const Buffer& now = buffer[step & 1];
      Buffer& other = buffer[(step + 1) & 1];
#pragma unroll
      for (int k = 0; k < TapStep / 8; ++k) {
        const Pair use = coming;
        if (k + 1 == TapStep / 8) {
          __syncthreads();
          coming = read(other, 0);
        } else {
          coming = read(now, k + 1);
        }
        if (k == 0) {
          next.put_down(other);
          next.bring(2 * (step + 2), step + 2 < steps);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            const uint4 x = use.left[i], y = use.right[p];
            if constexpr (Taps) {
              even[i][p].add_row_column(make_uint2(x.x, x.y), make_uint2(y.x, y.y));
              odd[i][p].add_row_column(make_uint2(x.z, x.w), make_uint2(y.z, y.w));
            } else {
              sums[i][p].add_row_column(make_uint2(x.x, x.y), make_uint2(y.x, y.y));
              sums[i][p].add_row_column(make_uint2(x.z, x.w), make_uint2(y.z, y.w));
            }
          }
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int p = 0; p < 2; ++p) if constexpr (Taps) {
        even[i][p].add(odd[i][p]);
        sums[i][p].add(even[i][p]);
      }
  }

#pragma unroll
  for (int p = 0; p < 2; ++p) {
    int c = spot.across * TapPanels * Panel + base + (seat.column & 7) + p * 16;
    if (c >= a.panels * Panel) return;
    const Part part = Taps ? a.parts.q : part_of(a.parts, c);
    const auto write = [&](int r, int col, float x, float y) {
      if (r < a.rows)
        *reinterpret_cast<half2*>(part.output + size_t(r) * part.columns + col) = __floats2half2_rn(x * part.scale, y * part.scale);
    };
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = top + first + seat.row + i * 16;
      const Tile& x = sums[i][p];
      write(r, c, x.v0, x.v1);
      write(r, c + 4, x.v4, x.v5);
      write(r + 2, c, x.v2, x.v3);
      write(r + 2, c + 4, x.v6, x.v7);
    }
  }
}

template<bool Taps>
int32_t quarter(const char* door, Tall a, void* queue) {
  a.down = (a.rows + TapRows - 1) / TapRows;
  a.across = (a.panels + TapPanels - 1) / TapPanels;
  return launch(door, quarter_kernel<Taps>, dim3(a.down * a.across), Threads, a, queue);
}

}  // namespace
}  // namespace honeypot
