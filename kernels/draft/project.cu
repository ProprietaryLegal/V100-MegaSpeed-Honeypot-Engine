// SPDX-License-Identifier: Apache-2.0
// A matrix of halves, 256 or 1,664 columns of 6,656 values, times up to 64 rows at a time on the tensor cores.
//
// The matrix is far larger than the rows, so what counts is how often it is read and how evenly. A block reads its columns
// once for all its rows. Its warps share out the width: each of the four groups of a warp takes eight values that lie side
// by side, and keeps sums of its own for eight rows by eight columns. At the end they are added up, first within the warp,
// then between the warps.
#include "shared.cuh"
#include "../common/tensor.cuh"

namespace honeypot::drafting {
namespace {

constexpr int Eights = H / 8;

// `Rows` and `Columns` count in eights. `Ahead`: so many steps are read before the first of them is multiplied.
template <int Rows, int Columns, int Ahead, int Warps>
__global__ __launch_bounds__(Warps * 32) void project(draft_project_t d) {
  constexpr int Tiles = Rows * Columns, Quarter = Warps * 4;  // of a block; its step along the width, in eights of values
  static_assert(Eights / Quarter % Ahead == 0);
  __shared__ float parts[Warps][Tiles][64];
  const int t = threadIdx.x, warp = t >> 5;
  const Seat seat(t & 31);
  const int first = blockIdx.y * Rows * 8, column = blockIdx.x * Columns * 8;
  const uint4* weight = read<uint4>(d.weight) + size_t(column + seat.line) * Eights + warp * 4 + seat.group;
  const uint4* input = read<uint4>(d.input) + size_t(first + seat.line) * Eights + warp * 4 + seat.group;
  const int rows = d.rows - first - seat.line;  // of this thread's rows, how far they go

  Tile sums[Rows][Columns];
#pragma unroll
  for (int i = 0; i < Rows; ++i)
#pragma unroll
    for (int j = 0; j < Columns; ++j) sums[i][j].clear();
#pragma unroll 1
  for (int step = 0; step < Eights / Quarter; step += Ahead) {
    uint4 w[Ahead][Columns], x[Ahead][Rows];
#pragma unroll
    for (int a = 0; a < Ahead; ++a) {
      const int at = (step + a) * Quarter;
#pragma unroll
      for (int j = 0; j < Columns; ++j) w[a][j] = __ldcs(weight + size_t(j) * 8 * Eights + at);
#pragma unroll
      for (int i = 0; i < Rows; ++i) x[a][i] = i * 8 < rows ? __ldcg(input + size_t(i) * 8 * Eights + at) : uint4{};
    }
#pragma unroll
    for (int a = 0; a < Ahead; ++a) {
#pragma unroll
      for (int i = 0; i < Rows; ++i)
#pragma unroll
        for (int j = 0; j < Columns; ++j)
          sums[i][j].add_row_column(make_uint2(x[a][i].x, x[a][i].y), make_uint2(w[a][j].x, w[a][j].y));
#pragma unroll
      for (int i = 0; i < Rows; ++i)
#pragma unroll
        for (int j = 0; j < Columns; ++j)
          sums[i][j].add_row_column(make_uint2(x[a][i].z, x[a][i].w), make_uint2(w[a][j].z, w[a][j].w));
    }
  }

#pragma unroll
  for (int i = 0; i < Rows; ++i) {
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
      Tile& s = sums[i][j];
      const auto groups = [](float v) {
        v += __shfl_xor_sync(~0u, v, 4);
        return v + __shfl_xor_sync(~0u, v, 8);
      };
      const float2 a = {groups(s.v0), groups(s.v1)}, b = {groups(s.v4), groups(s.v5)};
      const float2 c = {groups(s.v2), groups(s.v3)}, e = {groups(s.v6), groups(s.v7)};
      if (seat.group == 0) {
        float* to = parts[warp][i * Columns + j] + seat.row * 8 + seat.column;
        *reinterpret_cast<float2*>(to) = a;
        *reinterpret_cast<float2*>(to + 4) = b;
        *reinterpret_cast<float2*>(to + 16) = c;
        *reinterpret_cast<float2*>(to + 20) = e;
      }
    }
  }
  __syncthreads();
  for (int n = t; n < Tiles * 64; n += Warps * 32) {
    const int tile = n / 64, row = first + tile / Columns * 8 + n % 64 / 8;
    if (row >= d.rows) continue;
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < Warps; ++i) sum += parts[i][tile][n % 64];
    write<half>(d.output)[size_t(row) * d.columns + column + tile % Columns * 8 + n % 8] = __float2half_rn(sum);
  }
}

const Kernels kernels(project<1, 1, 2, 8>, project<2, 2, 2, 8>, project<2, 4, 1, 8>, project<4, 4, 1, 4>);

template <int Rows, int Columns, int Ahead, int Warps>
int32_t go(const draft_project_t& d, void* queue) {
  const dim3 blocks(d.columns / (Columns * 8), (d.rows + Rows * 8 - 1) / (Rows * 8));
  return launch("draft_project", project<Rows, Columns, Ahead, Warps>, blocks, Warps * 32, d, queue);
}

}  // namespace
}  // namespace honeypot::drafting

using namespace honeypot;
using namespace honeypot::drafting;

int32_t draft_project(const draft_project_t* d, void* queue) {
  if (d->rows < 1 || d->rows > 256 || (d->columns != 256 && d->columns != 1664))
    return refuse("draft_project", "expected up to 256 rows and either 256 or 1664 columns");
  // MEASURED on a V100, 2026-12-28, the best of 29 forms. 1,664 columns: 30.5 us for 8 rows, 33 for 16, 39 for 32, 58 for
  // 64. 256 columns: 9 us for 7 rows, 16 for 60.
  if (d->columns == 256 && d->rows <= 16) return go<1, 1, 2, 8>(*d, queue);
  if (d->columns == 256 || d->rows <= 16) return go<2, 2, 2, 8>(*d, queue);
  if (d->rows <= 40) return go<2, 4, 1, 8>(*d, queue);
  return go<4, 4, 1, 4>(*d, queue);
}
