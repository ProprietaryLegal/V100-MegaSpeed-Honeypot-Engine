// SPDX-License-Identifier: Apache-2.0
#include "../state/rows.cuh"
#include "../include/multiply_doors.h"
#include "../common/tiles.cuh"
#include "half_tiles.cuh"
#include "../round/half_rows.cuh"

namespace {
using namespace honeypot::rows;
namespace dense = honeypot::dense;

__device__ __forceinline__ half rounded(float s) { return __float2half_rn(s); }

struct Projection : multiply_half_rows_t {
  __device__ uint4 left(int r, int k) const { return dense::eight(h(input) + r * width + k); }
  __device__ uint4 right(int c, int k) const { return dense::eight(h(matrix) + size_t(c) * width + k); }
  __device__ void store(int r, int c, float x, float y) const {
    *reinterpret_cast<half2*>(h(output) + size_t(r) * columns + c) = __halves2half2(rounded(x), rounded(y));
  }
};

template <int Width>
struct WideTile {
  static constexpr int width = Width;
  int rows, columns;
  const half *in, *mat;
  half *out;
  __device__ __forceinline__ const half* row(int r) const { return in + size_t(r) * Width; }
  __device__ __forceinline__ const half* column(int c) const { return mat + size_t(c) * Width; }
  __device__ __forceinline__ void store(int r, int c, const honeypot::lines::Eight& e) const {
    *reinterpret_cast<uint4*>(out + size_t(r) * columns + c) = honeypot::lines::close(e);
  }
  __device__ __forceinline__ void store_pair(int r, int c, float x, float y) const {
    *reinterpret_cast<half2*>(out + size_t(r) * columns + c) = __halves2half2(rounded(x), rounded(y));
  }
};

template <int Width>
__global__ __launch_bounds__(128, 2) void wide_tiles_row(WideTile<Width> a) {
  honeypot::tiles::multiply(a, 128 * blockIdx.y, 128 * blockIdx.x);
}

// Column-major order when columns > rows: 160 concurrent blocks on 80 SMs cover
// 5 column tiles (2.6 MiB of W at K=2048) across all 32 row tiles in L2.
template <int Width>
__global__ __launch_bounds__(128, 2) void wide_tiles_col(WideTile<Width> a) {
  honeypot::tiles::multiply(a, 128 * blockIdx.x, 128 * blockIdx.y);
}

template <int Width>
__global__ __launch_bounds__(128, 4) void wide_128x64_row(WideTile<Width> a) {
  honeypot::tiles::multiply_128x64(a, 128 * blockIdx.y, 64 * blockIdx.x);
}

template <int Width>
__global__ __launch_bounds__(128, 4) void wide_128x64_col(WideTile<Width> a) {
  honeypot::tiles::multiply_128x64(a, 128 * blockIdx.x, 64 * blockIdx.y);
}

template <int Width>
__global__ __launch_bounds__(128, 4) void wide_128x32_row(WideTile<Width> a) {
  honeypot::tiles::multiply_128x32(a, 128 * blockIdx.y, 32 * blockIdx.x);
}

template <int Width>
__global__ __launch_bounds__(128, 4) void wide_128x32_col(WideTile<Width> a) {
  honeypot::tiles::multiply_128x32(a, 128 * blockIdx.x, 32 * blockIdx.y);
}

#include "together.cuh"

template <bool Solo>
__global__ void short_rows(Projection a) {
  __shared__ honeypot::project::Strip<Solo> strip;
  honeypot::project::multiply<Solo>(a, blockIdx.x, threadIdx.x / 32, threadIdx.x % 32, strip);
}

// The door also admits widths with an incomplete vector and unpaired columns.
// A weight feeds up to eight independent accumulators. The kth column
// always goes to lane k % 32 in the same order, even on the final tile.
template <int Tile>
__global__ void project(multiply_half_rows_t a) {
  const int col = warp(), first = blockIdx.y * Tile;
  if (col >= a.columns) return;
  const half* w = h(a.matrix) + size_t(col) * a.width;
  float acc[Tile];
  dots(acc, h(a.input) + first * a.width, a.width, w, a.width, a.rows - first);
#pragma unroll
  for (int j = 0; j < Tile; ++j) {
    const float s = acc[j];
    if (first + j < a.rows && !lane()) h(a.output)[size_t(first + j) * a.columns + col] = rounded(s);
  }
}

template <int Width>
int32_t launch_wide(const multiply_half_rows_t* d, void* queue) {
  const int gx = (d->columns + 127) / 128, gy = (d->rows + 127) / 128;
  const WideTile<Width> job{d->rows, d->columns, static_cast<const half*>(d->input),
                            static_cast<const half*>(d->matrix), static_cast<half*>(d->output)};
  // Keep BM=128 (zero extra HBM reads of large weights) and split N only when 128x128 under-fills 80 SMs at short rows.
  if (d->rows <= 256 && gx * gy < 120) {
    const int gx64 = (d->columns + 63) / 64;
    if (gx64 * gy < 128) {
      const int gx32 = (d->columns + 31) / 32;
      if (d->columns > d->rows)
        return honeypot::launch("multiply_half_rows", wide_128x32_col<Width>, dim3(gy, gx32), 128, job, queue);
      return honeypot::launch("multiply_half_rows", wide_128x32_row<Width>, dim3(gx32, gy), 128, job, queue);
    }
    if (d->columns > d->rows)
      return honeypot::launch("multiply_half_rows", wide_128x64_col<Width>, dim3(gy, gx64), 128, job, queue);
    return honeypot::launch("multiply_half_rows", wide_128x64_row<Width>, dim3(gx64, gy), 128, job, queue);
  }
  if (d->columns > d->rows)
    return honeypot::launch("multiply_half_rows", wide_tiles_col<Width>, dim3(gy, gx), 128, job, queue);
  return honeypot::launch("multiply_half_rows", wide_tiles_row<Width>, dim3(gx, gy), 128, job, queue);
}

honeypot::Kernels brought(short_rows<true>, short_rows<false>, project<1>, project<8>, dense::few<Projection, 16>, dense::many<Projection, 16>,
                         panel<32, 32>, panel<64, 32>, panel<32, 64>, panel<64, 64>,
                         wide_tiles_row<512>, wide_tiles_col<512>,
                         wide_tiles_row<2048>, wide_tiles_col<2048>,
                         wide_tiles_row<4096>, wide_tiles_col<4096>,
                         wide_128x64_row<512>, wide_128x64_col<512>, wide_128x32_row<512>, wide_128x32_col<512>,
                         wide_128x64_row<2048>, wide_128x64_col<2048>, wide_128x32_row<2048>, wide_128x32_col<2048>,
                         wide_128x64_row<4096>, wide_128x64_col<4096>, wide_128x32_row<4096>, wide_128x32_col<4096>);
}

int32_t multiply_half_rows(const multiply_half_rows_t* d, void* queue) {
  if (d->rows <= 8 && d->width % 1024 == 0 && d->columns % 8 == 0)
    return honeypot::launch("multiply_half_rows", d->rows == 1 ? short_rows<true> : short_rows<false>, d->columns / 8, 128, Projection{*d}, queue);
  if (d->rows > 8 && d->rows <= 64 && (d->width == 2048 || d->width == 4096) && d->columns % 8 == 0) {
    const bool narrow = d->columns < 8192;
    const int span = narrow ? 32 : 64;
    if (narrow && d->rows > 32)
      return honeypot::launch("multiply_half_rows", panel<32, 32>, dim3((d->columns + span - 1) / span, (d->rows + 31) / 32), 128, Projection{*d}, queue);
    auto kernel = narrow ? (d->rows <= 32 ? panel<32, 32> : panel<64, 32>)
                         : (d->rows <= 32 ? panel<32, 64> : panel<64, 64>);
    return honeypot::launch("multiply_half_rows", kernel, (d->columns + span - 1) / span, 128, Projection{*d}, queue);
  }
  if (d->rows > 64 && d->columns % 8 == 0) {
    if (d->width == 2048 && d->columns != 3072) return launch_wide<2048>(d, queue);
    if (d->width == 4096 && d->columns == 2048) return launch_wide<4096>(d, queue);
    if (d->width == 512) return launch_wide<512>(d, queue);
  }
  if (d->width % 512 == 0 && d->columns % 8 == 0)
    return dense::run<16>("multiply_half_rows", Projection{*d}, queue);
  const int tiles = (d->rows + 7) / 8;
  return honeypot::launch("multiply_half_rows", d->rows == 1 ? project<1> : project<8>,
                          dim3((d->columns + 7) / 8, tiles), 256, *d, queue);
}
