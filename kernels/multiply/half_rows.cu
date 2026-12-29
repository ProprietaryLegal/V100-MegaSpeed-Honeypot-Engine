// SPDX-License-Identifier: Apache-2.0
#include "../state/rows.cuh"
#include "../include/multiply_doors.h"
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
honeypot::Kernels brought(short_rows<true>, short_rows<false>, project<1>, project<8>, dense::few<Projection, 16>, dense::many<Projection, 16>,
                         panel<32, 32>, panel<64, 32>, panel<32, 64>, panel<64, 64>);
}

int32_t multiply_half_rows(const multiply_half_rows_t* d, void* queue) {
  if (d->rows <= 8 && d->width % 1024 == 0 && d->columns % 8 == 0)
    return honeypot::launch("multiply_half_rows", d->rows == 1 ? short_rows<true> : short_rows<false>, d->columns / 8, 128, Projection{*d}, queue);
  if (d->rows > 8 && d->rows <= 64 && (d->width == 2048 || d->width == 4096) && d->columns % 8 == 0) {
    const bool narrow = d->columns < 8192;
    const int span = narrow ? 32 : 64;
    auto kernel = narrow ? (d->rows <= 32 ? panel<32, 32> : panel<64, 32>)
                         : (d->rows <= 32 ? panel<32, 64> : panel<64, 64>);
    return honeypot::launch("multiply_half_rows", kernel, (d->columns + span - 1) / span, 128, Projection{*d}, queue);
  }
  if (d->width % 512 == 0 && d->columns % 8 == 0)
    return dense::run<16>("multiply_half_rows", Projection{*d}, queue);
  const int tiles = (d->rows + 7) / 8;
  return honeypot::launch("multiply_half_rows", d->rows == 1 ? project<1> : project<8>,
                          dim3((d->columns + 7) / 8, tiles), 256, *d, queue);
}
