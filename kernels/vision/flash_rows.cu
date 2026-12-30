// SPDX-License-Identifier: Apache-2.0
// DeepSeek V4.1's tower for still pictures: what is done row by row.
#include "../common/door.hpp"
#include "../include/vision_doors.h"
#include "../norm/eights.cuh"

#include <math_constants.h>

namespace honeypot {
namespace {

constexpr int Width = 1024;
constexpr int Text = 5120;

__device__ __forceinline__ const half* halves(const void* p) { return static_cast<const half*>(p); }

// Eight patches a block. A pixel is (2 byte - 255) / 255: the whole numbers above the line are exact, the line comes last.
constexpr int Patches = 8;
constexpr int Pixels = 588;

__global__ void __launch_bounds__(Width / 4) patches(vision_flash_patch_t a) {
  __shared__ float pixel[Pixels][Patches];
  const int t = threadIdx.x, top = blockIdx.x * Patches;
  const auto* bytes = static_cast<const unsigned char*>(a.input);
  for (int n = t; n < Patches * Pixels; n += blockDim.x) {
    const int row = n / Pixels, k = n % Pixels;
    pixel[k][row] = top + row < a.rows ? float(2 * int(bytes[(top + row) * Pixels + k]) - 255) : 0.f;
  }
  __syncthreads();
  float sum[4][Patches] = {};
#pragma unroll 1
  for (int k = 0; k < Pixels; ++k) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float w = __half2float(halves(a.weight)[(t + c * (Width / 4)) * Pixels + k]);
#pragma unroll
      for (int row = 0; row < Patches; ++row) sum[c][row] = fmaf(pixel[k][row], w, sum[c][row]);
    }
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int column = t + c * (Width / 4);
#pragma unroll
    for (int row = 0; row < Patches; ++row)
      if (top + row < a.rows) static_cast<float*>(a.past)[(top + row) * Width + column] = sum[c][row] / 255.f + __half2float(halves(a.bias)[column]);
  }
}

__global__ void __launch_bounds__(Threads) center(vision_flash_center_t a) {
  constexpr int Each = Width / Threads / 4;
  __shared__ float room[Threads / 32];
  const int row = blockIdx.x;
  float4 x[Each];
  float squares = 0.f;
#pragma unroll
  for (int i = 0; i < Each; ++i) {
    const float4 v = x[i] = static_cast<const float4*>(a.past)[row * (Width / 4) + i * Threads + threadIdx.x];
    squares = fmaf(v.x, v.x, squares);
    squares = fmaf(v.y, v.y, squares);
    squares = fmaf(v.z, v.z, squares);
    squares = fmaf(v.w, v.w, squares);
  }
  const float unit = to_unit(block_sum(squares, room), Width, 1e-6f);
#pragma unroll
  for (int i = 0; i < Each; ++i) {
    const int at = i * Threads + threadIdx.x;
    const uint2 w = static_cast<const uint2*>(a.weight)[at];
    const float2 w0 = as_floats(w.x), w1 = as_floats(w.y);
    const uint2 v = make_uint2(as_bits(__floats2half2_rn(x[i].x * unit * w0.x, x[i].y * unit * w0.y)), as_bits(__floats2half2_rn(x[i].z * unit * w1.x, x[i].w * unit * w1.y)));
#pragma unroll
    for (int card = 0; card < 4; ++card) {
      void* out = card == 0 ? a.out0 : card == 1 ? a.out1 : card == 2 ? a.out2 : a.out3;
      if (out) static_cast<uint2*>(out)[(a.first + row) * (Width / 4) + at] = v;
    }
  }
}

__global__ void __launch_bounds__(Threads) cells(vision_flash_cells_t a) {
  const int across = (a.columns + 2) / 3, cell = a.first + blockIdx.x;
  const int line = cell / across * 3, column = cell % across * 3;
  half* out = static_cast<half*>(a.output) + blockIdx.x * (9 * Width);
  for (int channel = threadIdx.x; channel < Width; channel += Threads) {
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int l = line + i / 3, c = column + i % 3;
      out[channel * 9 + i] = l < a.lines && c < a.columns ? halves(a.input)[(l * a.columns + c) * Width + channel] : __float2half_rn(0.f);
    }
  }
}

// Block 0 has the picture's start, the last one its end, those between them the new lines.
__global__ void __launch_bounds__(Threads) frame(vision_flash_frame_t a) {
  const int n = blockIdx.x, stride = a.across + 1;
  const int row = n == 0 ? 0 : n <= a.lines ? n * stride : a.lines * stride + 1;
  const auto* from = static_cast<const uint4*>(n == 0 ? a.start : n <= a.lines ? a.line : a.end);
  auto* to = static_cast<uint4*>(a.output) + row * (Text / 8);
  for (int k = threadIdx.x; k < Text / 8; k += Threads) to[k] = from[k];
}

__global__ void __launch_bounds__(Threads) over(vision_flash_over_t a) {
  const int row = blockIdx.x, from = static_cast<const int*>(a.source)[row];
  if (from == -1) return;
  const bool there = unsigned(from) < unsigned(a.taken);
  for (int k = threadIdx.x; k < Text / 2; k += Threads) {
    const float2 v = there ? as_floats(static_cast<const uint32_t*>(a.kept)[from * (Text / 2) + k]) : make_float2(CUDART_NAN_F, CUDART_NAN_F);
#pragma unroll
    for (int stream = 0; stream < 4; ++stream) static_cast<float2*>(a.wide)[(4 * row + stream) * (Text / 2) + k] = v;
  }
}

const Kernels kernels(patches, center, cells, frame, over);

}  // namespace
}  // namespace honeypot

using namespace honeypot;

int32_t vision_flash_patch(const vision_flash_patch_t* d, void* queue) {
  return launch("vision_flash_patch", patches, dim3((d->rows + Patches - 1) / Patches), Width / 4, *d, queue);
}

int32_t vision_flash_center(const vision_flash_center_t* d, void* queue) {
  if (d->first + d->rows > d->all) return refuse("vision_flash_center", "a row beyond the picture");
  return launch("vision_flash_center", center, dim3(d->rows), Threads, *d, queue);
}

int32_t vision_flash_cells(const vision_flash_cells_t* d, void* queue) {
  if (d->first + d->cells > ((d->lines + 2) / 3) * ((d->columns + 2) / 3)) return refuse("vision_flash_cells", "a cell beyond the picture");
  return launch("vision_flash_cells", cells, dim3(d->cells), Threads, *d, queue);
}

int32_t vision_flash_frame(const vision_flash_frame_t* d, void* queue) { return launch("vision_flash_frame", frame, dim3(d->lines + 2), Threads, *d, queue); }

int32_t vision_flash_over(const vision_flash_over_t* d, void* queue) { return launch("vision_flash_over", over, dim3(d->rows), Threads, *d, queue); }
