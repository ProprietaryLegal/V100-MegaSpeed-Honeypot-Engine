// SPDX-License-Identifier: Apache-2.0
// Two output types for the same half multiply. A projection back to the
// residual can exceed binary16 before its bias and skip connection are added.
#include "../common/door.hpp"
#include "../include/vision_doors.h"

#include <mma.h>

namespace honeypot {
namespace {

constexpr int Side = 128;
constexpr int Count = 256;

namespace wm = nvcuda::wmma;

struct __align__(32) Slab {
  // A fifth vector puts adjacent rows on different shared memory banks.
  uint4 input[Side][5];
  uint4 weight[Side][5];
  float temporary[Count / 32][16][16];
};

__device__ __forceinline__ unsigned int pair(unsigned int bytes) {
  const int lo = 2 * int(bytes & 255u) - 255;
  const int hi = 2 * int((bytes >> 8) & 255u) - 255;
  return __half_as_ushort(__int2half_rn(lo)) | (unsigned(__half_as_ushort(__int2half_rn(hi))) << 16);
}

template <class Args>
__device__ __forceinline__ uint4 read_input(const Args& a, int row, int k, int stride) {
  if (row >= a.rows || k >= stride) return uint4{};
  if constexpr (std::is_same_v<Args, vision_patch_t>) {
    // A vector can straddle the two identical frames. Read four bytes
    // at a time since a single patch has an odd number of these groups.
    const unsigned* source = static_cast<const unsigned*>(a.input) + row * 147;
    const unsigned x = source[2 * k % 147], y = source[(2 * k + 1) % 147];
    return make_uint4(pair(x), pair(x >> 16), pair(y), pair(y >> 16));
  } else if constexpr (std::is_same_v<Args, vision_qwen_patch_t>) {
    // The temporal dimension is inside the channel dimension.
    const unsigned* source = static_cast<const unsigned*>(a.input) + row * 192 + k / 64 * 64 + k % 32 * 2;
    const unsigned x = source[0], y = source[1];
    return make_uint4(pair(x), pair(x >> 16), pair(y), pair(y >> 16));
  } else {
    return static_cast<const uint4*>(a.input)[row * stride + k];
  }
}

template <class Args>
__device__ __forceinline__ int vectors(const Args& a) {
  if constexpr (std::is_same_v<Args, vision_patch_t>) return 1176 / 8;
  else if constexpr (std::is_same_v<Args, vision_qwen_patch_t>) return 1536 / 8;
  else return a.width / 8;
}

__device__ float position(const vision_qwen_patch_t& a, int p, int c) {
  const int cells = a.across / 2;
  const float y = 47.f * (2 * (p / 4 / cells) + p / 2 % 2) / (a.lines - 1);
  const float x = 47.f * (2 * (p / 4 % cells) + p % 2) / (a.across - 1);
  const int i = min(46, int(y)), j = min(46, int(x));
  const float v = y - i, u = x - j;
  const half* t = static_cast<const half*>(a.table) + (i * 48 + j) * 1152 + c;
  return (1.f - v) * ((1.f - u) * __half2float(t[0]) + u * __half2float(t[1152])) +
         v * ((1.f - u) * __half2float(t[48 * 1152]) + u * __half2float(t[49 * 1152]));
}

__device__ float activate(float x, int columns) {
  if (columns == 4304) return 0.5f * x * (1.f + tanhf(0.7978845608f * x * (1.f + 0.044715f * x * x)));
  if (columns == 4608) return 0.5f * x * (1.f + erff(0.7071067812f * x));
  return x;
}

template <typename Args>
__device__ __forceinline__ void write_pair(const Args& a, int r, int c, float x, float y) {
  if (r >= a.rows) return;
  if constexpr (std::is_same_v<Args, vision_qwen_dense_t>) {
    if (c >= a.columns) return;
  }
  if constexpr (!std::is_same_v<Args, vision_patch_t> && !std::is_same_v<Args, vision_qwen_patch_t>) {
    if (a.bias) {
      const half* bias = static_cast<const half*>(a.bias);
      x += __half2float(bias[c]);
      y += __half2float(bias[c + 1]);
    }
  }
  if constexpr (std::is_same_v<Args, vision_patch_t>) {
    float* past = static_cast<float*>(a.past) + r * 1536 + c;
    past[0] = x / 255.f;
    past[1] = y / 255.f;
  } else if constexpr (std::is_same_v<Args, vision_qwen_patch_t>) {
    float* past = static_cast<float*>(a.past) + r * 1152 + c;
    const half* bias = static_cast<const half*>(a.bias) + c;
    past[0] = x / 255.f + __half2float(bias[0]) + position(a, a.first + r, c);
    past[1] = y / 255.f + __half2float(bias[1]) + position(a, a.first + r, c + 1);
  } else if constexpr (std::is_same_v<Args, vision_qwen_add_t>) {
    float* past = static_cast<float*>(a.past) + r * 1152 + c;
    past[0] += x;
    past[1] += y;
  } else if constexpr (std::is_same_v<Args, vision_add_t>) {
    float* past = static_cast<float*>(a.past) + r * 1536 + c;
    past[0] += x;
    past[1] += y;
  } else {
    if constexpr (std::is_same_v<Args, vision_qwen_dense_t>) {
      x = activate(x, a.columns);
      y = activate(y, a.columns);
    }
    half* out = static_cast<half*>(a.output) + r * a.columns + c;
    *reinterpret_cast<half2*>(out) = __floats2half2_rn(x, y);
  }
}

template <class Args>
__global__ __launch_bounds__(Count) void product(Args a) {
  __shared__ Slab slab;
  const int top = blockIdx.y * Side, left = blockIdx.x * Side;
  const int t = threadIdx.x, warp = t / 32;
  const int y = (warp / 2) * 32, x = (warp % 2) * 64;
  const int stride = vectors(a);
  wm::fragment<wm::accumulator, 16, 16, 16, float> output[2][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int n = 0; n < 4; ++n) wm::fill_fragment(output[i][n], 0.f);
  }

  // Each warp accumulates 32 rows by 64 columns. The last step of
  // the patch embedding has only 24 inputs. Only whole vectors are read.
#pragma unroll 1
  for (int begin = 0; begin < stride; begin += 4) {
    const int part = t % 4, k = begin + part;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int r = t / 4 + j * 64;
      slab.input[r][part] = read_input(a, top + r, k, stride);
      bool take = k < stride;
      if constexpr (std::is_same_v<Args, vision_qwen_dense_t>) take &= left + r < a.columns;
      slab.weight[r][part] = take ?
          static_cast<const uint4*>(a.weight)[(left + r) * stride + k] : uint4{};
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> rows[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        wm::load_matrix_sync(rows[i], reinterpret_cast<const half*>(&slab.input[y + 16 * i][j]), 40);
      }
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> columns;
        wm::load_matrix_sync(columns, reinterpret_cast<const half*>(&slab.weight[x + n * 16][j]), 40);
#pragma unroll
        for (int i = 0; i < 2; ++i) wm::mma_sync(output[i][n], rows[i], columns, output[i][n]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      auto& z = slab.temporary[warp];
      wm::store_matrix_sync(&z[0][0], output[i][n], 16, wm::mem_row_major);
      __syncwarp();
#pragma unroll
      for (int j = 0; j < 16; j += 4) {
        const int r = j + (t % 32) / 8, c = 2 * (t % 8);
        write_pair(a, top + y + 16 * i + r, left + x + 16 * n + c, z[r][c], z[r][c + 1]);
      }
      __syncwarp();
    }
  }
}

const Kernels kernels(product<vision_patch_t>, product<vision_dense_t>, product<vision_add_t>,
                      product<vision_qwen_patch_t>, product<vision_qwen_dense_t>, product<vision_qwen_add_t>);

}  // namespace
}  // namespace honeypot

using namespace honeypot;

int32_t vision_patch(const vision_patch_t* d, void* queue) {
  return launch("vision_patch", product<vision_patch_t>, dim3(1536 / Side, (d->rows + Side - 1) / Side), Count, *d, queue);
}

int32_t vision_dense(const vision_dense_t* d, void* queue) {
  const int k = d->width, n = d->columns;
  const bool qkv = k == 1536 && n == 4608;
  const bool up = k == 1536 && n == 8960;  // vision_gelu adds its bias
  const bool adapter = (k == 6144 || k == 4096) && n == 4096;
  const bool projection = k == 4096 && n == 6656;
  if (!(qkv || up || adapter || projection) || (d->bias != nullptr) != qkv)
    return refuse("vision_dense", "expected biased QKV, feed-forward up, adapter or projection dimensions");
  return launch("vision_dense", product<vision_dense_t>, dim3(n / Side, (d->rows + Side - 1) / Side), Count, *d, queue);
}

int32_t vision_add(const vision_add_t* d, void* queue) {
  if ((d->width != 1536 && d->width != 8960) || !d->bias)
    return refuse("vision_add", "expected biased attention or feed-forward output");
  return launch("vision_add", product<vision_add_t>, dim3(1536 / Side, (d->rows + Side - 1) / Side), Count, *d, queue);
}

int32_t vision_qwen_patch(const vision_qwen_patch_t* d, void* queue) {
  if (d->lines % 2 || d->across % 2 || d->first % 4 || d->rows % 4 || d->first + d->rows > d->lines * d->across)
    return refuse("vision_qwen_patch", "expected whole cells within the picture");
  return launch("vision_qwen_patch", product<vision_qwen_patch_t>, dim3(9, (d->rows + 127) / 128), Count, *d, queue);
}

int32_t vision_qwen_dense(const vision_qwen_dense_t* d, void* queue) {
  const int k = d->width, n = d->columns;
  if (!((k == 1152 && (n == 3456 || n == 4304)) || (k == 4608 && (n == 4608 || n == 2048))))
    return refuse("vision_qwen_dense", "expected QKV, feed-forward or merger dimensions");
  return launch("vision_qwen_dense", product<vision_qwen_dense_t>, dim3((n + 127) / 128, (d->rows + 127) / 128), Count, *d, queue);
}

int32_t vision_qwen_add(const vision_qwen_add_t* d, void* queue) {
  if (d->width != 1152 && d->width != 4304)
    return refuse("vision_qwen_add", "expected attention or feed-forward dimensions");
  return launch("vision_qwen_add", product<vision_qwen_add_t>, dim3(9, (d->rows + 127) / 128), Count, *d, queue);
}
