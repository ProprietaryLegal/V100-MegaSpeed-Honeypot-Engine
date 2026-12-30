// SPDX-License-Identifier: Apache-2.0
// A warp takes 16 queries of one head. The host starts a fresh tile at each
// boundary, so neither the summation order nor any score depends on a neighbour.
#include "../attention/tiles.cuh"
#include "../common/door.hpp"
#include "../include/vision_doors.h"

#include <cfloat>
#include <mma.h>

namespace honeypot {
namespace {

constexpr int Warps = 4;
constexpr int Heads = 16;
constexpr int Dimension = 96;
constexpr int Vectors = Dimension / 8;
namespace wm = nvcuda::wmma;

struct __align__(32) Room {
  uint4 query[16][Vectors + 1];
  uint2 probability[16][10];
  float tile[16][32];
};

template <int Threads, int Size, int Parts, int Rows>
__device__ __forceinline__ void read_rows(uint4 (&out)[Rows][Vectors + 1], const uint4* input,
                                          int first, int end, int lane) {
#pragma unroll
  for (int i = 0; i < Rows * Vectors; i += Threads) {
    const int row = (i + lane) / Vectors, col = (i + lane) % Vectors;
    const int at = (first + row) * (Parts * Heads * (Size / 8)) + col;
    out[row][col] = col < Size / 8 && first + row < end ? input[at] : uint4{};
  }
}

// A warp makes 16 by 32 scores or weighted values. Go through shared
// memory to give each lane the same four entries of a row for both
// operations, independent of the card's fragment layout.
template <bool Scores>
__device__ __forceinline__ void product(Room& s, const uint4 (&other)[32][Vectors + 1], int offset) {
  constexpr int Stride = (Vectors + 1) * 8;
  using Layout = std::conditional_t<Scores, wm::col_major, wm::row_major>;
  wm::fragment<wm::accumulator, 16, 16, 16, float> out[2];
  wm::fill_fragment(out[0], 0.f);
  wm::fill_fragment(out[1], 0.f);
#pragma unroll
  for (int k = 0; k < (Scores ? Dimension : 32); k += 16) {
    wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> left;
    if constexpr (Scores)
      wm::load_matrix_sync(left, reinterpret_cast<const half*>(s.query) + k, Stride);
    else
      wm::load_matrix_sync(left, reinterpret_cast<const half*>(s.probability) + k, 40);
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      wm::fragment<wm::matrix_b, 16, 16, 16, half, Layout> right;
      const int at = Scores ? n * 16 * Stride + k : k * Stride + offset + n * 16;
      wm::load_matrix_sync(right, reinterpret_cast<const half*>(other) + at, Stride);
      wm::mma_sync(out[n], left, right, out[n]);
    }
  }
  __syncwarp();
  wm::store_matrix_sync(&s.tile[0][0], out[0], 32, wm::mem_row_major);
  wm::store_matrix_sync(&s.tile[0][16], out[1], 32, wm::mem_row_major);
  __syncwarp();
}

struct Sum {
  float peak, mass;

  // The eight lanes of a query row share one maximum and one denominator.
  // Keep the denominator in float even where a weight rounds to zero for PV.
  template <int Size>
  __device__ __forceinline__ float update(float a, float b, float c, float d, int column, int count, uint2* row) {
    constexpr float Scale = Size == 72 ? 0.11785113019775792f : 0.10206207261596575f;
    const float x = column < count ? a * Scale : -FLT_MAX;
    const float y = column + 1 < count ? b * Scale : -FLT_MAX;
    const float z = column + 4 < count ? c * Scale : -FLT_MAX;
    const float w = column + 5 < count ? d * Scale : -FLT_MAX;
    const float now = fmaxf(peak, row_max(fmaxf(fmaxf(x, y), fmaxf(z, w))));
    const float adjust = expf(peak - now);
    const float px = expf(x - now), py = expf(y - now);
    const float pz = expf(z - now), pw = expf(w - now);
    peak = now;
    mass = fmaf(mass, adjust, row_sum((px + py) + (pz + pw)));
    half2* to = reinterpret_cast<half2*>(row) + column / 2;
    to[0] = __floats2half2_rn(px, py);
    to[2] = __floats2half2_rn(pz, pw);
    return adjust;
  }
};

template <int Size>
__device__ __forceinline__ void store(half* out, int row, int end, int column, float x, float y, float mass) {
  if (row < end && column < Size) {
    half* destination = out + row * Heads * Size + column;
    *reinterpret_cast<half2*>(destination) = __floats2half2_rn(x / mass, y / mass);
  }
}

template <class Args>
__global__ __launch_bounds__(32 * Warps) void attention(Args a) {
  constexpr bool Qwen = std::is_same_v<Args, vision_qwen_attend_t>;
  constexpr int Size = Qwen ? 72 : Dimension;
  __shared__ Room space[Warps];
  __shared__ __align__(32) uint4 other[32][Vectors + 1];  // first K, then V
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int head = blockIdx.y;
  const Seat seat(lane);
  Room& s = space[warp];
  // Pad a Qwen head in shared memory only. The queries are local and
  // every card sees a complete picture in the separate K/V array.
  int query, first, end, limit;
  const uint4 *input, *keys;
  if constexpr (Qwen) {
    query = blockIdx.x * 64 + 16 * warp;
    first = 0;
    end = a.total;
    limit = a.rows;
    input = static_cast<const uint4*>(a.q) + head * (Size / 8);
    keys = static_cast<const uint4*>(a.kv) + head * (Size / 8);
  } else {
    const int* span = static_cast<const int*>(a.spans) + blockIdx.x * 3;
    query = span[0] + 16 * warp;
    first = span[1];
    end = limit = span[2];
    input = static_cast<const uint4*>(a.qkv) + head * Vectors;
    keys = input + Heads * Vectors;
  }
  const uint4* values = keys + Heads * (Size / 8);
  read_rows<32, Size, Qwen ? 1 : 3>(s.query, input, query, limit, lane);
  float4 result[4][3] = {};
  Sum sums[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) sums[r] = {-FLT_MAX, 0.f};

#pragma unroll 1
  for (int key = first; key < end; key += 32) {
    read_rows<32 * Warps, Size, Qwen ? 2 : 3>(other, keys, key, end, threadIdx.x);
    __syncthreads();
    product<true>(s, other, 0);
    __syncthreads();
    read_rows<32 * Warps, Size, Qwen ? 2 : 3>(other, values, key, end, threadIdx.x);
    float adjust[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = seat.row + 8 * (r / 2) + 2 * (r % 2);
      const float* v = s.tile[row] + seat.column;
      adjust[r] = sums[r].update<Size>(v[0], v[1], v[4], v[5], seat.column, end - key, s.probability[row]);
    }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < 3; ++n) {
      product<false>(s, other, n * 32);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float* v = s.tile[seat.row + 8 * (r / 2) + 2 * (r % 2)] + seat.column;
        float4& z = result[r][n];
        z.x = fmaf(z.x, adjust[r], v[0]);
        z.y = fmaf(z.y, adjust[r], v[1]);
        z.z = fmaf(z.z, adjust[r], v[4]);
        z.w = fmaf(z.w, adjust[r], v[5]);
      }
    }
    __syncthreads();
  }
  half* out = static_cast<half*>(a.output) + head * Size;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row = query + seat.row + 8 * (r / 2) + 2 * (r % 2);
#pragma unroll
    for (int n = 0; n < 3; ++n) {
      const float4& z = result[r][n];
      const int column = n * 32 + seat.column;
      store<Size>(out, row, limit, column, z.x, z.y, sums[r].mass);
      store<Size>(out, row, limit, column + 4, z.z, z.w, sums[r].mass);
    }
  }
}

const Kernels kernels(attention<vision_attend_t>, attention<vision_qwen_attend_t>);

}  // namespace
}  // namespace honeypot

int32_t vision_attend(const vision_attend_t* d, void* queue) {
  using namespace honeypot;
  if (d->rows % 4 || d->tiles > d->rows / 4 || d->tiles * 64 < d->rows)
    return refuse("vision_attend", "expected 4 to 64 queries in each tile");
  return launch("vision_attend", attention<vision_attend_t>, dim3(d->tiles, Heads), Warps * 32, *d, queue);
}

int32_t vision_qwen_attend(const vision_qwen_attend_t* d, void* queue) {
  using namespace honeypot;
  if (d->rows > d->total || d->rows % 4 || d->total % 4)
    return refuse("vision_qwen_attend", "expected whole cells within the picture");
  return launch("vision_qwen_attend", attention<vision_qwen_attend_t>,
                dim3((d->rows + 63) / 64, Heads), Warps * 32, *d, queue);
}
