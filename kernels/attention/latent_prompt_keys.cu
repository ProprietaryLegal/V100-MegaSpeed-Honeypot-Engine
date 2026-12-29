// SPDX-License-Identifier: Apache-2.0
// Full-prompt projections in the order of latent_keys.cu. Keep its six-row
// Work layout so reset, append, pair rollback and the short path are shared.
#include "../include/attention_doors.h"
#include "../multiply/half_tiles.cuh"

namespace {
using namespace honeypot;
constexpr int K = 5120, Parts = 20, Span = K / Parts;
constexpr int Made = 1024, WorkFloats = 26144 / 4;
__device__ float* output(void* state, int r, int c) {
  return static_cast<float*>(state) + (r / 6) * WorkFloats + (r % 6) * Made + c;
}

struct Single : attention_latent_prompt_single_t {
  static constexpr int width = K, columns = 512;
  __device__ uint4 left(int r, int k) const {
    return dense::eight(static_cast<const half*>(hidden) + r * K + k);
  }
  __device__ uint4 right(int c, int k) const {
    return dense::eight(static_cast<const half*>(matrix) + c * K + k);
  }
  __device__ void store(int r, int c, float x, float y) const {
    *reinterpret_cast<float2*>(output(state, r, c)) = __half22float2(__floats2half2_rn(x, y));
  }
};
constexpr auto single = dense::many<Single, Parts>;

// Each warp takes 16 consecutive columns. Four lanes own the four
// independent sums of each output, reducing (0+1)+(2+3) before adding
// the next split. A vector of eight BF16 weights serves sixteen rows.
constexpr int Rows = 16, Warps = 8, Columns = 16;
struct Inputs {
  float4 data[Rows][Span / 4];
};

__global__ __launch_bounds__(Warps * 32, 1)
void paired(attention_latent_prompt_pair_t a) {
  __shared__ Inputs x[2];
  const int t = threadIdx.x, lane = t & 31, chain = lane >> 3;
  const int tile = blockIdx.x * Warps + t / 32;
  const int first = blockIdx.y * Rows;
  const auto* w = static_cast<const uint4*>(a.matrix);
  const auto* hidden = static_cast<const half*>(a.hidden);
  uint4 pending[2];
  auto fetch = [&](int split) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int r = first + j * 8 + t / 32;
      pending[j] = r < a.rows ? dense::eight(hidden + r * K + split * Span + lane * 8) : uint4{};
    }
  };
  auto put = [&](Inputs& stage) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const auto* v = reinterpret_cast<const half2*>(&pending[j]);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float2 p = __half22float2(v[2*k]), q = __half22float2(v[2*k+1]);
        stage.data[j * 8 + t / 32][lane * 2 + k] = make_float4(p.x, p.y, q.x, q.y);
      }
    }
  };
  // Only chain i % 4 stores row i. Keep that lane's running totals
  // across the twenty splits, leaving room for another resident block.
  float total[Rows / 4][2]{};
  fetch(0);
  put(x[0]);
  __syncthreads();
#pragma unroll 1
  for (int split = 0; split < Parts; ++split) {
    if (split + 1 < Parts) fetch(split + 1);
    const uint4* base = w + ((tile * 2 + split / 10) * 8 * 2 * 320 + split % 10 * 32 + lane);
    const Inputs& here = x[split & 1];
    float part[Rows][2]{};
    uint4 right[2] = {__ldg(base), __ldg(base + 320)};
#pragma unroll 2
    for (int s = 0; s < 8; ++s) {
      const uint4 now[2] = {right[0], right[1]};
      if (s < 7) {
        right[0] = __ldg(base + (s + 1) * 640);
        right[1] = __ldg(base + (s + 1) * 640 + 320);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float4 b[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const unsigned lo = h ? now[j].z : now[j].x;
          const unsigned hi = h ? now[j].w : now[j].y;
          b[j] = make_float4(__uint_as_float(lo << 16), __uint_as_float(lo & 0xffff0000u),
                             __uint_as_float(hi << 16), __uint_as_float(hi & 0xffff0000u));
        }
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
          const float4 v = here.data[i][s*8 + chain*2 + h];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            float& z = part[i][j];
            z = __fmaf_rn(v.x, b[j].x, z);
            z = __fmaf_rn(v.y, b[j].y, z);
            z = __fmaf_rn(v.z, b[j].z, z);
            z = __fmaf_rn(v.w, b[j].w, z);
          }
        }
      }
    }
    if (split + 1 < Parts) put(x[(split+1) & 1]);
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float z = part[i][j];
        z = __fadd_rn(z, __shfl_xor_sync(0xffffffffu, z, 8));
        z = __fadd_rn(z, __shfl_xor_sync(0xffffffffu, z, 16));
        if (i % 4 == chain) total[i / 4][j] = __fadd_rn(total[i / 4][j], z);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < Rows; ++i) {
    const int r = first + i, c = tile * Columns + 2 * (lane & 7);
    if (i % 4 == chain && r < a.rows)
      *reinterpret_cast<float2*>(output(a.state, r, c)) = make_float2(total[i / 4][0], total[i / 4][1]);
  }
}
Kernels ready(single, paired);
}  // namespace

int32_t attention_latent_prompt_single(const attention_latent_prompt_single_t* d, void* q) {
  return honeypot::launch(__func__, single, dim3(4, (d->rows + 127) / 128), 256, Single{*d}, q);
}

int32_t attention_latent_prompt_pair(const attention_latent_prompt_pair_t* d, void* q) {
  return honeypot::launch(__func__, paired, dim3(8, (d->rows + Rows - 1) / Rows), 256, *d, q);
}
