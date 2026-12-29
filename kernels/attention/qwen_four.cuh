// SPDX-License-Identifier: Apache-2.0
// Four local queries share one K/V head on a four-card prompt pass.
// Keep the dot and value reductions of read_indexed in the same order.
#pragma once

struct FourQueries {
  int offset[513];
  float high[4][8], mass[4][8];
  union {
    float4 scores[2052];  // Four heads together at each visible position.
    float partial[4][8][256];  // Reuse that space after the last value read.
  };
};

// A score stripe with more than 512 rows has 512 bytes per slot
// plus room for alignment. After selection, transpose live keys there.
// Generation still sees the original page layout.
__device__ __forceinline__ uint4* packed_keys(A a) {
  return reinterpret_cast<uint4*>((uintptr_t(a.scores) + 15) & ~uintptr_t(15));
}

__global__ void arrange_keys(A a) {
  const int first = *ints(a.first), end = first + a.rows;
  const int l = threadIdx.x % 16;
  for (int i = blockIdx.x * 16 + threadIdx.x / 16; i < end; i += gridDim.x * 16) {
    if (i >= first && ints(a.places)[i - first] == -2) continue;
    const int where = ints(a.table)[i / 16] * 16 + i % 16;
    const half* src = h(a.keys) + where * 256 + l;
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      unsigned v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = side * 128 + j * 32;
        v[j] = honeypot::as_bits(__halves2half2(src[c], src[c + 16]));
      }
      packed_keys(a)[i * 32 + side * 16 + l] = make_uint4(v[0], v[1], v[2], v[3]);
    }
  }
}

template <bool Packed>
__global__ __launch_bounds__(256) void read_four(A a) {
  __shared__ FourQueries window;
  __shared__ int logical[Packed ? 513 : 1];
  const int r = blockIdx.y, t = threadIdx.x, warp = t / 32;
  half* out = h(a.output) + r * 1024;
  if (ints(a.places)[r] == -2) {
#pragma unroll
    for (int j = 0; j < 4; ++j) out[256 * j + t] = __float2half(0.f);
    return;
  }

  // The incomplete last group is always visible, even after selection.
  const int end = *ints(a.first) + r + 1, groups = end / 4;
  const int length = min(groups, 512) * 4 + end % 4;
  for (int i = t; 4 * i < length; i += 256) {
    const int g = groups <= 512 ? i : i == 512 ? groups : ints(a.chosen)[512 * r + i];
    const int page = ints(a.table)[g / 4];
    if constexpr (Packed) logical[i] = g * 128;
    window.offset[i] = (page * 16 + (g % 4) * 4) * 256;
  }
  const auto offset = [&](int i) { return window.offset[i / 4] + (i % 4) * 256; };

  // One position per half warp. Fold lanes 16 apart before the four
  // remaining levels of the original dot-product tree.
  const int l = lane() % 16;
  float q[4][16], peak[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    peak[j] = -CUDART_INF_F;
#pragma unroll
    for (int k = 0; k < 16; ++k)
      q[j][k] = f(a.sums)[r * stride + j * 256 + l + k * 16];
  }
  __syncthreads();
  const unsigned group = lane() < 16 ? 0xffffu : 0xffff0000u;
#pragma unroll 2
  for (int i = t / 16; i < length; i += 16) {
    float dots[4][2]{};
    if constexpr (Packed) {
      const uint4* keys = packed_keys(a) + logical[i / 4] + i % 4 * 32 + l;
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const uint4 x = __ldg(keys + side * 16);
        const float2 pairs[] = {honeypot::as_floats(x.x), honeypot::as_floats(x.y),
                                honeypot::as_floats(x.z), honeypot::as_floats(x.w)};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            dots[j][0] = fmaf(q[j][side * 8 + 2 * k], pairs[k].x, dots[j][0]);
            dots[j][1] = fmaf(q[j][side * 8 + 2 * k + 1], pairs[k].y, dots[j][1]);
          }
        }
      }
    } else {
      const half* key = h(a.keys) + offset(i) + l;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const float x = float(key[k * 16]);
#pragma unroll
        for (int j = 0; j < 4; ++j) dots[j][k % 2] = fmaf(q[j][k], x, dots[j][k % 2]);
      }
    }
    float score[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float v = dots[j][0] + dots[j][1];
#pragma unroll
      for (int d = 8; d; d >>= 1) v += __shfl_xor_sync(group, v, d, 16);
      score[j] = v * (1.f / 16);
      peak[j] = fmaxf(peak[j], score[j]);
    }
    if (!l) window.scores[i] = make_float4(score[0], score[1], score[2], score[3]);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float best = fmaxf(peak[j], __shfl_xor_sync(~0u, peak[j], 16));
    if (!lane()) window.high[j][warp] = best;
  }
  __syncthreads();

  // Each thread visits its positions once for all four denominators.
  float top[4], local[4]{};
#pragma unroll
  for (int j = 0; j < 4; ++j) top[j] = honeypot::warp_max(window.high[j][t % 8]);
  for (int i = t; i < length; i += 256) {
    const float4 v = window.scores[i];
    const float score[] = {v.x, v.y, v.z, v.w};
    float e[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      e[j] = expf(score[j] - top[j]);
      local[j] += e[j];
    }
    window.scores[i] = make_float4(e[0], e[1], e[2], e[3]);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float part = honeypot::warp_sum(local[j]);
    if (!lane()) window.mass[j][warp] = part;
  }
  __syncthreads();

  // All lanes of the warp use the same float4 for a value row.
  float sums[4][8]{};
#pragma unroll 4
  for (int i = warp; i < length; i += 8) {
    const uint4 x = *reinterpret_cast<const uint4*>(h(a.values) + offset(i) + lane() * 8);
    const float2 pairs[] = {honeypot::as_floats(x.x), honeypot::as_floats(x.y),
                            honeypot::as_floats(x.z), honeypot::as_floats(x.w)};
    const float4 v = window.scores[i];
    const float p[] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        sums[j][2 * k] += p[j] * pairs[k].x;
        sums[j][2 * k + 1] += p[j] * pairs[k].y;
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int k = 0; k < 8; ++k) window.partial[j][warp][k * 32 + lane()] = sums[j][k];
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float value = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) value += window.partial[j][i][(t % 8) * 32 + t / 8];
    const float scale = 1.f / honeypot::warp_sum(lane() < 8 ? window.mass[j][lane()] : 0.f);
    const float gate = float(h(a.projected)[r * Layout<4>::columns + j * 512 + 256 + t]);
    out[j * 256 + t] = gated_value(value, scale, gate);
  }
}
