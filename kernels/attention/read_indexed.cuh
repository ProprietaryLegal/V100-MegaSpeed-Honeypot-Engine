// SPDX-License-Identifier: Apache-2.0
// Included by indexed.cu. Four queries see the same positions. A group
// of four stays inside a single page, including the final, incomplete group.
#pragma once

// Each warp scores one page. The four index queries reuse its keys.
// Within a group, first sum the four lane quarters in the same order as
// xor 16 then xor 8 in the single-row dot. Finish the tree in eight lanes.
__global__ void read_score(A a) {
  const int r = blockIdx.y, n = (*ints(a.first) + r + 1) / 4;
  if (ints(a.places)[r] == -2 || n <= 512) return;
  const int l = lane() % 8, group = lane() / 8;
  const unsigned mask = 0xffu << (group * 8);
  float q[4][16];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int k = 0; k < 16; ++k)
      q[j][k] = f(a.sums)[r * stride + 4096 + j * 128 + l + 8 * k];
  for (int g = warp() * 4 + group; g < n; g += gridDim.x * 32) {
    const int page = ints(a.table)[g / 4];
    const half* key = h(a.index) + (page * 4 + group) * 128 + l;
    float dots[4][4]{};
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float x = float(key[k * 8]);
#pragma unroll
      for (int j = 0; j < 4; ++j) dots[j][k % 4] = fmaf(q[j][k], x, dots[j][k % 4]);
    }
    float total = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float* d = dots[j];
      float v = (d[0] + d[2]) + (d[1] + d[3]);
#pragma unroll
      for (int step = 4; step; step >>= 1) v += __shfl_xor_sync(mask, v, step, 8);
      total += fmaxf(0.f, v);
    }
    if (!l) f(a.scores)[r * (a.slots / 4) + g] = total * rsqrtf(128.f);
  }
}

struct Window {
  int offset[513];
  float high[4][8], mass[4][8];
  float scores[4][2052];
};

template <int Cards>
__global__ __launch_bounds__(256) void read_indexed(A a) {
  __shared__ Window window;
  const int r = blockIdx.y, head = blockIdx.x * 4, t = threadIdx.x, warp = t / 32;
  half* out = h(a.output) + r * (4096 / Cards) + head * 256;
  if (ints(a.places)[r] == -2) {
#pragma unroll
    for (int j = 0; j < 4; ++j) out[256 * j + t] = __float2half(0.f);
    return;
  }
  const int end = *ints(a.first) + r + 1, groups = end / 4;
  const int length = min(groups, 512) * 4 + end % 4;
  for (int i = t; 4 * i < length; i += 256) {
    const int g = groups <= 512 ? i : i == 512 ? groups : ints(a.chosen)[512 * r + i];
    const int page = ints(a.table)[g / 4];
    window.offset[i] = (page * 16 + (g % 4) * 4) * Layout<Cards>::kv + head / 8 * 256;
  }
  const auto offset = [&](int i) { return window.offset[i / 4] + (i % 4) * Layout<Cards>::kv; };
  // Give each half warp a position. Fold lanes 16 apart locally before
  // the four remaining levels of the original dot-product tree.
  const int l = lane() % 16;
  float q[4][16], peak[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    peak[j] = -CUDART_INF_F;
#pragma unroll
    for (int k = 0; k < 16; ++k)
      q[j][k] = f(a.sums)[r * stride + head * 256 + j * 256 + l + k * 16];
  }
  __syncthreads();
  const unsigned group = lane() < 16 ? 0xffffu : 0xffff0000u;
#pragma unroll 2
  for (int i = t / 16; i < length; i += 16) {
    const half* key = h(a.keys) + offset(i) + l;
    float dots[4][2]{};
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float x = float(key[k * 16]);
#pragma unroll
      for (int j = 0; j < 4; ++j) dots[j][k % 2] = fmaf(q[j][k], x, dots[j][k % 2]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float v = dots[j][0] + dots[j][1];
#pragma unroll
      for (int d = 8; d; d >>= 1) v += __shfl_xor_sync(group, v, d, 16);
      const float score = v * (1.f / 16);
      if (!l) window.scores[j][i] = score;
      peak[j] = fmaxf(peak[j], score);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float best = fmaxf(peak[j], __shfl_xor_sync(~0u, peak[j], 16));
    if (!lane()) window.high[j][warp] = best;
  }
  __syncthreads();
  // Reduce all four denominators together, in the same order as rows::sum.
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float top = honeypot::warp_max(window.high[j][t % 8]);
    float local = 0;
    for (int i = t; i < length; i += 256) {
      const float e = expf(window.scores[j][i] - top);
      window.scores[j][i] = e;
      local += e;
    }
    const float part = honeypot::warp_sum(local);
    if (!lane()) window.mass[j][warp] = part;
  }
  __syncthreads();
  float sums[4][8]{};
#pragma unroll 4
  for (int i = warp; i < length; i += 8) {
    const uint4 x = *reinterpret_cast<const uint4*>(h(a.values) + offset(i) + lane() * 8);
    const float2 pairs[] = {honeypot::as_floats(x.x), honeypot::as_floats(x.y),
                            honeypot::as_floats(x.z), honeypot::as_floats(x.w)};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float p = window.scores[j][i];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        sums[j][2 * k] += p * pairs[k].x;
        sums[j][2 * k + 1] += p * pairs[k].y;
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int k = 0; k < 8; ++k) window.scores[j][warp * 256 + k * 32 + lane()] = sums[j][k];
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float value = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) value += window.scores[j][i * 256 + (t % 8) * 32 + t / 8];
    const float scale = 1.f / honeypot::warp_sum(lane() < 8 ? window.mass[j][lane()] : 0.f);
    const float gate = float(h(a.projected)[r * Layout<Cards>::columns + (head + j) * 512 + 256 + t]);
    out[j * 256 + t] = gated_value(value, scale, gate);
  }
}
