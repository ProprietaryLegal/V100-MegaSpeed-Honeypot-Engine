// SPDX-License-Identifier: Apache-2.0
// PLI Labs. The two triangular products share a 32 by 32 tile.
// The diagonal belongs to QK. KK only uses strictly earlier rows.
#pragma once
namespace tile {
using Job = Delta<4>;
constexpr int T = 32, heads = 8, pitch = 2048, out = 512;

__device__ __forceinline__ float* coeff(Job a, int row, int head) {
  return f(a.output) + row * out + 4 * heads + head * T;
}

__device__ __forceinline__ float2* decay(Job a, int row, int head) {
  return static_cast<float2*>(a.output) + row * (out / 2) + heads + head;
}

__global__ void gram(Job a) {
  __shared__ float4 k[T][33], q[T][33], gates[T];
  const int first = blockIdx.y * T, n = min(T, a.rows - first);
  const int h = blockIdx.x, w = threadIdx.x / 32, s = lane();
  if (!w && s < n)
    gates[s] = static_cast<float4*>(a.output)[(first + s) * (out / 4) + h];
  for (int t = w; t < n; t += 8) {
    const float* row = f(a.scratch) + (first + t) * pitch + h * 128;
    k[t][s] = reinterpret_cast<const float4*>(row + 512)[s];
    q[t][s] = reinterpret_cast<const float4*>(row)[s];
  }
  __syncthreads();
  for (int t = w; t < n; t += 8) {
    // P(s,t) includes the decay at t but excludes the decay at s.
    float4 next = s < t ? gates[s + 1] : make_float4(1, 0, 1, 0);
    float p = next.x, r = next.z;
#pragma unroll
    for (int d = 1; d < T; d *= 2) {
      float u = __shfl_down_sync(~0u, p, d), v = __shfl_down_sync(~0u, r, d);
      if (s + d < T) { p *= u; r *= v; }
    }
    if (s > t) continue;
    float4 kk{}, qk{};
#pragma unroll 4
    for (int i = 0; i < 32; ++i) {
      const float4 x = k[s][i], y = k[t][i], z = q[t][i];
      kk.x += x.x * y.x;
      kk.y += x.y * y.y;
      kk.z += x.z * y.z;
      kk.w += x.w * y.w;
      qk.x += x.x * z.x;
      qk.y += x.y * z.y;
      qk.z += x.z * z.z;
      qk.w += x.w * z.w;
    }
    const float dot = (kk.x + kk.y) + (kk.z + kk.w);
    const float read = (qk.x + qk.y) + (qk.z + qk.w);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      int head = h * 2 + j;
      float product = j ? r : p;
      float beta = j ? gates[t].w : gates[t].y;
      if (s < t) coeff(a, first + t, head)[s] = -beta * product * dot;
      coeff(a, first + s, head)[t] = product * read;
      if (!s) decay(a, first + t, head)->x = product * (j ? gates[0].z : gates[0].x);
      if (t == n - 1) decay(a, first + s, head)->y = product;
    }
  }
}

struct Tile {
  float4 key[T][32], query[T][32];
  float matrix[T][33];
  float4 gate[T];
};

__device__ __forceinline__ float sum8(float x) {
#pragma unroll
  for (int d = 4; d; d /= 2) x += __shfl_xor_sync(~0u, x, d, 8);
  return x;
}

__global__ void sweep(Job a) {
  __shared__ Tile m;
  const int w = threadIdx.x / 32, l = lane(), group = l % 8;
  const int v = blockIdx.x * 16 + w * 4 + l / 8, h = v / 128;
  const int at = h * 16384 + group * 512 + v % 128;
  float4 state[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float* x = f(a.before) + at + j * 4096;
    state[j] = make_float4(x[0], x[128], x[256], x[384]);
  }
  // Hold the next 32-row operands in registers throughout the current
  // products. The matrix itself never leaves this block for another row.
  float4 next_key[8], next_query[8], next_gate;
  float weights[8], values[4]{};
  auto load = [&](int first) {
    if (!w && first + l < a.rows) {
      const float2 gb = static_cast<const float2*>(a.output)[(first + l) * (out / 2) + h];
      const float2 p = *decay(a, first + l, h);
      next_gate = make_float4(gb.x, gb.y, p.x, p.y);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int row = first + i * 4 + w;
      if (row < a.rows) {
        const float* x = f(a.scratch) + row * pitch + h / 2 * 128;
        next_key[i] = reinterpret_cast<const float4*>(x + 512)[l];
        next_query[i] = reinterpret_cast<const float4*>(x)[l];
        if (first + l < a.rows) weights[i] = coeff(a, row, h)[l];
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int row = first + j * 8 + group;
      if (row < a.rows) values[j] = f(a.scratch)[row * pitch + 1024 + v];
    }
  };
  load(0);
  for (int first = 0; first < a.rows; first += T) {
    const int n = min(a.rows - first, T);
    __syncthreads();
    if (!w) m.gate[l] = l < n ? next_gate : make_float4(1, 0, 0, 0);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int i = 4 * j + w;
      m.key[i][l] = i < n ? next_key[j] : make_float4(0, 0, 0, 0);
      m.query[i][l] = i < n ? next_query[j] : make_float4(0, 0, 0, 0);
      m.matrix[i][l] = i < n && l < n ? weights[j] : 0.f;
    }
    float local[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) local[i] = values[i];
    __syncthreads();
    load(first + T);
    // Each eight lanes own one value column, with four rows per lane.
    float u[4], y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int t = i * 8 + group;
      float x = t < n ? local[i] : 0.f;
      float r = 0, z = 0;
#pragma unroll 2
      for (int k = 0; k < 8; ++k) {
        float a0 = 0, b0 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          a0 = product(a0, state[j], m.key[i * 8 + k][group + j * 8]);
          b0 = product(b0, state[j], m.query[i * 8 + k][group + j * 8]);
        }
        a0 = sum8(a0);
        b0 = sum8(b0);
        if (group == k) { r = a0; z = b0; }
      }
      const float4 gate = m.gate[t];
      u[i] = gate.y * (x - gate.z * r);
      y[i] = gate.z * z;
    }
    // Forward substitution on all columns together. The upper triangle
    // accumulates the new outputs as soon as each update is known.
#pragma unroll
    for (int i = 0; i < T; ++i) {
      const float update = __shfl_sync(~0u, u[i / 8], i % 8, 8);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int t = j * 8 + group;
        if (i < t) u[j] += m.matrix[t][i] * update;
        if (i <= t) y[j] += m.matrix[i][t] * update;
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int t = j * 8 + group;
      if (t < n) f(a.scratch)[(first + t) * pitch + 1024 + v] = y[j] * rsqrtf(128.f);
      u[j] *= m.gate[t].w;
    }
    const float scale = m.gate[n - 1].z;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      state[j].x *= scale;
      state[j].y *= scale;
      state[j].z *= scale;
      state[j].w *= scale;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll 2
      for (int k = 0; k < 8; ++k) {
        const float update = __shfl_sync(~0u, u[i], k, 8);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float4 x = m.key[i * 8 + k][group + j * 8];
          state[j].x += update * x.x;
          state[j].y += update * x.y;
          state[j].z += update * x.z;
          state[j].w += update * x.w;
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float* x = f(a.matrices) + at + j * 4096;
    x[0] = state[j].x;
    x[128] = state[j].y;
    x[256] = state[j].z;
    x[384] = state[j].w;
  }
}
}  // namespace tile
