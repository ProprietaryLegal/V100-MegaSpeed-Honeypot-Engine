// SPDX-License-Identifier: Apache-2.0
// PLI Labs, gdp_prompt.cuh in Nemo 3891324fc1. Adapted to Nano's key-major
// banks, row-major history, packed projections and separate prompt snapshot.
#pragma once
#include "banks.cuh"
#include "nano_read_wy.cuh"

namespace honeypot::nano_gdp {

// One sequence. Keep the four FMAs (newest to oldest) and the half
// conversion after SiLU. Unrolling lets the loads for 16 rows issue together.
__global__ __launch_bounds__(128, 4) void convolve(state_nano_read_t d) {
  constexpr int stride = 4632;
  const int c = blockIdx.x * 128 + threadIdx.x;
  // Only the banked prefix belongs to this recurrence. A final page
  // can share the projection and continue directly from its state.
  const int slot = ints(d.banked)[2], end = ints(d.banked)[1], base = blockIdx.y * 16;
  if (slot < 0 || base >= end) return;
  const half* x = h(d.projected);
  const half* w = h(d.taps);
  const nano::Banks banks(ints(d.banked)[3]);
  half* const history = h(d.tail) + slot * nano::Banks::Each * 3 * 4224;
  half* y = h(d.conv);
  if (base == 0) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const half raw = x[(end - 3 + j) * stride + c];
      history[(banks.behind(0, end) * 3 + j) * 4224 + c] = raw;
      if (banks.keeps) history[(nano::Banks::Prompt * 3 + j) * 4224 + c] = raw;
    }
  }
  float taps[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) taps[j] = __half2float(w[4 * c + j]);
  float v[19];
#pragma unroll
  for (int j = 0; j < 3; ++j)
    v[j] = __half2float(
        blockIdx.y ? x[(base - 3 + j) * stride + c]
                   : history[(banks.from * 3 + j) * 4224 + c]);
#pragma unroll
  for (int j = 0; j < 16; ++j)
    v[j + 3] =
        (base + j < end) ? __half2float(x[(base + j) * stride + c]) : 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    float z = 0.f;
#pragma unroll
    for (int k = 3; k >= 0; --k) z = fmaf(v[j + k], taps[k], z);
    if (base + j < end) y[(base + j) * 4224 + c] = __float2half_rn(z / (1.f + expf(-z)));
  }
}

// The first product uses 48 rows of W followed by 16 rows of Q.
// Load two rows per warp octet in the order HMMA consumes them. The last
// two warps take the second row from Q instead of W.
struct GdpPromptRows {
  uint4 left[4], right[4], u;
  __device__ __forceinline__ void load(const __half* w, const __half* q,
                                       const __half* values, int slot, int v,
                                       int warp, int row, int quad, int tid) {
    int i = (warp * 8 + row) * 128 + quad * 32;
    const __half* a = w + slot * 6144 + i;
    const __half* b = warp < 2 ? a + 4096 : q + slot * 2048 + (i - 2048);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      left[j] = __ldg(reinterpret_cast<const uint4*>(a + j * 8));
      right[j] = __ldg(reinterpret_cast<const uint4*>(b + j * 8));
    }
    if (tid < 48)
      u = __ldg(
          reinterpret_cast<const uint4*>(values + slot * 3072 + tid * 64 + v));
  }
};

// Only 48 blocks. Leave space for both prefetched tiles without spilling.
template<bool Pairs>
__device__ __forceinline__ void span(state_nano_read_t d, GdpRecurrentSmem& sm) {
  const int slot = ints(d.banked)[2];
  if (slot < 0) return;
  d.rows = ints(d.banked)[1];
  const Work storage(d);
  const half *w = storage.w, *u = storage.u, *k = storage.k;
  const half *q = storage.q, *mqk = storage.mqk;
  const float* g = storage.g;
  float* out = f(d.gated);
  const int count = (d.rows + 15) / 16;
  const int h = blockIdx.x / 8, v = blockIdx.x % 8 * 8;
  const int tid = threadIdx.x, warp = tid / 32, l = tid % 32,
            quad = (l / 4) % 4;
  const int m = (l & 16) / 4, row = m + (l & 3), a = m + (l & 1), b = a + 2,
            col = l & 2;
  const int kb = warp * 32 + quad * 8, sk = kb + col;
  constexpr int stride = 6 * 128 * 64;
  const nano::Banks banks(ints(d.banked)[3]);
  float* const all = f(d.state) + slot * nano::Banks::Each * stride + (h * 128 + sk) * 64 + v;
  const float* const st = all + banks.from * stride;
  GdpMma8x8 s;
  s.v0 = st[a];
  s.v1 = st[a + 1 * 64];
  s.v2 = st[b];
  s.v3 = st[b + 1 * 64];
  s.v4 = st[a + 4 * 64];
  s.v5 = st[a + 5 * 64];
  s.v6 = st[b + 4 * 64];
  s.v7 = st[b + 5 * 64];
  GdpPromptRows rows;
  rows.load(w, q, u, h * count, v, warp, row, quad, tid);
  for (int c = 0; c < count; ++c) {
    const int idx = h * count + c;
    const float decay = __ldg(g + idx);
    uint4 key[6], mask;
#pragma unroll
    for (int i = 0; i < 6; ++i)
      key[i] = __ldg(reinterpret_cast<const uint4*>(k + idx * 6144) +
                     (i * 128 + tid));
    if (tid < 96)
      mask = __ldg(reinterpret_cast<const uint4*>(mqk + idx * 768) + tid);
    float mx = gdp_warp_reduce_max(s.max_abs());
    if (!l) sm.s_max[warp] = mx;
    if (tid < 48) *reinterpret_cast<uint4*>(&sm.s_u[tid][0]) = rows.u;
    __syncthreads();
    auto maximum = [&]() {
      return fmaxf(fmaxf(sm.s_max[0], sm.s_max[1]),
                   fmaxf(sm.s_max[2], sm.s_max[3]));
    };
    float smax = maximum();
    bool live = smax > 1.e-30f;
    float scale = live ? smax * (1.f / 64) : 0.f,
          inv = live ? 64.f / smax : 0.f;
    *reinterpret_cast<half2*>(&sm.s_s[a][sk]) =
        gdp_clamp_f2h2(s.v0 * inv, s.v1 * inv);
    *reinterpret_cast<half2*>(&sm.s_s[b][sk]) =
        gdp_clamp_f2h2(s.v2 * inv, s.v3 * inv);
    *reinterpret_cast<half2*>(&sm.s_s[a][sk + 4]) =
        gdp_clamp_f2h2(s.v4 * inv, s.v5 * inv);
    *reinterpret_cast<half2*>(&sm.s_s[b][sk + 4]) =
        gdp_clamp_f2h2(s.v6 * inv, s.v7 * inv);
    __syncthreads();
    GdpMma8x8 x, y;
    x.zero();
    y.zero();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint4 ss =
          *reinterpret_cast<const uint4*>(&sm.s_s[row][quad * 32 + j * 8]);
      auto mul = [&](GdpMma8x8& acc, uint4 r) {
        acc.mma_rc(r.x, r.y, ss.x, ss.y);
        acc.mma_rc(r.z, r.w, ss.z, ss.w);
      };
      mul(x, rows.left[j]);
      mul(y, rows.right[j]);
    }
    // Keep the next W, Q and U in registers across the whole state update.
    if (c + 1 < count) rows.load(w, q, u, idx + 1, v, warp, row, quad, tid);
#pragma unroll
    for (int i = 0; i < 6; ++i)
      *reinterpret_cast<uint4*>(&sm.wk.s_krev[i * 8 + tid / 16][tid % 16 * 8]) =
          key[i];
    if (tid < 96)
      *reinterpret_cast<uint4*>(&sm.s_mqk[tid / 6][tid % 6 * 8]) = mask;
    x.reduce_quads();
    y.reduce_quads();
    auto save_out = [&](float (*dst)[8], int offset, const GdpMma8x8& acc,
                        float factor) {
      dst[offset + a][col] = acc.v0 * factor;
      dst[offset + a][col + 1] = acc.v1 * factor;
      dst[offset + b][col] = acc.v2 * factor;
      dst[offset + b][col + 1] = acc.v3 * factor;
      dst[offset + a][col + 4] = acc.v4 * factor;
      dst[offset + a][col + 5] = acc.v5 * factor;
      dst[offset + b][col + 4] = acc.v6 * factor;
      dst[offset + b][col + 5] = acc.v7 * factor;
    };
    const int r = tid / 8, j = tid % 8;
    const int first = warp * 8 + a + 2 * (quad & 1), vc = col + 2 * (quad & 2);
    float2 vx, vy;
    float v0, v1, v2;
    if constexpr (Pairs) {
      // After the two XORs all four quads have the same eight sums. Give
      // each quad a separate pair, kept in registers up to the block maximum.
      auto pair = [&](const GdpMma8x8& z) {
        const float p = quad & 1 ? z.v2 : z.v0, q = quad & 1 ? z.v3 : z.v1;
        const float r = quad & 1 ? z.v6 : z.v4, t = quad & 1 ? z.v7 : z.v5;
        return quad & 2 ? make_float2(r, t) : make_float2(p, q);
      };
      auto residual = [&](int i, float2 z) {
        float2 u = __half22float2(*reinterpret_cast<const half2*>(&sm.s_u[i][vc]));
        return live ? make_float2(fmaf(-scale, z.x, u.x), fmaf(-scale, z.y, u.y)) : u;
      };
      vx = residual(first, pair(x));
      vy = pair(y);
      mx = fmaxf(fabsf(vx.x), fabsf(vx.y));
      if (warp < 2) {
        vy = residual(32 + first, vy);
        mx = fmaxf(mx, fmaxf(fabsf(vy.x), fabsf(vy.y)));
      } else {
        *reinterpret_cast<float2*>(&sm.s_o_inter[first - 16][vc]) =
            make_float2(vy.x * scale, vy.y * scale);
      }
      mx = gdp_warp_reduce_max(mx);
    } else {
      if (!quad) {
        auto save_v = [&](int offset, const GdpMma8x8& acc) {
          auto put = [&](int i, int j, float z) {
            float val = __half2float(sm.s_u[offset + i][j]);
            sm.s_vnew_f32[offset + i][j] = live ? fmaf(-scale, z, val) : val;
          };
          put(a, col, acc.v0);
          put(a, col + 1, acc.v1);
          put(b, col, acc.v2);
          put(b, col + 1, acc.v3);
          put(a, col + 4, acc.v4);
          put(a, col + 5, acc.v5);
          put(b, col + 4, acc.v6);
          put(b, col + 5, acc.v7);
        };
        save_v(warp * 8, x);
        if (warp < 2)
          save_v(32 + warp * 8, y);
        else
          save_out(sm.s_o_inter, (warp - 2) * 8, y, scale);
      }
      __syncthreads();
      v0 = sm.s_vnew_f32[r][j];
      v1 = sm.s_vnew_f32[r + 16][j];
      v2 = sm.s_vnew_f32[r + 32][j];
      mx = gdp_warp_reduce_max(fmaxf(fabsf(v0), fmaxf(fabsf(v1), fabsf(v2))));
    }
    if (!l) sm.s_max[warp] = mx;
    __syncthreads();
    float vmax = maximum();
    bool update = vmax > 1.e-30f;
    float factor = update ? vmax * (1.f / 64) : 0.f,
          vi = update ? 64.f / vmax : 0.f;
    if constexpr (Pairs) {
      auto put = [&](int i, float2 z) {
        *reinterpret_cast<half2*>(&sm.s_vnew[i][vc]) =
            update ? gdp_clamp_f2h2(z.x * vi, z.y * vi) : __float2half2_rn(0.f);
      };
      put(first, vx);
      if (warp < 2) put(32 + first, vy);
    } else {
      auto half_v = [&](float z) {
        return __float2half_rn(update ? fminf(fmaxf(z * vi, -65504.f), 65504.f)
                                      : 0.f);
      };
      sm.s_vnew[r][j] = half_v(v0);
      sm.s_vnew[r + 16][j] = half_v(v1);
      sm.s_vnew[r + 32][j] = half_v(v2);
    }
    __syncthreads();
    if (warp < 2) {
      GdpMma8x8 z;
      z.zero();
#pragma unroll
      for (int i = 0; i < 12; i += 4) {
        int p = quad * 12 + i;
        uint2 ma =
            *reinterpret_cast<const uint2*>(&sm.s_mqk[warp * 8 + row][p]);
        uint2 vb = *reinterpret_cast<const uint2*>(&sm.s_vnew[p + l % 4][m]);
        z.mma_rr(ma.x, ma.y, vb.x, vb.y);
      }
      z.reduce_quads();
      if (!quad) save_out(sm.s_o_intra, warp * 8, z, factor);
    }
    s.scale(decay);
    if (update) {
      GdpMma8x8 ds;
      ds.zero();
#pragma unroll
      for (int i = 0; i < 48; i += 4) {
        auto va = *reinterpret_cast<const uint2*>(&sm.s_vnew[i + l % 4][m]);
        auto kb4 =
            *reinterpret_cast<const uint2*>(&sm.wk.s_krev[i + l % 4][kb + m]);
        ds.mma_cr(va.x, va.y, kb4.x, kb4.y);
      }
      s.fma_add(factor, ds);
    }
    __syncthreads();
    int t = c * 16 + r;
    if (t < d.rows)
      out[t * 384 + h * 64 + v + j] =
          (sm.s_o_inter[r][j] + sm.s_o_intra[r][j]) * kInvSqrt128;
  }
  auto save = [&](int bank) {
    float* dst = all + bank * stride;
    dst[a] = s.v0;
    dst[a + 64] = s.v1;
    dst[b] = s.v2;
    dst[b + 64] = s.v3;
    dst[a + 4 * 64] = s.v4;
    dst[a + 5 * 64] = s.v5;
    dst[b + 4 * 64] = s.v6;
    dst[b + 5 * 64] = s.v7;
  };
  save(banks.behind(0, d.rows));
  if (banks.keeps) save(nano::Banks::Prompt);
}

// Two of the 64 numbers of a head: the gate, the head's norm. A warp is a head of a row.
__device__ __forceinline__ half2 finished(bool there, const float2* gated, const half2* projected, const half2* norms, int row, int head, int pair) {
  const int j = head * 32 + pair;
  const float2 value = there ? gated[row * 192 + j] : float2{};
  const float2 z = __half22float2(projected[row * 2316 + 2112 + j]);
  const float2 norm = __half22float2(norms[j]);
  const float a = value.x * (z.x / (1.f + expf(-z.x)));
  const float b = value.y * (z.y / (1.f + expf(-z.y)));
  const float inv = rsqrtf(warp_sum(fmaf(a, a, b * b)) / 64.f + 1.e-5f);
  return there ? __floats2half2_rn(a * inv * norm.x, b * inv * norm.y) : __float2half2_rn(0.f);
}

__global__ void finish(state_nano_read_t d) {
  static_cast<half2*>(d.output)[blockIdx.x * 192 + blockIdx.y * 32 + threadIdx.x] =
      finished(ints(d.banked)[2] >= 0, static_cast<const float2*>(d.gated), static_cast<const half2*>(d.projected), static_cast<const half2*>(d.norm), blockIdx.x, blockIdx.y, threadIdx.x);
}

}  // namespace honeypot::nano_gdp
