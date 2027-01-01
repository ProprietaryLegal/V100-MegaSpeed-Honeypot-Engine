// SPDX-License-Identifier: Apache-2.0
// PLI Labs' twelve-card build e1bc3acc3a2a355b, v41draft5/round.cu. Changed for Honeypot.
// Use the merged main and KV projection on the three target taps.
// Each card here has the full merged table and computes its local ring.
// A prompt reuses a weight across four eight-row tiles. Keep the same
// sixteen sums and the same order within each as in a six-row round.
#include "spark_shared.cuh"

namespace {
constexpr int Layers = 3, Taps = 3, Round = 6, Prompt = 32, Own = KeyDim, Tiles = Own / 32;
constexpr int Threads = 512, Warps = Threads / 32, KeyParts = Taps * Tiles;
static_assert(Context % Prompt == 0 && Context <= 22 * Round);

struct Keys {
  const half* tap[Taps];
  const uint4* matrix;
  const float* norm;
  const float* rope;
  half* cache;
  float* sums;
};
struct Books {
  const int64_t* positions;
  int rows;
};

struct Lane {  // a lane's weights of 32 inputs
  uint4 w[4];
};

// This card's 32 outputs of one tap: a warp takes ten steps of 32 inputs, the warps' sums are added in line.
template <int Batch>
__device__ __forceinline__ void multiply(const Keys& a, int block, int n) {
  constexpr int Steps = Hidden / Warps / 32, Groups = (Batch + 7) / 8;
  __shared__ float2 part[Warps][8][16];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, row = (lane & 3) + (lane >> 4) * 4;
  const int layer = block / KeyParts, tap = block % KeyParts / Tiles, tile = block % Tiles;
  const uint4* wp = a.matrix + (size_t(block) * (Hidden / 8) + warp * Steps * 4) * 32 + lane;
  const half* input = tap == 0 ? a.tap[0] : tap == 1 ? a.tap[1] : a.tap[2];
  const uint4* xp = reinterpret_cast<const uint4*>(input + warp * Steps * 32);
  const auto fetch = [&](int j) { return Lane{{__ldcs(wp + 4 * j * 32), __ldcs(wp + (4 * j + 1) * 32), __ldcs(wp + (4 * j + 2) * 32), __ldcs(wp + (4 * j + 3) * 32)}}; };
  const uint4 none = make_uint4(0, 0, 0, 0);
  float d[Groups][8] = {};
  Lane next = fetch(0);
#pragma unroll 1
  for (int j = 0; j < Steps; ++j) {
    const Lane s = next;
    if (j + 1 < Steps) next = fetch(j + 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 w = s.w[i];
#pragma unroll
      for (int g = 0; g < Groups; ++g) {
        const int r = row + 8 * g;
        const uint4 x = r < n ? __ldg(xp + r * (Hidden / 8) + 4 * j + i) : none;
        MMA(d[g], x.x, x.y, w.x, w.y);
        MMA(d[g], x.z, x.w, w.z, w.w);
      }
    }
  }
#pragma unroll
  for (int g = 0; g < Groups; ++g) {
    if (g) __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const int r = (lane & 1) + (i & 2) + (lane >> 4) * 4, pair = (lane & 12) + (lane & 2) / 2 + (i >> 2) * 2;
      part[warp][r][pair] = make_float2(d[g][i], d[g][i + 1]);
    }
    __syncthreads();
    const int r = t / 16, pair = t % 16, first = tile * 32 + pair * 2;
    if (r >= 8 || 8*g+r >= n) continue;
    float2 v = part[0][r][pair];
#pragma unroll
    for (int w = 1; w < Warps; ++w) v.x = __fadd_rn(v.x, part[w][r][pair].x), v.y = __fadd_rn(v.y, part[w][r][pair].y);
    *reinterpret_cast<float2*>(a.sums + ((layer * Taps + tap) * Batch + 8*g+r) * Own + first) = v;
  }
}

// The layer's last block: the three taps' sum, then thread t takes output t of every row: norm, rotation, round trip.
template <int Batch>
__device__ __forceinline__ void finish(const Keys& a, const Books& b, int offset, int layer) {
  constexpr int Checked = Batch < 8 ? Batch : 8;
  constexpr int Turning = KeyDim - 64, Packets = Own / 4;  // the last 32 pairs of a key are rotated; a row's packets of a card
  __shared__ __align__(16) float whole[Checked][KeyDim];
  __shared__ float every[Checked][Warps];
  __shared__ float2 turn[Checked][32];  // a row's cosines and sines
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, n = b.rows;
  for (int packet = t; packet < n * Packets; packet += Threads) {
    const int r = packet / Packets, p = packet % Packets;
    float v[4] = {};
#pragma unroll
    for (int tap = 0; tap < Taps; ++tap) {
      const float4 one = __ldcg(reinterpret_cast<const float4*>(a.sums + ((layer * Taps + tap) * Batch + offset + r) * Own) + p);
      v[0] = __fadd_rn(v[0], one.x), v[1] = __fadd_rn(v[1], one.y), v[2] = __fadd_rn(v[2], one.z), v[3] = __fadd_rn(v[3], one.w);
    }
    *reinterpret_cast<float4*>(whole[r] + p * 4) = make_float4(v[0], v[1], v[2], v[3]);
  }
  if (warp < n) {
    const float* const at = a.rope + (offset + warp) * 64 + lane;
    turn[warp][lane] = make_float2(__ldg(at), __ldg(at + 32));
  }
  __syncthreads();
  float v[Checked];
#pragma unroll
  for (int r = 0; r < Checked; ++r) {
    if (r >= n) break;
    v[r] = whole[r][t];
    const float sum = warp_sum(__fmul_rn(v[r], v[r]));
    if (!lane) every[r][warp] = sum;
  }
  __syncthreads();
  const float weight = __ldg(a.norm + layer * KeyDim + t);
#pragma unroll
  for (int r = 0; r < Checked; ++r) {
    if (r >= n) break;
    float sum = every[r][0];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sum = __fadd_rn(sum, every[r][w]);
    v[r] = __half2float(__float2half_rn(v[r] * rsqrtf(sum / KeyDim + NormEps) * weight));
    if (warp >= Turning / 32) {
      const float2 cs = turn[r][(t - Turning) >> 1];
      const float other = __shfl_xor_sync(~0u, v[r], 1), mine = __fmul_rn(v[r], cs.x), its = __fmul_rn(other, cs.y);
      v[r] = __half2float(__float2half_rn(t & 1 ? __fadd_rn(its, mine) : __fsub_rn(mine, its)));
    }
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < Checked; ++r) {
    if (r >= n) break;
    const float most = warp_most(fabsf(v[r]));
    if (!lane) every[r][warp] = most;
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < Checked; ++r) {
    if (r >= n) break;  // a guess that was refused leaves no key
    const int slot = int(b.positions[r] & 255);
    const float* const group = every[r] + (warp & ~3);  // 128 values share a scale
    a.cache[(layer * 256 + slot) * KeyDim + t] =
        __float2half_rn(trip(v[r], trip_exponent(fmaxf(fmaxf(group[0], group[1]), fmaxf(group[2], group[3])))));
  }
}

// The last of `all` blocks to come here is told so.
__device__ __forceinline__ bool comes_last(int* arrived, int all) {
  __shared__ int before;
  __threadfence();
  __syncthreads();
  if (!threadIdx.x) {
    before = atomicAdd(arrived, 1);
    if (before == all - 1) *arrived = 0;
  }
  __syncthreads();
  if (before != all - 1) return false;
  __threadfence();
  return true;
}

template <int Batch>
__global__ void __launch_bounds__(Threads, 1) context(const __grid_constant__ draft_spark_context_t d) {
  const int committed = *static_cast<const int*>(d.kept);
  assert(committed >= 0 && committed <= d.rows);
  const int batch = blockIdx.y;
  const int first = max(0, committed - Context) + batch * Batch;
  if (first >= committed) return;
  const int n = min(Batch, committed - first);
  const Keys a{{static_cast<const half*>(d.tap0) + first * Hidden,
                static_cast<const half*>(d.tap1) + first * Hidden,
                static_cast<const half*>(d.tap2) + first * Hidden},
               static_cast<const uint4*>(d.matrix), static_cast<const float*>(d.norm),
               static_cast<const float*>(d.angles) + first * 64, static_cast<half*>(d.ring),
               static_cast<float*>(d.sums) + batch * Layers * Taps * Batch * Own};
  const int layer = blockIdx.x / KeyParts;
  multiply<Batch>(a, blockIdx.x, n);
  if (comes_last(static_cast<int*>(d.arrived) + batch * Layers + layer, KeyParts)) {
#pragma unroll 1
    for (int r = 0; r < n; r += 8) {
      const Books b{static_cast<const int64_t*>(d.positions) + first + r, min(8, n-r)};
      finish<Batch>(a, b, r, layer);
      __syncthreads();
    }
  }
}
// Same finish as `finish<8>`, reading chat-local rope[0..n) and positions[0..n) while reading `sums` from `row_off`.
__device__ __forceinline__ void finish_chat(const float* sums, const float* norm, const float* rope, half* cache,
                                            const int64_t* positions, int row_off, int n, int layer) {
  constexpr int Checked = 6;
  constexpr int Turning = KeyDim - 64, Packets = Own / 4;
  __shared__ __align__(16) float whole[Checked][KeyDim];
  __shared__ float every[Checked][Warps];
  __shared__ float2 turn[Checked][32];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  for (int packet = t; packet < n * Packets; packet += Threads) {
    const int r = packet / Packets, p = packet % Packets;
    float v[4] = {};
#pragma unroll
    for (int tap = 0; tap < Taps; ++tap) {
      const float4 one = __ldcg(reinterpret_cast<const float4*>(sums + ((layer * Taps + tap) * 8 + row_off + r) * Own) + p);
      v[0] = __fadd_rn(v[0], one.x), v[1] = __fadd_rn(v[1], one.y), v[2] = __fadd_rn(v[2], one.z), v[3] = __fadd_rn(v[3], one.w);
    }
    *reinterpret_cast<float4*>(whole[r] + p * 4) = make_float4(v[0], v[1], v[2], v[3]);
  }
  if (warp < n) {
    const float* const at = rope + warp * 64 + lane;
    turn[warp][lane] = make_float2(__ldg(at), __ldg(at + 32));
  }
  __syncthreads();
  float v[Checked];
#pragma unroll
  for (int r = 0; r < Checked; ++r) {
    if (r >= n) break;
    v[r] = whole[r][t];
    const float sum = warp_sum(__fmul_rn(v[r], v[r]));
    if (!lane) every[r][warp] = sum;
  }
  __syncthreads();
  const float weight = __ldg(norm + layer * KeyDim + t);
#pragma unroll
  for (int r = 0; r < Checked; ++r) {
    if (r >= n) break;
    float sum = every[r][0];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sum = __fadd_rn(sum, every[r][w]);
    v[r] = __half2float(__float2half_rn(v[r] * rsqrtf(sum / KeyDim + NormEps) * weight));
    if (warp >= Turning / 32) {
      const float2 cs = turn[r][(t - Turning) >> 1];
      const float other = __shfl_xor_sync(~0u, v[r], 1), mine = __fmul_rn(v[r], cs.x), its = __fmul_rn(other, cs.y);
      v[r] = __half2float(__float2half_rn(t & 1 ? __fadd_rn(its, mine) : __fsub_rn(mine, its)));
    }
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < Checked; ++r) {
    if (r >= n) break;
    const float most = warp_most(fabsf(v[r]));
    if (!lane) every[r][warp] = most;
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < Checked; ++r) {
    if (r >= n) break;
    const int slot = int(positions[r] & 255);
    const float* const group = every[r] + (warp & ~3);
    cache[(layer * 256 + slot) * KeyDim + t] =
        __float2half_rn(trip(v[r], trip_exponent(fmaxf(fmaxf(group[0], group[1]), fmaxf(group[2], group[3])))));
  }
}

__global__ void __launch_bounds__(Threads, 1) context_many(const __grid_constant__ draft_spark_context_many_t d) {
  const Keys a{{static_cast<const half*>(d.tap0),
                static_cast<const half*>(d.tap1),
                static_cast<const half*>(d.tap2)},
               static_cast<const uint4*>(d.matrix), static_cast<const float*>(d.norm),
               nullptr, nullptr, static_cast<float*>(d.sums)};
  const int layer = blockIdx.x / KeyParts;
  multiply<8>(a, blockIdx.x, d.rows);
  if (comes_last(static_cast<int*>(d.arrived) + layer, KeyParts)) {
    int off = 0;
#pragma unroll 1
    for (int c = 0; c < d.chats; ++c) {
      const int rc = c == 0 ? d.rows0 : c == 1 ? d.rows1 : c == 2 ? d.rows2 : d.rows3;
      const void* const kp = c == 0 ? d.kept0 : c == 1 ? d.kept1 : c == 2 ? d.kept2 : d.kept3;
      const void* const pp = c == 0 ? d.positions0 : c == 1 ? d.positions1 : c == 2 ? d.positions2 : d.positions3;
      const void* const ap = c == 0 ? d.angles0 : c == 1 ? d.angles1 : c == 2 ? d.angles2 : d.angles3;
      void* const gp = c == 0 ? d.ring0 : c == 1 ? d.ring1 : c == 2 ? d.ring2 : d.ring3;
      const int committed = *static_cast<const int*>(kp);
      if (committed > 0) {
        finish_chat(a.sums, a.norm, static_cast<const float*>(ap), static_cast<half*>(gp),
                    static_cast<const int64_t*>(pp), off, committed, layer);
        __syncthreads();
      }
      off += rc;
    }
  }
}
}  // namespace

static honeypot::Kernels ready(context<Round>, context<Prompt>, context_many);

int32_t draft_spark_context(const draft_spark_context_t* d, void* queue) {
  const int rows = d->rows < Context ? d->rows : Context;
  if (rows <= Round)
    return honeypot::launch(__func__, context<Round>, Layers * KeyParts, Threads, *d, queue);
  return honeypot::launch(__func__, context<Prompt>, dim3(Layers * KeyParts, (rows+Prompt-1)/Prompt), Threads, *d, queue);
}

int32_t draft_spark_context_many(const draft_spark_context_many_t* d, void* queue) {
  if (d->chats < 2 || d->chats > 4 || d->rows < d->chats || d->rows > 8)
    return honeypot::refuse(__func__, "invalid chats or total rows");
  const int rs[4] = {d->rows0, d->rows1, d->rows2, d->rows3};
  const void* ks[4] = {d->kept0, d->kept1, d->kept2, d->kept3};
  const void* ps[4] = {d->positions0, d->positions1, d->positions2, d->positions3};
  const void* as[4] = {d->angles0, d->angles1, d->angles2, d->angles3};
  void* gs[4] = {d->ring0, d->ring1, d->ring2, d->ring3};
  int sum = 0;
  for (int c = 0; c < 4; ++c) {
    if (c < d->chats) {
      if (rs[c] < 1 || rs[c] > 6 || !ks[c] || !ps[c] || !as[c] || !gs[c])
        return honeypot::refuse(__func__, "missing active chat operand");
      sum += rs[c];
    } else if (rs[c] != 0 || ks[c] || ps[c] || as[c] || gs[c]) {
      return honeypot::refuse(__func__, "extra inactive chat operand");
    }
  }
  if (sum != d->rows) return honeypot::refuse(__func__, "chat rows do not sum to total rows");
  return honeypot::launch(__func__, context_many, Layers * KeyParts, Threads, *d, queue);
}
