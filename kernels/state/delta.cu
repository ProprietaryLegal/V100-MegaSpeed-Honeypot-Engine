// SPDX-License-Identifier: Apache-2.0
// Adapted and changed by PLI Labs: the update by one step and the sum that checks it; whose work it goes back to: README.md, Credits.
// The tape holds [key][value]. Eight adjacent value columns share a warp
// so its four groups each transfer an entire 32-byte sector.
#include "rows.cuh"
#include "qwen_project.cuh"
#include "../include/state_doors.h"

namespace honeypot::delta {
using namespace honeypot::rows;
__device__ __forceinline__ void gdn_upd_f4_1step(float4& s, float g, float u,
                                                 float4 k) {
  s.x = fmaf(u, k.x, g * s.x);
  s.y = fmaf(u, k.y, g * s.y);
  s.z = fmaf(u, k.z, g * s.z);
  s.w = fmaf(u, k.w, g * s.w);
}


template <int Cards>
using Delta = std::conditional_t<Cards == 1, state_delta_t, state_delta_part_t>;

template <int Cards>
__device__ inline half raw(Delta<Cards> a, int r, int i) {
  return r < 0 ? h(a.past)[(3 + r) * (8192 / Cards) + i] : h(a.projected)[r * (12352 / Cards) + i];
}

// How the queries and keys of a row lie in `scratch`: Short, so that a verifying thread reads four neighbours as one vector; Prompt, in the order of the heads.
template <bool Short, bool Prompt = false, int Cards = 1>
__device__ __forceinline__ void prepare_row(Delta<Cards> a, int head, int r) {
  int at = 128 * head;
  float x[4], norm = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int i = at + lane() + j * 32;
    int source = i;
    if constexpr (Cards > 1) source = honeypot::qwen::delta_column<Cards>(a.rank, i);
    float c = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      half v = raw<Cards>(a, r - 3 + t, i);
      c += float(v) * float(h(a.conv)[source * 4 + t]);
      const int snapshot = r - (a.rows - a.keep);
      if (t && snapshot >= 0) h(a.history)[(snapshot * 3 + t - 1) * (8192 / Cards) + i] = v;
    }
    x[j] = silu(c);
    norm += x[j] * x[j];
  }
  float* row = f(a.scratch) + (8192 / Cards) * r;
  if (head >= 32 / Cards) {
#pragma unroll
    for (int j = 0; j < 4; ++j) row[at + lane() + j * 32] = x[j];
    return;
  }
  const float scale = rsqrtf(honeypot::warp_sum(norm) + 1e-6f);
  if constexpr (Prompt) {
#pragma unroll
    for (int j = 0; j < 4; ++j) row[at + lane() + j * 32] = x[j] * scale;
  } else if constexpr (Short) {
    // Keep the four quarters together in the same cache line.
    float* dest = row + (head % (16 / Cards)) * 256 + (head / (16 / Cards)) * 128 + (lane() / 4) * 16 + lane() % 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) dest[4 * j] = x[j] * scale;
  } else {
    // The four key quarters and matching query quarters share one
    // sector. Each warp reads them in its original reduction order.
    float* dest = row + (head % (16 / Cards)) * 256 + (head / (16 / Cards)) * 4 + lane() * 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) dest[j] = x[j] * scale;
  }
  // The output is free until gated_norm. Save the pair once per
  // value head here instead of evaluating it in 16 warps per step.
  if (!lane()) {
    const half* b = h(a.projected) + r * (12352 / Cards) + (12288 / Cards) + head;
    const float dt = float(b[32 / Cards]) + float(h(a.bias)[head]);
    const float g = expf(-expf(float(h(a.decay)[head])) * (fmaxf(dt, 0.f) + log1pf(expf(-fabsf(dt)))));
    static_cast<float2*>(a.output)[r * (1024 / Cards) + head] = make_float2(g, sigmoid(float(b[0])));
  }
}

template <bool Short>
__device__ __forceinline__ float4 quarter(const float* p, int j) {
  if constexpr (Short) return reinterpret_cast<const float4*>(p)[j * 4];
  p += j * 32;
  return make_float4(p[0], p[8], p[16], p[24]);
}

__device__ inline float product(float d, float4 x, float4 k) {
  return fmaf(x.x, k.x, fmaf(x.y, k.y, fmaf(x.z, k.z, fmaf(x.w, k.w, d))));
}
__device__ inline float reduce(float d) {
  d += __shfl_xor_sync(0xffffffffu, d, 16);
  return d + __shfl_xor_sync(0xffffffffu, d, 8);
}
#ifndef HONEYPOT_QWEN_WALK
#include "read_delta.cuh"
#endif

// Overlap the next row's key loads with this row's state update.
// Each thread owns 32 entries. Reading v here is safe because each
// row is loaded before the first write to that row in the warp.
struct Inputs {
  float4 key[8];
  float2 gates;
  float value;

  template <bool Short, int Cards>
  __device__ __forceinline__ void load(Delta<Cards> a, int r, int head, int v) {
    gates = static_cast<const float2*>(a.output)[r * (1024 / Cards) + head];
    const float* x = f(a.scratch) + r * (8192 / Cards);
    value = x[(4096 / Cards) + v];
    const float* k = x + head / 2 * 256 + (lane() / 8) * (Short ? 4 : 1) + (Short ? 128 : 4);
#pragma unroll
    for (int j = 0; j < 8; ++j) key[j] = quarter<Short>(k, j);
  }
};

template <bool Short, bool Ahead = true, int Cards = 1>
__device__ __forceinline__ void verify_columns(Delta<Cards> a, int group) {
  const int v = group * 8 + lane() % 8, head = v / 128;
  const int key = lane() / 8 * 32;
  const int base = head * 16384 + key * 128 + v % 128;
  float4 st[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    auto p = f(a.before) + base + j * 512;
    st[j] = make_float4(p[0], p[128], p[256], p[384]);
  }
  Inputs next;
  if constexpr (Ahead) next.load<Short, Cards>(a, 0, head, v);
  for (int r = 0; r < a.rows; ++r) {
    // The walk shares its register budget with the list and counters.
    // Keep only one row of keys there.
    Inputs now;
    if constexpr (Ahead) {
      now = next;
      if (r + 1 < a.rows) next.load<Short, Cards>(a, r + 1, head, v);
    } else {
      now.load<Short, Cards>(a, r, head, v);
    }
    const float g = now.gates.x, beta = now.gates.y;
    float* x = f(a.scratch) + r * (8192 / Cards);
    const float* q = x + head / 2 * 256 + (lane() / 8) * (Short ? 4 : 1);
    float d = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      d = product(d, st[j], now.key[j]);
    }
    const float u = (now.value - g * reduce(d)) * beta;
    __syncwarp();
    float y = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      gdn_upd_f4_1step(st[j], g, u, now.key[j]);
      const int snapshot = r - (a.rows - a.keep);
      if (snapshot >= 0) {
        auto p = f(a.matrices) + snapshot * (524288 / Cards) + base + j * 512;
        p[0] = st[j].x;
        p[128] = st[j].y;
        p[256] = st[j].z;
        p[384] = st[j].w;
      }
      y = product(y, st[j], quarter<Short>(q, j));
    }
    y = reduce(y) * rsqrtf(128.f);
    if (!key) x[(4096 / Cards) + v] = y;
  }
}

template <int Cards = 1>
__device__ __forceinline__ void norm_row(Delta<Cards> a, int head, int r) {
  const int at = 128 * head + lane();
  const float* y = f(a.scratch) + r * (8192 / Cards) + (4096 / Cards) + at;
  float yy = 0;
#pragma unroll
  for (int i = 0; i < 128; i += 32) yy += y[i] * y[i];
  float inv = rsqrtf(honeypot::warp_sum(yy) / 128 + 1e-6f);
#pragma unroll
  for (int i = 0; i < 128; i += 32) {
    float z = float(h(a.projected)[r * (12352 / Cards) + (8192 / Cards) + at + i]);
    h(a.output)[r * (4096 / Cards) + at + i] = __float2half_rn(y[i] * inv * float(h(a.norm)[lane() + i]) * sigmoid(z));
  }
}
}  // namespace honeypot::delta

#ifndef HONEYPOT_QWEN_WALK
namespace {
using namespace honeypot::delta;

template <bool Short, bool Prompt = false, int Cards = 1>
__global__ void prepare(Delta<Cards> a) { prepare_row<Short, Prompt, Cards>(a, warp(), blockIdx.y); }

template <bool Short, int Cards = 1>
__global__ void verify(Delta<Cards> a) { verify_columns<Short, true, Cards>(a, warp()); }

template <int Cards>
__global__ void gate_heads(Delta<Cards> a) { norm_row<Cards>(a, warp(), blockIdx.y); }
constexpr auto gated_norm = gate_heads<1>;

#include "../round/delta.cuh"

template <int Cards>
honeypot::Kernels parts() {
  return honeypot::Kernels(prepare<true, false, Cards>, prepare<false, true, Cards>,
                           verify<true, Cards>, read_delta<Cards>, gate_heads<Cards>);
}
const auto two = parts<2>(), four = parts<4>();
using namespace honeypot::qwen;
const auto pair_project = projections<Projection<state_delta_project_t, 2, false>>();
const auto board_project = projections<Projection<state_delta_project_t, 4, false>>();

template <int Cards>
int delta_part(const state_delta_part_t& d, void* queue) {
  const bool prompt = d.rows > 8;
  constexpr auto name = "state_delta_part";
  auto prep = prompt ? prepare<false, true, Cards> : prepare<true, false, Cards>;
  if (int e = honeypot::launch(name, prep, dim3(8 / Cards, d.rows), 256, d, queue)) return e;
  auto run = prompt ? read_delta<Cards> : verify<true, Cards>;
  if (int e = honeypot::launch(name, run, 128 / Cards, 128, d, queue)) return e;
  return honeypot::launch(name, gate_heads<Cards>, dim3(4 / Cards, d.rows), 256, d, queue);
}

honeypot::Kernels brought(prepare<true>, verify<true>, prepare<false>, verify<false>, prepare<false, true>, read_delta<1>, gated_norm);
}

int32_t state_delta(const state_delta_t* d, void* queue) {
  // One state behind up to eight rows is what a chat has room for when its written rounds keep a tape. The short form leaves every row's.
  if (d->keep != 1 && (d->rows > 8 || d->keep != d->rows)) return honeypot::refuse("state_delta", "wrong number of snapshots");
  if (d->keep == d->rows && uintptr_t(d->scratch) % 16 == 0) return short_delta(d, queue);
  const bool prompt = d->rows > 8;
  if (int e = honeypot::launch("state_delta", prompt ? prepare<false, true> : prepare<false>, dim3(8, d->rows), 256, *d, queue)) return e;
  if (int e = honeypot::launch("state_delta", prompt ? read_delta<1> : verify<false>, 128, 128, *d, queue)) return e;
  return honeypot::launch("state_delta", gated_norm, dim3(4, d->rows), 256, *d, queue);
}

int32_t state_delta_project(const state_delta_project_t* d, void* queue) {
  return honeypot::qwen::project_rank<false>("state_delta_project", *d, queue);
}

int32_t state_delta_part(const state_delta_part_t* d, void* queue) {
  if ((d->cards != 2 && d->cards != 4) || d->rank < 0 || d->rank >= d->cards)
    return honeypot::refuse("state_delta_part", "invalid rank");
  if ((d->keep != 1 && d->keep != d->rows) || uintptr_t(d->scratch) % 16)
    return honeypot::refuse("state_delta_part", "wrong snapshot count or unaligned scratch");
  return d->cards == 2 ? delta_part<2>(*d, queue) : delta_part<4>(*d, queue);
}
#endif
