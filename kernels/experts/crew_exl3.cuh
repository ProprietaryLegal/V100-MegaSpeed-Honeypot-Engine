// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Four-part EXL3 (`exl3-8r-v3`) tasks for `crew_six.cu`, running inside `six.cu`'s single crew of
// 160 blocks x 256 threads alongside native `words.rs` tasks and the shared expert.
// Bit-for-bit identical sums to `exl3_six.cu` (v2: `__dp4a` + `expf`), with `split_routes` fused
// into the EXL3 Down epilogue via `Hall::parts` (6,144 B shared memory, zero extra SMEM).
#pragma once

#include "../common/count.cuh"
#include "../include/experts_doors.h"
#include <cuda_fp16.h>
#include <cstdint>

namespace crew_exl3 {
constexpr int H = 5120;
constexpr int TOP = 6;
constexpr int SLOTS = 36;
constexpr int EXPERTS = 384;
constexpr int BLOCK = 128;
constexpr int MOST = 5;
constexpr int WIDE = MOST * BLOCK;
constexpr int SCALES = H + WIDE;
constexpr int STEP = H / 64;     // 80 groups of 16 K positions per quarter of H
constexpr int Unroll = 2;
constexpr int PrePerJob = 5;     // 5 blocks of 8 warps * 128 = 5,120 columns per EXL3 expert
constexpr int DownsPerJob = 20;  // 20 blocks of 2 half-blocks * 128 = 5,120 columns

constexpr int IndexBytes = 2048;
constexpr int UnitWords = H * BLOCK / 32;  // 20,480 u32 words per 1-bit block
// Local status words (crates/card/src/peers.rs): avoid 1..11 (peer exchange timeouts/mismatches).
constexpr unsigned FaultWait = 21;
constexpr unsigned FaultBadExpert = 22;
constexpr unsigned FaultBadPlacement = 26;
constexpr unsigned FaultBadCount = 30;
constexpr unsigned FaultBadBlocks = 31;
constexpr unsigned FaultBadBits = 32;

__device__ __forceinline__ void fault(void* status, unsigned code) {
  atomicCAS(static_cast<unsigned*>(status), 0u, code);
}

// Compact plan and per-EXL3-job completion counters inside `scratch[0..2048]`.
// Zeroed by `plan_exl3` before `work[Plan]` is published, so no external clear is needed.
template <int MaxRows>
struct alignas(16) HeaderOf {
  static constexpr int Slots = MaxRows * TOP;
  int jobs;                 // number of distinct active EXL3 experts (0..Slots)
  int routes;               // number of active EXL3 routes (0..Slots)
  int up_tasks;             // sum of 4 * blocks[e] across active EXL3 jobs
  int pad;
  int route[Slots];            // compact EXL3 route index -> original route 0..Slots-1
  int expert[Slots];           // compact EXL3 route index -> local EXL3 slot 0..held-1
  int4 tile[Slots];            // compact EXL3 job j -> {local_slot, first, rows, blocks}
  uint16_t up_off[Slots + 1];  // prefix sum of 4 * blocks for jobs 0..jobs
  uint16_t pad_off;
  unsigned pre_done[Slots];    // reaches PrePerJob (5) per job
  unsigned up_done[Slots];     // reaches 4 * blocks per job
  unsigned mid_done[Slots];    // reaches 1 per job
};
using Header = HeaderOf<6>;
static_assert(sizeof(HeaderOf<6>) <= IndexBytes);
static_assert(sizeof(HeaderOf<8>) <= IndexBytes);

template <int MaxRows>
struct PlanScratchOf {
  static constexpr int Slots = MaxRows * TOP;
  int all[Slots];
  int key[Slots];
  int4 sparse[Slots];
};
using PlanScratch = PlanScratchOf<6>;

template <int MaxRows>
struct RoomOf {
  HeaderOf<MaxRows>* hdr;
  half* xg;
  half* xu;
  float* yg;
  float* yu;
  half* mid;
};
using Room = RoomOf<6>;

template <int MaxRows = 6, class A>
__device__ __forceinline__ RoomOf<MaxRows> room_of(const A& a) {
  const int s = a.rows * TOP;
  auto* base = static_cast<uint8_t*>(a.scratch);
  half* xg = reinterpret_cast<half*>(base + IndexBytes);
  half* xu = xg + s * H;
  float* yg = reinterpret_cast<float*>(xg + 2 * s * H);
  float* yu = yg + 4 * s * WIDE;
  half* mid = reinterpret_cast<half*>(yu + 4 * s * WIDE);
  return {reinterpret_cast<HeaderOf<MaxRows>*>(base), xg, xu, yg, yu, mid};
}

__device__ __forceinline__ void mma884(float (&d)[8], const uint32_t (&a)[2], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
}

// ExLlamaV3 `mul1` codebook (v2 winner on V100: `__dp4a` beats `vabsdiff4` by 5-7%).
__device__ __forceinline__ uint32_t mul1_sum(uint32_t state) {
  return __dp4a(state * 0x83DCD12Du, 0x01010101u, 0x6400u);
}

__device__ __forceinline__ uint32_t pair(uint32_t sum0, uint32_t sum1) {
  half2 h = __halves2half2(__ushort_as_half(static_cast<uint16_t>(sum0)), __ushort_as_half(static_cast<uint16_t>(sum1)));
  h = __hfma2(h, __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void fwht128(float (&v)[4]) {
  const int lane = threadIdx.x & 31;
  const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
  v[0] = a + c;
  v[1] = b + d;
  v[2] = a - c;
  v[3] = b - d;
#pragma unroll 1
  for (int dl = 1; dl < 32; dl <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float o = __shfl_xor_sync(0xffffffffu, v[i], dl);
      v[i] = (lane & dl) ? o - v[i] : v[i] + o;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;
}

__device__ __forceinline__ void load4h(const half* p, float (&v)[4]) {
  const uint2 r = *reinterpret_cast<const uint2*>(p);
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&r.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&r.y));
  v[0] = f0.x;
  v[1] = f0.y;
  v[2] = f1.x;
  v[3] = f1.y;
}

__device__ __forceinline__ void store4h_cs(half* p, const float (&v)[4]) {
  const half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
  uint2 r;
  r.x = *reinterpret_cast<const uint32_t*>(&h0);
  r.y = *reinterpret_cast<const uint32_t*>(&h1);
  __stcs(reinterpret_cast<uint2*>(p), r);
}

__device__ __forceinline__ void store_mma(half* p, const float (&v)[4]) {
  const half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
  uint2 r;
  r.x = *reinterpret_cast<const uint32_t*>(&h0);
  r.y = *reinterpret_cast<const uint32_t*>(&h1);
  const int lane = threadIdx.x & 3;
  half* const group = p - 4 * lane;
  uint32_t* const dest = reinterpret_cast<uint32_t*>(group);
  dest[(lane & 1) * 4 + (lane >> 1)] = r.x;
  dest[(lane & 1) * 4 + (lane >> 1) + 2] = r.y;
}

template <int B, int U>
__device__ __forceinline__ uint32_t window(const uint32_t (&w)[B + 1], int high) {
  constexpr int e0 = (8 * U + 4) * B;
  constexpr int e1 = (8 * U + 8) * B;
  constexpr int i = (e0 - 1) / 32, j = (e1 - 1) / 32;
  if constexpr (i != j) {
    const uint32_t first = __funnelshift_lc(w[i + 1], w[i], e0 - 32 * i);
    const uint32_t second = __funnelshift_lc(w[j + 1], w[j], e1 - 32 * j);
    return high ? second : first;
  }
  const unsigned a = high ? w[j] : w[i];
  const unsigned b = high ? w[j + 1] : w[i + 1];
  const int shift = high ? e1 - 32 * j : e0 - 32 * i;
  return __funnelshift_lc(b, a, shift);
}

template <int B>
struct Bits {
  __host__ __device__ static constexpr int turn(int k) { return (8 - (k + 5) * B % 8) % 8; }
  __host__ __device__ static constexpr int end(int k, int u) { return B * u + ((k + 5) * B + turn(k)) / 8; }
};

template <int e>
__device__ __forceinline__ uint32_t pick(const uint32_t* w) {
  constexpr int i = (e - 2) / 4, b = (e - 2) % 4;
  if constexpr (b == 0) return w[i] >> 16;
  if constexpr (b == 1) return __byte_perm(w[i], 0, 0x4421);
  if constexpr (b == 2) return w[i] & 0xffffu;
  return __funnelshift_rc(w[i + 1], w[i], 24) & 0xffffu;
}

template <int B>
__device__ __forceinline__ void group16(const uint32_t (&w)[B + 1], int high, const uint4& lo, const uint4& hi, float (&d)[8]) {
  uint32_t b[4][2];
  if constexpr (B == 2 || B == 3 || B == 4) {
    constexpr int Turns = B == 4 ? 2 : 4;
    uint32_t s[Turns][B];
    const int half_shift = high ? 0 : 4 * B;
#pragma unroll
    for (int k = 0; k < Turns; ++k) {
#pragma unroll
      for (int j = 0; j < B; ++j) s[k][j] = __funnelshift_rc(w[j + 1], w[j], half_shift + Bits<B>::turn(k));
    }
#define CREW_EXL3_STEP(U)                                                                             \
  b[U][0] = pair(mul1_sum(pick<Bits<B>::end(0, U)>(s[0])), mul1_sum(pick<Bits<B>::end(1, U)>(s[1]))); \
  b[U][1] = pair(mul1_sum(pick<Bits<B>::end(2, U)>(s[2 % Turns])), mul1_sum(pick<Bits<B>::end(3, U)>(s[3 % Turns])));
    CREW_EXL3_STEP(0) CREW_EXL3_STEP(1) CREW_EXL3_STEP(2) CREW_EXL3_STEP(3)
#undef CREW_EXL3_STEP
  } else {
    const uint32_t v[4] = {window<B, 0>(w, high), window<B, 1>(w, high), window<B, 2>(w, high), window<B, 3>(w, high)};
#pragma unroll
    for (int u = 0; u < 4; ++u) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
        b[u][i] = pair(mul1_sum((v[u] >> ((3 - 2 * i) * B)) & 0xffffu), mul1_sum((v[u] >> ((2 - 2 * i) * B)) & 0xffffu));
    }
  }
  const uint32_t a[4][2] = {{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
#pragma unroll
  for (int u = 0; u < 4; ++u) mma884(d, a[u], b[u]);
}

template <int B>
__device__ __forceinline__ void fetch(const uint32_t* code, const uint4* act, int p, uint32_t (&w)[B + 1], uint4& lo, uint4& hi) {
  const uint32_t* const c = code + p * 16 * B;
  if constexpr (B == 2) {
    const uint2 v = __ldcs(reinterpret_cast<const uint2*>(c));
    w[1] = v.x;
    w[2] = v.y;
  } else if constexpr (B == 4) {
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(c));
    w[1] = v.x;
    w[2] = v.y;
    w[3] = v.z;
    w[4] = v.w;
  } else {
#pragma unroll
    for (int j = 0; j < B; ++j) w[j + 1] = __ldcs(c + j);
  }
  // Plain coherent global loads (unified L1 on sm_70) so `red.release.gpu` -> `ld.acquire.gpu` orders `xg`/`xu`/`mid`.
  lo = act[2 * p];
  hi = act[2 * p + 1];
}

// One 128-thread half-block trellis product (no shared memory, 0 stack, exact bit-order as exl3_six.cu).
template <int B>
__device__ __forceinline__ void product(const uint32_t* __restrict__ trellis, const half* __restrict__ x, int span, float (&d)[8]) {
  const int lane = threadIdx.x & 31;
  const int t = (lane >> 3) & 1;
  const int high = (lane >> 2) & 1;
  const int row = (lane >> 4) * 4 + (lane & 3);
  const int base = t * 8 * B + row * B;
  const int before = (row + 7) & 7;
  const int source = (lane & 12) | ((before & 4) << 2) | (before & 3);
  const uint32_t* code = trellis + base;
  const uint4* act = reinterpret_cast<const uint4*>(x);
  uint32_t w[Unroll][B + 1];
  uint4 lo[Unroll], hi[Unroll];
#pragma unroll
  for (int p = 0; p < Unroll; ++p) fetch<B>(code, act, p, w[p], lo[p], hi[p]);
#pragma unroll 1
  for (int left = span - Unroll; left >= 0; left -= Unroll) {
    code += Unroll * 16 * B;
    act += Unroll * 2;
#pragma unroll
    for (int p = 0; p < Unroll; ++p) {
      w[p][0] = __shfl_sync(0xffffffffu, w[p][B], source);
      group16<B>(w[p], high, lo[p], hi[p], d);
      if (left > 0) fetch<B>(code, act, p, w[p], lo[p], hi[p]);
    }
  }
}

__device__ __forceinline__ void dispatch_product(int b, const uint32_t* tr, int64_t groups, const half* x, int span, float (&d)[8], void* status) {
  switch (b) {
    case 2: product<2>(tr + groups * 32, x, span, d); break;
    case 3: product<3>(tr + groups * 48, x, span, d); break;
    case 4: product<4>(tr + groups * 64, x, span, d); break;
    default:
      if (!(threadIdx.x & 127)) fault(status, FaultBadBits);
      break;
  }
}

// Build compact EXL3 plan and zero per-job counters inside `a.scratch` before `work[Plan]` is published.
// Reuses `Hall::parts` as temporary shared memory so static SMEM stays unchanged.
template <int MaxRows = 6, class A>
__device__ __forceinline__ void plan_exl3(const A& a, void* scratch_smem) {
  constexpr int Slots = MaxRows * TOP;
  PlanScratchOf<MaxRows>& tmp = *static_cast<PlanScratchOf<MaxRows>*>(scratch_smem);
  const int t = threadIdx.x;
  const int s = a.rows * TOP;
  HeaderOf<MaxRows>* const hdr = room_of<MaxRows>(a).hdr;
  const auto* local = static_cast<const int*>(a.local);
  const auto* blocks = static_cast<const int*>(a.blocks);
  const auto* bits = static_cast<const int*>(a.bits);
  const auto* off = static_cast<const uint64_t*>(a.off);
  if (t < Slots) {
    hdr->pre_done[t] = 0;
    hdr->up_done[t] = 0;
    hdr->mid_done[t] = 0;
    hdr->expert[t] = -1;
    hdr->route[t] = -1;
    tmp.sparse[t] = make_int4(-1, 0, 0, 0);
    int e = -1;
    if (t < s) {
      const int id = static_cast<const volatile int*>(a.ids)[t];
      if (static_cast<unsigned>(id) >= static_cast<unsigned>(EXPERTS)) {
        fault(a.status, FaultBadExpert);
      } else {
        e = local[id];
        if (e >= a.held || e < -1) {
          fault(a.status, FaultBadPlacement);
          e = -1;
        }
      }
    }
    tmp.all[t] = e;
    int key = 0x7fffffff;
    if (e >= 0) {
      const int c = (blocks[e] == 5 ? 5 : 4) * ((bits[a.held + e] & 7) * 4 + (bits[e] & 7));
      key = ((255 - (c & 255)) << 10) | e;
    }
    tmp.key[t] = key;
  }
  __syncthreads();
  if (t < s) {
    const int e = tmp.all[t];
    if (e >= 0) {
      const int my_key = tmp.key[t];
      int less = 0, before = 0, same = 0;
#pragma unroll 1
      for (int j = 0; j < s; ++j) {
        const int other = tmp.all[j];
        less += other >= 0 && tmp.key[j] < my_key;
        same += other == e;
        before += other == e && j < t;
      }
      if (same > MaxRows) {
        fault(a.status, FaultBadCount);
      } else {
        hdr->route[less + before] = t;
        hdr->expert[less + before] = e;
        if (!before) {
          const int blks = blocks[e];
          const int b0 = bits[e], b1 = bits[a.held + e];
          if (blks != 4 && blks != 5) {
            fault(a.status, FaultBadBlocks);
          } else if (b0 < 2 || b0 > 4 || b1 < 2 || b1 > 4) {
            fault(a.status, FaultBadBits);
          } else {
            const uint64_t limit = static_cast<uint64_t>(a.words);
            const uint64_t w0 = static_cast<uint64_t>(b0) * blks * UnitWords;
            const uint64_t w1 = static_cast<uint64_t>(b1) * blks * UnitWords;
            const uint64_t o0 = off[e], o1 = off[a.held + e], o2 = off[2 * a.held + e];
            if (o0 > limit || w0 > limit - o0 || o1 > limit || w0 > limit - o1 || o2 > limit || w1 > limit - o2) {
              fault(a.status, FaultBadPlacement);
            } else {
              tmp.sparse[less] = make_int4(e, less, same, blks);
            }
          }
        }
      }
    }
  }
  __syncthreads();
  if (!t) {
    int n_jobs = 0, n_routes = 0, ups = 0;
    hdr->up_off[0] = 0;
    for (int i = 0; i < s; ++i) {
      const int4 tile = tmp.sparse[i];
      if (tile.x >= 0) {
        hdr->tile[n_jobs] = tile;
        n_routes += tile.z;
        ups += 4 * tile.w;
        ++n_jobs;
        hdr->up_off[n_jobs] = static_cast<uint16_t>(ups);
      }
    }
    hdr->jobs = n_jobs;
    hdr->routes = n_routes;
    hdr->up_tasks = ups;
    hdr->pad = 0;
  }
  __syncthreads();
}

// Phase 1: transform 1,024 columns (8 warps x 128) of BOTH `xg` and `xu` for all routes of EXL3 job `j`.
// Loads `suh` once per job across all its routes, and `x` once for gate and up.
template <int MaxRows = 6, class A>
__device__ __forceinline__ void run_pre(const A& a, const RoomOf<MaxRows>& r, int job_idx, int chunk) {
  const int4 tile = r.hdr->tile[job_idx];
  const int e = tile.x, first = tile.y, rows = tile.z;
  const int o = (chunk * 8 + (threadIdx.x >> 5)) * 128 + (threadIdx.x & 31) * 4;
  const auto* scales = static_cast<const half*>(a.scales);
  const auto* x = static_cast<const half*>(a.hidden);
  float sg[4], su[4];
  load4h(scales + static_cast<int64_t>(e) * SCALES + o, sg);
  load4h(scales + static_cast<int64_t>(a.held + e) * SCALES + o, su);
#pragma unroll 1
  for (int i = 0; i < rows; ++i) {
    const int orig = r.hdr->route[first + i];
    float vx[4];
    load4h(x + (orig / TOP) * H + o, vx);
#pragma unroll 1
    for (int u = 0; u < 2; ++u) {
      float v[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) v[k] = vx[k] * (u ? su[k] : sg[k]);
      fwht128(v);
      store_mma((u ? r.xu : r.xg) + orig * H + o, v);
    }
  }
  __syncthreads();
  if (!threadIdx.x) honeypot::add_after(&r.hdr->pre_done[job_idx]);
}

__device__ __forceinline__ unsigned count_up_acq_rel(unsigned* p) {
  unsigned old;
  asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
  return old;
}

// Phase 3: EXL3 Mid body — run directly by the last EXL3 Up block of job `j` while `yg`/`yu` are hot in L2.
template <int MaxRows = 6, class A>
__device__ __forceinline__ void run_mid_body(const A& a, const RoomOf<MaxRows>& r, int job_idx) {
  const int4 tile = r.hdr->tile[job_idx];
  const int e = tile.x, first = tile.y, rows = tile.z, parts = tile.w;
  const int warp = threadIdx.x >> 5;
  if (warp < parts) {
    const int o = warp * 128 + (threadIdx.x & 31) * 4;
    const auto* scales = static_cast<const half*>(a.scales);
    float sg[4], su[4], sd[4];
    load4h(scales + static_cast<int64_t>(e) * SCALES + H + o, sg);
    load4h(scales + static_cast<int64_t>(a.held + e) * SCALES + H + o, su);
    load4h(scales + static_cast<int64_t>(2 * a.held + e) * SCALES + o, sd);
    const int s = a.rows * TOP;
#pragma unroll 1
    for (int i = 0; i < rows; ++i) {
      const int rr = first + i;
      float g[4] = {}, u[4] = {};
#pragma unroll
      for (int z = 0; z < 4; ++z) {
        const float4 v = *reinterpret_cast<const float4*>(r.yg + (z * s + rr) * WIDE + o);
        const float4 w = *reinterpret_cast<const float4*>(r.yu + (z * s + rr) * WIDE + o);
        g[0] += v.x, g[1] += v.y, g[2] += v.z, g[3] += v.w;
        u[0] += w.x, u[1] += w.y, u[2] += w.z, u[3] += w.w;
      }
      fwht128(g);
      fwht128(u);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float gate = g[k] * sg[k], wide = u[k] * su[k];
        gate = gate > 10.f ? 10.f : gate;
        wide = wide > 10.f ? 10.f : wide;
        wide = wide < -10.f ? -10.f : wide;
        g[k] = __fmul_rn(__fdiv_rn(gate, __fadd_rn(1.f, expf(-gate))), wide) * sd[k];
      }
      fwht128(g);
      store_mma(r.mid + rr * WIDE + o, g);
    }
  }
  __syncthreads();
  if (!threadIdx.x) honeypot::add_after(&r.hdr->mid_done[job_idx]);
}

// Unified EXL3 Product (Phase 2 Gate+Up when `!is_down`, Phase 4 Down+Routes when `is_down`).
// Single `dispatch_product` call site emits only ONE copy of `product<2/3/4>` with zero stack.
template <int MaxRows = 6, class A>
__device__ __forceinline__ void run_product(
    const A& a, const RoomOf<MaxRows>& r, int job_idx, int m, bool is_down, float (&smem)[2][MaxRows][128]) {
  if (!threadIdx.x) {
    if (is_down) honeypot::until(&r.hdr->mid_done[job_idx], 1, a.status, FaultWait);
    else honeypot::until(&r.hdr->pre_done[job_idx], PrePerJob, a.status, FaultWait);
  }
  __syncthreads();
  const int4 tile = r.hdr->tile[job_idx];
  const int e = tile.x, first = tile.y, rows = tile.z, parts = tile.w;
  const int half_id = threadIdx.x >> 7;
  const int local_warp = (threadIdx.x >> 5) & 3;
  const int lane = threadIdx.x & 31;
  const int bx = is_down ? (2 * m + half_id) : (m >> 2);
  const int z = is_down ? 0 : (m & 3);
  const int strip = bx * 4 + local_warp;
  const int span = is_down ? (parts * (BLOCK / 16)) : STEP;
  const int64_t groups = is_down ? (static_cast<int64_t>(strip) * span) : (static_cast<int64_t>(strip) * (4 * STEP) + z * STEP);
  const int mat_idx = is_down ? 2 : half_id;
  const auto* tr = static_cast<const uint32_t*>(a.tr) + static_cast<const uint64_t*>(a.off)[mat_idx * a.held + e];
  const int rr = first + min(rows - 1, ((lane >> 4) & 1) * 4 + (lane & 3));
  const half* const x = is_down ? (r.mid + rr * WIDE) : ((half_id ? r.xu : r.xg) + r.hdr->route[rr] * H + z * STEP * 16);
  const int b = static_cast<const int*>(a.bits)[(is_down ? a.held : 0) + e];
  float d[8] = {};
  dispatch_product(b, tr, groups, x, span, d, a.status);

  if (!is_down) {
    const int s = a.rows * TOP;
    float* const y = (half_id ? r.yu : r.yg) + (z * s + first) * WIDE + strip * 32 + ((lane >> 2) & 3) * 8 + (lane & 2);
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const int row = (lane & 1) + (i & 2) + (lane >= 16 ? 4 : 0);
      if (row < rows) *reinterpret_cast<float2*>(y + row * WIDE + (i & 4)) = make_float2(d[i], d[i + 1]);
    }
    __syncthreads();
    int& last_up = *reinterpret_cast<int*>(&smem[0][0][0]);
    if (!threadIdx.x) last_up = (count_up_acq_rel(&r.hdr->up_done[job_idx]) == static_cast<unsigned>(4 * parts - 1));
    __syncthreads();
    if (last_up) run_mid_body(a, r, job_idx);
  } else {
    // Transpose 2 half-blocks x up to 6 rows x 128 floats through `Hall::parts` (6,144 B == sizeof(Parts)).
    const int col_base = local_warp * 32 + ((lane >> 2) & 3) * 8 + (lane & 2);
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const int row = (lane & 1) + (i & 2) + (lane >= 16 ? 4 : 0);
      if (row < rows) *reinterpret_cast<float2*>(&smem[half_id][row][col_base + (i & 4)]) = make_float2(d[i], d[i + 1]);
    }
    __syncthreads();
    // Fused `split_routes`: warps 0..3 finish half 0 (`bx = 2*m`), warps 4..7 finish half 1 (`bx = 2*m + 1`).
    if (local_warp < rows) {
      const int o_col = bx * 128 + lane * 4;
      float sv[4];
      load4h(static_cast<const half*>(a.scales) + static_cast<int64_t>(2 * a.held + e) * SCALES + WIDE + o_col, sv);
      auto* routes_out = static_cast<half*>(a.routes);
#pragma unroll 1
      for (int row = local_warp; row < rows; row += 4) {
        const float4 y = *reinterpret_cast<const float4*>(&smem[half_id][row][lane * 4]);
        float v[4] = {y.x, y.y, y.z, y.w};
        fwht128(v);
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] *= sv[k];
        const int orig = r.hdr->route[first + row];
        store4h_cs(routes_out + static_cast<int64_t>(orig) * H + o_col, v);
      }
    }
  }
}

// Find `(job_idx, local_m)` for global EXL3 Up index `idx` via binary search over `up_off[0..jobs]`.
__device__ __forceinline__ void find_up_job(const uint16_t* up_off, int jobs, int idx, int& job_idx, int& m) {
  int lo = 0, hi = jobs;
#pragma unroll 1
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (up_off[mid] <= idx) lo = mid;
    else hi = mid;
  }
  job_idx = lo;
  m = idx - up_off[lo];
}

}  // namespace crew_exl3
