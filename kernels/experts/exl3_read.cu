// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Four-part EXL3 routed experts (`exl3-8r-v3`) for prompt reads of 7 to 4,092 rows, writing this
// card's weighted partial sum into `output[rows][5120]`.
//
// Adapted from PLI Labs V-8 `kernels/exl3/exl3_split_prompt.cu` and `exl3_prompt_tall.cuh`, derived
// from Rivet Philbot, philbert440/deepseek-v4.1-v100 (`csrc/sm70_turbomind/ops/exl3_moe_sm70.cu`,
// 1Cat #1102 / #1243), with ExLlamaV3's `mul1` codebook (MIT). Changed: widths 2..4 only, dead
// `G > 8` tile instantiations removed, zero local-memory spills on `sm_70`, status-word fault
// reporting without `trap`, single-struct kernels registered via `honeypot::Kernels`.
#include "../common/door.hpp"
#include "../include/experts_doors.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int H = 5120;
constexpr int TOP = 6;
constexpr int HELD = 384;
constexpr int BLOCK = 128;
constexpr int MOST = 5;
constexpr int WIDE = MOST * BLOCK;
constexpr int SCALES = H + WIDE;

constexpr int Units = 80;
constexpr int WARPS = 8;
constexpr int THREADS = 32 * WARPS;
constexpr int TILE = 64;
constexpr int ON_UNIT = 2;
static_assert(THREADS == 2 * BLOCK);

constexpr int MaxRows = 4096;  // bucket-aligned upper bound (>= 4092)
constexpr int MaxRoutes = MaxRows * TOP;
constexpr int Bucket = 32;
constexpr int Pieces = 3;
constexpr int MinPieceSlots = 8448;
constexpr int MaxPieceSlots = 24552;
constexpr int IndexBytes = 524288;
constexpr int64_t PartBytes = 4 * H + 2 * WIDE;
static_assert(PartBytes == 21760);
static_assert(Pieces * (MinPieceSlots - Bucket * TOP) >= 4092 * TOP);

constexpr int UnitWords = H * BLOCK / 32;  // 20,480 u32 words per 1-bit block
// Local status words (crates/card/src/peers.rs): avoid 1..11 (peer exchange timeouts/mismatches).
constexpr unsigned FaultBadExpert = 22;
constexpr unsigned FaultBadPlacement = 26;
constexpr unsigned FaultBadWave = 30;
constexpr unsigned FaultBadBlocks = 31;
constexpr unsigned FaultBadBits = 32;

__device__ __forceinline__ void fault(unsigned* status, unsigned code) {
  atomicCAS(status, 0u, code);
}

struct Parts {
  const uint32_t* tr;
  const half* scales;
  const uint64_t* off;
  const int* bits;
  const int* blocks;
  const int* local;
  int held;
  int words;
};

struct Cut {
  int expert, first, rows, pad;
};

struct SplitPlan {
  int slots;
  int token[Pieces + 1];
  int hit[Pieces + 1];
  int tiles[Pieces];
  int next[Pieces][2];
  Cut cut[Pieces][HELD + MaxPieceSlots / TILE];
  int route[MaxRoutes];
  int expert[MaxRoutes];
  int where[MaxRoutes];
};
static_assert(sizeof(SplitPlan) <= IndexBytes);

template <int Tile>
using Panel = uint4[2][Tile][5];  // two ping-pong buffers of [Tile][32 K positions + 1 pad]

__device__ __forceinline__ void mma884(float (&d)[8], uint32_t a0, uint32_t a1, const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b[0]), "r"(b[1]));
}

// ExLlamaV3 `mul1` byte sum via `vabsdiff4` so integer decoding does not contend with HMMA.
__device__ __forceinline__ uint32_t mul1_sum(uint32_t state) {
  uint32_t sum;
  asm("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;" : "=r"(sum) : "r"(state * 0x83DCD12Du), "r"(0), "r"(0x6400));
  return sum;
}

__device__ __forceinline__ half2 halves(uint32_t bits) {
  half2 h;
  *reinterpret_cast<uint32_t*>(&h) = bits;
  return h;
}

__device__ __forceinline__ uint32_t pair(uint32_t sum0, uint32_t sum1) {
  const half2 v = __hfma2(halves(sum1 * 65536u + sum0), halves(0x1eee1eeeu), halves(0xc931c931u));
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void load4h(const half* p, float (&v)[4]) {
  const uint2 r = *reinterpret_cast<const uint2*>(p);
  const float2 f0 = __half22float2(halves(r.x)), f1 = __half22float2(halves(r.y));
  v[0] = f0.x, v[1] = f0.y, v[2] = f1.x, v[3] = f1.y;
}

__device__ __forceinline__ uint2 rounded(const float (&v)[4]) {
  const half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
  return {*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)};
}

__device__ __forceinline__ void store_mma(half* p, const float (&v)[4]) {
  const uint2 r = rounded(v);
  const int lane = threadIdx.x & 3;
  uint32_t* const dest = reinterpret_cast<uint32_t*>(p - 4 * lane);
  dest[(lane & 1) * 4 + (lane >> 1)] = r.x;
  dest[(lane & 1) * 4 + (lane >> 1) + 2] = r.y;
}

__device__ __forceinline__ void butterflies(float (&v)[4]) {
  const int lane = threadIdx.x & 31;
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = __fadd_rn(a, c);
  v[1] = __fadd_rn(b, d);
  v[2] = __fsub_rn(a, c);
  v[3] = __fsub_rn(b, d);
#pragma unroll
  for (int dl = 1; dl < 32; dl <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float o = __shfl_xor_sync(0xffffffffu, v[i], dl);
      v[i] = __fadd_rn(o, (lane & dl) ? -v[i] : v[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(v[i], 0.08838834764831845f);
}

__device__ __forceinline__ void fwht128(float (&v)[4]) {
  const float a = __fadd_rn(v[0], v[1]), b = __fsub_rn(v[0], v[1]), c = __fadd_rn(v[2], v[3]), d = __fsub_rn(v[2], v[3]);
  v[0] = a, v[1] = b, v[2] = c, v[3] = d;
  butterflies(v);
}

__device__ __forceinline__ void fwht128(float (&v)[4], const float (&by)[4]) {
  const float p = __fmul_rn(v[1], by[1]), q = __fmul_rn(v[3], by[3]);
  const float a = __fmaf_rn(v[0], by[0], p), b = __fmaf_rn(v[0], by[0], -p);
  const float c = __fmaf_rn(v[2], by[2], q), d = __fmaf_rn(v[2], by[2], -q);
  v[0] = a, v[1] = b, v[2] = c, v[3] = d;
  butterflies(v);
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
  static_assert(b != 3);
  if constexpr (b == 0) return w[i] >> 16;
  if constexpr (b == 1) return __byte_perm(w[i], 0, 0x4421);
  return w[i] & 0xffffu;
}

template <int B, bool Whole = (B == 2 || B == 4)>
struct Weights {
  static constexpr int Turns = B == 2 ? 4 : 2;
  uint32_t s[Whole ? Turns : 1][B + 1];
  int high;
  __device__ __forceinline__ Weights(const uint32_t (&w)[B + 1], int high) : high(high) {
    if constexpr (Whole) {
      const int half_shift = high ? 0 : 4 * B;
#pragma unroll
      for (int k = 0; k < Turns; ++k) {
#pragma unroll
        for (int j = 0; j < B; ++j) s[k][j] = __funnelshift_rc(w[j + 1], w[j], half_shift + Bits<B>::turn(k));
      }
    } else {
#pragma unroll
      for (int j = 0; j <= B; ++j) s[0][j] = w[j];
    }
  }
  template <int U>
  __device__ __forceinline__ void step(uint32_t (&b)[2]) const {
    if constexpr (Whole) {
      b[0] = pair(mul1_sum(pick<Bits<B>::end(0, U)>(s[0])), mul1_sum(pick<Bits<B>::end(1, U)>(s[1])));
      b[1] = pair(mul1_sum(pick<Bits<B>::end(2, U)>(s[2 % Turns])), mul1_sum(pick<Bits<B>::end(3, U)>(s[3 % Turns])));
    } else {
      const uint32_t v = window<B, U>(s[0], high);
#pragma unroll
      for (int i = 0; i < 2; ++i)
        b[i] = pair(mul1_sum((v >> ((3 - 2 * i) * B)) & 0xffffu), mul1_sum((v >> ((2 - 2 * i) * B)) & 0xffffu));
    }
  }
};

__device__ __forceinline__ int thread() {
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}

// Keep register pressure under 128/thread (2 blocks/SM) with zero local-memory spills:
// for large tiles (`G >= 7`), use `Whole = false` on 4-bit weights and defer loads until after `phase`.
template <int B, int G, int Sharing, int Tile>
__device__ __forceinline__ void multiply(const uint32_t* __restrict__ c, const uint4* __restrict__ in, int rows, int k, int t, Panel<Tile>& a, float (&sum)[G][8]) {
  constexpr int Lead = Sharing / 4;
  constexpr int In = Lead < Tile ? (Tile + Lead - 1) / Lead : 1;
  constexpr bool Tight = (Tile == 64 && G >= 7);
  constexpr bool FastWhole = !Tight && (B == 2 || B == 4);
  const int lane = t & 31, row = (lane & 3) + (lane >> 4) * 4, high = (lane >> 2) & 1;
  const int before = (row + 7) & 7, source = (lane & 12) | ((before & 4) << 2) | (before & 3);
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < 8; ++i) sum[g][i] = 0.f;
  c += (((lane >> 3) & 1) * 8 + row) * B;
  const int mine = t >> 2;
  in += mine * (k / 8) + (t & 3);
  uint32_t code[2][B + 1];
  uint4 act[In];
  bool brings[In];
#pragma unroll
  for (int i = 0; i < In; ++i) act[i] = make_uint4(0, 0, 0, 0), brings[i] = mine + i * Lead < rows;
  auto bring = [&] {
#pragma unroll
    for (int i = 0; i < In; ++i)
      if (brings[i]) act[i] = __ldg(in + i * (Lead * (k / 8)));
  };
  auto load = [&](uint32_t (&w)[B + 1], const uint32_t* p) {
    if constexpr (B == 4) {
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
      w[1] = v.x, w[2] = v.y, w[3] = v.z, w[4] = v.w;
    } else if constexpr (B == 2) {
      const uint2 v = __ldg(reinterpret_cast<const uint2*>(p));
      w[1] = v.x, w[2] = v.y;
    } else {
#pragma unroll
      for (int i = 0; i < B; ++i) w[i + 1] = __ldg(p + i);
    }
  };
  auto phase = [&](const uint4* p, const uint32_t (&b)[4][2], const Weights<B, FastWhole>& next, uint32_t (&made)[4][2]) {
    int m = 0;
#pragma unroll
    for (int g = 0; g < G; g += 2) {
      const int two = g + 1 < G ? 2 : 1;
#pragma unroll
      for (int j = 0; j < 4; j += 2) {
        uint4 v[2];
#pragma unroll
        for (int s = 0; s < two; ++s) v[s] = p[5 * 8 * (g + s) + j / 2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
          for (int s = 0; s < two; ++s) {
            if (m == 0) next.template step<0>(made[0]);
            if (m == G) next.template step<1>(made[1]);
            if (m == 2 * G) next.template step<2>(made[2]);
            if (m == 3 * G) next.template step<3>(made[3]);
            ++m;
            mma884(sum[g + s], i ? v[s].z : v[s].x, i ? v[s].w : v[s].y, b[j + i]);
          }
        }
      }
    }
  };
  auto before_of = [&](uint32_t (&w)[B + 1]) { w[0] = __shfl_sync(0xffffffffu, w[B], source); };
  load(code[0], c);
  load(code[1], c + 16 * B);
  uint32_t b[2][4][2];
  {
    before_of(code[0]);
    const Weights<B, false> first(code[0], high);
    first.template step<0>(b[0][0]);
    first.template step<1>(b[0][1]);
    first.template step<2>(b[0][2]);
    first.template step<3>(b[0][3]);
  }
  bring();
  c += 32 * B;
  load(code[0], c);
#pragma unroll 1
  for (int left = k / 32 - 1; left >= 0; --left) {
#pragma unroll
    for (int i = 0; i < In; ++i)
      if (brings[i]) a[left & 1][mine + i * Lead][t & 3] = act[i];
    __syncthreads();
    in += left ? 4 : 0;
    bring();
    const uint4* const p = &a[left & 1][row][0];
    before_of(code[1]);
    const Weights<B, FastWhole> odd(code[1], high);
    if constexpr (!Tight) load(code[1], c + (left ? 16 * B : 0));
    phase(p, b[0], odd, b[1]);
    if constexpr (Tight) load(code[1], c + (left ? 16 * B : 0));
    before_of(code[0]);
    const Weights<B, FastWhole> even(code[0], high);
    c += left > 1 ? 32 * B : 0;
    if constexpr (!Tight) load(code[0], c);
    phase(p + 2, b[1], even, b[0]);
    if constexpr (Tight) load(code[0], c);
  }
}

struct PlanArgs {
  const int* ids;
  const int* local;
  int held;
  int tokens;
  int slots;
  SplitPlan* plan;
  unsigned* status;
};

__global__ void __launch_bounds__(1024) split_plan(PlanArgs arg) {
  constexpr int Mine = MaxRoutes / 1024;
  constexpr int Buckets = MaxRows / Bucket;
  constexpr int Kinds = Pieces * HELD;
  constexpr int Classes = TILE / 8;
  constexpr int Turns = (Kinds + 1023) / 1024;
  __shared__ int size[Buckets], wave[Buckets], many[Kinds], cursor[Kinds], sort[Pieces * (Classes + 1)], bad;
  const int t = threadIdx.x, routes = arg.tokens * TOP, buckets = (arg.tokens + Bucket - 1) / Bucket;
  if (!t) bad = 0;
  int key[Mine], start[Turns];
#pragma unroll
  for (int u = 0; u < Mine; ++u) {
    const int s = u * 1024 + t;
    key[u] = -1;
    if (s >= routes) continue;
    const int id = arg.ids[s];
    if (static_cast<unsigned>(id) >= static_cast<unsigned>(HELD)) {
      fault(arg.status, FaultBadExpert);
      atomicExch(&bad, 1);
      arg.plan->where[s] = -1;
      continue;
    }
    const int e = arg.local[id];
    if (e >= arg.held || e < -1) {
      fault(arg.status, FaultBadPlacement);
      atomicExch(&bad, 1);
      arg.plan->where[s] = -1;
      continue;
    }
    key[u] = e;
    if (e < 0) arg.plan->where[s] = -1;
  }
  if (t < Buckets) size[t] = 0;
  if (t < Pieces * (Classes + 1)) sort[t] = 0;
#pragma unroll
  for (int u = 0; u < Turns; ++u)
    if (u * 1024 + t < Kinds) many[u * 1024 + t] = 0;
  __syncthreads();
  if (bad) {
    if (t <= Pieces) arg.plan->token[t] = 0, arg.plan->hit[t] = 0;
    if (t < Pieces) arg.plan->tiles[t] = 0, arg.plan->next[t][0] = arg.plan->next[t][1] = 0;
    if (!t) arg.plan->slots = arg.slots;
    return;
  }
#pragma unroll
  for (int u = 0; u < Mine; ++u)
    if (key[u] >= 0) atomicAdd(&size[(u * 1024 + t) / (Bucket * TOP)], 1);
  __syncthreads();
  if (t < buckets) {
    int before = 0, all = 0;
    for (int b = 0; b < buckets; ++b) {
      if (b < t) before += size[b];
      all += size[b];
    }
    int w = all > arg.slots ? before / (arg.slots - Bucket * TOP) : 0;
    if (w >= Pieces) {
      fault(arg.status, FaultBadWave);
      atomicExch(&bad, 1);
      w = 0;
    }
    wave[t] = w;
  }
  if (t <= Pieces) arg.plan->token[t] = t ? arg.tokens : 0;
  __syncthreads();
  if (bad) {
    if (t <= Pieces) arg.plan->token[t] = 0, arg.plan->hit[t] = 0;
    if (t < Pieces) arg.plan->tiles[t] = 0, arg.plan->next[t][0] = arg.plan->next[t][1] = 0;
    if (!t) arg.plan->slots = arg.slots;
    return;
  }
  if (t && t < buckets && wave[t] != wave[t - 1])
    for (int p = wave[t - 1] + 1; p <= wave[t]; ++p) arg.plan->token[p] = t * Bucket;
#pragma unroll
  for (int u = 0; u < Mine; ++u)
    if (key[u] >= 0) atomicAdd(&many[wave[(u * 1024 + t) / (Bucket * TOP)] * HELD + key[u]], 1);
  __syncthreads();
#pragma unroll
  for (int u = 0; u < Turns; ++u) {
    const int i = u * 1024 + t;
    start[u] = 0;
    if (i >= Kinds) continue;
    const int p = i / HELD, n = many[i], last = (n % TILE + 7) / 8;
    for (int k = p * HELD; k < i; ++k) start[u] += many[k];
    cursor[i] = start[u];
    if (n >= TILE) atomicAdd(&sort[p * (Classes + 1) + Classes], n / TILE);
    if (last) atomicAdd(&sort[p * (Classes + 1) + last], 1);
  }
  if (t <= Pieces) {
    int hits = 0;
    for (int k = 0; k < t * HELD; ++k) hits += many[k];
    arg.plan->hit[t] = hits;
  }
  __syncthreads();
  if (t < Pieces) {
    int at = 0;
    for (int c = Classes; c > 0; --c) {
      const int n = sort[t * (Classes + 1) + c];
      sort[t * (Classes + 1) + c] = at;
      at += n;
    }
    arg.plan->tiles[t] = at;
    arg.plan->next[t][0] = arg.plan->next[t][1] = 0;
  }
  if (!t) arg.plan->slots = arg.slots;
  __syncthreads();
#pragma unroll
  for (int u = 0; u < Turns; ++u) {
    const int i = u * 1024 + t;
    if (i >= Kinds) continue;
    const int p = i / HELD, n = many[i], whole = n / TILE, last = (n % TILE + 7) / 8;
    if (whole) {
      const int at = atomicAdd(&sort[p * (Classes + 1) + Classes], whole);
      for (int k = 0; k < whole; ++k) arg.plan->cut[p][at + k] = {i % HELD, start[u] + k * TILE, TILE, 0};
    }
    if (last) arg.plan->cut[p][atomicAdd(&sort[p * (Classes + 1) + last], 1)] = {i % HELD, start[u] + whole * TILE, n % TILE, 0};
  }
#pragma unroll
  for (int u = 0; u < Mine; ++u) {
    const int s = u * 1024 + t;
    if (key[u] < 0) continue;
    const int p = wave[s / (Bucket * TOP)], r = atomicAdd(&cursor[p * HELD + key[u]], 1), at = arg.plan->hit[p] + r;
    arg.plan->where[s] = r;
    arg.plan->route[at] = s;
    arg.plan->expert[at] = key[u];
  }
}

struct InputArgs {
  Parts bank;
  const SplitPlan* plan;
  const half* x;
  char* work;
  int p;
};

__global__ void __launch_bounds__(128, 8) split_inputs(InputArgs arg) {
  constexpr int Each = H / 512;
  const int o = threadIdx.x * 4, begin = arg.plan->hit[arg.p], items = (arg.plan->hit[arg.p + 1] - begin) * Each;
  half* const out = reinterpret_cast<half*>(arg.work + IndexBytes);
  const int64_t up = static_cast<int64_t>(arg.plan->slots) * H;
  for (int i = static_cast<int>(blockIdx.x); i < items; i += static_cast<int>(gridDim.x)) {
    const int r = i / Each, at = (i % Each) * 512 + o;
    const half* const scale = arg.bank.scales + static_cast<int64_t>(arg.plan->expert[begin + r]) * SCALES + at;
    float row[4], v[4], by[4];
    load4h(arg.x + static_cast<int64_t>(arg.plan->route[begin + r] / TOP) * H + at, row);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      load4h(scale + static_cast<int64_t>(j) * arg.bank.held * SCALES, by);
#pragma unroll
      for (int k = 0; k < 4; ++k) v[k] = row[k];
      fwht128(v, by);
      store_mma(out + j * up + static_cast<int64_t>(r) * H + at, v);
    }
  }
}

struct Piece {
  int expert, first, rows, part;
  int width, slots;
};

template <int B, int G>
__device__ __forceinline__ void split_wide(const Parts& bank, half* input, const volatile Piece& tile, Panel<TILE>* stage) {
  constexpr int Half = WARPS / 2;
  const int t = thread(), lane = t & 31, j = unsigned(t) / BLOCK, w = unsigned(t) / 32 % Half;
  float sum[G][8];
  multiply<B, G, BLOCK, TILE>(
      bank.tr + bank.off[j * bank.held + tile.expert] + static_cast<int64_t>(tile.part * Half + w) * H * B,
      reinterpret_cast<const uint4*>(input + static_cast<int64_t>(j * tile.slots + tile.first) * H),
      tile.rows, H, t & (BLOCK - 1), stage[j], sum);
  __syncthreads();
  float* const hand = reinterpret_cast<float*>(&stage[0][0][0][0]);
  static_assert(2 * sizeof(Panel<TILE>) >= 2 * 8 * BLOCK * sizeof(float));
  const int row = unsigned(t) / 32, expert = tile.expert, rows = tile.rows, width = tile.width, at = tile.part * BLOCK + lane * 4;
  half* const out = input + static_cast<int64_t>(tile.slots) * 2 * H + static_cast<int64_t>(tile.first) * WIDE + at;
#pragma unroll 1
  for (int g = 0; g < G; ++g) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const int r = (lane & 1) + (i & 2) + (lane >> 4) * 4;
      const int c = w * 32 + 8 * ((lane >> 2) & 3) + (i & 4) + (lane & 2);
      *reinterpret_cast<float2*>(hand + (j * 8 + r) * BLOCK + c) = make_float2(sum[0][i], sum[0][i + 1]);
    }
#pragma unroll
    for (int m = 0; m + 1 < G; ++m)
#pragma unroll
      for (int i = 0; i < 8; ++i) sum[m][i] = sum[m + 1][i];
    __syncthreads();
    float gate[4], v[4], by[4];
    {
      const float4 a = *reinterpret_cast<const float4*>(hand + row * BLOCK + lane * 4);
      const float4 b = *reinterpret_cast<const float4*>(hand + (8 + row) * BLOCK + lane * 4);
      gate[0] = a.x, gate[1] = a.y, gate[2] = a.z, gate[3] = a.w;
      v[0] = b.x, v[1] = b.y, v[2] = b.z, v[3] = b.w;
    }
    __syncthreads();
    if (8 * g + row < rows) {
      const half* const scale = bank.scales + static_cast<int64_t>(expert) * SCALES;
      const int64_t matrix = static_cast<int64_t>(bank.held) * SCALES;
      fwht128(gate);
      load4h(scale + H + at, by);
#pragma unroll
      for (int i = 0; i < 4; ++i) gate[i] = __fmul_rn(gate[i], by[i]);
      fwht128(v);
      load4h(scale + matrix + H + at, by);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float a = gate[i], b = __fmul_rn(v[i], by[i]);
        a = a > 10.f ? 10.f : a;
        b = b > 10.f ? 10.f : b;
        b = b < -10.f ? -10.f : b;
        v[i] = __fmul_rn(a / __fadd_rn(1.f, __expf(-a)), b);
      }
      load4h(scale + 2 * matrix + at, by);
      fwht128(v, by);
      store_mma(out + static_cast<int64_t>(8 * g + row) * width, v);
    }
  }
}

template <int B, int G>
__device__ __forceinline__ void split_down(const Parts& bank, half* input, const volatile Piece& tile, Panel<TILE>* stage) {
  const int t = thread(), lane = t & 31, width = tile.width;
  float sum[G][8];
  multiply<B, G, THREADS, TILE>(
      bank.tr + bank.off[2 * bank.held + tile.expert] + static_cast<int64_t>(tile.part * WARPS + (t >> 5)) * width * B,
      reinterpret_cast<const uint4*>(input + static_cast<int64_t>(tile.slots) * 2 * H + static_cast<int64_t>(tile.first) * WIDE),
      tile.rows, width, t, stage[0], sum);
  float* const out = reinterpret_cast<float*>(input) + static_cast<int64_t>(tile.first) * H + tile.part * THREADS + (t >> 5) * 32 + 8 * ((lane >> 2) & 3) + 2 * (lane & 2);
  const int rows = tile.rows;
#pragma unroll
  for (int g = 0; g < G; ++g)
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
      const int r = 8 * g + (lane & 1) + i + (lane >> 4) * 4;
      const float x = __shfl_xor_sync(0xffffffffu, (lane & 2) ? sum[g][i] : sum[g][i + 4], 2);
      const float y = __shfl_xor_sync(0xffffffffu, (lane & 2) ? sum[g][i + 1] : sum[g][i + 5], 2);
      const float4 v = (lane & 2) ? make_float4(x, y, sum[g][i + 4], sum[g][i + 5]) : make_float4(sum[g][i], sum[g][i + 1], x, y);
      if (r < rows) *reinterpret_cast<float4*>(out + static_cast<int64_t>(r) * H) = v;
    }
}

template <bool Down, int B>
__device__ __forceinline__ void split_tile_of(const Parts& bank, half* input, const volatile Piece& item, Panel<TILE>* stage) {
  const auto run = [&](auto tag) {
    constexpr int G = decltype(tag)::value;
    if constexpr (Down)
      split_down<B, G>(bank, input, item, stage);
    else
      split_wide<B, G>(bank, input, item, stage);
  };
  switch ((item.rows + 7) / 8) {
    case 1: run(std::integral_constant<int, 1>{}); break;
    case 2: run(std::integral_constant<int, 2>{}); break;
    case 3: run(std::integral_constant<int, 3>{}); break;
    case 4: run(std::integral_constant<int, 4>{}); break;
    case 5: run(std::integral_constant<int, 5>{}); break;
    case 6: run(std::integral_constant<int, 6>{}); break;
    case 7: run(std::integral_constant<int, 7>{}); break;
    case 8: run(std::integral_constant<int, 8>{}); break;
    default: break;
  }
}

struct StripArgs {
  Parts bank;
  SplitPlan* plan;
  char* work;
  unsigned* status;
  int p;
};

template <bool Down>
__global__ void __launch_bounds__(THREADS, ON_UNIT) split_strips(StripArgs arg) {
  constexpr int Each = Down ? H / THREADS : MOST;
  __shared__ Panel<TILE> stage[Down ? 1 : 2];
  __shared__ Piece item;
  const volatile Piece& now = item;
  half* const input = reinterpret_cast<half*>(arg.work + IndexBytes);
  for (;;) {
    if (!threadIdx.x) {
      item.part = -1;
      for (;;) {
        const int number = arg.plan->tiles[arg.p] ? atomicAdd(&arg.plan->next[arg.p][Down], 1) : 0;
        if (number >= arg.plan->tiles[arg.p] * Each) break;
        const Cut c = arg.plan->cut[arg.p][number / Each];
        const int blks = arg.bank.blocks[c.expert];
        if (blks != 4 && blks != 5) {
          fault(arg.status, FaultBadBlocks);
          break;
        }
        const int b = arg.bank.bits[(Down ? arg.bank.held : 0) + c.expert];
        if (b < 2 || b > 4) {
          fault(arg.status, FaultBadBits);
          break;
        }
        const uint64_t limit = static_cast<uint64_t>(arg.bank.words);
        const uint64_t need = static_cast<uint64_t>(b) * blks * UnitWords;
        if constexpr (Down) {
          const uint64_t o2 = arg.bank.off[2 * arg.bank.held + c.expert];
          if (o2 > limit || need > limit - o2) {
            fault(arg.status, FaultBadPlacement);
            break;
          }
        } else {
          const uint64_t o0 = arg.bank.off[c.expert], o1 = arg.bank.off[arg.bank.held + c.expert];
          if (o0 > limit || need > limit - o0 || o1 > limit || need > limit - o1) {
            fault(arg.status, FaultBadPlacement);
            break;
          }
        }
        if (!Down && number % Each >= blks) continue;
        item.expert = c.expert, item.first = c.first, item.rows = c.rows, item.width = blks * BLOCK, item.slots = arg.plan->slots;
        item.part = number % Each;
        break;
      }
    }
    __syncthreads();
    if (now.part < 0) return;
    const int b = arg.bank.bits[(Down ? arg.bank.held : 0) + now.expert];
    switch (b) {
      case 2: split_tile_of<Down, 2>(arg.bank, input, now, stage); break;
      case 3: split_tile_of<Down, 3>(arg.bank, input, now, stage); break;
      case 4: split_tile_of<Down, 4>(arg.bank, input, now, stage); break;
      default:
        if (!threadIdx.x) fault(arg.status, FaultBadBits);
        return;
    }
    __syncthreads();
  }
}

struct JoinArgs {
  Parts bank;
  const SplitPlan* plan;
  const float* gains;
  const char* work;
  half* out;
  int p;
  int add;
};

__global__ void __launch_bounds__(128, 8) split_join(JoinArgs arg) {
  constexpr int Each = H / 512;
  const int o = threadIdx.x * 4, begin = arg.plan->token[arg.p], items = (arg.plan->token[arg.p + 1] - begin) * Each;
  const float* const down = reinterpret_cast<const float*>(arg.work + IndexBytes);
  const int* const expert = arg.plan->expert + arg.plan->hit[arg.p];
  for (int i = static_cast<int>(blockIdx.x); i < items; i += static_cast<int>(gridDim.x)) {
    const int token = begin + i / Each, at = (i % Each) * 512 + o;
    float sum[4] = {};
    bool any = false;
#pragma unroll 1
    for (int s = token * TOP; s < token * TOP + TOP; ++s) {
      const int r = arg.plan->where[s];
      if (r < 0) continue;
      any = true;
      const float weight = arg.gains[s];
      float v[4], by[4];
      const float4 a = *reinterpret_cast<const float4*>(down + static_cast<int64_t>(r) * H + at);
      load4h(arg.bank.scales + static_cast<int64_t>(2 * arg.bank.held + expert[r]) * SCALES + WIDE + at, by);
      v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
      fwht128(v);
#pragma unroll
      for (int k = 0; k < 4; ++k) sum[k] = __fmaf_rn(__fmul_rn(weight, v[k]), by[k], sum[k]);
    }
    if (!any && arg.add) continue;
    half* const dst = arg.out + static_cast<int64_t>(token) * H + at;
    if (arg.add) {
      float prev[4];
      load4h(dst, prev);
#pragma unroll
      for (int k = 0; k < 4; ++k) sum[k] = __fadd_rn(sum[k], prev[k]);
    }
    *reinterpret_cast<uint2*>(dst) = rounded(sum);
  }
}

honeypot::Kernels brought(split_plan, split_inputs, split_strips<false>, split_strips<true>, split_join);
}  // namespace

int32_t experts_exl3_read(const experts_exl3_read_t* d, void* queue) {
  const Parts bank{
      static_cast<const uint32_t*>(d->tr),
      static_cast<const half*>(d->scales),
      static_cast<const uint64_t*>(d->off),
      static_cast<const int*>(d->bits),
      static_cast<const int*>(d->blocks),
      static_cast<const int*>(d->local),
      d->held,
      d->words,
  };
  char* const work = static_cast<char*>(d->scratch);
  auto* const plan = reinterpret_cast<SplitPlan*>(work);
  unsigned* const status = static_cast<unsigned*>(d->status);
  const int slots = d->rows * TOP < d->slots ? d->rows * TOP : d->slots;
  const int stride = slots - Bucket * TOP;
  const int pieces = d->rows * TOP <= slots ? 1 : (d->rows * TOP + stride - 1) / stride;
  int32_t err = honeypot::launch(
      __func__, split_plan, dim3(1), 1024,
      PlanArgs{static_cast<const int*>(d->ids), bank.local, bank.held, d->rows, slots, plan, status}, queue);
  if (err) return err;
  for (int p = 0; p < pieces; ++p) {
    err = honeypot::launch(
        __func__, split_inputs, dim3(Units * 8), 128,
        InputArgs{bank, plan, static_cast<const half*>(d->hidden), work, p}, queue);
    if (err) return err;
    err = honeypot::launch(
        __func__, split_strips<false>, dim3(Units * ON_UNIT), THREADS,
        StripArgs{bank, plan, work, status, p}, queue);
    if (err) return err;
    err = honeypot::launch(
        __func__, split_strips<true>, dim3(Units * ON_UNIT), THREADS,
        StripArgs{bank, plan, work, status, p}, queue);
    if (err) return err;
    err = honeypot::launch(
        __func__, split_join, dim3(Units * 8), 128,
        JoinArgs{bank, plan, static_cast<const float*>(d->gains), work, static_cast<half*>(d->output), p, d->add}, queue);
    if (err) return err;
  }
  return 0;
}
