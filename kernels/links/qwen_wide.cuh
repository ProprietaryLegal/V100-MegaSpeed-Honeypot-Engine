// SPDX-License-Identifier: Apache-2.0
// Wide one-card Qwen4 routed + shared experts and mixer for 1 to 64 rows (FP16 and twelve-bit dense weights).
// Reads each chosen expert's weights once for all rows of the round while preserving the exact
// reduction order and bit-for-bit results of links/qwen_moe.cuh and links/qwen_mixer.cuh (C = 1).
#pragma once
#include <math_constants.h>

#include "../common/nvfp4.cuh"
#include "../common/tensor.cuh"
#include "qwen_letters.cuh"
#include "qwen_moe.cuh"
#include "qwen_tiles.cuh"
#include "qwen_twelve.cuh"

namespace honeypot::qwen::wide {

using mixer::as;
constexpr int MaxRows = 64, MaxEights = MaxRows / Rows;  // 8 tiles of 8 rows
constexpr int Experts = 256, Picks = 8, MaxSlots = MaxRows * Picks;
constexpr int Middle = 512, Panel = 32, Line = Hidden / 8;
constexpr int Scored = Experts / 8, Downs = Hidden / Panel;
constexpr int UpPanels = Middle / Panel;                 // 16 panels of 32 columns
constexpr int UpTasks = UpPanels / 2;                    // 8 tasks of 64 columns per expert
constexpr int MixDowns = 64, MixCols = 128;              // mixer::Downs, mixer::Columns
constexpr int MixInner = 256, MixQuarters = 16;          // C = 1 mixer inner quarters
constexpr int MixUps = Hidden / 8;                       // 256 mixer up parts
constexpr int UpSmemBytes = 45056;
static_assert(MaxEights == 8 && MaxSlots == 512 && Scored == 32 && Downs == 64 && UpTasks == 8);

struct alignas(256) WidePlan {
  int num_experts;
  float gain[MaxRows];
  float g13_scale[Experts];
  float slot_weight[MaxSlots];
  uint16_t expert_offset[Experts + 2];  // 0..num_experts
  uint8_t expert_id[Experts];           // strictly ascending expert IDs
  uint8_t up_order[Experts];            // multi-tile experts first, then single-tile experts
  uint8_t slot_row[MaxSlots];           // strictly ascending row IDs per expert
};

struct alignas(256) MixScratch {
  float parts[MaxRows][4][MixDowns][64];     // 4,194,304 B (256 B contiguous per (row, s, number))
  float sq[MaxRows][MixDowns];               //    16,384 B (written once per (row, number))
  float gain[MaxRows][4][MixDowns];          //    65,536 B (written once per (row, s, number))
  half inner[MaxRows][MixInner];             //    32,768 B
  float size[MaxRows][mixer::Streams];       //     1,024 B
  float out_gain[MaxRows][mixer::Streams];   //     1,024 B
  uint8_t pad[4753408 - 4194304 - 16384 - 65536 - 32768 - 1024 - 1024];
};
static_assert(sizeof(MixScratch) == 4753408);

struct alignas(256) WideWork {
  half sums[MaxRows][Hidden];  // 262,144 B
  union {
    struct {
      WidePlan plan;
      float4 scores[MaxRows * Scored * 3]; // 98,304 B
      half middle[MaxSlots][Middle];       // 524,288 B
      half shared_mid[MaxRows][Middle];    // 65,536 B
    } moe;
    MixScratch mix;                        // 4,753,408 B
  };
};
static_assert(sizeof(WideWork) == 5015552);

template <class Loader>
struct ArgsT {
  int rows;
  half* hidden;
  const half* router;
  typename Loader::Source gate;
  typename Loader::Source up;
  const half* bypass;
  typename Loader::Source down;
  const uint2 *w13, *w2;
  const uint8_t *s13, *s2;
  const float *g13, *g2;
  WideWork* work;
  float* wide;
  float* gains;
  half* mixed;
  const half* mix_norm;
  typename Loader::Source mix_down;
  typename Loader::Source mix_up;
  const half* mix_block;
};

struct RoutedArgs {
  int rows;
  const half* hidden;
  const uint2* w13;
  const uint8_t* s13;
  const float *g13, *g2;
  WideWork* work;
};

struct MixInnerArgs {
  int rows;
  WideWork* work;
  const half* mix_block;
};

__device__ __forceinline__ half2 let_through_plain(float2 g, float2 u) {
  const auto passed = [](float g, float u) { return g / (1.f + expf(-g)) * u; };
  return __floats2half2_rn(passed(g.x, u.x), passed(g.y, u.y));
}

__device__ __forceinline__ int up_place(int row, int col) { return col ^ ((row & 1) * 4); }

__device__ __forceinline__ void store_tile_f(float (&dst)[Rows][Panel], const Tile& t, const Seat& seat) {
  const int c = up_place(seat.row, seat.column), d = up_place(seat.row, seat.column + 4);
  *reinterpret_cast<float2*>(&dst[seat.row][c]) = make_float2(t.v0, t.v1);
  *reinterpret_cast<float2*>(&dst[seat.row][d]) = make_float2(t.v4, t.v5);
  *reinterpret_cast<float2*>(&dst[seat.row + 2][c]) = make_float2(t.v2, t.v3);
  *reinterpret_cast<float2*>(&dst[seat.row + 2][d]) = make_float2(t.v6, t.v7);
}

__device__ __forceinline__ Tile load_tile_f(const float (&src)[Rows][Panel], const Seat& seat) {
  const int c = up_place(seat.row, seat.column), d = up_place(seat.row, seat.column + 4);
  const float2 a0 = *reinterpret_cast<const float2*>(&src[seat.row][c]);
  const float2 a1 = *reinterpret_cast<const float2*>(&src[seat.row][d]);
  const float2 b0 = *reinterpret_cast<const float2*>(&src[seat.row + 2][c]);
  const float2 b1 = *reinterpret_cast<const float2*>(&src[seat.row + 2][d]);
  return {a0.x, a0.y, b0.x, b0.y, a1.x, a1.y, b1.x, b1.y};
}

__device__ __forceinline__ void add_panel16(Tile& sum, uint4 x0, uint4 x1, uint2 codes, uint8_t scale) {
  const half2 by = plain_scale_pair(scale);
  eight(sum, x0, eight_of_panel(codes.x, by));
  eight(sum, x1, eight_of_panel(codes.y, by));
}

// ============================================================================
// Kernel 1: Router (blocks 0..31), Shared gate/up (blocks 32..63), Bypass (block 64).
// 65 blocks x 512 threads. Exact qwen_moe.cuh reduction orders.
// ============================================================================
template <class Loader>
__global__ void __launch_bounds__(512, 1) wide_route_shared(const __grid_constant__ ArgsT<Loader> a) {
  const int b = blockIdx.x;
  const int t = self(), lane = t & 31, warp = t >> 5;
  const int eights = (a.rows + Rows - 1) >> 3;

  __shared__ union {
    struct {
      Piece sums[64];
      float value[Rows][8], line[Rows][8];
      uint8_t place[Rows][8];
    } router;
    struct {
      Piece sums[2][8];
      uint4 wopen[2][8][4][32];  // 32,768 B (used by Twelve)
    } sh;
    float by_sums[16][Rows];
  } sm;

  if (b < Scored) {
    auto& in = sm.router;
    const int line = line_of(lane);
    const int piece = warp * 4 + (lane >> 2 & 3);
    const uint4* w = as<uint4>(a.router) + (b * 8 + line) * Line + piece * 4;
    uint4 u[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) u[i] = __ldcs(w + i);

    const uint4* const hx = as<uint4>(a.hidden);
#pragma unroll 1
    for (int e = 0; e < eights; ++e) {
      const int r_in = min(e * Rows + line, a.rows - 1);
      const uint4* const x = hx + r_in * Line + piece * 4;
      Tile sum;
      sum.clear();
#pragma unroll
      for (int i = 0; i < 4; ++i) eight(sum, __ldg(x + i), u[i]);
      put_piece(in.sums, piece, sum);
      __syncthreads();
      if (warp < Rows) {
        const int row = e * Rows + warp;
        if (row < a.rows) {
          const int own = lane & 7, part = lane >> 3;
          float total = 0.f;
#pragma unroll
          for (int i = 0; i < 16; ++i)
            total += reinterpret_cast<const float*>(&Turned(part * 16 + i).of(in.sums[part * 16 + i], warp, own / 2))[own % 2];
          total += __shfl_xor_sync(~0u, total, 8);
          total += __shfl_xor_sync(~0u, total, 16);
          if (lane >= 8) total = 0.f;
          const bool bad = __any_sync(~0u, !isfinite(total));
          if (lane < 8) in.value[warp][lane] = total;
          __syncwarp();
          if (lane < 8) {
            int above = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const float other = in.value[warp][j];
              above += other > total;
              above += other == total && j < lane;
            }
            if (bad) above = lane, total = CUDART_NAN_F;
            in.line[warp][above] = total;
            in.place[warp][above] = uint8_t(lane);
          }
          __syncwarp();
          float4* lists = a.work->moe.scores + row * Scored * 3;
          if (lane < 2) lists[lane * Scored + b] = reinterpret_cast<const float4*>(in.line[warp])[lane];
          if (lane == 2) *reinterpret_cast<uint2*>(lists + 2 * Scored + b) = *reinterpret_cast<const uint2*>(in.place[warp]);
        }
      }
      __syncthreads();
    }
    return;
  }

  if (b < Scored + 32) {
    auto& sums = sm.sh.sums;
    const int s = side();
    const int st = in_side(), slane = st & 31, sline = line_of(slane), swarp = st >> 5;
    const int column = (b - Scored) * 2 + s;
    const int piece = (swarp & 3) * 4 + (slane >> 2 & 3);
    const uint4* const hx = as<uint4>(a.hidden);

    Tile acc[MaxEights];
#pragma unroll
    for (int e = 0; e < MaxEights; ++e) acc[e].clear();

    const int x_base = piece * 16;
    if constexpr (!Loader::Scaled) {
      const uint4* const w = Loader::shared_up_ptr(swarp >= 4 ? a.up : a.gate, column, sline, piece);
#pragma unroll 1
      for (int first = 0; first < 16; ++first) {
        const uint4 ww = __ldcs(w + first);
        const int col_u4 = x_base + first;
#pragma unroll
        for (int e = 0; e < MaxEights; ++e) {
          if (e < eights) {
            const int r = min(e * Rows + sline, a.rows - 1);
            eight(acc[e], __ldg(hx + r * Line + col_u4), ww);
          }
        }
      }
    } else {
      const uint4* const w0 = Loader::shared_up_ptr(swarp >= 4 ? a.up : a.gate, column, swarp & 3, slane);
#pragma unroll 1
      for (int u = 0; u < 4; ++u) {
        const uint4* const wu = w0 + u * Loader::UnitWords;
        const uint4 wa = __ldcs(wu);
        const uint4 wb = __ldcs(wu + 32);
        const uint4 wc = __ldcs(wu + 64);
        sm.sh.wopen[s][swarp][0][slane] = twelve::open(wa.x, wa.y, wa.z);
        sm.sh.wopen[s][swarp][1][slane] = twelve::open(wa.w, wb.x, wb.y);
        sm.sh.wopen[s][swarp][2][slane] = twelve::open(wb.z, wb.w, wc.x);
        sm.sh.wopen[s][swarp][3][slane] = twelve::open(wc.y, wc.z, wc.w);
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
          const uint4 ww = sm.sh.wopen[s][swarp][j][slane];
          const int col_u4 = x_base + u * 4 + j;
#pragma unroll
          for (int e = 0; e < MaxEights; ++e) {
            if (e < eights) {
              const int r = min(e * Rows + sline, a.rows - 1);
              eight(acc[e], __ldg(hx + r * Line + col_u4), ww);
            }
          }
        }
      }
    }

#pragma unroll
    for (int e = 0; e < MaxEights; ++e) {
      if (e < eights) {
        add_groups(acc[e]);
        if (!(slane & 12)) put_group(sums[s][swarp], acc[e]);
        __syncthreads();
        if (swarp == 0) {
          const int row = slane >> 2, pair = slane & 3;
          const int gr = e * Rows + row;
          if (gr < a.rows) {
            float2 g{}, u{};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float2 p = sums[s][k][row][pair], q = sums[s][4 + k][row][pair];
              g.x += p.x, g.y += p.y, u.x += q.x, u.y += q.y;
            }
            if constexpr (Loader::Scaled) {
              const float gs = Loader::scale_of(a.gate), us = Loader::scale_of(a.up);
              g.x *= gs, g.y *= gs, u.x *= us, u.y *= us;
            }
            *reinterpret_cast<half2*>(a.work->moe.shared_mid[gr] + column * 8 + pair * 2) = let_through_plain(g, u);
          }
        }
        __syncthreads();
      }
    }
    return;
  }

  // Block 64: Bypass dot product for all rows, exact qwen_moe.cuh::Bypass<1> order.
  auto& by_sums = sm.by_sums;
  const int g = warp * 4 + (lane >> 3);
  const int r_in = lane & 7;
  uint4 of[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) of[i] = __ldcs(as<uint4>(a.bypass) + g + i * 64);

  const uint4* const hx = as<uint4>(a.hidden);
#pragma unroll 1
  for (int e = 0; e < eights; ++e) {
    const int row = min(e * Rows + r_in, a.rows - 1);
    float part = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 p = __ldg(hx + row * Line + g + i * 64), q = of[i];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 u = as_floats(reinterpret_cast<const unsigned*>(&p)[j]);
        const float2 v = as_floats(reinterpret_cast<const unsigned*>(&q)[j]);
        part = fmaf(u.x, v.x, part);
        part = fmaf(u.y, v.y, part);
      }
    }
    float sum = part + __shfl_xor_sync(~0u, part, 8);
    sum += __shfl_xor_sync(~0u, sum, 16);
    if (lane < Rows) by_sums[warp][lane] = sum;
    __syncthreads();
    if (warp == 0 && lane < Rows && e * Rows + lane < a.rows) {
      float all = 0.f;
#pragma unroll
      for (int k = 0; k < 16; ++k) all += by_sums[k][lane];
      a.work->moe.plan.gain[e * Rows + lane] = 1.f / (1.f + expf(-all));
    }
    __syncthreads();
  }
}

// ============================================================================
// Kernel 2: Plan (1 block x 512 threads).
// Exact qwen_moe.cuh::choose + weigh, builds compact WidePlan with ascending
// expert IDs, ascending row lists per expert, and multi-tile-first up_order.
// ============================================================================
__global__ void __launch_bounds__(512, 1) wide_plan(const __grid_constant__ RoutedArgs a) {
  __shared__ struct {
    float first[16][32];
    float few[16][8 * Picks];
    float best[16][Picks];
    float share[16][Picks];
    float down[Experts];
    uint8_t expert[16][8 * Picks];
    int who[16][Picks];
    unsigned long long mask[Experts];
    uint8_t row_expert[MaxRows][Picks];
    float row_weight[MaxRows][Picks];
    int w_chosen[8], w_cnt[8], w_multi[8];
    int w_chosen_off[8], w_cnt_off[8], w_multi_off[8];
    int total_multi;
  } sm;

  const int t = self(), lane = t & 31, warp = t >> 5;
  const float g13_val = t < Experts ? a.g13[t] * Undone : 0.f;
  const float g2_val = t < Experts ? a.g2[t] * Undone : 0.f;
  if (t < Experts) {
    sm.down[t] = g2_val;
    sm.mask[t] = 0ULL;
  }
  __syncthreads();

#pragma unroll 1
  for (int row = warp; row < a.rows; row += 16) {
    reinterpret_cast<float2*>(sm.few[warp])[lane] = make_float2(-CUDART_INF_F, -CUDART_INF_F);
    const float4* lists = a.work->moe.scores + row * Scored * 3 + lane;
    const float4 front = lists[0];
    const float4 back = lists[Scored];
    const uint2 place = *reinterpret_cast<const uint2*>(lists + 2 * Scored);
    const float value[8] = {front.x, front.y, front.z, front.w, back.x, back.y, back.z, back.w};
    sm.first[warp][lane] = value[0];
    const bool bad = __any_sync(~0u, !isfinite(value[0]));
    int lists_above = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float4 w = reinterpret_cast<const float4*>(sm.first[warp])[j];
      lists_above += (w.x > value[0]) + (w.y > value[0]) + ((w.z > value[0]) + (w.w > value[0]));
    }
    unsigned eighth = __ballot_sync(~0u, lists_above == Picks - 1);
    if (!eighth || __popc(__ballot_sync(~0u, lists_above < Picks)) != Picks) {
      lists_above = 0;
#pragma unroll 1
      for (int j = 0; j < 8; ++j) lists_above += moe::above(reinterpret_cast<const float4*>(sm.first[warp])[j], value[0], 4 * j, lane);
      eighth = __ballot_sync(~0u, lists_above == Picks - 1);
    }
    if (!bad) {
      const float least = __shfl_sync(~0u, value[0], __ffs(eighth) - 1);
      int own = 0, before = 0, many = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) own += int(value[i] >= least);
      own = lists_above < Picks ? own : 0;
#pragma unroll
      for (int bit = 0; bit < 4; ++bit) {
        const unsigned with = __ballot_sync(~0u, own >> bit & 1);
        before += __popc(with & ((1u << lane) - 1u)) << bit;
        many += __popc(with) << bit;
      }
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (i < own) {
          sm.few[warp][before + i] = value[i];
          sm.expert[warp][before + i] = uint8_t(lane * 8 + ((i < 4 ? place.x >> (i * 8) : place.y >> (i * 8 - 32)) & 7));
        }
      __syncwarp();
#pragma unroll 1
      for (int one = lane; one < many; one += 32) {
        const float v = sm.few[warp][one];
        const int e = sm.expert[warp][one];
        int p = 0;
#pragma unroll 1
        for (int from = 0; from < many; from += 16)
#pragma unroll
          for (int k = 0; k < 4; ++k) p += moe::above(reinterpret_cast<const float4*>(sm.few[warp] + from)[k], v, from + 4 * k, one);
        if (p < Picks) sm.best[warp][p] = v, sm.who[warp][p] = e;
      }
    } else if (lane < Picks) {
      sm.best[warp][lane] = CUDART_NAN_F, sm.who[warp][lane] = lane;
    }
    __syncwarp();
    if (lane < Picks) sm.share[warp][lane] = expf(sm.best[warp][lane] - sm.best[warp][0]);
    __syncwarp();
    if (lane < Picks) {
      float total = 0.f;
#pragma unroll
      for (int j = 0; j < Picks; ++j) total += sm.share[warp][j];
      const int e = sm.who[warp][lane];
      sm.row_expert[row][lane] = uint8_t(e);
      sm.row_weight[row][lane] = sm.share[warp][lane] / total * sm.down[e];
      atomicOr(&sm.mask[e], 1ULL << row);
    }
  }
  __syncthreads();

  unsigned long long m = 0ULL;
  int cnt = 0, chosen = 0, multi = 0;
  int ch_ex = 0, cnt_ex = 0, mul_ex = 0;
  if (t < Experts) {
    m = sm.mask[t];
    cnt = __popcll(m);
    chosen = cnt > 0 ? 1 : 0;
    multi = cnt > Rows ? 1 : 0;
    int ch_in = chosen, cnt_in = cnt, mul_in = multi;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a0 = __shfl_up_sync(~0u, ch_in, d);
      const int a1 = __shfl_up_sync(~0u, cnt_in, d);
      const int a2 = __shfl_up_sync(~0u, mul_in, d);
      if (lane >= d) ch_in += a0, cnt_in += a1, mul_in += a2;
    }
    ch_ex = ch_in - chosen;
    cnt_ex = cnt_in - cnt;
    mul_ex = mul_in - multi;
    if (lane == 31) sm.w_chosen[warp] = ch_in, sm.w_cnt[warp] = cnt_in, sm.w_multi[warp] = mul_in;
  }
  __syncthreads();

  if (t == 0) {
    int c0 = 0, c1 = 0, c2 = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      sm.w_chosen_off[w] = c0;
      sm.w_cnt_off[w] = c1;
      sm.w_multi_off[w] = c2;
      c0 += sm.w_chosen[w];
      c1 += sm.w_cnt[w];
      c2 += sm.w_multi[w];
    }
    sm.total_multi = c2;
    WidePlan& plan = a.work->moe.plan;
    plan.num_experts = c0;
    plan.expert_offset[c0] = uint16_t(c1);
  }
  __syncthreads();

  if (t < Experts && chosen) {
    WidePlan& plan = a.work->moe.plan;
    const int k = sm.w_chosen_off[warp] + ch_ex;
    const int off = sm.w_cnt_off[warp] + cnt_ex;
    const int m_before = sm.w_multi_off[warp] + mul_ex;
    plan.expert_id[k] = uint8_t(t);
    plan.g13_scale[k] = g13_val;
    plan.expert_offset[k] = uint16_t(off);
    plan.up_order[multi ? m_before : sm.total_multi + (k - m_before)] = uint8_t(k);

    int pos = off;
    unsigned long long rem = m;
    while (rem) {
      const int r = __ffsll(rem) - 1;
      rem &= rem - 1;
      float w = 0.f;
#pragma unroll
      for (int j = 0; j < Picks; ++j)
        if (sm.row_expert[r][j] == uint8_t(t)) w = sm.row_weight[r][j];
      plan.slot_row[pos] = uint8_t(r);
      plan.slot_weight[pos] = w;
      ++pos;
    }
  }
}

// ============================================================================
// Kernel 3: Routed Gate & Up (w13).
// Grid: dim3(8, 256), Block: 256 threads (8 warps), 2 blocks/SM.
// Multi-tile experts scheduled first so they overlap single-tile experts on SMs.
// ============================================================================
__global__ void __launch_bounds__(256, 2) wide_up(const __grid_constant__ RoutedArgs a) {
  const WidePlan& plan = a.work->moe.plan;
  const int by = blockIdx.y;
  if (by >= plan.num_experts) return;

  const int k_idx = plan.up_order[by];
  const int expert = plan.expert_id[k_idx];
  const int begin = plan.expert_offset[k_idx];
  const int count = plan.expert_offset[k_idx + 1] - begin;
  const int n_tiles = (count + Rows - 1) >> 3;

  const int t = self(), lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  const int task = blockIdx.x;                  // 0..7 -> panels 2*task, 2*task+1
  const int is_up = warp >> 2;                  // 0=gate, 1=up
  const int p_local = (warp >> 1) & 1;          // 0 or 1
  const int half_k = warp & 1;                  // 0=piece[2w], 1=piece[2w+1]
  const int panel_id = warp >> 1;               // 0..3 (0,1=gate; 2,3=up)
  const int panel = task * 2 + p_local;         // 0..15

  extern __shared__ uint4 up_room[];
  struct UpSmem {
    uint4 x[2][32][Rows];                  // 8,192 B
    float handoff[4][Rows][Panel];         // 4,096 B
    float acc[MaxEights][4][Rows][Panel];  // 32,768 B (used when n_tiles > 1)
  };
  static_assert(sizeof(UpSmem) == UpSmemBytes);
  auto& sm = *reinterpret_cast<UpSmem*>(up_room);

  constexpr int Matrix = Middle * (Hidden / 16);
  const int w_base = (2 * expert + is_up) * Matrix + panel * (Hidden / 16) * 32 + half_k * 8 * 32 + lane;
  const uint2* const w_codes = a.w13 + w_base;
  const uint8_t* const w_scales = a.s13 + w_base;
  const uint4* const hx = as<uint4>(a.hidden);

  const int load_r = t >> 5;
  const int load_k = t & 31;
  const int load_r_swiz = load_r ^ (load_k & 7);

  if (n_tiles == 1) {
    const int gr = plan.slot_row[begin + min(load_r, count - 1)];
    const uint4* const row_x = hx + gr * Line;

    sm.x[0][load_k][load_r_swiz] = __ldg(row_x + load_k);
    uint2 hc0 = __ldcs(w_codes + 0 * 32), hc1 = __ldcs(w_codes + 1 * 32);
    uint8_t hs0 = __ldcs(w_scales + 0 * 32), hs1 = __ldcs(w_scales + 1 * 32);
    __syncthreads();

    Tile acc;
    acc.clear();
    const int k_off = half_k * 16;

#pragma unroll 1
    for (int w = 0; w < 8; ++w) {
      const int cur = w & 1;
      const int nxt = cur ^ 1;
      Tile piece;
      piece.clear();
      const int w_off = w * 16 * 32;
#pragma unroll 1
      for (int i = 0; i < 8; i += 2) {
        const uint2 c0 = hc0, c1 = hc1;
        const uint8_t s0 = hs0, s1 = hs1;
        if (i + 2 < 8) {
          hc0 = __ldcs(w_codes + w_off + (i + 2) * 32);
          hs0 = __ldcs(w_scales + w_off + (i + 2) * 32);
          hc1 = __ldcs(w_codes + w_off + (i + 3) * 32);
          hs1 = __ldcs(w_scales + w_off + (i + 3) * 32);
        } else if (w + 1 < 8) {
          const int nw_off = (w + 1) * 16 * 32;
          hc0 = __ldcs(w_codes + nw_off + 0 * 32);
          hs0 = __ldcs(w_scales + nw_off + 0 * 32);
          hc1 = __ldcs(w_codes + nw_off + 1 * 32);
          hs1 = __ldcs(w_scales + nw_off + 1 * 32);
        }
        const int k0 = k_off + 2 * i;
        add_panel16(piece, sm.x[cur][k0][seat.line ^ (k0 & 7)], sm.x[cur][k0 + 1][seat.line ^ ((k0 + 1) & 7)], c0, s0);
        add_panel16(piece, sm.x[cur][k0 + 2][seat.line ^ ((k0 + 2) & 7)], sm.x[cur][k0 + 3][seat.line ^ ((k0 + 3) & 7)], c1, s1);
      }

      if (half_k == 1) store_tile_f(sm.handoff[panel_id], piece, seat);
      if (w + 1 < 8) sm.x[nxt][load_k][load_r_swiz] = __ldg(row_x + (w + 1) * 32 + load_k);
      __syncthreads();
      if (half_k == 0) {
        const Tile p1 = load_tile_f(sm.handoff[panel_id], seat);
        piece.add(p1);
        acc.add(piece);
      }
      if (w + 1 < 8) __syncthreads();
    }

    if (half_k == 0 && is_up == 0) store_tile_f(sm.handoff[p_local], acc, seat);
    __syncthreads();

    if (half_k == 0 && is_up == 1) {
      const Tile g_tile = load_tile_f(sm.handoff[p_local], seat);
      const float scale = plan.g13_scale[k_idx];
      const auto emit_row = [&](int local_r, float g0, float g1, float g4, float g5, float u0, float u1, float u4, float u5) {
        if (local_r >= count) return;
        half* dst = a.work->moe.middle[begin + local_r] + panel * Panel + seat.column;
        *reinterpret_cast<half2*>(dst) = let_through_plain(make_float2(g0 * scale, g1 * scale), make_float2(u0 * scale, u1 * scale));
        *reinterpret_cast<half2*>(dst + 4) = let_through_plain(make_float2(g4 * scale, g5 * scale), make_float2(u4 * scale, u5 * scale));
      };
      emit_row(seat.row, g_tile.v0, g_tile.v1, g_tile.v4, g_tile.v5, acc.v0, acc.v1, acc.v4, acc.v5);
      emit_row(seat.row + 2, g_tile.v2, g_tile.v3, g_tile.v6, g_tile.v7, acc.v2, acc.v3, acc.v6, acc.v7);
    }
    return;
  }

  if (half_k == 0) {
    Tile zero;
    zero.clear();
#pragma unroll 1
    for (int ti = 0; ti < n_tiles; ++ti) store_tile_f(sm.acc[ti][panel_id], zero, seat);
  }
  __syncthreads();

#pragma unroll 1
  for (int w = 0; w < 8; ++w) {
    const int w_off = w * 16 * 32;
    const uint2 c0 = __ldcs(w_codes + w_off + 0 * 32);
    const uint2 c1 = __ldcs(w_codes + w_off + 1 * 32);
    const uint2 c2 = __ldcs(w_codes + w_off + 2 * 32);
    const uint2 c3 = __ldcs(w_codes + w_off + 3 * 32);
    const uint2 c4 = __ldcs(w_codes + w_off + 4 * 32);
    const uint2 c5 = __ldcs(w_codes + w_off + 5 * 32);
    const uint2 c6 = __ldcs(w_codes + w_off + 6 * 32);
    const uint2 c7 = __ldcs(w_codes + w_off + 7 * 32);
    const uint32_t s_lo = uint32_t(__ldcs(w_scales + w_off + 0 * 32)) | (uint32_t(__ldcs(w_scales + w_off + 1 * 32)) << 8) |
                          (uint32_t(__ldcs(w_scales + w_off + 2 * 32)) << 16) | (uint32_t(__ldcs(w_scales + w_off + 3 * 32)) << 24);
    const uint32_t s_hi = uint32_t(__ldcs(w_scales + w_off + 4 * 32)) | (uint32_t(__ldcs(w_scales + w_off + 5 * 32)) << 8) |
                          (uint32_t(__ldcs(w_scales + w_off + 6 * 32)) << 16) | (uint32_t(__ldcs(w_scales + w_off + 7 * 32)) << 24);

    {
      const int lr = self() >> 5, lk = self() & 31;
      const int gr = plan.slot_row[begin + min(lr, count - 1)];
      sm.x[0][lk][lr ^ (lk & 7)] = __ldg(hx + gr * Line + w * 32 + lk);
    }
    __syncthreads();

#pragma unroll 1
    for (int ti = 0; ti < n_tiles; ++ti) {
      const int cur = ti & 1;
      const int nxt = cur ^ 1;
      const int sline = line_of(self() & 31);
      const int ko = ((self() >> 5) & 1) * 16;

      Tile piece;
      piece.clear();
      const auto step = [&](int i, uint2 codes, uint8_t scale) {
        const int k0 = ko + 2 * i;
        add_panel16(piece, sm.x[cur][k0][sline ^ (k0 & 7)], sm.x[cur][k0 + 1][sline ^ ((k0 + 1) & 7)], codes, scale);
      };
      step(0, c0, uint8_t(s_lo));
      step(1, c1, uint8_t(s_lo >> 8));
      step(2, c2, uint8_t(s_lo >> 16));
      step(3, c3, uint8_t(s_lo >> 24));
      step(4, c4, uint8_t(s_hi));
      step(5, c5, uint8_t(s_hi >> 8));
      step(6, c6, uint8_t(s_hi >> 16));
      step(7, c7, uint8_t(s_hi >> 24));

      const int pid = self() >> 6;
      const Seat s_here(self() & 31);
      if ((self() >> 5) & 1) store_tile_f(sm.handoff[pid], piece, s_here);
      if (ti + 1 < n_tiles) {
        const int lr = self() >> 5, lk = self() & 31;
        const int gr = plan.slot_row[begin + min((ti + 1) * Rows + lr, count - 1)];
        sm.x[nxt][lk][lr ^ (lk & 7)] = __ldg(hx + gr * Line + w * 32 + lk);
      }
      __syncthreads();
      if (!((self() >> 5) & 1)) {
        piece.add(load_tile_f(sm.handoff[pid], s_here));
        Tile cur_acc = load_tile_f(sm.acc[ti][pid], s_here);
        cur_acc.add(piece);
        store_tile_f(sm.acc[ti][pid], cur_acc, s_here);
      }
      __syncthreads();
    }
  }

  if (half_k == 0 && is_up == 1) {
    const float scale = plan.g13_scale[k_idx];
#pragma unroll 1
    for (int ti = 0; ti < n_tiles; ++ti) {
      const Tile g_tile = load_tile_f(sm.acc[ti][p_local], seat);
      const Tile u_tile = load_tile_f(sm.acc[ti][2 + p_local], seat);
      const auto emit_row = [&](int local_r, float g0, float g1, float g4, float g5, float u0, float u1, float u4, float u5) {
        if (local_r >= count) return;
        half* dst = a.work->moe.middle[begin + local_r] + panel * Panel + seat.column;
        *reinterpret_cast<half2*>(dst) = let_through_plain(make_float2(g0 * scale, g1 * scale), make_float2(u0 * scale, u1 * scale));
        *reinterpret_cast<half2*>(dst + 4) = let_through_plain(make_float2(g4 * scale, g5 * scale), make_float2(u4 * scale, u5 * scale));
      };
      emit_row(ti * Rows + seat.row, g_tile.v0, g_tile.v1, g_tile.v4, g_tile.v5, u_tile.v0, u_tile.v1, u_tile.v4, u_tile.v5);
      emit_row(ti * Rows + seat.row + 2, g_tile.v2, g_tile.v3, g_tile.v6, g_tile.v7, u_tile.v2, u_tile.v3, u_tile.v6, u_tile.v7);
    }
  }
}

// ============================================================================
// Kernel 4: Routed Down (w2) + Shared Down (down) -> work->sums[rows][2048].
// Grid: 64 blocks (1 per 32-col panel), Block: 512 threads (16 warps).
// Sum over chosen experts stays in SMEM (8 KB) and is accumulated in strictly
// ascending expert_id order. Exact qwen_moe.cuh::routed + add_shared bits!
// ============================================================================
template <class Loader>
__global__ void __launch_bounds__(512, 1) wide_down(const __grid_constant__ ArgsT<Loader> a) {
  const int panel = blockIdx.x;
  const int t = self(), lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  const WidePlan& plan = a.work->moe.plan;
  const int num_experts = plan.num_experts;
  const int turns = (num_experts + 15) >> 4;
  const int eights = (a.rows + Rows - 1) >> 3;

  __shared__ struct {
    float sum[MaxRows][Panel];         // 8,192 B
    moe::Tiles tiles;                  // 16,384 B
    unsigned long long row_mask[16];   // 128 B
    uint8_t row_pos[16][MaxRows];      // 1,024 B
    int warp_tiles[16];                // 64 B
  } sm;

#pragma unroll 1
  for (int r = warp; r < a.rows; r += 16) sm.sum[r][lane] = 0.f;
  __syncthreads();

  constexpr int DownSteps = Middle / 16;  // 32 steps

  const auto flush_tiles = [&](int total_slots) {
    __syncthreads();
#pragma unroll 1
    for (int r = warp; r < a.rows; r += 16) {
      float s = sm.sum[r][lane];
      const unsigned long long bit = 1ULL << r;
      for (int slot = 0; slot < total_slots; ++slot) {
        if (sm.row_mask[slot] & bit) {
          const int lr = sm.row_pos[slot][r];
          s += sm.tiles[slot][lr][moe::place(lr, lane)];
        }
      }
      sm.sum[r][lane] = s;
    }
    __syncthreads();
  };

  const auto put_scaled_tile = [&](int slot_idx, const Tile& tile, int begin, int count, int tile_base) {
    const int r0 = tile_base + seat.row;
    const int r2 = tile_base + seat.row + 2;
    const float w0 = r0 < count ? plan.slot_weight[begin + r0] : 0.f;
    const float w2 = r2 < count ? plan.slot_weight[begin + r2] : 0.f;
    Tile scaled = tile;
    if (r0 >= count) scaled.v0 = scaled.v1 = scaled.v4 = scaled.v5 = 0.f;
    if (r2 >= count) scaled.v2 = scaled.v3 = scaled.v6 = scaled.v7 = 0.f;
    moe::put(sm.tiles, slot_idx, scaled, w0, w2);
    if (lane == 0) {
      unsigned long long m = 0ULL;
      const int lim = min(Rows, count - tile_base);
      for (int i = 0; i < lim; ++i) {
        const int gr = plan.slot_row[begin + tile_base + i];
        m |= 1ULL << gr;
        sm.row_pos[slot_idx][gr] = uint8_t(i);
      }
      sm.row_mask[slot_idx] = m;
    }
  };

#pragma unroll 1
  for (int turn = 0; turn < turns; ++turn) {
    const int e_idx = turn * 16 + warp;
    const bool has = e_idx < num_experts;
    int begin = 0, count = 0, n_tiles = 0;
    const uint2* wc = nullptr;
    const uint8_t* ws = nullptr;
    if (has) {
      const int expert = plan.expert_id[e_idx];
      begin = plan.expert_offset[e_idx];
      count = plan.expert_offset[e_idx + 1] - begin;
      n_tiles = (count + Rows - 1) >> 3;
      const int from = (expert * Downs + panel) * DownSteps * 32 + lane;
      wc = a.w2 + from;
      ws = a.s2 + from;
    }
    if (lane == 0) sm.warp_tiles[warp] = n_tiles;

    constexpr int BatchT = 2;
    Tile acc0, acc1;
    acc0.clear();
    acc1.clear();

    const auto compute_chunk = [&](int tile_start, int chunk_tiles) {
      acc0.clear();
      acc1.clear();
      if (chunk_tiles == 1) {
        constexpr int Window = 4;
        uint2 hc[Window];
        uint8_t hs[Window];
#pragma unroll
        for (int i = 0; i < Window; ++i) {
          hc[i] = __ldcs(wc + i * 32);
          hs[i] = __ldcs(ws + i * 32);
        }
        const uint4* const mid0 = as<uint4>(a.work->moe.middle[begin + min(tile_start * Rows + seat.line, count - 1)]);
#pragma unroll 1
        for (int kb = 0; kb < DownSteps; kb += Window) {
#pragma unroll
          for (int i = 0; i < Window; ++i) {
            const int k = kb + i;
            const uint2 c = hc[i];
            const uint8_t s = hs[i];
            if (kb + Window < DownSteps) {
              hc[i] = __ldcs(wc + (k + Window) * 32);
              hs[i] = __ldcs(ws + (k + Window) * 32);
            }
            add_panel16(acc0, __ldg(mid0 + 2 * k), __ldg(mid0 + 2 * k + 1), c, s);
          }
        }
      } else {
        uint2 hc0 = __ldcs(wc + 0 * 32), hc1 = __ldcs(wc + 1 * 32);
        uint8_t hs0 = __ldcs(ws + 0 * 32), hs1 = __ldcs(ws + 1 * 32);
        const uint4* const mid0 = as<uint4>(a.work->moe.middle[begin + min((tile_start + 0) * Rows + seat.line, count - 1)]);
        const uint4* const mid1 = as<uint4>(a.work->moe.middle[begin + min((tile_start + 1) * Rows + seat.line, count - 1)]);
#pragma unroll 1
        for (int kb = 0; kb < DownSteps; kb += 2) {
          const uint2 c0 = hc0, c1 = hc1;
          const uint8_t s0 = hs0, s1 = hs1;
          if (kb + 2 < DownSteps) {
            hc0 = __ldcs(wc + (kb + 2) * 32);
            hs0 = __ldcs(ws + (kb + 2) * 32);
            hc1 = __ldcs(wc + (kb + 3) * 32);
            hs1 = __ldcs(ws + (kb + 3) * 32);
          }
          const half2 by0 = plain_scale_pair(s0);
          const uint4 w0a = eight_of_panel(c0.x, by0), w0b = eight_of_panel(c0.y, by0);
          eight(acc0, __ldg(mid0 + 2 * kb), w0a);
          eight(acc0, __ldg(mid0 + 2 * kb + 1), w0b);
          eight(acc1, __ldg(mid1 + 2 * kb), w0a);
          eight(acc1, __ldg(mid1 + 2 * kb + 1), w0b);
          const half2 by1 = plain_scale_pair(s1);
          const uint4 w1a = eight_of_panel(c1.x, by1), w1b = eight_of_panel(c1.y, by1);
          eight(acc0, __ldg(mid0 + 2 * kb + 2), w1a);
          eight(acc0, __ldg(mid0 + 2 * kb + 3), w1b);
          eight(acc1, __ldg(mid1 + 2 * kb + 2), w1a);
          eight(acc1, __ldg(mid1 + 2 * kb + 3), w1b);
        }
      }
    };

    const int first_tiles = min(n_tiles, BatchT);
    if (has) compute_chunk(0, first_tiles);

    __syncthreads();
    int w_start = 0;
    while (w_start < 16) {
      int batch_tiles = 0;
      int w_end = w_start;
      int my_slot = -1;
      bool any_more = false;
      while (w_end < 16) {
        const int wt = sm.warp_tiles[w_end];
        if (batch_tiles > 0 && batch_tiles + wt > 16) break;
        if (w_end == warp) my_slot = batch_tiles;
        if (wt > BatchT) any_more = true;
        batch_tiles += wt;
        ++w_end;
      }
      if (batch_tiles == 0) break;
      if (my_slot >= 0 && first_tiles > 0) {
        put_scaled_tile(my_slot + 0, acc0, begin, count, 0 * Rows);
        if (first_tiles > 1) put_scaled_tile(my_slot + 1, acc1, begin, count, 1 * Rows);
      }
      if (any_more && my_slot >= 0 && n_tiles > BatchT) {
#pragma unroll 1
        for (int tb = BatchT; tb < n_tiles; tb += BatchT) {
          const int ct = min(BatchT, n_tiles - tb);
          compute_chunk(tb, ct);
          put_scaled_tile(my_slot + tb + 0, acc0, begin, count, (tb + 0) * Rows);
          if (ct > 1) put_scaled_tile(my_slot + tb + 1, acc1, begin, count, (tb + 1) * Rows);
        }
      }
      flush_tiles(batch_tiles);
      w_start = w_end;
    }
  }

  // Shared expert down: exact qwen_moe.cuh::add_shared order.
  const int line = line_of(lane);
  uint4 sw[4];
  if constexpr (!Loader::Scaled) {
    const uint4* const w_base = Loader::shared_down_ptr(a.down, panel, lane >> 2 & 3, line, warp, 0);
#pragma unroll
    for (int s = 0; s < 4; ++s) sw[s] = __ldcs(w_base + s * 16);
  } else {
    typename Loader::ProjectHeld held;
    Loader::load_unit(held, Loader::shared_down_ptr(a.down, panel, warp, lane));
#pragma unroll
    for (int s = 0; s < 4; ++s) sw[s] = Loader::open_step(held, s);
  }

  half* const out_sums = Loader::present(a.mix_down) ? &a.work->sums[0][0] : (a.mixed ? a.mixed : a.hidden);
  const float dscale = Loader::scale_of(a.down);

#pragma unroll 1
  for (int e = 0; e < eights; ++e) {
    const int gr_in = min(e * Rows + line, a.rows - 1);
    const uint4* const x_ptr = as<uint4>(a.work->moe.shared_mid[gr_in]) + warp;
    Tile st;
    st.clear();
#pragma unroll
    for (int s = 0; s < 4; ++s) eight(st, __ldg(x_ptr + s * 16), sw[s]);

    const int r0 = min(e * Rows + seat.row, a.rows - 1);
    const int r2 = min(e * Rows + seat.row + 2, a.rows - 1);
    const float g0 = Loader::Scaled ? plan.gain[r0] * dscale : plan.gain[r0];
    const float g2 = Loader::Scaled ? plan.gain[r2] * dscale : plan.gain[r2];
    moe::put(sm.tiles, warp, st, g0, g2);
    __syncthreads();
    if (warp < Rows) {
      const int row = e * Rows + warp;
      if (row < a.rows) {
        const float others = moe::add_to<16>(0.f, sm.tiles, 0, warp);
        out_sums[row * Hidden + panel * Panel + lane] = __float2half_rn(sm.sum[row][lane] + others);
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// Kernels 5..7: Fast Coalesced Wide Mixer (C = 1, 1..64 rows, Half or Twelve).
// Exact qwen_mixer.cuh (down, inner, up) math, coalesced parts[row][s][number][64],
// compact sq/gain (80 KB vs 524 KB), 256-blk inner, 2-eight batched barriers.
// ============================================================================
template <class Loader>
__global__ void __launch_bounds__(256, 2) wide_mix_down(const __grid_constant__ ArgsT<Loader> a) {
  const int number = blockIdx.x;
  const int t = self(), lane = t & 31, warp = t >> 5;
  const int stream = number / 16, first = (number % 16) * MixCols, at = stream * Hidden + first;
  const Seat seat(lane);
  const int eights = (a.rows + Rows - 1) >> 3;

  __shared__ struct {
    Piece sums[2][32];
    uint4 in[MaxRows][MixCols / 8];  // 16,384 B
    float back[MaxRows];
  } sm;

  const auto w_of = [&](int s) { return Loader::template down_ptr<1>(a.mix_down, 0, s, warp, lane, seat, at, number); };
  typename Loader::ProjectHeld held;
  Loader::load_unit(held, w_of(0));

  const uint2 norm = as<uint2>(a.mix_norm + at)[lane];
  const float2 np = as_floats(norm.x), nq = as_floats(norm.y);
  const float4 lift = make_float4(np.x + 1.f, np.y + 1.f, nq.x + 1.f, nq.y + 1.f);
  const auto inject_of = [&](int s) {
    return a.mix_block ? as<uint2>(a.mix_block + size_t(s) * (mixer::Streams * Hidden) + at)[lane] : uint2{};
  };
  const auto unpack4 = [](uint2 g) {
    const float2 p = as_floats(g.x), q = as_floats(g.y);
    return make_float4(p.x, p.y, q.x, q.y);
  };
  float4 into = unpack4(inject_of(0));

  MixScratch& mx = a.work->mix;
#pragma unroll 1
  for (int e = 0; e < eights; ++e) {
    const int row = e * Rows + warp;
    if (row < a.rows) {
      float4* const wide_ptr = reinterpret_cast<float4*>(a.wide + (row * mixer::Streams + stream) * Hidden + first) + lane;
      float4 v = __ldcg(wide_ptr);
      const float by = a.gains[row * mixer::Streams + stream];
      const uint2 got = *as<uint2>(&a.work->sums[row][first + 4 * lane]);
      const float2 front = as_floats(got.x), rest = as_floats(got.y);
      v = make_float4(fmaf(by, front.x, v.x), fmaf(by, front.y, v.y), fmaf(by, rest.x, v.z), fmaf(by, rest.y, v.w));
      *wide_ptr = v;
      const float sq = warp_sum(dot(v, v));
      const int power = (int(__float_as_uint(sq) >> 23) - 127 - 7) >> 1;
      const float near = __uint_as_float(unsigned(127 - power) << 23);
      const float back = __uint_as_float(unsigned(127 + power) << 23);
      const half2 x = __floats2half2_rn(v.x * near * lift.x, v.y * near * lift.y);
      const half2 y = __floats2half2_rn(v.z * near * lift.z, v.w * near * lift.w);
      *(reinterpret_cast<uint2*>(sm.in[row] + turned_place(lane / 2, warp)) + (lane & 1)) = make_uint2(as_bits(x), as_bits(y));
      if (lane == 0) sm.back[row] = back, mx.sq[row][number] = sq;
    }
  }
  __syncthreads();

#pragma unroll 1
  for (int s = 0; s < 4; ++s) {
    if (s > 0) into = unpack4(inject_of(s));
    uint4 weights[4];
    if constexpr (!Loader::Scaled) {
#pragma unroll
      for (int i = 0; i < 4; ++i) weights[i] = held.v[i];
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) weights[i] = Loader::open_step(held, i);
    }
    if (s + 1 < 4) Loader::load_unit(held, w_of(s + 1));

#pragma unroll 1
    for (int eb = 0; eb < eights; eb += 2) {
      const int cnt = min(2, eights - eb);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        if (k < cnt) {
          const int e = eb + k;
          const int row = e * Rows + warp;
          if (row < a.rows) {
            const uint2 xy = *(reinterpret_cast<const uint2*>(sm.in[row] + turned_place(lane / 2, warp)) + (lane & 1));
            const float2 p = as_floats(xy.x), q = as_floats(xy.y);
            const float gain_e = warp_sum(dot(make_float4(p.x, p.y, q.x, q.y), into)) * sm.back[row];
            if (lane == 0) mx.gain[row][s][number] = gain_e;
          }
          const int r_in = min(e * Rows + seat.line, a.rows - 1);
          const Fourths f(sm.in[r_in], seat.line, seat.group);
          Tile sum;
          sum.clear();
#pragma unroll
          for (int i = 0; i < 4; ++i) eight(sum, f[i], weights[i]);
          put_piece(sm.sums[k], warp * 4 + seat.group, sum);
        }
      }
      __syncthreads();
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        if (k < cnt) {
          const int row = (eb + k) * Rows + warp;
          if (row < a.rows) {
            const float2 y = all_of<4>(sm.sums[k], (lane >> 2) * 4, warp, lane & 3);
            const float sb = Loader::Scaled ? sm.back[row] * Loader::scale_of(a.mix_down) : sm.back[row];
            reinterpret_cast<float2*>(mx.parts[row][s][number])[lane] = make_float2(y.x * sb, y.y * sb);
          }
        }
      }
      __syncthreads();
    }
  }
}

__global__ void __launch_bounds__(256, 2) wide_mix_inner(const __grid_constant__ MixInnerArgs a) {
  const int s = blockIdx.x, row = blockIdx.y;
  const int t = self();

  __shared__ struct {
    float parts[mixer::Streams][16][68];
    float sq[mixer::Streams][16];
    float gain[mixer::Streams][16];
    float sums[64][mixer::Streams];
    float size[mixer::Streams];
    float gain_sum[mixer::Streams];
  } sm;

  MixScratch& mx = a.work->mix;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int idx = m * 256 + t;
    const int num = idx >> 4, col4 = idx & 15;
    const float4 v = reinterpret_cast<const float4*>(mx.parts[row][s][num])[col4];
    float* const dst = sm.parts[num >> 4][num & 15] + col4 * 4;
    dst[0] = v.x, dst[1] = v.y, dst[2] = v.z, dst[3] = v.w;
  }
  if (t < MixDowns) {
    sm.sq[t >> 4][t & 15] = mx.sq[row][t];
    sm.gain[t >> 4][t & 15] = mx.gain[row][s][t];
  }
  __syncthreads();

  {
    const int stream = t >> 6, col = t & 63;
    float2 v[16]{};
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i].x = sm.parts[stream][i][col];
    sm.sums[col][stream] = mixer::tree(v, [](float2 f) { return f.x; });
  }
  if (t < mixer::Streams) {
    float2 v[16]{};
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = make_float2(sm.sq[t][i], sm.gain[t][i]);
    sm.size[t] = rsqrtf(mixer::tree(v, [](float2 f) { return f.x; }) / Hidden + 1e-6f);
    sm.gain_sum[t] = mixer::tree(v, [](float2 f) { return f.y; });
  }
  __syncthreads();

  if (t < 64) {
    const float4 size = *reinterpret_cast<const float4*>(sm.size);
    const float4 of = *reinterpret_cast<const float4*>(sm.sums[t]);
    const float y = .25f * fmaf(size.w, of.w, fmaf(size.z, of.z, fmaf(size.y, of.y, fmaf(size.x, of.x, 0.f))));
    mx.inner[row][s * 64 + t] = __float2half_rn(y / (1.f + expf(-y)));
    if (s == 0 && t < mixer::Streams) mx.size[row][t] = sm.size[t];
    if (a.mix_block && t == 0) {
      const float4 gs = *reinterpret_cast<const float4*>(sm.gain_sum);
      mx.out_gain[row][s] = fmaf(size.w, gs.w, fmaf(size.z, gs.z, fmaf(size.y, gs.y, fmaf(size.x, gs.x, 0.f))));
    }
  }
}

template <class Loader>
__global__ void __launch_bounds__(256, 2) wide_mix_up(const __grid_constant__ ArgsT<Loader> a) {
  const int number = blockIdx.x, first = number * 8;
  const int t = self(), lane = t & 31, warp = t >> 5;
  const Seat seat(lane);
  const int eights = (a.rows + Rows - 1) >> 3;

  __shared__ struct {
    Piece sums[2][32];
    uint4 inner[2][Rows][MixInner / 8];
    half hidden[2][Rows][8];
  } sm;

  const uint4* const w = Loader::up_ptr(a.mix_up, first, warp, lane, seat);
  uint4 weights[4];
  if constexpr (!Loader::Scaled) {
#pragma unroll
    for (int i = 0; i < 4; ++i) weights[i] = __ldcs(w + 4 * i);
  } else {
    typename Loader::ProjectHeld held;
    Loader::load_unit(held, w);
#pragma unroll
    for (int i = 0; i < 4; ++i) weights[i] = Loader::open_step(held, i);
  }

  const int stream = lane >> 3, channel = lane & 7;
  const float norm_lift = 1.f + __half2float(a.mix_norm[stream * Hidden + first + channel]);
  MixScratch& mx = a.work->mix;
  half* const out_hidden = a.mixed ? a.mixed : a.hidden;

#pragma unroll 1
  for (int eb = 0; eb < eights; eb += 2) {
    const int cnt = min(2, eights - eb);
    float own[2]{0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (k < cnt) {
        const int row = (eb + k) * Rows + warp;
        if (row < a.rows) {
          sm.inner[k][warp][turned_place(lane, warp)] = as<uint4>(mx.inner[row])[lane];
          own[k] = __ldcg(&a.wide[(row * mixer::Streams + stream) * Hidden + first + channel]) * norm_lift * mx.size[row][stream];
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (k < cnt) {
        const int e = eb + k;
        const int r_in = min(seat.line, a.rows - 1 - e * Rows);
        const Fourths f(sm.inner[k][r_in] + (warp & 1) * (MixInner / 16), r_in, seat.group);
        Tile sum;
        sum.clear();
#pragma unroll
        for (int i = 0; i < 4; ++i) eight(sum, f[i], weights[i]);
        put_piece(sm.sums[k], warp * 4 + seat.group, sum);
      }
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (k < cnt) {
        const int row = (eb + k) * Rows + warp;
        if (row < a.rows) {
          const float2 pair = all_of<8>(sm.sums[k], stream * 8, warp, channel >> 1);
          float g = channel & 1 ? pair.y : pair.x;
          if constexpr (Loader::Scaled) g *= Loader::scale_of(a.mix_up);
          float v = own[k] / (1.f + expf(-g));
          v += __shfl_xor_sync(~0u, v, 8);
          v += __shfl_xor_sync(~0u, v, 16);
          if (lane < 8) sm.hidden[k][warp][channel] = __float2half_rn(.25f * v);
        }
      }
    }
    __syncthreads();

    if (warp == 0 && lane < cnt * Rows) {
      const int k = lane >> 3, rl = lane & 7;
      const int gr = (eb + k) * Rows + rl;
      if (gr < a.rows) *reinterpret_cast<uint4*>(out_hidden + gr * Hidden + first) = *reinterpret_cast<const uint4*>(sm.hidden[k][rl]);
    }
    if (number == 0 && warp == 0) {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        if (k < cnt) {
          const int gr = (eb + k) * Rows + (lane >> 2);
          const int st = lane & 3;
          if (gr < a.rows) a.gains[gr * mixer::Streams + st] = a.mix_block ? 2.f / (1.f + expf(-.25f * mx.out_gain[gr][st])) : 0.f;
        }
      }
    }
    __syncthreads();
  }
}

struct PostArgs {
  int rows;
  const half* sums;
  PostT<1>* post;
};

__global__ void __launch_bounds__(256, 2) post_sums_one(const __grid_constant__ PostArgs a) {
  const unsigned page = look(&a.post->page);
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int total = a.rows * (Hidden / 8);
  if (idx >= total) return;
  const int row = idx / (Hidden / 8);
  const int col8 = idx % (Hidden / 8);
  const int panel = col8 >> 2;
  const int place = (col8 & 3) * 8;
  const uint4 v = as<uint4>(a.sums)[idx];
  tell(a.post->pages[page].from[0].sums[panel][row] + place, shown(v));
}

}  // namespace honeypot::qwen::wide
