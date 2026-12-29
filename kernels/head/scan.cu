// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// From 1CatRT 651a55f5cd, csrc/sm70/kernels/gemm/fp8_lm_head.cu and
// fp8_gemm_common.cuh. The partial scores belong to this call. Padded
// vocabulary rows can neither enter the shortlist nor win a tie.
#include "../common/door.hpp"
#include "../include/head_doors.h"
#include <cuda_fp16.h>

namespace {
#define FP16_MMA_8N8K4(C, A0, A1, B0, B1)                           \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))


constexpr int kQpn8LmGridX = 320;
struct Picks {
  float val[kQpn8LmGridX][8];
  int32_t id[kQpn8LmGridX][8];
  float val2[kQpn8LmGridX][8];
  int32_t id2[kQpn8LmGridX][8];
  float val3[kQpn8LmGridX][8];
  int32_t id3[kQpn8LmGridX][8];
  float val4[kQpn8LmGridX][8];
  int32_t id4[kQpn8LmGridX][8];
};
static_assert(sizeof(Picks) == 8 * 320 * 8 * sizeof(uint32_t));
__device__ __forceinline__ void lm_insert_top4(
    float val, int32_t id, float& b1, int32_t& i1, float& b2, int32_t& i2,
    float& b3, int32_t& i3, float& b4, int32_t& i4) {
  if (val > b1 || (val == b1 && id < i1)) {
    b4 = b3;
    i4 = i3;
    b3 = b2;
    i3 = i2;
    b2 = b1;
    i2 = i1;
    b1 = val;
    i1 = id;
  } else if (val > b2 || (val == b2 && id < i2)) {
    b4 = b3;
    i4 = i3;
    b3 = b2;
    i3 = i2;
    b2 = val;
    i2 = id;
  } else if (val > b3 || (val == b3 && id < i3)) {
    b4 = b3;
    i4 = i3;
    b3 = val;
    i3 = id;
  } else if (val > b4 || (val == b4 && id < i4)) {
    b4 = val;
    i4 = id;
  }
}
__device__ __forceinline__ void int4x8_to_half2x4_fast(unsigned q,
                                                       half2 out[4]) {
  constexpr unsigned kMask = 0x000f000fu;
  constexpr unsigned kBias = 0x64006400u;
  const half2 kOff = __float2half2_rn(1032.0f);
  const unsigned v0 = (q & kMask) | kBias;
  const unsigned v1 = ((q >> 4) & kMask) | kBias;
  const unsigned v2 = ((q >> 8) & kMask) | kBias;
  const unsigned v3 = ((q >> 12) & kMask) | kBias;
  out[0] = __hsub2(*reinterpret_cast<const half2*>(&v0), kOff);
  out[1] = __hsub2(*reinterpret_cast<const half2*>(&v1), kOff);
  out[2] = __hsub2(*reinterpret_cast<const half2*>(&v2), kOff);
  out[3] = __hsub2(*reinterpret_cast<const half2*>(&v3), kOff);
}


__global__ __launch_bounds__(256, 4) void shortlist(head_scan_t d) {
  constexpr int kK = 2048, RowGroups = 1;
  constexpr bool kTop2 = true;
  const int m = d.rows, n = d.columns, vocab_offset = d.first;
  const auto* input = static_cast<const half*>(d.input);
  const auto* codes = static_cast<const uint8_t*>(d.panel);
  const auto* group_scales = reinterpret_cast<const half*>(codes + n * 1024);
  auto& picks = *static_cast<Picks*>(d.partial);
  static_assert((kK % 512) == 0, "kK must be a multiple of 512 (8 warps x 64)");
  constexpr int kGroups32 = kK >> 5;
  constexpr int kKbPerWarp = (kK >> 6) / 8;
  constexpr int kSmRows = (RowGroups > 1) ? (RowGroups * 8) : 1;
  alignas(16) __shared__ float s_part[8][8][33];
  __shared__ float s_best_v[kSmRows];
  __shared__ int32_t s_best_i[kSmRows];
  __shared__ float s_best_v2[kSmRows];
  __shared__ int32_t s_best_i2[kSmRows];
  __shared__ float s_best_v3[kSmRows];
  __shared__ int32_t s_best_i3[kSmRows];
  __shared__ float s_best_v4[kSmRows];
  __shared__ int32_t s_best_i4[kSmRows];

  const int bid = static_cast<int>(blockIdx.x);
  const int row_tile_base = static_cast<int>(blockIdx.y) * (RowGroups * 8);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int row = (lane & 3) + ((lane & 16) ? 4 : 0);

  // Register-resident top-1 (or top-4 when kTop2/certify) for RowGroups == 1.
  float reg_b1 = -3.402823466e+38f;
  int32_t reg_i1 = 0x7fffffff;
  float reg_b2 = -3.402823466e+38f;
  int32_t reg_i2 = 0x7fffffff;
  float reg_b3 = -3.402823466e+38f;
  int32_t reg_i3 = 0x7fffffff;
  float reg_b4 = -3.402823466e+38f;
  int32_t reg_i4 = 0x7fffffff;
  if constexpr (RowGroups > 1) {
    if (tid < RowGroups * 8) {
      s_best_v[tid] = -3.402823466e+38f;
      s_best_i[tid] = 0x7fffffff;
      if constexpr (kTop2) {
        s_best_v2[tid] = -3.402823466e+38f;
        s_best_i2[tid] = 0x7fffffff;
        s_best_v3[tid] = -3.402823466e+38f;
        s_best_i3[tid] = 0x7fffffff;
        s_best_v4[tid] = -3.402823466e+38f;
        s_best_i4[tid] = 0x7fffffff;
      }
    }
    __syncthreads();
  }

  const int n_tiles32 = n >> 5;
  const int safe_row =
      (row_tile_base + row < m) ? (row_tile_base + row) : (m - 1);

  for (int tile32 = bid; tile32 < n_tiles32; tile32 += kQpn8LmGridX) {
    const int col_base = tile32 * 32;
    const int c0_loc = quad * 8 + (((lane >> 1) & 1) << 1);

    float tot[RowGroups][8];
#pragma unroll
    for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
      for (int i = 0; i < 8; ++i) tot[mg][i] = 0.0f;
    }

    const uint4* cp_tile =
        reinterpret_cast<const uint4*>(codes) +
        (static_cast<size_t>(tile32) * kGroups32 + warp * (kKbPerWarp * 2)) * 32 +
        lane;

#pragma unroll 1
    for (int kb_i = 0; kb_i < kKbPerWarp; ++kb_i) {
      const int kb64 = warp * kKbPerWarp + kb_i;
      const float sc_lane = __half2float(
          __ldg(group_scales + static_cast<size_t>(kb64) * n + col_base + lane));

      float sub[RowGroups][8];
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
        for (int i = 0; i < 8; ++i) sub[mg][i] = 0.0f;
      }

      uint4 q_cur = __ldcs(cp_tile + kb_i * 64);
#pragma unroll
      for (int h32 = 0; h32 < 2; ++h32) {
        uint4 q_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (h32 == 0) {
          q_nxt = __ldcs(cp_tile + kb_i * 64 + 32);
        }
        const unsigned qw[4] = {q_cur.x, q_cur.y, q_cur.z, q_cur.w};
        q_cur = q_nxt;
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
          const int k_base = kb64 * 64 + h32 * 32 + h16 * 16;
          half2 bw[8];
          int4x8_to_half2x4_fast(qw[h16 * 2 + 0], bw + 0);
          int4x8_to_half2x4_fast(qw[h16 * 2 + 1], bw + 4);
          const unsigned* b = reinterpret_cast<const unsigned*>(bw);
#pragma unroll
          for (int mg = 0; mg < RowGroups; ++mg) {
            const int r_glob = row_tile_base + mg * 8 + row;
            const int r_eff = (r_glob < m) ? r_glob : safe_row;
            const half* xp = input + static_cast<size_t>(r_eff) * kK + k_base;
            const uint4 in01 = __ldg(reinterpret_cast<const uint4*>(xp));
            const uint4 in23 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
            FP16_MMA_8N8K4(sub[mg], in01.x, in01.y, b[0], b[1]);
            FP16_MMA_8N8K4(sub[mg], in01.z, in01.w, b[2], b[3]);
            FP16_MMA_8N8K4(sub[mg], in23.x, in23.y, b[4], b[5]);
            FP16_MMA_8N8K4(sub[mg], in23.z, in23.w, b[6], b[7]);
          }
        }
      }

      const float sc0 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 0);
      const float sc1 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 1);
      const float sc4 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 4);
      const float sc5 = __shfl_sync(0xffffffffu, sc_lane, c0_loc + 5);
#pragma unroll
      for (int mg = 0; mg < RowGroups; ++mg) {
        tot[mg][0] = fmaf(sub[mg][0], sc0, tot[mg][0]);
        tot[mg][1] = fmaf(sub[mg][1], sc1, tot[mg][1]);
        tot[mg][2] = fmaf(sub[mg][2], sc0, tot[mg][2]);
        tot[mg][3] = fmaf(sub[mg][3], sc1, tot[mg][3]);
        tot[mg][4] = fmaf(sub[mg][4], sc4, tot[mg][4]);
        tot[mg][5] = fmaf(sub[mg][5], sc5, tot[mg][5]);
        tot[mg][6] = fmaf(sub[mg][6], sc4, tot[mg][6]);
        tot[mg][7] = fmaf(sub[mg][7], sc5, tot[mg][7]);
      }
    }

#pragma unroll
    for (int mg = 0; mg < RowGroups; ++mg) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int out_r = (i & 2) + ((lane & 16) ? 4 : 0) + (lane & 1);
        const int out_c =
            quad * 8 + ((i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2));
        s_part[warp][out_r][out_c] = tot[mg][i];
      }
      __syncthreads();
      const int out_row = row_tile_base + mg * 8 + warp;
      if (out_row < m) {
        const float sum =
            (s_part[0][warp][lane] + s_part[1][warp][lane]) +
            (s_part[2][warp][lane] + s_part[3][warp][lane]) +
            (s_part[4][warp][lane] + s_part[5][warp][lane]) +
            (s_part[6][warp][lane] + s_part[7][warp][lane]);
        const bool valid = col_base + lane < d.live;
        const float orig_val = valid ? sum : -3.402823466e+38f;
        const int32_t orig_id = valid ? vocab_offset + col_base + lane : 0x7fffffff;
        float val = orig_val;
        int32_t id = orig_id;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, val, mask);
          const int32_t oi = __shfl_xor_sync(0xffffffffu, id, mask);
          if (ov > val || (ov == val && oi < id)) {
            val = ov;
            id = oi;
          }
        }
        if constexpr (RowGroups == 1) {
          if constexpr (kTop2) {
            if (val > reg_b4 || (val == reg_b4 && id < reg_i4)) {
              lm_insert_top4(val, id, reg_b1, reg_i1, reg_b2, reg_i2, reg_b3,
                             reg_i3, reg_b4, reg_i4);
              float cv = (orig_id == id) ? -3.402823466e+38f : orig_val;
              int32_t ci = (orig_id == id) ? 0x7fffffff : orig_id;
#pragma unroll
              for (int ext = 0; ext < 3; ++ext) {
                float mv = cv;
                int32_t mi = ci;
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                  const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
                  const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, mask);
                  if (ov > mv || (ov == mv && oi < mi)) {
                    mv = ov;
                    mi = oi;
                  }
                }
                if (!(mv > reg_b4 || (mv == reg_b4 && mi < reg_i4))) break;
                lm_insert_top4(mv, mi, reg_b1, reg_i1, reg_b2, reg_i2, reg_b3,
                               reg_i3, reg_b4, reg_i4);
                if (ci == mi) {
                  cv = -3.402823466e+38f;
                  ci = 0x7fffffff;
                }
              }
            }
          } else {
            if (val > reg_b1 || (val == reg_b1 && id < reg_i1)) {
              reg_b1 = val;
              reg_i1 = id;
            }
          }
        } else if constexpr (kTop2) {
          const int s_r = mg * 8 + warp;
          float b4 = s_best_v4[s_r];
          int32_t i4 = s_best_i4[s_r];
          if (val > b4 || (val == b4 && id < i4)) {
            float b1 = s_best_v[s_r], b2 = s_best_v2[s_r], b3 = s_best_v3[s_r];
            int32_t i1 = s_best_i[s_r], i2 = s_best_i2[s_r],
                    i3 = s_best_i3[s_r];
            lm_insert_top4(val, id, b1, i1, b2, i2, b3, i3, b4, i4);
            float cv = (orig_id == id) ? -3.402823466e+38f : orig_val;
            int32_t ci = (orig_id == id) ? 0x7fffffff : orig_id;
#pragma unroll
            for (int ext = 0; ext < 3; ++ext) {
              float mv = cv;
              int32_t mi = ci;
#pragma unroll
              for (int mask = 16; mask > 0; mask >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, mask);
                if (ov > mv || (ov == mv && oi < mi)) {
                  mv = ov;
                  mi = oi;
                }
              }
              if (!(mv > b4 || (mv == b4 && mi < i4))) break;
              lm_insert_top4(mv, mi, b1, i1, b2, i2, b3, i3, b4, i4);
              if (ci == mi) {
                cv = -3.402823466e+38f;
                ci = 0x7fffffff;
              }
            }
            if (lane == 0) {
              s_best_v[s_r] = b1;
              s_best_i[s_r] = i1;
              s_best_v2[s_r] = b2;
              s_best_i2[s_r] = i2;
              s_best_v3[s_r] = b3;
              s_best_i3[s_r] = i3;
              s_best_v4[s_r] = b4;
              s_best_i4[s_r] = i4;
            }
          }
        } else if (lane == 0) {
          const int s_r = mg * 8 + warp;
          const float bv = s_best_v[s_r];
          const int32_t bi = s_best_i[s_r];
          if (val > bv || (val == bv && id < bi)) {
            s_best_v[s_r] = val;
            s_best_i[s_r] = id;
          }
        }
      }
      if (mg + 1 < RowGroups || tile32 + kQpn8LmGridX < n_tiles32) {
        __syncthreads();
      }
    }
  }

  if constexpr (RowGroups == 1) {
    if (lane == 0) {
      const int out_row = row_tile_base + warp;
      if (out_row < m) {
        picks.val[bid][out_row] = reg_b1;
        picks.id[bid][out_row] = reg_i1;
        if constexpr (kTop2) {
          picks.val2[bid][out_row] = reg_b2;
          picks.id2[bid][out_row] = reg_i2;
          picks.val3[bid][out_row] = reg_b3;
          picks.id3[bid][out_row] = reg_i3;
          picks.val4[bid][out_row] = reg_b4;
          picks.id4[bid][out_row] = reg_i4;
        }
      }
    }
  } else {
    __syncthreads();
    if (tid < RowGroups * 8) {
      const int out_row = row_tile_base + tid;
      if (out_row < m) {
        picks.val[bid][out_row] = s_best_v[tid];
        picks.id[bid][out_row] = s_best_i[tid];
        if constexpr (kTop2) {
          picks.val2[bid][out_row] = s_best_v2[tid];
          picks.id2[bid][out_row] = s_best_i2[tid];
          picks.val3[bid][out_row] = s_best_v3[tid];
          picks.id3[bid][out_row] = s_best_i3[tid];
          picks.val4[bid][out_row] = s_best_v4[tid];
          picks.id4[bid][out_row] = s_best_i4[tid];
        }
      }
    }
  }
}


template <bool kTopK>
__global__ __launch_bounds__(256, 4) void rescore(head_scan_t d) {
  constexpr int kK = 2048;
  const int m = d.rows, n = d.live, vocab_offset = d.first, top_k = d.take;
  const auto* input = static_cast<const half*>(d.input);
  const auto* fp16_weight = static_cast<const half*>(d.matrix);
  auto* out_vals = static_cast<float*>(d.scores);
  auto* out_ids = static_cast<int32_t*>(d.ids);
  const auto& picks = *static_cast<const Picks*>(d.partial);
  __shared__ __align__(16) uint4 s_x4[kK >> 3];
  __shared__ float s_wv[kTopK ? 64 : 8];
  __shared__ int32_t s_wi[kTopK ? 64 : 8];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= m) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint4* const in_u4 =
      reinterpret_cast<const uint4*>(input + static_cast<size_t>(row) * kK);
  static_assert((kK >> 3) == 256);
  const uint4 x = __ldg(in_u4 + tid);
  s_x4[tid] = x;
  auto bad_pair = [](unsigned pair) {
    return (pair & 0x7c00u) == 0x7c00u || (pair & 0x7c000000u) == 0x7c000000u;
  };
  if (__syncthreads_or(bad_pair(x.x) || bad_pair(x.y) || bad_pair(x.z) || bad_pair(x.w))) {
    if (tid < top_k) {
      out_vals[row * top_k + tid] = __int_as_float(0x7fc00000);
      out_ids[row * top_k + tid] = -1;
    }
    return;
  }

  const int b_base = warp * 40;
  float v0 = picks.val[b_base + lane][row];
  int32_t id0 = picks.id[b_base + lane][row];
  float v1 = picks.val2[b_base + lane][row];
  int32_t id1 = picks.id2[b_base + lane][row];
  float v2 = picks.val3[b_base + lane][row];
  int32_t id2 = picks.id3[b_base + lane][row];
  float v3 = picks.val4[b_base + lane][row];
  int32_t id3 = picks.id4[b_base + lane][row];
  const int b_ex = b_base + 32 + (lane >> 2);
  const int slot = lane & 3;
  float v4;
  int32_t id4;
  if (slot == 0) {
    v4 = picks.val[b_ex][row];
    id4 = picks.id[b_ex][row];
  } else if (slot == 1) {
    v4 = picks.val2[b_ex][row];
    id4 = picks.id2[b_ex][row];
  } else if (slot == 2) {
    v4 = picks.val3[b_ex][row];
    id4 = picks.id3[b_ex][row];
  } else {
    v4 = picks.val4[b_ex][row];
    id4 = picks.id4[b_ex][row];
  }

  auto pick_next_cand = [&]() -> int32_t {
    float mv = v0;
    int32_t mi = id0;
    if (v1 > mv || (v1 == mv && id1 < mi)) {
      mv = v1;
      mi = id1;
    }
    if (v2 > mv || (v2 == mv && id2 < mi)) {
      mv = v2;
      mi = id2;
    }
    if (v3 > mv || (v3 == mv && id3 < mi)) {
      mv = v3;
      mi = id3;
    }
    if (v4 > mv || (v4 == mv && id4 < mi)) {
      mv = v4;
      mi = id4;
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, mask);
      if (ov > mv || (ov == mv && oi < mi)) {
        mv = ov;
        mi = oi;
      }
    }
    if (id0 == mi) v0 = -3.402823466e+38f;
    if (id1 == mi) v1 = -3.402823466e+38f;
    if (id2 == mi) v2 = -3.402823466e+38f;
    if (id3 == mi) v3 = -3.402823466e+38f;
    if (id4 == mi) v4 = -3.402823466e+38f;
    return mi;
  };

  auto acc_dot = [](float dot, const float2& x0, const float2& x1,
                    const float2& x2, const float2& x3, const uint4& w4) -> float {
    const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&w4.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&w4.y));
    const float2 w2 = __half22float2(*reinterpret_cast<const half2*>(&w4.z));
    const float2 w3 = __half22float2(*reinterpret_cast<const half2*>(&w4.w));
    dot = fmaf(x0.x, w0.x, dot);
    dot = fmaf(x0.y, w0.y, dot);
    dot = fmaf(x1.x, w1.x, dot);
    dot = fmaf(x1.y, w1.y, dot);
    dot = fmaf(x2.x, w2.x, dot);
    dot = fmaf(x2.y, w2.y, dot);
    dot = fmaf(x3.x, w3.x, dot);
    dot = fmaf(x3.y, w3.y, dot);
    return dot;
  };

  float exact_best_v = -3.402823466e+38f;
  int32_t exact_best_i = 0x7fffffff;
  auto finalize_cand = [&](bool ok, float d, int32_t mi, int slot_idx) {
    if (ok) {
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        d += __shfl_xor_sync(0xffffffffu, d, mask);
      }
    }
    if constexpr (kTopK) {
      if (lane == 0) {
        s_wv[slot_idx] = ok ? d : -3.402823466e+38f;
        s_wi[slot_idx] = ok ? mi : 0x7fffffff;
      }
    } else if (ok) {
      const float exact_v = __half2float(__float2half_rn(d));
      if (exact_v > exact_best_v ||
          (exact_v == exact_best_v && mi < exact_best_i)) {
        exact_best_v = exact_v;
        exact_best_i = mi;
      }
    }
  };

#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    const int32_t mi0 = pick_next_cand();
    const int32_t mi1 = pick_next_cand();
    const int32_t mi2 = pick_next_cand();
    const int32_t mi3 = pick_next_cand();

    const int c0 = mi0 - vocab_offset;
    const int c1 = mi1 - vocab_offset;
    const int c2 = mi2 - vocab_offset;
    const int c3 = mi3 - vocab_offset;
    const bool ok0 = (mi0 != 0x7fffffff && c0 >= 0 && c0 < n);
    const bool ok1 = (mi1 != 0x7fffffff && c1 >= 0 && c1 < n);
    const bool ok2 = (mi2 != 0x7fffffff && c2 >= 0 && c2 < n);
    const bool ok3 = (mi3 != 0x7fffffff && c3 >= 0 && c3 < n);
    const uint4* w_u4_0 =
        ok0 ? reinterpret_cast<const uint4*>(
                  fp16_weight + static_cast<size_t>(c0) * kK)
            : nullptr;
    const uint4* w_u4_1 =
        ok1 ? reinterpret_cast<const uint4*>(
                  fp16_weight + static_cast<size_t>(c1) * kK)
            : nullptr;
    const uint4* w_u4_2 =
        ok2 ? reinterpret_cast<const uint4*>(
                  fp16_weight + static_cast<size_t>(c2) * kK)
            : nullptr;
    const uint4* w_u4_3 =
        ok3 ? reinterpret_cast<const uint4*>(
                  fp16_weight + static_cast<size_t>(c3) * kK)
            : nullptr;

    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
#pragma unroll 4
    for (int idx = lane; idx < (kK >> 3); idx += 32) {
      const uint4 w4_0 =
          ok0 ? __ldcs(w_u4_0 + idx) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 w4_1 =
          ok1 ? __ldcs(w_u4_1 + idx) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 w4_2 =
          ok2 ? __ldcs(w_u4_2 + idx) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 w4_3 =
          ok3 ? __ldcs(w_u4_3 + idx) : make_uint4(0u, 0u, 0u, 0u);
      const uint4 x4 = s_x4[idx];
      const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&x4.x));
      const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&x4.y));
      const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&x4.z));
      const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&x4.w));
      if (ok0) dot0 = acc_dot(dot0, x0, x1, x2, x3, w4_0);
      if (ok1) dot1 = acc_dot(dot1, x0, x1, x2, x3, w4_1);
      if (ok2) dot2 = acc_dot(dot2, x0, x1, x2, x3, w4_2);
      if (ok3) dot3 = acc_dot(dot3, x0, x1, x2, x3, w4_3);
    }
    const int base_slot = warp * 8 + pass * 4;
    finalize_cand(ok0, dot0, mi0, base_slot + 0);
    finalize_cand(ok1, dot1, mi1, base_slot + 1);
    finalize_cand(ok2, dot2, mi2, base_slot + 2);
    finalize_cand(ok3, dot3, mi3, base_slot + 3);
  }

  if constexpr (kTopK) {
    __syncthreads();
    if (warp == 0) {
      float va = s_wv[lane];
      int32_t ia = s_wi[lane];
      float vb = s_wv[lane + 32];
      int32_t ib = s_wi[lane + 32];
      const int tk = (top_k > 32) ? 32 : top_k;
      for (int s = 0; s < tk; ++s) {
        const bool a_win = (va > vb) || (va == vb && ia < ib);
        float mv = a_win ? va : vb;
        int32_t mi = a_win ? ia : ib;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, mv, mask);
          const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, mask);
          if (ov > mv || (ov == mv && oi < mi)) {
            mv = ov;
            mi = oi;
          }
        }
        if (lane == 0) {
          const bool valid = mi != 0x7fffffff && isfinite(mv);
          out_vals[static_cast<size_t>(row) * tk + s] = valid ? mv : __int_as_float(0x7fc00000);
          out_ids[static_cast<size_t>(row) * tk + s] = valid ? mi : -1;
        }
        if (ia == mi && va == mv) {
          va = -3.402823466e+38f;
          ia = 0x7fffffff;
        } else if (ib == mi && vb == mv) {
          vb = -3.402823466e+38f;
          ib = 0x7fffffff;
        }
      }
    }
    return;
  }

  if (lane == 0) {
    s_wv[warp] = exact_best_v;
    s_wi[warp] = exact_best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_wv[lane] : -3.402823466e+38f;
    int32_t id = (lane < 8) ? s_wi[lane] : 0x7fffffff;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, mask);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, id, mask);
      if (ov > v || (ov == v && oi < id)) {
        v = ov;
        id = oi;
      }
    }
    if (lane == 0) {
      const bool valid = id != 0x7fffffff && isfinite(v);
      out_vals[row] = valid ? v : __int_as_float(0x7fc00000);
      out_ids[row] = valid ? id : -1;
    }
  }
}

honeypot::Kernels kernels(shortlist, rescore<false>, rescore<true>);
}  // namespace

int32_t head_scan(const head_scan_t* d, void* queue) {
  constexpr const char* name = "head_scan";
  if ((d->columns != 248320 && d->columns != 124160 && d->columns != 62080) ||
      d->rows < 1 || d->rows > 8 || (d->take != 1 && d->take != 16) ||
      d->first < 0 || d->first > 248320 - d->columns || d->first % d->columns ||
      d->live < d->columns - 243 || d->live > d->columns || !d->input || !d->panel ||
      !d->matrix || !d->partial || !d->scores || !d->ids)
    return honeypot::refuse(name, "expected a Qwen vocabulary shard and one or sixteen candidates");
  const int rc = honeypot::launch(name, shortlist, kQpn8LmGridX, 256, *d, queue);
  if (rc) return rc;
  return honeypot::launch(name, d->take == 1 ? rescore<false> : rescore<true>, d->rows, 256, *d, queue);
}
