// SPDX-License-Identifier: Apache-2.0
// Two-strip 48-row prompt expert tiles for ds-four bank.cuh with packed 64-bit scales.
// MEASURED on V100-SXM2-32GB at 185 W (30-31 Dec 2026): the 80-row one-strip kernel stood
// behind two ~52 ms walls at once (53.5 ms compute+shared loads, 52.5 ms global traffic)
// because one strip per warp saturated the 128 B/clock shared/L1 port with 40 LDS.128 per
// round. Two strips per warp halve shared loads and cut input traffic nearly in half; among
// tile heights 40, 48, 56, and 80 (and 24-row 3-block/SM Down), 48 rows is fastest at 185 W.
// Up holds 24 of 96 partial-sum floats per thread in shared memory as float2 (22.0 KiB/block),
// reads packed 64-bit scale words with one LDS.64 per strip, prefetches next-round weights on
// h == 0, and splits part 4 across the two warp pairs (zero wasted tensor work). Down loads
// contiguous intermediate rows in full 128-byte aligned cache-line pairs (one barrier every
// two rounds, 28.2 KiB/block) and writes outputs directly with streaming uint2 stores.
// On-chip memory keeps the default carveout (DESIGN.md rule 4): setting MaxL1 dropped
// occupancy from two blocks to one block per SM (+18 ms, MEASURED).
#pragma once

namespace {
namespace bank_tile {

struct Form {
  static constexpr int Tall = 48, Strips = 2, Threads = 128;
  static constexpr int SumSmem = 24;  // floats per thread held in shared memory (multiple of 8)
};

template <class M, int G>
struct Round {
  static constexpr int Groups = 2;
  static constexpr bool Pair128 = std::is_same_v<M, Down>;
  static constexpr int InSlices = Pair128 ? 8 : 2 * Groups;
  static constexpr int InNext = Form::Threads / InSlices;
  static constexpr int Per = (8 * G + InNext - 1) / InNext;
  static constexpr int Row = InSlices + 1;
  static constexpr int Stage = 8 * G * Row;
};

template <class M>
struct Scratch {
  // Only G = 2, 4, 6 are dispatched; G = 6 is always the largest stage (240 uint4 Up, 432 uint4 Down).
  static constexpr int InputU4 = 2 * Round<M, Form::Tall / 8>::Stage;
  uint4 input[InputU4];
  float2 sum_smem[(Form::SumSmem / 2) * Form::Threads];
  uint2 scale_words[Form::Strips * Form::Threads];
};

// Each (strip, group) slot holds 8 FP32 partial-sum floats. Slots below reg_slots() stay in
// registers; the tail lives in shared memory, touched only at partial-sum boundaries.
template <int G>
__host__ __device__ constexpr int smem_slots() {
  constexpr int total = Form::Strips * G, want = Form::SumSmem / 8;
  return want < total ? want : total;
}

template <int G>
__host__ __device__ constexpr int reg_slots() {
  return Form::Strips * G - smem_slots<G>();
}

__device__ __forceinline__ uint32_t scale_at(const uint2& word_in_smem, int index) {
  // Read as one 64-bit word so ptxas emits a single LDS.64 instead of LDS.64 + LDS.32.
  const uint64_t raw = *reinterpret_cast<const uint64_t*>(&word_in_smem);
  const uint32_t base = (uint32_t(raw) & 15u) + 14u;
  const uint32_t diff = uint32_t(raw >> (4 + 3 * index)) & 7u;
  return (base + diff) * 0x04000400u;
}

template <class M, int G_load, int G_comp, class RowOf>
__device__ __forceinline__ void multiply(
    const uint2* __restrict__ code, const uint2* __restrict__ scale,
    const uint4* __restrict__ x, int strip, int rows, int row_group_offset, RowOf row_of,
    Scratch<M>& scratch,
    float (&sum_reg)[(G_comp == G_load ? (reg_slots<G_comp>() > 0 ? reg_slots<G_comp>() : 1) : Form::Strips * G_comp)][8]) {
  using R = Round<M, G_load>;
  constexpr int Groups = R::Groups, Per = R::Per, Rounds = M::K / 16 / Groups;
  constexpr bool Pair128 = R::Pair128;
  constexpr int Pointers = M::InLine ? 1 : Per, Strips = Form::Strips;
  constexpr int Stretches = std::is_same_v<M, Up> ? placed::GateStretches : 1;
  constexpr int Code = M::Other * (M::K / 16) * 32, Scale = M::Other * Stretches * 32;
  constexpr int TotalSlots = Strips * G_comp;
  constexpr int SmemS = (G_comp == G_load) ? smem_slots<G_comp>() : 0;
  constexpr int RegS = TotalSlots - SmemS;
  static_assert(M::K / 16 % Groups == 0 && (!Pair128 || Rounds % 2 == 0));
  static_assert(Stretches == 1 || 2 * placed::Stretch % Groups == 0);

  const int t = threadIdx.x, l = t & 31;
  uint2 q[Strips][Groups];
  uint4 in[Per];
  const uint4* from[Pointers];
  bool mine[Per];
  code += strip * (M::K / 16) * 32 + l;
  scale += strip * Stretches * 32 + l;

#pragma unroll
  for (int i = 0; i < Per; ++i) {
    const int row = t / R::InSlices + i * R::InNext;
    mine[i] = row < rows;
    if (i < Pointers) from[i] = x + (mine[i] ? row_of(row) * (M::K / 8) + t % R::InSlices : 0);
    in[i] = make_uint4(0, 0, 0, 0);
  }

  auto load_in = [&] {
#pragma unroll
    for (int i = 0; i < Per; ++i)
      if (mine[i]) in[i] = __ldg(from[M::InLine ? 0 : i] + (M::InLine ? i * R::InNext * (M::K / 8) : 0));
  };

#pragma unroll
  for (int k = 0; k < Strips; ++k)
#pragma unroll
    for (int j = 0; j < Groups; ++j) q[k][j] = __ldg(code + k * Code + j * 32);
  load_in();

  float c[Strips][G_comp][8] = {};
  if constexpr (RegS > 0) {
#pragma unroll
    for (int s = 0; s < RegS; ++s)
#pragma unroll
      for (int i = 0; i < 8; ++i) sum_reg[s][i] = 0.f;
  }
  if constexpr (SmemS > 0) {
#pragma unroll
    for (int s = 0; s < SmemS; ++s)
#pragma unroll
      for (int i = 0; i < 4; ++i) scratch.sum_smem[(s * 4 + i) * Form::Threads + t] = make_float2(0.f, 0.f);
  }

  auto close_one = [&]<int K, int M_>() {
    constexpr int slot = K * G_comp + M_;
    if constexpr (slot < RegS) {
#pragma unroll
      for (int i = 0; i < 8; ++i) sum_reg[slot][i] += c[K][M_][i], c[K][M_][i] = 0.f;
    } else {
      constexpr int ss = slot - RegS;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2* ptr = scratch.sum_smem + (ss * 4 + i) * Form::Threads + t;
        float2 v = *ptr;
        v.x += c[K][M_][2 * i];
        v.y += c[K][M_][2 * i + 1];
        *ptr = v;
        c[K][M_][2 * i] = 0.f;
        c[K][M_][2 * i + 1] = 0.f;
      }
    }
  };
  auto close = [&] {
    [&]<int... Ms>(std::integer_sequence<int, Ms...>) {
      (close_one.template operator()<0, Ms>(), ...);
      (close_one.template operator()<1, Ms>(), ...);
    }(std::make_integer_sequence<int, G_comp>{});
  };

  const int base_row_off = (8 * row_group_offset + (l & 3) + (l >> 4) * 4) * R::Row;
  const int wr_base_off = (t / R::InSlices) * R::Row + (t % R::InSlices);

  auto run_round = [&](int r_idx, bool more, uint32_t (&s)[Strips], bool check_close, int& open) {
    uint4* stage;
    if constexpr (Pair128) {
      // Load full 128-byte aligned input lines once per pair of rounds (one barrier per two rounds).
      uint4* pair_base = scratch.input + ((r_idx >> 1) & 1) * R::Stage;
      if ((r_idx & 1) == 0) {
#pragma unroll
        for (int i = 0; i < Per; ++i)
          if (mine[i]) pair_base[wr_base_off + i * (R::InNext * R::Row)] = in[i];
        __syncthreads();
        if (r_idx + 2 < Rounds) {
          from[0] += R::InSlices;
          load_in();
        }
      }
      stage = pair_base + (r_idx & 1) * 4;
      if (more) code += Groups * 32;
    } else {
      stage = scratch.input + (r_idx & 1) * R::Stage;
#pragma unroll
      for (int i = 0; i < Per; ++i)
        if (mine[i]) stage[wr_base_off + i * (R::InNext * R::Row)] = in[i];
      __syncthreads();
      if (more) {
        code += Groups * 32;
#pragma unroll
        for (int i = 0; i < Pointers; ++i) from[i] += R::InSlices;
        load_in();
      }
    }
#pragma unroll
    for (int j = 0; j < Groups; ++j) {
      uint2 v[Strips];
#pragma unroll
      for (int k = 0; k < Strips; ++k) v[k] = q[k][j];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t w[Strips][4];
#pragma unroll
        for (int k = 0; k < Strips; ++k) {
          weights(h ? v[k].y : v[k].x, s[k], w[k]);
          if (!h && more) q[k][j] = __ldg(code + k * Code + j * 32);
        }
        const uint4* place = stage + base_row_off + 2 * j + h;
#pragma unroll
        for (int m = 0; m < G_comp; m += Strips) {
          uint4 a[Strips];
#pragma unroll
          for (int u = 0; u < Strips; ++u)
            if (m + u < G_comp) a[u] = place[8 * (m + u) * R::Row];
#pragma unroll
          for (int u = 0; u < Strips; ++u)
#pragma unroll
            for (int k = 0; k < Strips; ++k)
              if (m + u < G_comp) mma(c[k][m + u < G_comp ? m + u : 0], a[u].x, a[u].y, w[k][0], w[k][1]);
#pragma unroll
          for (int u = 0; u < Strips; ++u)
#pragma unroll
            for (int k = 0; k < Strips; ++k)
              if (m + u < G_comp) mma(c[k][m + u < G_comp ? m + u : 0], a[u].z, a[u].w, w[k][2], w[k][3]);
        }
      }
      if (check_close) {
        if (M::Partial % Groups || j == Groups - 1) {
          open -= M::Partial % Groups ? 1 : Groups;
          if (!open) close(), open = M::Partial;
        }
      }
    }
  };

  if constexpr (Stretches > 1 && M::Partial == 2 * placed::Stretch && M::Partial % Groups == 0) {
    // Up: one 20-scale word covers one exact 40-group partial window.
    constexpr int RoundsPerPartial = M::Partial / Groups;
    int r_idx = 0, dummy_open = 0;
#pragma unroll 1
    for (int p = 0; p < Stretches; ++p) {
#pragma unroll
      for (int k = 0; k < Strips; ++k)
        scratch.scale_words[k * Form::Threads + t] = __ldg(scale + k * Scale + p * 32);
#pragma unroll 1
      for (int r = 0; r < RoundsPerPartial; ++r) {
        uint32_t s[Strips];
#pragma unroll
        for (int k = 0; k < Strips; ++k) s[k] = scale_at(scratch.scale_words[k * Form::Threads + t], r);
        run_round(r_idx, r_idx + 1 < Rounds, s, false, dummy_open);
        ++r_idx;
      }
      close();
    }
  } else {
    // Down: one 18-scale word covers all K = 576 inputs.
#pragma unroll
    for (int k = 0; k < Strips; ++k)
      scratch.scale_words[k * Form::Threads + t] = __ldg(scale + k * Scale);
    int open = M::Partial;
#pragma unroll 1
    for (int r = 0; r < Rounds; ++r) {
      uint32_t s[Strips];
#pragma unroll
      for (int k = 0; k < Strips; ++k) s[k] = scale_at(scratch.scale_words[k * Form::Threads + t], r);
      run_round(r, r + 1 < Rounds, s, true, open);
    }
    if constexpr (M::K / 16 % M::Partial != 0) close();
  }
}

// Four warps compute gate and up for 128 intermediate columns (64 on part 4).
// Full 48-row tiles on part 4 split across the two warp pairs (24 rows each, zero wasted tensor work).
template <int G, class Index>
__device__ __forceinline__ void gate_up(
    const uint2* code, const uint2* scale, const uint4* x, const Index* perm,
    half* inter, const volatile Item& tile, Scratch<Up>& scratch) {
  const int t = threadIdx.x, l = t & 31;
  if constexpr (G == Form::Tall / 8) {
    if (tile.part == 4) {
      constexpr int GH = G / 2;
      const int half_id = t >> 6;
      const int col = 16 + ((t >> 5) & 1);
      float sum_reg[Form::Strips * GH][8];
      multiply<Up, G, GH>(code, scale, x, tile.expert * (Up::N / 32) + col, tile.rows, half_id * GH,
                          [&](int row) { return perm[tile.first + row] / TOP; }, scratch, sum_reg);
      auto emit_half = [&](auto mg) {
        constexpr int m = decltype(mg)::value;
        uint32_t g_h[4], u_h[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          g_h[i] = as_bits(__floats2half2_rn(sum_reg[m][2 * i], sum_reg[m][2 * i + 1]));
          u_h[i] = as_bits(__floats2half2_rn(sum_reg[GH + m][2 * i], sum_reg[GH + m][2 * i + 1]));
        }
        const uint32_t a[4] = {swiglu(g_h[0], u_h[0]), swiglu(g_h[1], u_h[1]),
                               swiglu(g_h[2], u_h[2]), swiglu(g_h[3], u_h[3])};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int row = 8 * (half_id * GH + m) + (l & 1) + 2 * i + (l >> 4) * 4;
          const uint2 out = four(a[i], a[i + 2]);
          if (row < tile.rows)
            reinterpret_cast<uint2*>(inter)[(tile.first + row) * (INTER / 4) + col * 8 + ((l & 14) >> 1)] = out;
        }
      };
      [&]<int... Ms>(std::integer_sequence<int, Ms...>) {
        (emit_half(std::integral_constant<int, Ms>{}), ...);
      }(std::make_integer_sequence<int, GH>{});
      return;
    }
  }

  constexpr int RegS = reg_slots<G>();
  auto column = [&] {
    const int col = tile.part * 4 + (t >> 5);
    return col >= INTER / 32 ? col - 2 : col;
  };
  float sum_reg[RegS > 0 ? RegS : 1][8];
  multiply<Up, G, G>(code, scale, x, tile.expert * (Up::N / 32) + column(), tile.rows, 0,
                     [&](int row) { return perm[tile.first + row] / TOP; }, scratch, sum_reg);
  if (tile.part == 4 && t >= 64) return;
  auto emit_group = [&](auto mg) {
    constexpr int m = decltype(mg)::value;
    uint32_t g_h[4], u_h[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if constexpr (m < RegS) {
        g_h[i] = as_bits(__floats2half2_rn(sum_reg[m][2 * i], sum_reg[m][2 * i + 1]));
      } else {
        constexpr int ss = m - RegS;
        const float2 fv = scratch.sum_smem[(ss * 4 + i) * Form::Threads + t];
        g_h[i] = as_bits(__floats2half2_rn(fv.x, fv.y));
      }
      if constexpr (G + m < RegS) {
        u_h[i] = as_bits(__floats2half2_rn(sum_reg[G + m][2 * i], sum_reg[G + m][2 * i + 1]));
      } else {
        constexpr int ss = G + m - RegS;
        const float2 fv = scratch.sum_smem[(ss * 4 + i) * Form::Threads + t];
        u_h[i] = as_bits(__floats2half2_rn(fv.x, fv.y));
      }
    }
    const uint32_t a[4] = {swiglu(g_h[0], u_h[0]), swiglu(g_h[1], u_h[1]),
                           swiglu(g_h[2], u_h[2]), swiglu(g_h[3], u_h[3])};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int row = 8 * m + (l & 1) + 2 * i + (l >> 4) * 4;
      const uint2 out = four(a[i], a[i + 2]);
      if (row < tile.rows)
        reinterpret_cast<uint2*>(inter)[(tile.first + row) * (INTER / 4) + column() * 8 + ((l & 14) >> 1)] = out;
    }
  };
  [&]<int... Ms>(std::integer_sequence<int, Ms...>) {
    (emit_group(std::integral_constant<int, Ms>{}), ...);
  }(std::make_integer_sequence<int, G>{});
}

// Four warps compute one full 256-column band and write outputs directly with streaming uint2
// stores (no epilogue shared staging or barriers).
template <int G, int Width, class Index>
__device__ __forceinline__ void down(
    const uint2* code, const uint2* scale, const uint4* inter, const Index* perm,
    half* y, const volatile Item& tile, int band, Scratch<Down>& scratch) {
  static_assert(Width == 256);
  constexpr int RegS = reg_slots<G>();
  const int t = threadIdx.x, l = t & 31, warp = t >> 5;
  const int column = band * 8 + warp * 2;
  float sum_reg[RegS > 0 ? RegS : 1][8];
  multiply<Down, G, G>(code, scale, inter, tile.expert * (Down::N / 32) + column, tile.rows, 0,
                       [&](int row) { return tile.first + row; }, scratch, sum_reg);

  auto fetch2 = [&](auto kg, auto mg, int i2) -> float2 {
    constexpr int slot = decltype(kg)::value * G + decltype(mg)::value;
    if constexpr (slot < RegS) return make_float2(sum_reg[slot][2 * i2], sum_reg[slot][2 * i2 + 1]);
    else return scratch.sum_smem[((slot - RegS) * 4 + i2) * Form::Threads + t];
  };

  auto emit_group = [&](auto mg) {
    constexpr int m = decltype(mg)::value;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int row = 8 * m + (l & 1) + 2 * i + (l >> 4) * 4;
      const float2 f0a = fetch2(std::integral_constant<int, 0>{}, mg, i);
      const float2 f0b = fetch2(std::integral_constant<int, 0>{}, mg, i + 2);
      const float2 f1a = fetch2(std::integral_constant<int, 1>{}, mg, i);
      const float2 f1b = fetch2(std::integral_constant<int, 1>{}, mg, i + 2);
      const uint2 o0 = four(as_bits(__floats2half2_rn(f0a.x, f0a.y)),
                            as_bits(__floats2half2_rn(f0b.x, f0b.y)));
      const uint2 o1 = four(as_bits(__floats2half2_rn(f1a.x, f1a.y)),
                            as_bits(__floats2half2_rn(f1b.x, f1b.y)));
      if (row < tile.rows) {
        const unsigned route = perm[tile.first + row];
        uint2* dst = reinterpret_cast<uint2*>(y) + route * (Width / 4) + warp * 16 + ((l & 14) >> 1);
        __stcs(dst, o0);
        __stcs(dst + 8, o1);
      }
    }
  };
  [&]<int... Ms>(std::integer_sequence<int, Ms...>) {
    (emit_group(std::integral_constant<int, Ms>{}), ...);
  }(std::make_integer_sequence<int, G>{});
}

}  // namespace bank_tile
}  // namespace
