// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors, copyright contributors to the vLLM project. Changed by PLI Labs.
// Load and decode of PLI Labs' engine 4784adc3, csrc/sm70_turbomind/ops/gguf_dmv13_x.cuh. Its helpers came from the history of 1CatRT before
// 651a55f5cd, under Apache-2.0: csrc/sm70_turbomind/ops/gguf_dense_segments_sm70.cuh of 3e69bbc155.
#pragma once
namespace {

constexpr int kXQ5K = 1;  // dmv13 Fmt::Q5K
constexpr int kXQ8 = 4;   // dmv13 Fmt::Q8
constexpr int kXMaxSeg = 4;

struct XSeg {
  const uint4* codes;
  const uint4* high;
  const uint4* scale;
  half* out;
  long long out_ld;
  long long x_off;  // first input column of this segment
  int n;
  int tile0;
};
struct XSegs {
  XSeg s[kXMaxSeg];
  int nseg;
};

__device__ __forceinline__ void x_mma(float (&d)[8], uint32_t a0, uint32_t a1,
                                      uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t x_lop_or(uint32_t a, uint32_t mask,
                                             uint32_t c) {
  uint32_t r;  // (a & mask) | c
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(mask), "r"(c));
  return r;
}
__device__ __forceinline__ half2 x_h2(uint32_t v) {
  return *reinterpret_cast<half2*>(&v);
}
__device__ __forceinline__ uint32_t x_u32(half2 v) {
  return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ half2 x_lo2(uint32_t v) {
  return x_h2((v & 0xffffu) | (v << 16));
}
__device__ __forceinline__ half2 x_hi2(uint32_t v) {
  return x_h2((v >> 16) | (v & 0xffff0000u));
}
__device__ __forceinline__ uint32_t x_word(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

template <int FMT>
struct XLd {
  uint4 c[4][FMT == kXQ8 ? 2 : 1];
  uint4 sc;
  uint4 hi;
};

template <int FMT>
__device__ __forceinline__ void x_load(XLd<FMT>& L, const XSeg& s, int t, int g,
                                       int G, int lane) {
  constexpr int CW = FMT == kXQ8 ? 2 : 1;
  const size_t tg = static_cast<size_t>(t) * G + g;
  L.sc = __ldcs(s.scale + tg * 32 + lane);
  if constexpr (FMT == kXQ5K) L.hi = __ldcs(s.high + tg * 32 + lane);
  const size_t Sp = static_cast<size_t>(G) * 4;
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    const int sidx = g * 4 + st;
#pragma unroll
    for (int j = 0; j < CW; ++j)
      L.c[st][j] =
          __ldcs(s.codes +
                 ((static_cast<size_t>(t) * Sp + sidx) * CW + j) * 32 + lane);
  }
}

// Decode one 32-weight step into 16 half2 in k order (dmv13 decode<Q5K/Q8>).
template <int FMT>
__device__ __forceinline__ void x_decode(const XLd<FMT>& L, int st,
                                         uint32_t (&hw)[16]) {
  const uint32_t MAGIC = 0x64006400u;
  const uint32_t sc = x_word(L.sc, st);
  if constexpr (FMT == kXQ5K) {
    const half2 s2 = x_lo2(sc), m2 = x_hi2(sc);
    const uint32_t hb = x_word(L.hi, st);
    const uint32_t cr[4] = {L.c[st][0].x, L.c[st][0].y, L.c[st][0].z,
                            L.c[st][0].w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int s = 4 * c + j - 4;
        const uint32_t sh =
            s >= 0 ? (hb >> (s >= 0 ? s : 0)) : (hb << (s < 0 ? -s : 0));
        const uint32_t extra = x_lop_or(sh, 0x00100010u, MAGIC);
        const uint32_t h = x_lop_or(cr[c] >> (4 * j), 0x000f000fu, extra);
        hw[4 * c + j] = x_u32(__hfma2(__hsub2(x_h2(h), x_h2(MAGIC)), s2, m2));
      }
    }
  } else {  // Q8: int8 codes, (x ^ 0x80) + 1024 trick, minus 1152.
    const half2 s2 = x_lo2(sc);
    const half2 bias = x_h2(0x64806480u);  // 1152
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint32_t v = x_word(L.c[st][c >> 2], c & 3) ^ 0x80808080u;
      uint32_t a, b;
      asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(a) : "r"(v), "r"(0x64646464u));
      asm("prmt.b32 %0, %1, %2, 0x4342;" : "=r"(b) : "r"(v), "r"(0x64646464u));
      hw[2 * c] = x_u32(__hmul2(__hsub2(x_h2(a), bias), s2));
      hw[2 * c + 1] = x_u32(__hmul2(__hsub2(x_h2(b), bias), s2));
    }
  }
}
}  // namespace
