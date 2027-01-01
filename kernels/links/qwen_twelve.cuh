// SPDX-License-Identifier: Apache-2.0
// Weight loaders for Qwen4's written-round dense products: FP16 rows (Half) and twelve-bit coalesced units (Twelve).
//
// Twelve-bit unit layout for an [N, K] matrix (N % 8 == 0, K % 128 == 0):
//   [strip (N/8)][unit (K/128)][load (3)][lane (32)] of uint4 = 1,536 bytes/unit = 12 whole 128-byte L2 lines.
// Inside each unit, lane l (0..31) owns Seat(l).line = (l & 3) + (l >> 4) * 4 and Seat(l).group = (l >> 2) & 3,
// loading three coalesced uint4s (512 contiguous bytes per warp per load) that open via honeypot::twelve::open()
// into four eight-weight FP16 vectors for steps j = 0..3 at columns unit * 128 + (4 * j + group) * 8 .. +7,
// scaled by 2^(3 - by). Multiplying the final FP32 sum by scale = 2^(by - 3) recovers exact FP16 bits wherever
// the weights are held exactly in twelve bits.
#pragma once
#include "../common/twelve.cuh"
#include "qwen_tiles.cuh"

namespace honeypot::qwen::weights {

// Always 0, unknown to the compiler: sequences memory requests behind `v`.
__device__ __forceinline__ int after(unsigned v) {
  int none;
  asm volatile("popc.b32 %0, %1;\n\tshr.u32 %0, %0, 6;" : "=&r"(none) : "r"(v));
  return none;
}

template <class T, class U>
__device__ __forceinline__ const T* as_ptr(const U* p) {
  return reinterpret_cast<const T*>(p);
}

// Default FP16 row-major weight loader: identical instructions and memory traffic to the original FP16 loops.
struct Half {
  using Source = const half*;
  using Strip = const half*;
  static constexpr bool Scaled = false;

  struct ProjectHeld {
    uint4 v[4];
  };

  __device__ __forceinline__ static bool present(Source matrix) { return matrix != nullptr; }
  __device__ __forceinline__ static Strip strip(Source matrix, int row0) { return matrix + size_t(row0) * Hidden; }
  __device__ __forceinline__ static float scale_of(Source) { return 1.f; }
  __device__ __forceinline__ static const uint4* project_ptr(Strip base, int warp, int, Seat seat) {
    return as_ptr<uint4>(base + size_t(seat.line) * Hidden + warp * (Hidden / 8)) + seat.group;
  }
  __device__ __forceinline__ static const uint4* next_unit(const uint4* w, int u) { return w + 16 * u; }
  __device__ __forceinline__ static void load_unit(ProjectHeld& held, const uint4* w) {
#pragma unroll
    for (int i = 0; i < 4; ++i) held.v[i] = __ldcs(w + 4 * i);
  }
  template <class Use>
  __device__ __forceinline__ static void step_unit(ProjectHeld& held, const uint4* then_w, bool fetch, const Use& use) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      use(i, held.v[i]);
      if (fetch) held.v[i] = __ldcs(then_w + 4 * i);
    }
  }
  __device__ __forceinline__ static void prefetch_project(Strip part, int t) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(as_ptr<char>(part + size_t(t >> 5) * Hidden) + ((t >> 2 & 7) * 8 + 4 + (t & 3)) * 64));
  }

  template <int Eights, int C, class From>
  __device__ __forceinline__ static void out_mul(int rank, int rows, Piece* sums, int number, Source matrix, const From& seen, int warp, int, Seat seat) {
    constexpr int Seen = 1024, Chunks = 4 / C, Steps = Seen / 8 / 8;
    if constexpr (C == 4) {
      const uint4* w = as_ptr<uint4>(matrix + size_t(number * 32 + warp / 2 * 8 + seat.line) * 4096 + rank * Seen + warp % 2 * (Seen / 2)) + seat.group;
      uint4 weights[Steps];
#pragma unroll
      for (int i = 0; i < Steps; ++i) weights[i] = __ldcs(w + 4 * i + (i < 4 ? 0 : after(weights[i - 4].x)));
      const auto x_rows = seen(0);
#pragma unroll
      for (int e = 0; e < Eights; ++e) {
        const int row = min(e * Rows + seat.line, rows - 1);
        const auto x = x_rows(row, warp % 2, seat.group);
        Tile sum;
        sum.clear();
#pragma unroll
        for (int i = 0; i < Steps; ++i) eight(sum, x[i], weights[i]);
        put_piece(sums + e * 32, warp * 4 + seat.group, sum);
      }
    } else {
      const uint4* const w0 = as_ptr<uint4>(matrix + size_t(number * 32 + warp / 2 * 8 + seat.line) * 4096 + warp % 2 * (Seen / 2)) + seat.group;
      uint4 weights[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) weights[i] = __ldcs(w0 + 4 * i);
      if constexpr (Eights == 1) {
        // Ask ahead for steps 4..11 of chunk 0 into L2 (32 KB/side, 2.0 MiB across 64 sides) while seen(0) waits for output.
        if (!seat.group) {
#pragma unroll
          for (int i = 4; i < 12; ++i) asm volatile("prefetch.global.L2 [%0];" :: "l"(w0 + 4 * i));
        }
      }
      Tile sum[Eights];
#pragma unroll
      for (int e = 0; e < Eights; ++e) sum[e].clear();
#pragma unroll 1
      for (int c = 0; c < Chunks; ++c) {
        const uint4* const w = w0 + c * (Seen / 8);
        if constexpr (Eights == 1) {
          if (c > 0 && !seat.group) {
#pragma unroll
            for (int i = 4; i < 12; ++i) asm volatile("prefetch.global.L2 [%0];" :: "l"(w + 4 * i));
          }
        }
        const auto x_rows = seen(c);
        const uint4* const wn = w + (Seen / 8);
#pragma unroll
        for (int i = 0; i < Steps; ++i) {
          const uint4 ww = weights[i % 4];
#pragma unroll
          for (int e = 0; e < Eights; ++e) {
            const int row = min(e * Rows + seat.line, rows - 1);
            eight(sum[e], x_rows(row, warp % 2, seat.group)[i], ww);
          }
          if (i + 4 < Steps) weights[i % 4] = __ldcs(w + 4 * (i + 4));
          else if (c + 1 < Chunks) weights[i % 4] = __ldcs(wn + 4 * (i + 4 - Steps));
        }
        if (c + 1 < Chunks) __syncthreads();
      }
#pragma unroll
      for (int e = 0; e < Eights; ++e) put_piece(sums + e * 32, warp * 4 + seat.group, sum[e]);
    }
  }

  template <int C>
  __device__ __forceinline__ static const uint4* down_ptr(Source down, int rank, int stripe, int warp, int, Seat seat, int at, int) {
    constexpr int Own = 64;  // Inner / Cards (256 / 4); on 1 card stripe = 0..3 covers all 256 rows.
    return as_ptr<uint4>(down + size_t((C == 4 ? rank : stripe) * Own + warp * 8 + seat.line) * (4 * Hidden) + at) + seat.group;
  }
  template <int Eights>
  __device__ __forceinline__ static void down_mul(ProjectHeld& held, const uint4* wn, const int (&even)[Eights], const int (&odd)[Eights], const Four& piece) {
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      Tile sum;
      sum.clear();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        eight(sum, at_spot<uint4>((i & 1 ? odd : even)[e] + 4 * (i & ~1) * 16), held.v[i]);
        if (wn && e == Eights - 1) held.v[i] = __ldcs(wn + 4 * i);
      }
      piece.put(sum, e * 32);
    }
  }
  __device__ __forceinline__ static const uint4* up_ptr(Source up, int first, int warp, int, Seat seat) {
    return as_ptr<uint4>(up + size_t(warp / 2 * Hidden + first + seat.line) * 256 + warp % 2 * 128) + seat.group;
  }
  template <int Eights>
  __device__ __forceinline__ static void up_mul(const ProjectHeld& held, const int (&even)[Eights], const int (&odd)[Eights], const Four& piece) {
#pragma unroll
    for (int e = 0; e < Eights; ++e) {
      Tile sum;
      sum.clear();
#pragma unroll
      for (int i = 0; i < 4; ++i) eight(sum, at_spot<uint4>((i & 1 ? odd : even)[e] + 4 * (i & ~1) * 16), held.v[i]);
      piece.put(sum, e * 32);
    }
  }
  __device__ __forceinline__ static const uint4* shared_up_ptr(Source matrix, int column, int line, int piece) {
    return as_ptr<uint4>(matrix) + (column * 8 + line) * (Hidden / 8) + piece * 16;
  }
  __device__ __forceinline__ static const uint4* shared_down_ptr(Source matrix, int panel, int group, int line, int warp, int slice_offset) {
    return as_ptr<uint4>(matrix) + (panel * 32 + group * 8 + line) * (512 / 8) + slice_offset + warp;
  }
};

// Twelve-bit coalesced unit weight loader.
struct Twelve {
  struct Source {
    const uint4* codes;
    float scale;
  };
  using Strip = const uint4*;
  static constexpr bool Scaled = true;
  static constexpr int UnitWords = 96;  // 3 loads * 32 lanes of uint4 = 1,536 bytes = 12 whole L2 lines

  struct ProjectHeld {
    uint4 v[3];
  };

  __device__ __forceinline__ static bool present(Source matrix) { return matrix.codes != nullptr; }
  __device__ __forceinline__ static Strip strip(Source matrix, int row0) { return matrix.codes + size_t(row0 / 8) * (Hidden / 128) * UnitWords; }
  __device__ __forceinline__ static float scale_of(Source matrix) { return matrix.scale; }
  __device__ __forceinline__ static const uint4* project_ptr(Strip base, int warp, int lane, Seat) { return base + warp * 2 * UnitWords + lane; }
  __device__ __forceinline__ static const uint4* next_unit(const uint4* w, int u) { return w + u * UnitWords; }
  __device__ __forceinline__ static void load_unit(ProjectHeld& held, const uint4* w) {
    held.v[0] = __ldcs(w);
    held.v[1] = __ldcs(w + 32);
    held.v[2] = __ldcs(w + 64);
  }
  template <class Use>
  __device__ __forceinline__ static void step_unit(ProjectHeld& held, const uint4* then_w, bool fetch, const Use& use) {
    const uint4 a = held.v[0], b = held.v[1], c = held.v[2];
    use(0, twelve::open(a.x, a.y, a.z));
    if (fetch) held.v[0] = __ldcs(then_w);
    use(1, twelve::open(a.w, b.x, b.y));
    if (fetch) held.v[1] = __ldcs(then_w + 32);
    use(2, twelve::open(b.z, b.w, c.x));
    if (fetch) held.v[2] = __ldcs(then_w + 64);
    use(3, twelve::open(c.y, c.z, c.w));
  }
  __device__ __forceinline__ static void prefetch_project(Strip part, int t) {
    const int warp = t >> 5, lane = t & 31;
    if (lane < 24) asm volatile("prefetch.global.L2 [%0];" :: "l"(as_ptr<char>(part + (warp * 2 + 1) * UnitWords) + lane * 64));
  }

  template <int Eights, int C, class From>
  __device__ __forceinline__ static void out_mul(int rank, int rows, Piece* sums, int number, Source matrix, const From& seen, int warp, int lane, Seat seat) {
    constexpr int Chunks = 4 / C, UnitsPerHalf = 4, UnitsPerChunk = 8, UnitsPerStrip = 32;
    const int s = number * 4 + warp / 2;
    if constexpr (C == 4) {
      const uint4* const w = matrix.codes + (size_t(s) * UnitsPerStrip + rank * UnitsPerChunk + (warp % 2) * UnitsPerHalf) * UnitWords + lane;
      uint4 held[UnitsPerHalf][3];
#pragma unroll
      for (int u = 0; u < UnitsPerHalf; ++u) {
        const int dep = u ? after(held[u - 1][0].x) : 0;
        const uint4* const p = w + u * UnitWords + dep;
        held[u][0] = __ldcs(p);
        held[u][1] = __ldcs(p + 32);
        held[u][2] = __ldcs(p + 64);
      }
      const auto x_rows = seen(0);
#pragma unroll
      for (int e = 0; e < Eights; ++e) {
        const int row = min(e * Rows + seat.line, rows - 1);
        const auto x = x_rows(row, warp % 2, seat.group);
        Tile sum;
        sum.clear();
#pragma unroll
        for (int u = 0; u < UnitsPerHalf; ++u) {
          const uint4 a = held[u][0], b = held[u][1], c = held[u][2];
          eight(sum, x[u * 4 + 0], twelve::open(a.x, a.y, a.z));
          eight(sum, x[u * 4 + 1], twelve::open(a.w, b.x, b.y));
          eight(sum, x[u * 4 + 2], twelve::open(b.z, b.w, c.x));
          eight(sum, x[u * 4 + 3], twelve::open(c.y, c.z, c.w));
        }
        put_piece(sums + e * 32, warp * 4 + seat.group, sum);
      }
    } else {
      const uint4* const w0 = matrix.codes + (size_t(s) * UnitsPerStrip + (warp % 2) * UnitsPerHalf) * UnitWords + lane;
      ProjectHeld held;
      load_unit(held, w0);
      Tile sum[Eights];
#pragma unroll
      for (int e = 0; e < Eights; ++e) sum[e].clear();
#pragma unroll 1
      for (int c = 0; c < Chunks; ++c) {
        const uint4* const wc = w0 + c * UnitsPerChunk * UnitWords;
        if constexpr (Eights == 1) {
          if (lane < 24) {
            const char* const p = as_ptr<char>(wc) + lane * 48;  // wc holds +lane*16 -> +lane*64
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p + 1 * UnitWords * int(sizeof(uint4))));
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p + 2 * UnitWords * int(sizeof(uint4))));
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p + 3 * UnitWords * int(sizeof(uint4))));
          }
        }
        const auto x_rows = seen(c);
        const uint4* const wn = wc + UnitsPerChunk * UnitWords;
#pragma unroll 1
        for (int u = 0; u < UnitsPerHalf; ++u) {
          const bool inside = u + 1 < UnitsPerHalf;
          const bool fetch = inside || c + 1 < Chunks;
          const uint4* const next_u = inside ? (wc + (u + 1) * UnitWords) : wn;
          step_unit(held, next_u, fetch, [&](int j, uint4 ww) {
#pragma unroll
            for (int e = 0; e < Eights; ++e) {
              const int row = min(e * Rows + seat.line, rows - 1);
              eight(sum[e], x_rows(row, warp % 2, seat.group)[u * 4 + j], ww);
            }
          });
        }
        if (c + 1 < Chunks) __syncthreads();
      }
#pragma unroll
      for (int e = 0; e < Eights; ++e) put_piece(sums + e * 32, warp * 4 + seat.group, sum[e]);
    }
  }

  template <int C>
  __device__ __forceinline__ static const uint4* down_ptr(Source down, int rank, int stripe, int warp, int lane, Seat, int, int number) {
    constexpr int StripsPerStripe = 8;  // 64 rows / 8 = 8 strips per stripe (4 stripes = 32 strips = 256 rows).
    const int s = (C == 4 ? rank : stripe) * StripsPerStripe + warp;
    return down.codes + (size_t(s) * 64 + number) * UnitWords + lane;
  }
  __device__ __forceinline__ static void prefetch_down_stripes(Source down, int warp, int lane, int number) {
    if (lane >= 24) return;
#pragma unroll
    for (int stripe = 1; stripe < 4; ++stripe) {
      const int s = stripe * 8 + warp;
      asm volatile("prefetch.global.L2 [%0];" :: "l"(as_ptr<char>(down.codes + (size_t(s) * 64 + number) * UnitWords) + lane * 64));
    }
  }
  __device__ __forceinline__ static void prefetch_down_stripe(Source down, int stripe, int warp, int lane, int number) {
    if (lane >= 24) return;
    const int s = stripe * 8 + warp;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(as_ptr<char>(down.codes + (size_t(s) * 64 + number) * UnitWords) + lane * 64));
  }
  template <int Eights>
  __device__ __forceinline__ static void down_mul(ProjectHeld& held, const uint4* wn, const int (&even)[Eights], const int (&odd)[Eights], const Four& piece) {
    Tile sum[Eights];
#pragma unroll
    for (int e = 0; e < Eights; ++e) sum[e].clear();
    step_unit(held, wn, wn != nullptr, [&](int j, uint4 ww) {
#pragma unroll
      for (int e = 0; e < Eights; ++e) eight(sum[e], at_spot<uint4>((j & 1 ? odd : even)[e] + 4 * (j & ~1) * 16), ww);
    });
#pragma unroll
    for (int e = 0; e < Eights; ++e) piece.put(sum[e], e * 32);
  }
  __device__ __forceinline__ static const uint4* up_ptr(Source up, int first, int warp, int lane, Seat) {
    const int s = (warp / 2) * (Hidden / 8) + first / 8;
    return up.codes + (size_t(s) * 2 + (warp % 2)) * UnitWords + lane;
  }
  __device__ __forceinline__ static void prefetch_up_unit(Source up, int first, int warp, int lane) {
    if (lane >= 24) return;
    const int s = (warp / 2) * (Hidden / 8) + first / 8;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(as_ptr<char>(up.codes + (size_t(s) * 2 + (warp % 2)) * UnitWords) + lane * 64));
  }
  template <int Eights>
  __device__ __forceinline__ static void up_mul_next(ProjectHeld& held, const uint4* wn, const int (&even)[Eights], const int (&odd)[Eights], const Four& piece) {
    down_mul(held, wn, even, odd, piece);
  }
  template <int Eights>
  __device__ __forceinline__ static void up_mul(const ProjectHeld& held, const int (&even)[Eights], const int (&odd)[Eights], const Four& piece) {
    Tile sum[Eights];
#pragma unroll
    for (int e = 0; e < Eights; ++e) sum[e].clear();
    ProjectHeld copy = held;
    step_unit(copy, nullptr, false, [&](int j, uint4 ww) {
#pragma unroll
      for (int e = 0; e < Eights; ++e) eight(sum[e], at_spot<uint4>((j & 1 ? odd : even)[e] + 4 * (j & ~1) * 16), ww);
    });
#pragma unroll
    for (int e = 0; e < Eights; ++e) piece.put(sum[e], e * 32);
  }
  // Shared expert gate/up [512, 2048] packed as [strip (64)][warp4 (4)][unit (4)][load (3)][lane (32)] of uint4.
  // Each unit holds 4 consecutive 8-packs of (warp4*4 + group)*16 + unit*4 + j, matching FP16 shared_up's exact reduction order.
  __device__ __forceinline__ static const uint4* shared_up_ptr(Source matrix, int column, int warp4, int lane) {
    return matrix.codes + ((size_t(column) * 4 + warp4) * 4) * UnitWords + lane;
  }
  // Shared expert down [2048, 512] packed as [panel (64)][warp (16)][load (3)][lane (32)] of uint4 (1 card, 4 slices per unit).
  __device__ __forceinline__ static const uint4* shared_down_ptr(Source matrix, int panel, int warp, int lane) {
    return matrix.codes + (size_t(panel) * 16 + warp) * UnitWords + lane;
  }
  __device__ __forceinline__ static uint4 open_step(const ProjectHeld& held, int j) {
    const uint4 a = held.v[0], b = held.v[1], c = held.v[2];
    return j == 0 ? twelve::open(a.x, a.y, a.z) : j == 1 ? twelve::open(a.w, b.x, b.y) : j == 2 ? twelve::open(b.z, b.w, c.x) : twelve::open(c.y, c.z, c.w);
  }
};

}  // namespace honeypot::qwen::weights
