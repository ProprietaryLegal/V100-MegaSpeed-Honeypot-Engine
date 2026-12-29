// SPDX-License-Identifier: Apache-2.0
// A test module loaded directly by ladder.py. Build from here with CUDA 12.8:
// nvcc -std=c++20 -O3 -Wno-deprecated-gpu-targets -arch=compute_70 -ptx ladder.cu -o OUT/ladder.ptx
// nvcc -std=c++20 -O3 -Wno-deprecated-gpu-targets -arch=sm_70 -cubin -Xptxas=-v,-warn-lmem-usage,-Werror ladder.cu -o OUT/ladder.cubin
#include "../tall.cuh"

namespace honeypot {
namespace {

// One launch does half the columns of each matrix. The two halves share 265,814,016 bytes of scratch.
struct Product {
  const uint2* codes;
  const uint8_t* scales;
  const uint4* input;
  uint4* expanded;
  half* output;
  float* dots;
  float gate, up;
  int height, width, columns, slab;
  unsigned increment;

  __device__ int panel(int place) const {
    return slab * (columns / (2 * Panel)) + place / 2 + (place & 1) * (columns / Panel);
  }
};

struct Weights {
  uint4 first, second, third, fourth;
};

__device__ __forceinline__ Weights decode(uint2 a, uint2 b, uint8_t s, uint8_t t) {
  const half2 x = scale_pair(s), y = scale_pair(t);
  return {eight_of_panel(a.x, x), eight_of_panel(a.y, x), eight_of_panel(b.x, y), eight_of_panel(b.y, y)};
}

// Same K order as the codes, with four vectors per lane in place of two groups of codes and scales.
extern "C" __global__ void expand(Product p) {
  const int lane = threadIdx.x % 32, item = blockIdx.x * 8 + threadIdx.x / 32;
  const int steps = p.width / Step;
  const int from = (p.panel(item / steps) * steps + item % steps) * 64 + lane;
  const Weights w = decode(p.codes[from], p.codes[from + 32], p.scales[from], p.scales[from + 32]);
  uint4* to = p.expanded + item * 128 + lane;
  to[0] = w.first;
  to[32] = w.second;
  to[64] = w.third;
  to[96] = w.fourth;
}

enum class Stage { Registers, Shared, Unpack, L2, RowsInMemory, WeightsInMemory, Output };

template <bool Half, Stage At>
__device__ __forceinline__ void run(Product p) {
  __shared__ Buffer buffers[2];
  constexpr bool fetch_weights = At >= Stage::WeightsInMemory;
  constexpr bool unpack = !Half && At >= Stage::Unpack;
  const Tall a{Matrix(p.codes, p.scales, p.width), p.input, {}, p.height, 2 * p.columns / Panel,
               p.height / Rows, p.columns / Panels / Panel};
  const Spot spot(a);
  const int t = threadIdx.x, warp = t / 32, lane = t % 32, top = spot.down * Rows;
  const int place = spot.across * Panels + warp, steps = p.width / Step;
  const Seat seat(lane);
  Load next(a, At == Stage::L2 ? 0 : top, p.panel(place));
  Weights w;
  if constexpr (!fetch_weights) {
    next.bring(0);
    if constexpr (!unpack) w = decode(next.c0, next.c1, next.s0, next.s1);
  }
  const auto bring = [&](int step, bool needed) {
    if constexpr (fetch_weights && unpack) {
      next.bring(step, needed);
    } else if constexpr (At >= Stage::L2) {
      // First isolate a 128 × 6656 tile (1.625 MiB) with L1 bypassed. Then use the serving row stream.
      const auto row = [&](const uint4* address) {
        return At == Stage::L2 ? __ldcg(address + 4 * step) : __ldcs(address + 4 * step);
      };
      next.a0 = needed ? row(next.upper) : uint4{};
      next.a1 = needed ? row(next.lower) : uint4{};
      if constexpr (fetch_weights) {
        if (needed) {
          const uint4* from = p.expanded + (place * steps + step) * 128 + lane;
          w = {__ldcs(from), __ldcs(from + 32), __ldcs(from + 64), __ldcs(from + 96)};
        } else {
          w = {};
        }
      }
    }
  };
  const auto put = [&](Buffer& b) {
    // An increment of zero, unknown to ptxas, keeps decoding inside the loop. Charge six adds
    // to both forms from shared through rows. Without this the assembler hoists all 17 HMUL2.
    if constexpr (!fetch_weights && At != Stage::Registers) {
      if constexpr (unpack) {
        next.c0.x += p.increment;
        next.c0.y += p.increment;
        next.c1.x += p.increment;
        next.c1.y += p.increment;
        next.s0 += p.increment;
        next.s1 += p.increment;
      } else {
        w.first.x += p.increment;
        w.first.y += p.increment;
        w.second.x += p.increment;
        w.second.y += p.increment;
        w.third.x += p.increment;
        w.fourth.x += p.increment;
      }
    }
    if constexpr (unpack) {
      next.put_down(b);
    } else {
      const int r = t / 4, c = warp * Panel + seat.group * 8 + seat.line;
      b.left[r][(t % 4) ^ stagger(r)] = next.a0;
      b.left[r + Rows / 2][(t % 4) ^ stagger(r)] = next.a1;
      b.right[c][0 ^ stagger(c)] = w.first;
      b.right[c][1 ^ stagger(c)] = w.second;
      b.right[c][2 ^ stagger(c)] = w.third;
      b.right[c][3 ^ stagger(c)] = w.fourth;
    }
  };
  bring(0, true);
  put(buffers[0]);
  bring(1, true);
  const int row_base = (warp >> 2) * WarpRows + (seat.group >> 1) * 8;
  const int col_base = (warp & 3) * WarpPanels * Panel + (seat.group & 1) * 8;
  const int row = row_base + seat.line, column = col_base + seat.line;
  struct Pair {
    uint4 left[TileRows], right[TileColumns];
  };
  const auto read = [&](const Buffer& b, int k) {
    Pair pair;
#pragma unroll
    for (int j = 0; j < TileColumns; ++j) pair.right[j] = ahead(&b.right[column + j * 16][k ^ stagger(column)]);
#pragma unroll
    for (int i = 0; i < TileRows; ++i) pair.left[i] = ahead(&b.left[row + i * 16][k ^ stagger(row)]);
    return pair;
  };
  Tile sums[TileRows][TileColumns]{};
  __syncthreads();
  Pair coming = read(buffers[0], 0);
#pragma unroll 1
  for (int step = 0; step < steps; ++step) {
#pragma unroll
    for (int k = 0; k < Step / 8; ++k) {
      const Pair use = coming;
      if constexpr (At != Stage::Registers) {
        Buffer& other = buffers[(step + 1) & 1];
        if (k + 1 == Step / 8) {
          __syncthreads();
          coming = read(other, 0);
        } else {
          coming = read(buffers[step & 1], k + 1);
        }
        if (k == 0) {
          put(other);
          bring(step + 2, step + 2 < steps);
        }
      }
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < TileRows; ++i)
#pragma unroll
          for (int j = 0; j < TileColumns; ++j) {
            const uint4 l = use.left[i], r = use.right[j];
            sums[i][j].add_row_column(h ? make_uint2(l.z, l.w) : make_uint2(l.x, l.y),
                                      h ? make_uint2(r.z, r.w) : make_uint2(r.x, r.y));
          }
    }
  }
  const int base = p.slab * (p.columns / 2) + (spot.across * 4 + (warp & 3)) * Panel;
  if constexpr (At != Stage::Output) {
    // Keep every accumulator chain live. Only one of the 256 dots per tile leaves the warp.
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < TileRows; ++i)
#pragma unroll
        for (int j = 0; j < TileColumns; ++j) {
          const int col = base + j / 2 * p.columns + j % 2 * 16;
          p.dots[((top + row_base) / 16 + i) * (2 * p.columns / 16) + col / 16] = sums[i][j].v0;
        }
    }
  } else {
    const auto times = [&](float g, float u) { return silu(g * (p.gate * Undone)) * (u * (p.up * Undone)); };
#pragma unroll
    for (int j = 0; j < TileColumns / 2; ++j)
#pragma unroll
      for (int i = 0; i < TileRows; ++i) {
        const Tile &g = sums[i][j], &u = sums[i][j + TileColumns / 2];
        const int r = top + row_base + seat.row + i * 16, c = base + j * 16 + (seat.group & 1) * 8 + (seat.column & 7);
        const auto store = [&](int dr, int dc, float x, float y) {
          *reinterpret_cast<half2*>(p.output + (r + dr) * p.columns + c + dc) = __floats2half2_rn(x, y);
        };
        store(0, 0, times(g.v0, u.v0), times(g.v1, u.v1));
        store(0, 4, times(g.v4, u.v4), times(g.v5, u.v5));
        store(2, 0, times(g.v2, u.v2), times(g.v3, u.v3));
        store(2, 4, times(g.v6, u.v6), times(g.v7, u.v7));
      }
  }
}

#define LADDER(name, half, stage) \
  extern "C" __global__ __launch_bounds__(Threads, 1) void name(Product p) { run<half, Stage::stage>(p); }
LADDER(packed_a, false, Registers)
LADDER(packed_b, false, Shared)
LADDER(packed_c, false, Unpack)
LADDER(packed_d, false, L2)
LADDER(packed_rows, false, RowsInMemory)
LADDER(packed_e, false, WeightsInMemory)
LADDER(packed_f, false, Output)
LADDER(half_a, true, Registers)
LADDER(half_b, true, Shared)
LADDER(half_c, true, Unpack)
LADDER(half_d, true, L2)
LADDER(half_rows, true, RowsInMemory)
LADDER(half_e, true, WeightsInMemory)
LADDER(half_f, true, Output)
#undef LADDER

}  // namespace
}  // namespace honeypot
