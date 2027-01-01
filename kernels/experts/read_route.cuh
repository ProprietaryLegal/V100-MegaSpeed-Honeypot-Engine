// SPDX-License-Identifier: Apache-2.0
// B rows (B in {8, 16, 32}) by all 256 experts on the tensor cores (8 warps, 256 threads),
// with identical linear K=32 HMMA.884 FP32 accumulation across all B so 64..4096 rows are
// bit-for-bit prefix invariant. Shared memory holds two K=32 stages (33-36 KiB), then
// becomes scores[B][256] for winners().
#pragma once

constexpr int Batch = 32;
constexpr int RouteThreads = 256;

template <int B>
struct RouteStage {
  uint4 x[B][4], w[256][4];
  __device__ static __forceinline__ int slot(int r, int k) {
    return k ^ ((r >> 1) & 1) ^ ((r >> 2) & 2);
  }
};

template <int B>
union RouteRoom {
  RouteStage<B> stage[2];
  float scores[B][256];
};

template <int B>
__device__ __forceinline__ void read_route_body(experts_route_t a) {
  static_assert(B == 8 || B == 16 || B == 32);
  constexpr int TR = B == 32 ? 2 : 1;
  constexpr int TC = B == 8 ? 1 : 2;
  constexpr int RowBand = TR * 8;
  constexpr int ColBand = TC * 32;
  __shared__ RouteRoom<B> room;
  const int t = threadIdx.x, warp = t >> 5, first = blockIdx.x * B;
  const honeypot::Seat seat(t & 31);
  const int wy = B == 8 ? 0 : (warp >> 2);
  const int wx = B == 8 ? warp : (warp & 3);
  const int r_in = t >> 2, c_in = t & 3;
  const int x_row = min(first + r_in, a.rows - 1);
  const uint4* w_base = reinterpret_cast<const uint4*>(h(a.router) + r_in * 2048) + c_in;

  uint4 x_reg{}, w_reg[4];
  const auto fetch = [&](int step) {
    const int off = step * 4;
    if (r_in < B) x_reg = reinterpret_cast<const uint4*>(h(a.hidden) + x_row * 2048)[c_in + off];
#pragma unroll
    for (int i = 0; i < 4; ++i) w_reg[i] = __ldg(w_base + i * (64 * 256) + off);
  };
  const auto put = [&](RouteStage<B>& s) {
    if (r_in < B) s.x[r_in][RouteStage<B>::slot(r_in, c_in)] = x_reg;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      s.w[r_in + i * 64][RouteStage<B>::slot(r_in + i * 64, c_in)] = w_reg[i];
  };

  fetch(0);
  put(room.stage[0]);
  honeypot::Tile acc[TR][TC]{};
  __syncthreads();
#pragma unroll 1
  for (int step = 0; step < 64; ++step) {
    if (step + 1 < 64) fetch(step + 1);
    const RouteStage<B>& now = room.stage[step & 1];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      uint4 b[TC];
#pragma unroll
      for (int j = 0; j < TC; ++j) {
        const int c = wx * ColBand + j * 32 + seat.group * 8 + seat.line;
        b[j] = now.w[c][RouteStage<B>::slot(c, k)];
      }
#pragma unroll
      for (int i = 0; i < TR; ++i) {
        const int r = wy * RowBand + i * 8 + seat.line;
        const uint4 v = now.x[r][RouteStage<B>::slot(r, k)];
#pragma unroll
        for (int j = 0; j < TC; ++j) {
          acc[i][j].add_row_column(make_uint2(v.x, v.y), make_uint2(b[j].x, b[j].y));
          acc[i][j].add_row_column(make_uint2(v.z, v.w), make_uint2(b[j].z, b[j].w));
        }
      }
    }
    if (step + 1 < 64) put(room.stage[(step + 1) & 1]);
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TR; ++i) {
    const int r0 = wy * RowBand + i * 8 + seat.row;
#pragma unroll
    for (int j = 0; j < TC; ++j) {
      const int c0 = wx * ColBand + j * 32 + seat.column;
      const honeypot::Tile& v = acc[i][j];
      room.scores[r0][c0] = v.v0;
      room.scores[r0][c0 + 1] = v.v1;
      room.scores[r0][c0 + 4] = v.v4;
      room.scores[r0][c0 + 5] = v.v5;
      room.scores[r0 + 2][c0] = v.v2;
      room.scores[r0 + 2][c0 + 1] = v.v3;
      room.scores[r0 + 2][c0 + 4] = v.v6;
      room.scores[r0 + 2][c0 + 5] = v.v7;
    }
  }
  __syncthreads();
#pragma unroll
  for (int r = warp; r < B; r += 8) {
    if (first + r < a.rows) winners(a, first + r, lane(), room.scores[r]);
  }
}

template <int B>
__global__ __launch_bounds__(RouteThreads, 2) void read_route_b(experts_route_t a) {
  read_route_body<B>(a);
}

__global__ __launch_bounds__(RouteThreads, 2) void read_route(experts_route_t a) {
  read_route_body<Batch>(a);
}
