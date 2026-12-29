// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "round.cuh"
#include "../state/rows.cuh"

namespace honeypot::links::nano {
using rows::h;
using rows::sigmoid;

__device__ __forceinline__ void post(const Mail& m, int row, int c, float x, float y) {
  const unsigned turn = m.head(row).turn[c / PieceWidth];
  const unsigned word = pack(x, y) | mark(turn);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    if (i < m.cards) m.row(i, m.rank, row, turn)[c / 2] = word;
}

template <int Width>
__device__ __forceinline__ void receive(const Mail& m, int r, half* values) {
  MailHead& head = m.head(r);
  for (int p = threadIdx.x / 32; p < Width / PieceWidth; p += blockDim.x / 32) {
    const unsigned turn = head.turn[p];
    uint4 x = m.cards == 4 ? row_of_all<4>(m, r, p, turn) : row_of_all<2>(m, r, p, turn);
    put_fours(reinterpret_cast<uint4*>(values), p, x);
    __syncwarp();
    if (!(threadIdx.x & 31)) head.turn[p] = turn + 1;
  }
  __syncthreads();
}

__device__ __forceinline__ float inverse(float value, int width) {
  __shared__ float sums[8];
  const int lane = threadIdx.x & 31;
  value = warp_sum(value);
  if (!lane) sums[threadIdx.x / 32] = value;
  __syncthreads();
  return rsqrtf(warp_sum(lane < int(blockDim.x / 32) ? sums[lane] : 0.f) / width + 1.e-5f);
}

template <bool Many, int Parts, bool InHall = false>
__device__ __forceinline__ void residual(const Mail& m, const links_nano_wide_t& a, int r, half* update) {
  receive<3072>(m, r, update);
  half* x = h(a.wide) + r * a.streams * 3072;
  float keep[3], write[3], read[3];
  if (a.streams == 3) {
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      keep[s] = 1.f - .1f * sigmoid(-float(h(a.retention)[s]));
      write[s] = 2.f * sigmoid(float(h(a.write)[s]));
      read[s] = a.read ? sigmoid(float(h(a.read)[s])) : 0.f;
    }
  }

  // A row has the same RMS reduction tree in either projection grid.
  // Extra warps of the long tile contribute zero to the final shuffle.
  constexpr int stride = 8 * Parts;
  // On a short write every lane owns the same columns through the
  // normalization. Keep their mixed values, including half rounding.
  constexpr int columns = 3072 / stride;
  // A walk has 256 threads and spare shared space after the update.
  // Holding 48 mixed floats per lane would spill into local memory.
  constexpr bool in_registers = !Many && !InHall;
  float mixed[in_registers ? columns : 1];
  float* shared = reinterpret_cast<float*>(update + 3072);
  float squares = 0;
#pragma unroll (in_registers ? columns : 1)
  for (int i = 0; threadIdx.x < stride && i < columns; ++i) {
    int j = threadIdx.x + i * stride;
    float y = float(update[j]);
    if (a.routed) y += float(h(a.routed)[r * 3072 + j]);
    float z = 0;
    if (a.streams == 1) {
      const half next = float(x[j]) + y;
      x[j] = next;
      z = float(next);
    } else {
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        half& v = x[s * 3072 + j];
        const half next = keep[s] * float(v) + write[s] * y;
        v = next;
        z += read[s] * float(next);
      }
    }
    if constexpr (in_registers) mixed[i] = z;
    if constexpr (InHall) shared[j] = z;
    squares += z * z;
  }
  if (!a.norm) return;
  float scale = inverse(squares, 3072);
  if (in_registers && threadIdx.x >= stride) return;
#pragma unroll (in_registers ? columns : 1)
  for (int i = 0; i < (in_registers ? columns : 12); ++i) {
    int j = threadIdx.x + i * (in_registers ? stride : 256);
    float z = 0;
    if constexpr (in_registers) z = mixed[i];
    else if constexpr (InHall) z = shared[j];
    else if (a.streams == 1) z = float(x[j]);
    else {
#pragma unroll
      for (int s = 0; s < 3; ++s) z += read[s] * float(x[s * 3072 + j]);
    }
    h(a.output)[r * 3072 + j] = z * scale * float(h(a.norm)[j]);
  }
}

__device__ __forceinline__ void normalize_latent(const Mail& m, const links_nano_latent_t& a, int row, half* values) {
  receive<768>(m, row, values);
  float squares = 0;
  for (int j = threadIdx.x; threadIdx.x < 64 && j < 768; j += 64)
    squares += float(values[j]) * float(values[j]);
  float scale = inverse(squares, 768);
  for (int j = threadIdx.x; j < 768; j += blockDim.x)
    h(a.mid)[row * 768 + j] = float(values[j]) * scale * float(h(a.norm)[j]);
}

}  // namespace honeypot::links::nano
