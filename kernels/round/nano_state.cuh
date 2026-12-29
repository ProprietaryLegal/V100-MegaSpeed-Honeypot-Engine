// SPDX-License-Identifier: Apache-2.0
// The recurrent mixer of Nano's layers in a walk: the sums and corrections of state/nano_rows.cuh, to the last bit, in another order of the work. There the filters, the matrices and their
// outputs are launches behind each other, and a warp loads what a row needs when it comes to that row; beside the experts' codes every such load takes 2,000 steps of the clock (MEASURED on a
// V100: 48 us of a layer for four rows). Here a block filters the channels that its columns need by itself, and everything is on its way at once.
#pragma once
#include "../state/nano_rows.cuh"
#include "nano_list.cuh"

namespace honeypot::nano {

// A block has sixteen columns of one head's matrix, two a warp, and goes through eight rows of a chat at a time.
constexpr int Columns16 = 16, Stretch = 8;
struct StateRoom {
  float vectors[Stretch][4][128];  // of each row the head's three keys and its query
  float gain[Stretch][4], decay[Stretch], gate[Stretch][3], values[Stretch][3][Columns16], open[Stretch][Columns16];
  float matrix[2][Columns16][128 + 2];  // as a row leaves it: goes out while the next row is worked on. So wide that no load or store of a warp meets a bank twice
};
static_assert(sizeof(StateRoom) <= sizeof(walk::Hall::room));

__device__ __forceinline__ void recur_step(Here& here) {
  using namespace rows;
  const auto door = [&]() -> const state_gdp_t& { return here.step().as<state_gdp_t>(); };
  StateRoom& room = *reinterpret_cast<StateRoom*>(here.room());
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, heads = door().heads, width = 704 * heads;
  const auto two = [](const half* at) { return __ldcg(reinterpret_cast<const uint32_t*>(at)); };
  constexpr int Keys = 256, Pairs = Keys + 3 * Columns16 / 2;  // of channels: those of the four vectors, and those of the values

  bool waited = false;
  int done = 0;  // rows of this chat, if it has more than a stretch: then what they left lies where the next ones look for it
#pragma unroll 1
  for (int share = here.block(); share < door().groups * heads * 4; share += done ? 0 : here.step().blocks) {
    const int group = share / (heads * 4), head = share / 4 % heads, quarter = share % 4, first = quarter * Columns16;
    const int4 span = __ldcg(reinterpret_cast<const int4*>(ints(door().spans) + 4 * group));
    const int stride = heads * 128 * 64, begin = Eights == 1 ? 0 : done, rows = Eights == 1 ? span.y : min(span.y - begin, Stretch), front = span.x + begin;
    const bool ends = Eights == 1 || begin + rows == span.y, all = Eights == 1 || span.y <= Stretch;  // of a chat with more rows only the last one's state is kept, in the first bank
    const bool lives = span.z >= 0;
    half* const tail = h(door().tail) + size_t(max(span.z, 0)) * 10 * 3 * width;
    float* const state = f(door().state) + size_t(max(span.z, 0)) * 10 * stride + head * 128 * 64 + first;
    const auto channel = [&](int i) {
      return i < Keys ? (i / 64 == 3 ? head : heads + 3 * head + i / 64) * 128 + i % 64 * 2 : 512 * heads + (3 * head + (i - Keys) / 8) * 64 + first + (i - Keys) % 8 * 2;
    };
    const half* const raw = h(door().projected) + size_t(front) * heads * 772;
    // What is there already: taps, the rows before these, and the matrix.
    uint4 taps[2] = {};
    uint32_t past[2][3] = {}, now[2][Stretch] = {};
    float4 before[2] = {};
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int i = t + q * 256;
      if (lives && i < Pairs) {
        const int c = channel(i);
        taps[q] = __ldcg(reinterpret_cast<const uint4*>(h(door().taps) + 4 * c));
#pragma unroll
        for (int k = 0; k < 3; ++k) past[q][k] = two(begin ? raw + (k - 3) * heads * 772 + c : tail + k * width + c);
      }
      if (lives && !begin) before[q] = __ldcg(reinterpret_cast<const float4*>(state + i / 4 * 64 + i % 4 * 4));
    }
    if (!waited) here.wait(), waited = true;
    if (!lives) {
      for (int j = 0; j < span.y; ++j)
        if (t < Columns16) f(door().gated)[((span.x + j) * heads + head) * 64 + first + t] = 0;
      continue;
    }
#pragma unroll
    for (int q = 0; q < 2; ++q)
      if (t + q * 256 < Pairs)
#pragma unroll
        for (int j = 0; j < Stretch; ++j)
          if (j < rows) now[q][j] = two(raw + j * heads * 772 + channel(t + q * 256));
    // The few numbers of a row that no filter goes over.
    const int j = t / 8, what = t % 8;
    uint4 opened = {};
    half one{};
    if (j < rows) {
      const half* const from = raw + j * heads * 772;
      if (what < 2) opened = __ldcg(reinterpret_cast<const uint4*>(from + 704 * heads + head * 64 + first + what * 8));
      else if (what > 3) one = from[what == 7 ? 768 * heads + head : 769 * heads + head * 3 + what - 4];
    }
    const float slow = what == 7 ? -expf(float(h(door().decay)[head])) : 0, bias = what == 7 ? float(h(door().bias)[head]) : 0;

    if (!begin)
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int i = t + q * 256, column = i % 4 * 4;
        room.matrix[1][column][i / 4] = before[q].x, room.matrix[1][column + 1][i / 4] = before[q].y;
        room.matrix[1][column + 2][i / 4] = before[q].z, room.matrix[1][column + 3][i / 4] = before[q].w;
      }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int i = t + q * 256;
      if (i >= Pairs) continue;
      const float2 w01 = as_floats(taps[q].x), w23 = as_floats(taps[q].y), v01 = as_floats(taps[q].z), v23 = as_floats(taps[q].w);
      const bool keeps = i >= Keys || i / 64 == quarter;  // four blocks filter a head's vectors: each writes one of them down
      half* const down = tail + channel(i);
      uint32_t x = past[q][0], y = past[q][1], z = past[q][2];
#pragma unroll
      for (int j = 0; j < Stretch; ++j) {
        if (j >= rows) break;
        const uint32_t v = now[q][j];
        const float2 a = as_floats(x), b = as_floats(y), d = as_floats(z), e = as_floats(v);
        const float one = a.x * w01.x + b.x * w01.y + d.x * w23.x + e.x * w23.y, other = a.y * v01.x + b.y * v01.y + d.y * v23.x + e.y * v23.y;
        const half2 made = __floats2half2_rn(rows::silu(one), rows::silu(other));
        float2* const to = reinterpret_cast<float2*>(i < Keys ? &room.vectors[j][i / 64][i % 64 * 2] : &room.values[j][(i - Keys) / 8][(i - Keys) % 8 * 2]);
        *to = {__low2float(made), __high2float(made)};
        x = y, y = z, z = v;
        if (!keeps) continue;
        const auto keep = [&](int bank) {
          half* const at = down + size_t(bank) * 3 * width;
          *reinterpret_cast<uint32_t*>(at) = x, *reinterpret_cast<uint32_t*>(at + width) = y, *reinterpret_cast<uint32_t*>(at + 2 * width) = z;
        };
        const bool last = ends && j + 1 == rows;
        if (all || last) keep(all ? j + 1 : 1);
        if (last && span.w) keep(9);
      }
    }
    if (j < rows) {
      if (what < 2) {
        const float2 a = as_floats(opened.x), b = as_floats(opened.y), c = as_floats(opened.z), d = as_floats(opened.w);
        float4* const to = reinterpret_cast<float4*>(room.open[j] + what * 8);
        to[0] = {a.x, a.y, b.x, b.y}, to[1] = {c.x, c.y, d.x, d.y};
      } else if (what == 7) {
        const float x = float(one) + bias;
        room.decay[j] = expf(slow * (fmaxf(x, 0.f) + log1pf(expf(-fabsf(x)))));
      } else if (what > 3) room.gate[j][what - 4] = sigmoid(float(one));
    }
    __syncthreads();
#pragma unroll 1
    for (int i = warp; i < rows * 4; i += BlockWarps) {
      float squared = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float z = room.vectors[i / 4][i % 4][k * 32 + lane];
        squared += z * z;
      }
      const float g = rsqrtf(warp_sum(squared) + 1.e-6f);
      if (!lane) room.gain[i / 4][i % 4] = g;
    }
    float s[2][4];
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int k = 0; k < 4; ++k) s[c][k] = room.matrix[1][2 * warp + c][k * 32 + lane];
    __syncthreads();
    // What row j has left goes to the card's memory.
    const auto write = [&](int j) __attribute__((always_inline)) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int i = t + q * 256, column = i % 4 * 4;
        const float(&matrix)[Columns16][128 + 2] = room.matrix[j & 1];
        const float4 after = {matrix[column][i / 4], matrix[column + 1][i / 4], matrix[column + 2][i / 4], matrix[column + 3][i / 4]};
        const bool last = ends && j + 1 == rows;
        if (all || last) *reinterpret_cast<float4*>(state + size_t(all ? j + 1 : 1) * stride + i / 4 * 64 + i % 4 * 4) = after;
        if (last && span.w) *reinterpret_cast<float4*>(state + size_t(9) * stride + i / 4 * 64 + i % 4 * 4) = after;
      }
    };
#pragma unroll 1
    for (int j = 0; j < rows; ++j) {
      float part[4][4], gain[4], opens[2];
      const float decay = room.decay[j];
#pragma unroll
      for (int pass = 0; pass < 4; ++pass) {
        gain[pass] = room.gain[j][pass];
#pragma unroll
        for (int k = 0; k < 4; ++k) part[pass][k] = room.vectors[j][pass][k * 32 + lane];
      }
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        opens[c] = rows::silu(room.open[j][2 * warp + c]);
#pragma unroll
        for (int k = 0; k < 4; ++k) s[c][k] *= decay;
      }
#pragma unroll
      for (int pass = 0; pass < 4; ++pass) {
        float inner[2] = {};
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
          for (int c = 0; c < 2; ++c) inner[c] += s[c][k] * part[pass][k];
#pragma unroll
        for (int mask = 16; mask; mask >>= 1)
#pragma unroll
          for (int c = 0; c < 2; ++c) inner[c] += __shfl_xor_sync(~0u, inner[c], mask);
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int column = 2 * warp + c;
          // Round the projection before subtracting it from V, as in the shared query/key loop. An FMA here changes the saved state.
          const float value = __fmul_rn(inner[c], gain[pass]);
          if (pass == 3) {
            if (!lane) f(door().gated)[((front + j) * heads + head) * 64 + first + column] = value * rsqrtf(128.f) * opens[c];
          } else {
            const float delta = (room.values[j][pass][column] - value) * room.gate[j][pass] * gain[pass];
#pragma unroll
            for (int k = 0; k < 4; ++k) s[c][k] += delta * part[pass][k];
          }
        }
        if (pass == 0 && j) {
          __syncthreads();  // everybody put the row before down long ago
          write(j - 1);
        }
      }
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int k = 0; k < 4; ++k) room.matrix[j & 1][2 * warp + c][k * 32 + lane] = s[c][k];
    }
    __syncthreads();
    write(rows - 1);
    __syncthreads();
    if constexpr (Eights > 1) done = ends ? 0 : begin + rows;
  }
  here.block_tells();
}
}  // namespace honeypot::nano
