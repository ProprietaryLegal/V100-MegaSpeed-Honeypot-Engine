// SPDX-License-Identifier: Apache-2.0
// The recurrent mixer of Nano's layers in a walk: the sums and corrections of state/nano_rows.cuh, to the last bit, in another order of the work. There the filters, the matrices and their
// outputs are launches behind each other, and a warp loads what a row needs when it comes to that row; beside the experts' codes every such load takes 2,000 steps of the clock (MEASURED on a
// V100: 48 us of a layer for four rows). Here a block filters the channels that its columns need by itself, and everything is on its way at once.
#pragma once
#include <type_traits>
#include "../state/banks.cuh"
#include "../state/nano_rows.cuh"
#include "nano_list.cuh"

namespace honeypot::nano {

// A block has sixteen columns of one head's matrix, two a warp, and goes through eight rows of a chat at a time.
constexpr int Columns16 = 16, Stretch = 8;
struct StateRoom {
  float vectors[Stretch][4][2][32][2];  // of each row the head's three keys and its query: a lane's four numbers, which are thirty-two apart, by twos
  float4 gain[Stretch];                 // one over the length of each of these
  float gates[Stretch][4];              // of the three keys, and behind them how much of the matrix stays
  float values[Stretch][Columns16][4];  // of a column: what each key brings, and behind that how far the output is open
  float2 matrix[2][128 * Columns16 / 2];  // as a row leaves it: goes out while the next row is worked on
};
static_assert(sizeof(StateRoom) <= sizeof(walk::Hall::room));
// Where two columns of the matrix lie, turned by the row: so no load or store of a warp meets a bank more often than it must. Sixteen rows on it is the same turn.
constexpr int Pairs8 = Columns16 / 2;
__device__ __forceinline__ int pair_at(int row, int pair) { return row * Pairs8 + (pair + (row >> 1)) % Pairs8; }
// Sixteen bytes at once: without this the compiler makes four stores of it, which take three times as long.
__device__ __forceinline__ void put_four(float* to, float2 x, float2 y) {
  asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(to), "f"(x.x), "f"(x.y), "f"(y.x), "f"(y.y) : "memory");
}

// The next of several addresses that lie equally far apart, made from the one before it: left to itself the compiler keeps a product for each of them.
template <class T>
__device__ __forceinline__ T* further(T* at, size_t by) {
  asm("add.s64 %0, %1, %2;" : "=l"(at) : "l"(at), "l"(by * sizeof(T)));
  return at;
}

// rows::silu(), without the branch that the compiler needs for a sum beyond 2^126: what comes of such a one is nothing in a half, by this way too. All others have the same bits. So several rows can be
// worked on beside each other.
__device__ __forceinline__ float opened_by(float x) {
  const float sum = fminf(1.f + expf(-x), 0x1p125f);
  float over;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(over) : "f"(sum));
  return x * fmaf(over, -fmaf(sum, over, -1.f), over);
}

__device__ __forceinline__ void recur_step(Here& here) {
  using namespace rows;
  const auto door = [&]() -> const state_gdp_t& { return here.step().as<state_gdp_t>(); };
  StateRoom& room = *reinterpret_cast<StateRoom*>(here.room());
  const auto two = [](const half* at) { return __ldcg(reinterpret_cast<const uint32_t*>(at)); };
  constexpr int Keys = 256, Pairs = Keys + 3 * Columns16 / 2;  // of channels: those of the four vectors, and those of the values

  bool waited = false;
  int done = 0;  // rows of this chat, if it has more than a stretch: then what they left lies where the next ones look for it
#pragma unroll 1
  for (int share = here.block(); share < door().groups * door().heads * 4; share += done ? 0 : here.step().blocks) {
    // Both anew in every turn: or all that hangs on them is worked out in front of the loop and kept through it.
    const int t = here.thread(), warp = t >> 5, lane = t & 31, heads = here.anew(door().heads), width = 704 * heads;
    const int group = share / (heads * 4), head = share / 4 % heads, quarter = share % 4, first = quarter * Columns16;
    const int4 span = __ldcg(reinterpret_cast<const int4*>(ints(door().banked) + 4 * group));
    const int stride = heads * 128 * 64, begin = Eights == 1 ? 0 : done, rows = Eights == 1 ? span.y : min(span.y - begin, Stretch), front = span.x + begin;
    const bool ends = Eights == 1 || begin + rows == span.y, all = Eights == 1 || span.y <= Stretch;  // of a chat with more rows only what the last one leaves is kept
    const bool lives = span.z >= 0;
    const Banks banks(span.w);
    half* const tail = h(door().tail) + size_t(max(span.z, 0)) * 10 * 3 * width;
    float* const state = f(door().state) + size_t(max(span.z, 0)) * 10 * stride + head * 128 * 64 + first;
    const auto channel = [&](int i) {
      return i < Keys ? (i / 64 == 3 ? head : heads + 3 * head + i / 64) * 128 + i % 64 * 2 : 512 * heads + (3 * head + (i - Keys) / 8) * 64 + first + (i - Keys) % 8 * 2;
    };
    const size_t apart = size_t(heads) * 772;  // two rows
    const half* const raw = h(door().projected) + front * apart;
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
        const half* from = begin ? raw - 3 * apart + c : tail + size_t(banks.from) * 3 * width + c;
#pragma unroll
        for (int k = 0; k < 3; ++k) past[q][k] = two(from), from = further(from, begin ? apart : width);
      }
      if (lives && !begin) before[q] = __ldcg(reinterpret_cast<const float4*>(state + size_t(banks.from) * stride + i / 4 * 64 + i % 4 * 4));
    }
    if (!waited) here.wait(), waited = true;
    if (!lives) {
      for (int j = 0; j < span.y; ++j)
        if (t < Columns16) f(door().gated)[((span.x + j) * heads + head) * 64 + first + t] = 0;
      continue;
    }
#pragma unroll
    for (int q = 0; q < 2; ++q)
      if (t + q * 256 < Pairs) {
        const half* from = raw + channel(t + q * 256);
#pragma unroll
        for (int j = 0; j < Stretch; ++j) {
          if (j < rows) now[q][j] = two(from);
          from = further(from, apart);
        }
      }
    // The few numbers of a row that no filter goes over.
    const int j = t / 8, what = t % 8;
    uint32_t opened = 0;
    half one{};
    if (j < rows) {
      const half* const from = raw + j * apart;
      opened = two(from + 704 * heads + head * 64 + first + what * 2);
      if (what > 3) one = from[what == 7 ? 768 * heads + head : 769 * heads + head * 3 + what - 4];
    }
    const float slow = what == 7 ? -expf(float(h(door().decay)[head])) : 0, bias = what == 7 ? float(h(door().bias)[head]) : 0;

    if (!begin)
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        float2* const to = room.matrix[1] + q * 64 * Pairs8;
        to[pair_at(t / 4, t % 4 * 2)] = {before[q].x, before[q].y}, to[pair_at(t / 4, t % 4 * 2 + 1)] = {before[q].z, before[q].w};
      }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int i = t + q * 256;
      if (i >= Pairs) continue;
      const float2 w01 = as_floats(taps[q].x), w23 = as_floats(taps[q].y), v01 = as_floats(taps[q].z), v23 = as_floats(taps[q].w);
      static_assert(Keys == 256);
      const bool vectors = q == 0, keeps = !vectors || t / 64 == quarter;  // four blocks filter a head's vectors: each writes one of them down
      half* const down = tail + channel(i);
      const auto seen = [&](int j) { return j < 0 ? past[q][j + 3] : now[q][j]; };
      // So many rows at once, from the row `from` on.
      const auto filter = [&](int from, auto count) __attribute__((always_inline)) {
        constexpr int Many = decltype(count)::value;
        half2 made[Many];
#pragma unroll
        for (int k = 0; k < Many; ++k) {
          const float2 a = as_floats(seen(from + k - 3)), b = as_floats(seen(from + k - 2)), d = as_floats(seen(from + k - 1)), e = as_floats(seen(from + k));
          const float one = a.x * w01.x + b.x * w01.y + d.x * w23.x + e.x * w23.y, other = a.y * v01.x + b.y * v01.y + d.y * v23.x + e.y * v23.y;
          made[k] = __floats2half2_rn(opened_by(one), opened_by(other));
        }
#pragma unroll
        for (int k = 0; k < Many; ++k) {
          const int j = from + k, at = t % 64;
          if (j >= rows) break;
          float* const to = vectors ? &room.vectors[j][t / 64][at / 32][at % 16 * 2][at / 16 % 2] : &room.values[j][t % 8 * 2][t / 8];
          to[0] = __low2float(made[k]), to[vectors ? 2 : 4] = __high2float(made[k]);
          if (!keeps) continue;
          const auto keep = [&](int bank) {
            half* const at = down + size_t(bank) * 3 * width;
            *reinterpret_cast<uint32_t*>(at) = seen(j - 2), *reinterpret_cast<uint32_t*>(at + width) = seen(j - 1), *reinterpret_cast<uint32_t*>(at + 2 * width) = seen(j);
          };
          const bool last = ends && j + 1 == rows;
          if (all || last) keep(banks.behind(j, span.y));
          if (last && banks.keeps) keep(Banks::Prompt);
        }
      };
      if (rows == 1) {
        filter(0, std::integral_constant<int, 1>());
      } else {
        filter(0, std::integral_constant<int, 4>());
        if (rows > 4) filter(4, std::integral_constant<int, 4>());
      }
    }
    if (j < rows) {
      const float2 x = as_floats(opened);
      room.values[j][what * 2][3] = opened_by(x.x), room.values[j][what * 2 + 1][3] = opened_by(x.y);
      if (what == 7) {
        const float x = float(one) + bias;
        room.gates[j][3] = expf(slow * (fmaxf(x, 0.f) + log1pf(expf(-fabsf(x)))));
      } else if (what > 3) room.gates[j][what - 4] = sigmoid(float(one));
    }
    __syncthreads();
#pragma unroll 1
    for (int i = warp; i < rows * 4; i += BlockWarps) {
      float squared = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float z = room.vectors[i / 4][i % 4][k / 2][lane][k % 2];
        squared += z * z;
      }
      const float g = rsqrtf(warp_sum(squared) + 1.e-6f);
      if (!lane) (&room.gain[i / 4].x)[i % 4] = g;
    }
    float s[2][4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 two = room.matrix[1][pair_at(lane, warp) + k * 32 * Pairs8];
      s[0][k] = two.x, s[1][k] = two.y;
    }
    __syncthreads();
    // What row j has left goes to the card's memory.
    const auto write = [&](int j) __attribute__((always_inline)) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int i = t + q * 256;
        const float2* const from = room.matrix[j & 1] + q * 64 * Pairs8;
        const float2 x = from[pair_at(t / 4, t % 4 * 2)], y = from[pair_at(t / 4, t % 4 * 2 + 1)];
        const bool last = ends && j + 1 == rows;
        if (all || last) put_four(state + size_t(banks.behind(j, span.y)) * stride + i / 4 * 64 + i % 4 * 4, x, y);
        if (last && banks.keeps) put_four(state + size_t(Banks::Prompt) * stride + i / 4 * 64 + i % 4 * 4, x, y);
      }
    };
#pragma unroll 1
    for (int j = 0; j < rows; ++j) {
      // Both columns of a warp are multiplied by all of it; each half of it adds up one of them and says what comes of that.
      const int own = lane >> 4, column = 2 * warp + own;
      const float4 gain = room.gain[j], gates = *reinterpret_cast<const float4*>(room.gates[j]), brings = *reinterpret_cast<const float4*>(room.values[j][column]);
      float part[4][4];
#pragma unroll
      for (int pass = 0; pass < 4; ++pass)
#pragma unroll
        for (int k = 0; k < 4; k += 2) {
          const float2 two = *reinterpret_cast<const float2*>(room.vectors[j][pass][k / 2][lane]);
          part[pass][k] = two.x, part[pass][k + 1] = two.y;
        }
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int k = 0; k < 4; ++k) s[c][k] *= gates.w;
#pragma unroll
      for (int pass = 0; pass < 4; ++pass) {
        const float by = pass == 0 ? gain.x : pass == 1 ? gain.y : pass == 2 ? gain.z : gain.w;
        float inner[2] = {};
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
          for (int c = 0; c < 2; ++c) inner[c] += s[c][k] * part[pass][k];
        float sum = (own ? inner[1] : inner[0]) + __shfl_xor_sync(~0u, own ? inner[0] : inner[1], 16);
#pragma unroll
        for (int mask = 8; mask; mask >>= 1) sum += __shfl_xor_sync(~0u, sum, mask);
        // Round the projection before subtracting it from V, as in the shared query/key loop. An FMA here changes the saved state.
        const float value = __fmul_rn(sum, by);
        if (pass == 3) {
          if (lane % 16 == 0) f(door().gated)[((front + j) * heads + head) * 64 + first + column] = value * rsqrtf(128.f) * brings.w;
        } else {
          const float gate = pass == 0 ? gates.x : pass == 1 ? gates.y : gates.z, brought = pass == 0 ? brings.x : pass == 1 ? brings.y : brings.z;
          const float delta = (brought - value) * gate * by, other = __shfl_xor_sync(~0u, delta, 16), deltas[2] = {own ? other : delta, own ? delta : other};
#pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int k = 0; k < 4; ++k) s[c][k] += deltas[c] * part[pass][k];
        }
        if (pass == 0 && j) {
          __syncthreads();  // everybody put the row before down long ago
          write(j - 1);
        }
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) room.matrix[j & 1][pair_at(lane, warp) + k * 32 * Pairs8] = {s[0][k], s[1][k]};
    }
    __syncthreads();
    write(rows - 1);
    __syncthreads();
    if constexpr (Eights > 1) done = ends ? 0 : begin + rows;
  }
  here.block_tells();
}
}  // namespace honeypot::nano
