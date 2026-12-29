// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "nano_product.cuh"

namespace honeypot::nano::expert {

// One block owns a column of every selected expert. Each warp takes
// one expert at a time. The links may be in any order because every
// sum goes back to its original (row, router choice).
struct Choices {
  int head[512], next[64 * 10], active[512], count;

  __device__ __forceinline__ void group(const int* ids, int slots) {
    const int t = threadIdx.x;
    if (!t) count = 0;
    head[t] = head[t + 256] = -1;
    __syncthreads();
    for (int i = t; i < slots; i += 256) {
      const int id = ids[i];
      next[i] = atomicExch(head + id, i);
      if (next[i] == -1) active[atomicAdd(&count, 1)] = id;
    }
    __syncthreads();
  }
};

// Keep four row sums in registers. For a fifth row or more, keep this
// warp's compressed weight and exponent in shared memory as well.
// Each weight is fetched from the card only on the first visit.
template <bool Inner, int Width>
__global__ void grouped(experts_latent_t a) {
  constexpr int input = Inner ? 768 : Width;
  constexpr int columns = Inner ? Width : 768;
  constexpr int chunk = 4;
  __shared__ Choices choices;
  __shared__ uint16_t saved[8][input / 2];
  __shared__ float result[Inner ? 1 : 64 * 10];
  choices.group(ints(a.ids), a.rows * 10);
  const int w = threadIdx.x / 32, col = blockIdx.x;
  const auto* values = static_cast<const half2*>(Inner ? a.x : a.mid);
  for (int p = w; p < choices.count; p += 8) {
    const int id = choices.active[p], row = id * columns + col;
    const auto* bytes = static_cast<const uint8_t*>(Inner ? a.w1 : a.w2) + row * (input / 2);
    const auto* scales = static_cast<const uint8_t*>(Inner ? a.s1 : a.s2) + row * (input / 32);
    bool first = true;
    int cursor = choices.head[id];
    do {
      int slots[chunk];
#pragma unroll
      for (int j = 0; j < chunk; ++j) {
        slots[j] = cursor;
        if (cursor >= 0) cursor = choices.next[cursor];
      }
      float sums[chunk]{};
#pragma unroll 4
      for (int k = lane(); k < input / 2; k += 32) {
        unsigned packed;
        if (first) {
          packed = unsigned(bytes[k]) | (unsigned(scales[k / 16]) << 8);
          if (cursor >= 0) saved[w][k] = uint16_t(packed);
        } else {
          packed = saved[w][k];
        }
        const unsigned exponent = packed >> 8;
        const float factor = __uint_as_float(exponent ? exponent << 23 : 1u << 22);
        const float2 weight = unpack(packed & 255);
#pragma unroll
        for (int j = 0; j < chunk; ++j) {
          if (slots[j] < 0) continue;
          const int source = Inner ? slots[j] / 10 : slots[j];
          const float2 x = __half22float2(values[source * (input / 2) + k]);
          const float pair = weight.x * x.x + weight.y * x.y;
          sums[j] += __fmul_rn(pair, factor);
        }
      }
#pragma unroll
      for (int j = 0; j < chunk; ++j) {
        if (slots[j] < 0) continue;
        float value = warp_sum(sums[j]);
        if (!lane()) {
          if constexpr (Inner) h(a.mid)[slots[j] * Width + col] = activate(value);
          else result[slots[j]] = value;
        }
      }
      first = false;
    } while (cursor >= 0);
  }
  if constexpr (!Inner) {
    __syncthreads();
    const int r = threadIdx.x;
    if (r < a.rows) {
      float sum = 0;
#pragma unroll
      for (int j = 0; j < 10; ++j) sum += f(a.gains)[r * 10 + j] * result[r * 10 + j];
      h(a.output)[r * 768 + col] = sum;
    }
  }
}
}  // namespace honeypot::nano::expert
