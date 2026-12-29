// SPDX-License-Identifier: Apache-2.0
#include <math_constants.h>
#include "nano_batch.cuh"

namespace {
using namespace honeypot::rows;
using namespace honeypot::nano::expert;

__global__ void squared(experts_squared_t a) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < a.rows * a.width) h(a.hidden)[i] = activate(float(h(a.hidden)[i]));
}

__global__ void route(experts_choose_ten_t a) {
  __shared__ float logits[512], scores[512];
  __shared__ float input[3072];
  const int row = blockIdx.x;
#pragma unroll
  for (int k = threadIdx.x; k < 3072; k += 1024)
    input[k] = float(h(a.shortcut)[row * 3072 + k]);
  __syncthreads();

  // Each warp owns sixteen experts. Read the shortcut once for four
  // independent sums, keeping each lane's original order of products.
  for (int e = 4 * (threadIdx.x / 32); e < 512; e += 128) {
    float sums[4] = {};
#pragma unroll 4
    for (int k = lane(); k < 3072; k += 32) {
      const float x = input[k];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        sums[j] = fmaf(float(h(a.gate)[(e + j) * 3072 + k]), x, sums[j]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float x = sigmoid(honeypot::warp_sum(sums[j]));
      if (!lane()) {
        logits[e + j] = x;
        scores[e + j] = x + f(a.bias)[e + j];
      }
    }
  }
  __syncthreads();
  // One warp selects winners. No special case at a tie across lanes.
  if (threadIdx.x >= 32) return;
  float total = 0;
  for (int j = 0; j < 10; ++j) {
    int id = lane();
    for (int e = id + 32; e < 512; e += 32)
      if (scores[e] > scores[id]) id = e;
    float best = honeypot::warp_max(scores[id]);
    int winner = scores[id] == best ? id : 512;
#pragma unroll
    for (int n = 16; n; n /= 2) winner = min(winner, __shfl_xor_sync(~0u, winner, n));
    total += logits[winner];
    if (!lane()) {
      ints(a.ids)[10 * row + j] = winner;
      scores[winner] = -CUDART_INF_F;
    }
    __syncwarp();
  }
  if (lane() < 10) {
    int i = 10 * row + lane();
    f(a.gains)[i] = 3.16f * logits[ints(a.ids)[i]] / total;
  }
}

// For a short write, spread the 512 projections across the card. The
// ten 64-bit offers fit exactly in the two result arrays. The top word
// orders the biased FP32 score, the low word breaks ties by lower id.
using Offer = unsigned long long;

__device__ inline Offer* at(experts_choose_ten_t a, int row, int n) {
  return static_cast<Offer*>(n < 5 ? a.ids : a.gains) + 5 * row + n % 5;
}

__global__ void clear_offers(experts_choose_ten_t a) {
  int n = threadIdx.x;
  if (n < a.rows * 10) *at(a, n / 10, n % 10) = 0;
}

__device__ __forceinline__ void offer(experts_choose_ten_t a, int row, int e, float value) {
  float score = value + f(a.bias)[e];
  unsigned bits = __float_as_uint(score == 0.f ? 0.f : score);
  bits = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
  Offer bid = (Offer(bits) << 32) | ~unsigned(e);
  // Each address keeps the largest offer it ever sees. Every other
  // offer moves on exactly once, including one displaced by a later warp.
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    Offer previous = atomicMax(at(a, row, i), bid);
    if (!previous) return;
    bid = min(previous, bid);
  }
}

__global__ void compete(experts_choose_ten_t a) {
  const int e = warp() % 512, row = warp() / 512;
  const float value = gate_score(a, row, e);
  if (!lane()) offer(a, row, e, value);
}

// At sixteen rows the one-block-per-row router leaves most SMs idle.
// Read each gate row once for four shortcuts. Preserve each original
// lane's sequence of FMAs and the order of the shuffle reduction.
__global__ void compete_four(experts_choose_ten_t a) {
  const int e = warp() % 512, first = (warp() / 512) * 4;
  float sum[4]{};
#pragma unroll 4
  for (int k = lane(); k < 3072; k += 32) {
    const float weight = float(h(a.gate)[e * 3072 + k]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = first + i < a.rows ? first + i : first;
      sum[i] = fmaf(weight, float(h(a.shortcut)[r * 3072 + k]), sum[i]);
    }
  }
  float score = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float value = honeypot::warp_sum(sum[i]);
    if (lane() == i) score = value;
  }
  if (lane() < 4 && first + lane() < a.rows)
    offer(a, first + lane(), e, sigmoid(score));
}

__global__ void settle(experts_choose_ten_t a) {
  __shared__ float logits[10];
  __shared__ int ids[10];
  const int i = threadIdx.x / 32, row = blockIdx.x;
  int e = int(~unsigned(*at(a, row, i)));
  float value = gate_score(a, row, e);
  if (!lane()) {
    ids[i] = e;
    logits[i] = value;
  }
  __syncthreads();
  // Reproject the ten winners. Subtracting the bias from a rounded
  // score would lose bits before normalizing the gains.
  int j = threadIdx.x;
  if (j < 10) {
    float total = 0;
#pragma unroll
    for (int n = 0; n < 10; ++n) total += logits[n];
    ints(a.ids)[10 * row + j] = ids[j];
    f(a.gains)[10 * row + j] = 3.16f * logits[j] / total;
  }
}

__global__ void inner(experts_latent_t a) {
  int i = warp(), slot = i / a.width;
  if (slot >= a.rows * 10) return;
  int row = ints(a.ids)[slot] * a.width + i % a.width;
  float x = project(a.w1, a.s1, row, h(a.x) + slot / 10 * 768, 768);
  if (!lane()) h(a.mid)[i] = activate(x);
}

// One block handles 64 neurons of one expert. The reverse lookup is
// local: no planner, counters or new storage in the pack. Each index is
// the original (row, choice) pair, so the order of W2's sum never changes.
constexpr int Neurons = 64;
constexpr int Batch = 8;

__global__ void prompt_inner(experts_latent_t a) {
  __shared__ int selected[4096], count;
  __shared__ __align__(16) half input[Batch][768];
  const int t = threadIdx.x, expert = blockIdx.y;
  const int column = blockIdx.x * Neurons;
  // A complete window fits even if the IDs repeat within a row.
  for (int start = 0; start < a.rows * 10; start += 4096) {
    if (!t) count = 0;
    __syncthreads();
    const int end = min(a.rows * 10, start + 4096);
    for (int i = start + t; i < end; i += 256) {
      if (ints(a.ids)[i] == expert) selected[atomicAdd(&count, 1)] = i;
    }
    __syncthreads();
    for (int base = 0; base < count; base += Batch) {
      int active = min(Batch, count - base);
      for (int i = t; i < Batch * 96; i += 256) {
        int r = i / 96, k = i % 96;
        int source = selected[base + (r < active ? r : 0)] / 10;
        reinterpret_cast<uint4*>(input[r])[k] = reinterpret_cast<const uint4*>(a.x)[source * 96 + k];
      }
      __syncthreads();
      for (int n = column + t / 32; n < column + Neurons; n += 8) {
        int row = expert * a.width + n;
        const auto* bytes = static_cast<const uint8_t*>(a.w1) + row * 384;
        const auto* scales = static_cast<const uint8_t*>(a.s1) + row * 24;
        float sum[Batch] = {};
#pragma unroll 4
        for (int i = lane(); i < 384; i += 32) {
          float2 weight = unpack(bytes[i]);
          unsigned scale = scales[i / 16];
          float factor = __uint_as_float(scale ? scale << 23 : 1u << 22);
#pragma unroll
          for (int r = 0; r < Batch; ++r) {
            float2 x = __half22float2(reinterpret_cast<const half2*>(input[r])[i]);
            float product = weight.x * x.x + weight.y * x.y;
            sum[r] += __fmul_rn(product, factor);
          }
        }
#pragma unroll
        for (int r = 0; r < Batch; ++r) {
          float x = honeypot::warp_sum(sum[r]);
          if (!lane() && r < active) h(a.mid)[selected[base + r] * a.width + n] = activate(x);
        }
      }
      __syncthreads();
    }
    __syncthreads();
  }
}

__global__ void strip_inner(experts_latent_t a) {
  first_four(a, warp() * Strip);
}

__global__ void strip_outer(experts_latent_t a) {
  __shared__ float products[10 * Strip];
  const int i = blockIdx.x * Strip, choice = threadIdx.x / 32;
  last_four(a, i / 768 * 10 + choice, i % 768, products + choice * Strip);
  __syncthreads();
  combine<Strip>(a, i, products);
}

__global__ void outer(experts_latent_t a) {
  int i = warp(), first = i / 768 * 10;
  float result = 0;
  for (int j = first; j < first + 10; ++j) {
    int row = ints(a.ids)[j] * 768 + i % 768;
    float x = project(a.w2, a.s2, row, h(a.mid) + j * a.width, a.width);
    result += f(a.gains)[j] * x;
  }
  if (!lane()) h(a.output)[i] = result;
}
honeypot::Kernels brought(squared, route, clear_offers, compete, compete_four, settle, inner, prompt_inner, strip_inner, strip_outer, outer,
                         grouped<true, 1024>, grouped<false, 1024>, grouped<true, 2048>, grouped<false, 2048>);
}  // namespace

int32_t experts_squared(const experts_squared_t* d, void* queue) {
  return honeypot::launch("experts_squared", squared, (d->rows * d->width + 255) / 256, 256, *d, queue);
}
int32_t experts_choose_ten(const experts_choose_ten_t* d, void* queue) {
  // The door permits 4-byte alignment. Only the aligned layout used
  // by the family allows two result words to form one atomic offer.
  if (d->rows <= 24 && !((uintptr_t(d->ids) | uintptr_t(d->gains)) & 7)) {
    int code = honeypot::launch("experts_choose_ten", clear_offers, 1, d->rows <= 8 ? 96 : 256, *d, queue);
    if (code) return code;
    const int cohorts = d->rows <= 8 ? d->rows : (d->rows + 3) / 4;
    code = honeypot::launch("experts_choose_ten", d->rows <= 8 ? compete : compete_four, cohorts * 64, 256, *d, queue);
    if (code) return code;
    return honeypot::launch("experts_choose_ten", settle, d->rows, 320, *d, queue);
  }
  return honeypot::launch("experts_choose_ten", route, d->rows, 1024, *d, queue);
}
int32_t experts_latent(const experts_latent_t* d, void* queue) {
  if (d->rows >= 9 && d->rows <= 64 && (d->width == 1024 || d->width == 2048)) {
    int code = honeypot::launch("experts_latent", d->width == 1024 ? grouped<true, 1024> : grouped<true, 2048>,
                                d->width, 256, *d, queue);
    if (code) return code;
    return honeypot::launch("experts_latent", d->width == 1024 ? grouped<false, 1024> : grouped<false, 2048>,
                            768, 256, *d, queue);
  }
  if (d->rows <= 8 && (d->width == 1024 || d->width == 2048)) {
    int code = honeypot::launch("experts_latent", strip_inner, d->rows * 10 * d->width / (8 * Strip), 256, *d, queue);
    if (code) return code;
    return honeypot::launch("experts_latent", strip_outer, d->rows * (768 / Strip), 320, *d, queue);
  }
  int code = d->rows >= 256 && d->width % Neurons == 0
      ? honeypot::launch("experts_latent", prompt_inner, dim3(d->width / Neurons, 512), 256, *d, queue)
      : honeypot::launch("experts_latent", inner, (d->rows * 10 * d->width + 7) / 8, 256, *d, queue);
  if (code) return code;
  return honeypot::launch("experts_latent", outer, d->rows * 96, 256, *d, queue);
}
