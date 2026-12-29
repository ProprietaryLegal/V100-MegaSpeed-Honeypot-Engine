// SPDX-License-Identifier: Apache-2.0
// Qwen4 writes the next layer half to the other bank. In particular no
// block can replace the previous row while a neighbour still needs it.
#include "silu.cuh"

namespace honeypot::drafting {
namespace {
constexpr int Threads = 256, Pack = 8, Width = Threads * Pack;
struct alignas(16) Halves { half x[Pack]; };
struct alignas(16) Values { float x[Pack]; };

// Only the MLP has a restoration factor and a residual gain of 256.
template <bool Mlp>
__global__ void join(draft_qwen_join_t d) {
  const int row = blockIdx.y * d.block + blockIdx.x, lane = threadIdx.x;
  const int at = row * Threads + lane;
  const Halves weight = read<Halves>(d.weight)[lane];
  Values past = read<Values>(d.past)[at], filtered{};
#pragma unroll
  for (int tap = 0; tap < 2; ++tap) {
    if (tap && !blockIdx.x) continue;
    const int source = row - tap, side = 2 + tap;
    const Halves input = read<Halves>(d.input)[source * Threads + lane];
    const Halves base = read<Halves>(d.base)[side * Threads + lane];
    const float delta = number(d.delta, (4 * row + side) * 128 + lane / 2);
#pragma unroll
    for (int i = 0; i < Pack; ++i) {
      float x = __half2float(input.x[i]);
      if constexpr (Mlp) x = __half2float(__float2half_rn(x * (read<float>(d.restore)[source] / 256.f)));
      filtered.x[i] = fmaf(__half2float(base.x[i]) + delta, x, filtered.x[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < Pack; ++i) {
    const float y = __half2float(__float2half_rn(filtered.x[i]));
    const float v = bf(fmaf(y, Mlp ? 256.f : 1.f, past.x[i]));
    past.x[i] = v;
  }
  write<Values>(d.past)[at] = past;
  // Consecutive eights on the way in and out, but the original strided
  // order for the sum of squares. This preserves each rounded sum.
  __shared__ Values parts[Threads];
  parts[lane] = past;
  __syncthreads();
  float sq = 0.f;
#pragma unroll
  for (int i = 0; i < Pack; ++i) {
    const int c = lane + i * Threads;
    const float v = parts[c / Pack].x[c % Pack];
    sq = fmaf(v, v, sq);
  }
  __shared__ float sums[8];
  sq = warp_sum(sq);
  if (!(lane % 32)) sums[lane / 32] = sq;
  __syncthreads();
  const int j = lane % 32;
  const float inverse = rsqrtf(warp_sum(j < 8 ? sums[j] : 0.f) / Width + 1.e-6f);
  Halves result;
#pragma unroll
  for (int i = 0; i < Pack; ++i)
    result.x[i] = __float2half_rn(bf(past.x[i] * inverse * __half2float(weight.x[i])));
  write<Halves>(d.output)[at] = result;
}

const Kernels kernels(join<false>, join<true>);
}
}

int32_t draft_qwen_join(const draft_qwen_join_t* d, void* queue) {
  using namespace honeypot;
  using namespace honeypot::drafting;
  constexpr char Door[] = "draft_qwen_join";
  if (d->block < 2 || d->block > 8 || d->rows < 2 || d->rows > 32 || d->rows % d->block)
    return refuse(Door, "expected whole chat blocks of two to eight rows, at most 32 rows");
  return launch(Door, d->restore ? join<true> : join<false>, dim3(d->block, d->rows / d->block), Threads, *d, queue);
}
