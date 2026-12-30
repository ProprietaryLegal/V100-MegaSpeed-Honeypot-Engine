// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2025-2026 1CatAI and contributors. Changed by PLI Labs.
// From 1CatRT at 651a55f5cd (Apache-2.0), csrc/sm70/kernels/norm_quant/hc_dflash2.cu.
// Keep the BF16 rounding and row scales. Fixed widths, separate gate and up, raw NVFP4 lookup.
#include "silu.cuh"
#include "../common/nvfp4.cuh"

namespace honeypot::drafting {
namespace {

template <bool Peak, int Warps>
__device__ __forceinline__ float reduce(float x) {
  __shared__ float totals[Warps];
  const int lane = threadIdx.x & 31;
  x = Peak ? warp_max(x) : warp_sum(x);
  if (lane == 0) totals[threadIdx.x / 32] = x;
  __syncthreads();
  x = lane < Warps ? totals[lane] : 0.f;
  const float all = Peak ? warp_max(x) : warp_sum(x);
  return __shfl_sync(~0u, all, 0);
}

__device__ __forceinline__ void normalize(float sum, const float* past, const void* weight, half* hidden) {
  const float factor = rsqrtf(reduce<false, 8>(sum) / float(H) + Epsilon);
  for (int c = threadIdx.x; c < H; c += 256)
    hidden[c] = __float2half_rn(bf(past[c] * factor * bf(number(weight, c))));
}

template<class Door>
__global__ void seed(Door d) {
  const int id = blockIdx.x % d.block ? Mask : index_of(d.anchor, blockIdx.x / d.block);
  float* past = write<float>(d.past) + blockIdx.x * H;
  float sum = 0.f;
  for (int c = threadIdx.x; c < H; c += 256) {
    float x = 0;
    if (id >= 0 && id < Words) {
      const int i = id * H + c;
      if constexpr (std::is_same_v<Door, draft_begin_half_t>) {
        x = __half2float(read<half>(d.table)[i]);
      } else {
        const unsigned code = (read<uint8_t>(d.codes)[i / 2] >> (4 * (i & 1))) & 15u;
        const float value = value_of_code(code) * value_of_scale(read<uint8_t>(d.scales)[i / 16]);
        x = __half2float(__float2half_rn(value * d.scale));
      }
    }
    past[c] = x;
    sum = fmaf(x, x, sum);
  }
  normalize(sum, past, d.weight, write<half>(d.hidden) + blockIdx.x * H);
}

__global__ void residual(draft_join_t d) {
  const int offset = blockIdx.x * H;
  float* past = write<float>(d.past) + offset;
  float sum = 0;
  for (int c = threadIdx.x; c < H; c += 256) {
    float x = bf(fmaf(number(d.input, offset + c), 256.f, past[c]));
    past[c] = x;
    sum = fmaf(x, x, sum);
  }
  normalize(sum, past, d.weight, write<half>(d.hidden) + offset);
}

template <class D>
__global__ void convolve(D d) {
  int width = H;
  if constexpr (requires { d.hidden; }) width = d.hidden;
  const int row = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  float y = 0;
#pragma unroll
  for (int tap = 0; tap < 2; ++tap) {
    if (row % d.block >= tap) {
      const int source = row - tap;
      float val = number(d.input, width * source + c);
      if (d.restore)
        val = __half2float(__float2half_rn(val * (read<float>(d.restore)[source] / 256.f)));
      const int i = d.side * 2 + tap;
      const float coeff = number(d.base, i * width + c) + number(d.delta, (4 * row + i) * (width / 16) + c / 16);
      y = fmaf(coeff, val, y);
    }
  }
  write<half>(d.output)[row * width + c] = __float2half_rn(__half2float(__float2half_rn(y)) * d.scale);
}

// A block a row, or a card's share of it; each of its threads has up to `Times` times eight values. `Whole`: the row gets a scale of its own. A card that
// has only a share holds it by a fixed one, so that down needs no scale of any row.
template <int Warps, int Times, bool Whole>
__global__ void product(draft_product_t d) {
  constexpr int Team = Warps * 32;
  const int width = d.columns / 8, row = blockIdx.x * width;
  const auto place = [&](int i) { return int(threadIdx.x) + i * Team; };
  Eight mine[Times];
  float peak = 0;
#pragma unroll
  for (int i = 0; i < Times; ++i)
    if (place(i) < width) {
      mine[i] = Eight(read<uint4>(d.gate)[row + place(i)], read<uint4>(d.up)[row + place(i)]);
      peak = fmaxf(peak, mine[i].peak());
    }
  float by = 1.f;
  if constexpr (Whole) {
    const float scale = scale_for(reduce<true, Warps>(peak));
    if (threadIdx.x == 0) write<float>(d.restore)[blockIdx.x] = scale;
    by = 1.f / scale;  // exact: a power of two
  } else {
#pragma unroll
    for (int i = 0; i < Times; ++i)
#pragma unroll
      for (float& y : mine[i].y) y = held(y);
  }
#pragma unroll
  for (int i = 0; i < Times; ++i)
    if (place(i) < width) write<uint4>(d.output)[row + place(i)] = mine[i].halves(by);
}

__global__ void masks(draft_masks_t d) {
  const int row = blockIdx.x;
  const int source = row + 1 + row / (d.block - 1);
  for (int i = threadIdx.x; i < H / 8; i += 256)
    write<uint4>(d.output)[row * (H / 8) + i] = read<uint4>(d.hidden)[source * (H / 8) + i];
}

const Kernels kernels(seed<draft_begin_t>, seed<draft_begin_half_t>, residual, convolve<draft_filter_t>, convolve<draft_sized_filter_t>, product<26, 3, true>, product<8, 3, true>,
                      product<20, 2, false>, product<20, 1, false>, masks);
}  // namespace
}  // namespace honeypot::drafting

using namespace honeypot;
using namespace honeypot::drafting;

int32_t draft_begin(const draft_begin_t* d, void* queue) {
  if (!chats_ok(d->chats) || !block_ok(d->block)) return refuse("draft_begin", "expected a block of 2 to 16 rows");
  return launch("draft_begin", seed<draft_begin_t>, d->chats * d->block, 256, *d, queue);
}
int32_t draft_begin_half(const draft_begin_half_t* d, void* queue) {
  if (!chats_ok(d->chats) || !block_ok(d->block)) return refuse("draft_begin_half", "expected a block of 2 to 16 rows");
  return launch("draft_begin_half", seed<draft_begin_half_t>, d->chats * d->block, 256, *d, queue);
}
int32_t draft_join(const draft_join_t* d, void* queue) {
  if (d->rows < 2 || d->rows > 256) return refuse("draft_join", "expected 2 to 256 rows");
  return launch("draft_join", residual, d->rows, 256, *d, queue);
}
int32_t draft_filter(const draft_filter_t* d, void* queue) {
  if (!chats_ok(d->chats) || !block_ok(d->block) || (d->side != 0 && d->side != 1) || (d->restore && d->side != 1))
    return refuse("draft_filter", "expected 2 to 16 rows, side 0 or 1, scales only on side 1");
  return launch("draft_filter", convolve<draft_filter_t>, dim3(H / 256, d->chats * d->block), 256, *d, queue);
}
int32_t draft_product(const draft_product_t* d, void* queue) {
  if (d->rows < 2 || d->rows > 256) return refuse("draft_product", "expected 2 to 256 rows");
  if (bool(d->restore) != (d->columns == Mlp || d->columns == 6144)) return refuse("draft_product", "whole rows have a scale of their own, a card's share has none");
  if (d->columns == 6144) return launch("draft_product", product<8, 3, true>, d->rows, 256, *d, queue);
  if (d->columns == Mlp) return launch("draft_product", product<26, 3, true>, d->rows, 832, *d, queue);
  if (d->columns == Mlp / 2) return launch("draft_product", product<20, 2, false>, d->rows, 640, *d, queue);
  if (d->columns == Mlp / 4) return launch("draft_product", product<20, 1, false>, d->rows, 640, *d, queue);
  return refuse("draft_product", "expected 6144 columns, 19968 columns, a half or a quarter of 19968");
}

int32_t draft_masks(const draft_masks_t* d, void* queue) {
  if (!chats_ok(d->chats) || !block_ok(d->block)) return refuse("draft_masks", "expected 1 to 16 blocks of 2 to 16 rows");
  return launch("draft_masks", masks, d->chats * (d->block - 1), 256, *d, queue);
}

int32_t draft_sized_filter(const draft_sized_filter_t* d, void* queue) {
  if (!chats_ok(d->chats) || !block_ok(d->block) || (d->side != 0 && d->side != 1) || (d->restore && d->side != 1)
      || d->hidden < 2048 || d->hidden > H || d->hidden % 256)
    return refuse("draft_sized_filter", "invalid causal filter shape");
  return launch("draft_sized_filter", convolve<draft_sized_filter_t>, dim3(d->hidden / 256, d->chats * d->block), 256, *d, queue);
}
