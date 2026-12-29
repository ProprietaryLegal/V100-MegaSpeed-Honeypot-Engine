// SPDX-License-Identifier: Apache-2.0
#define HONEYPOT_QWEN_WALK
#include "delta.cu"
#undef HONEYPOT_QWEN_WALK

namespace honeypot::delta::wide {
template <int Cards>
__global__ void prepare(Delta<Cards> a) { prepare_row<false, true, Cards>(a, warp(), blockIdx.y); }

template <int Cards>
__global__ void finish(Delta<Cards> a) { norm_row<Cards>(a, warp(), blockIdx.y); }

// A warp, instead of four, keeps the next group of queries and keys.
// All four quarters still own the original eight value columns.
struct Frame {
  float4 key[4][9], query[4][9];
  float2 gate;
  float values[8];
};

template <int Cards>
__global__ void walk(Delta<Cards> a) {
  constexpr int stride = 8192 / Cards, count = 4;
  const int t = lane(), quarter = t / 8, col = t % 8;
  const int v = blockIdx.x * 8 + col, head = v / 128;
  const int base = head * 16384 + quarter * 4096 + v % 128;
  float4 state[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float* src = f(a.before) + base + j * 512;
    state[j] = make_float4(src[0], src[128], src[256], src[384]);
  }
  // Each quarter brings the values for one row. Stage the next four
  // rows in registers while the current four update the state.
  float4 key[count], query[count];
  float value;
  float2 gate;
  const auto fetch = [&](int start) {
#pragma unroll
    for (int j = 0; j < count; ++j) {
      if (start + j < a.rows) {
        const float* q = f(a.scratch) + (start + j) * stride + head / 2 * 128;
        query[j] = reinterpret_cast<const float4*>(q)[t];
        key[j] = reinterpret_cast<const float4*>(q + 2048 / Cards)[t];
      }
    }
    if (t < count && start + t < a.rows)
      gate = static_cast<const float2*>(a.output)[(start + t) * (1024 / Cards) + head];
    if (start + quarter < a.rows) value = f(a.scratch)[(start + quarter) * stride + 4096 / Cards + v];
  };
  __shared__ Frame frames[count];
  fetch(0);
  for (int start = 0; start < a.rows; start += count) {
    const int size = min(a.rows - start, count);
    __syncwarp();
#pragma unroll
    for (int j = 0; j < count; ++j) {
      frames[j].query[quarter][col] = query[j];
      frames[j].key[quarter][col] = key[j];
    }
    if (t < count) frames[t].gate = gate;
    frames[quarter].values[col] = value;
    __syncwarp();
    fetch(start + count);
#pragma unroll
    for (int j = 0; j < count; ++j) {
      if (j >= size) break;
      const Frame& step = frames[j];
      float dot = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) dot = product(dot, state[i], step.key[quarter][i]);
      const float g = step.gate.x;
      const float u = (step.values[col] - g * reduce(dot)) * step.gate.y;
      float y = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        gdn_upd_f4_1step(state[i], g, u, step.key[quarter][i]);
        y = product(y, state[i], step.query[quarter][i]);
      }
      y = reduce(y) * rsqrtf(128.f);
      if (!quarter) f(a.scratch)[(start + j) * stride + 4096 / Cards + v] = y;
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float* dst = f(a.matrices) + base + j * 512;
    dst[0] = state[j].x;
    dst[128] = state[j].y;
    dst[256] = state[j].z;
    dst[384] = state[j].w;
  }
}
#include "qwen_tile.cuh"
Kernels kernels(tile::gram, tile::sweep, prepare<2>, prepare<4>, walk<2>, walk<4>, finish<2>, finish<4>);

template <int Cards, bool Block = false>
int run(const state_delta_part_t& d, void* queue, const char* name) {
  if (int e = launch(name, prepare<Cards>, dim3(8 / Cards, d.rows), 256, d, queue)) return e;
  if constexpr (Block) {
    static_assert(Cards == 4);
    if (int e = launch(name, tile::gram, dim3(4, (d.rows + tile::T - 1) / tile::T), 256, d, queue)) return e;
    if (int e = launch(name, tile::sweep, 64, 128, d, queue)) return e;
  } else if (int e = launch(name, walk<Cards>, 512 / Cards, 32, d, queue)) return e;
  return launch(name, finish<Cards>, dim3(4 / Cards, d.rows), 256, d, queue);
}

template <int First, int Last, bool Block = false, class D>
int advance(const D* d, void* queue, const char* name) {
  if ((d->cards != 2 && d->cards != 4) || d->rank < 0 || d->rank >= d->cards ||
      d->rows < First || d->rows > Last || d->keep != 1 || uintptr_t(d->scratch) % 16)
    return honeypot::refuse(name, "invalid rank, rows, snapshot count or alignment");
  const state_delta_part_t a{d->rank, d->cards, d->rows, d->keep, d->projected, d->conv, d->decay, d->bias,
                             d->norm, d->past, d->before, d->history, d->matrices, d->output, d->scratch};
  if constexpr (Block) {
    if (d->cards != 4 || uintptr_t(d->output) % 16)
      return honeypot::refuse(name, "expected four cards and a 16-byte aligned output");
    return run<4, true>(a, queue, name);
  }
  return d->cards == 2 ? run<2>(a, queue, name) : run<4>(a, queue, name);
}
}  // namespace honeypot::delta::wide

int32_t state_qwen_long_delta(const state_qwen_long_delta_t* d, void* queue) {
  return honeypot::delta::wide::advance<1024, 4096>(d, queue, "state_qwen_long_delta");
}

int32_t state_qwen_turn_delta(const state_qwen_turn_delta_t* d, void* queue) {
  return honeypot::delta::wide::advance<512, 1023>(d, queue, "state_qwen_turn_delta");
}

int32_t state_qwen_block_delta(const state_qwen_block_delta_t* d, void* queue) {
  return honeypot::delta::wide::advance<1024, 4096, true>(d, queue, "state_qwen_block_delta");
}
