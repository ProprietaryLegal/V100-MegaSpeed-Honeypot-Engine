// SPDX-License-Identifier: Apache-2.0
#include <cooperative_groups.h>
#include "rows.cuh"
#include "qwen_mix.cuh"
#include "../include/state_doors.h"
#include "../common/tiles.cuh"
#include "../multiply/half_tiles.cuh"

namespace {
using namespace honeypot::rows;
using namespace honeypot::mix;

template <class Input>
constexpr int normalizers = Input::readers;
template <>
constexpr int normalizers<Read> = streams;

template <class Input>
__device__ __forceinline__ void normalize(Input a, int stream, int r) {
  if constexpr (requires { a.receive(stream, r); }) {
    a.receive(stream, r);
    return;
  }
  from_stream(a, stream, r, [&](float value, int i) {
    value += f(a.gains)[r * streams + stream] * float(h(a.result)[r * channels + i]);
    return value;
  }, [](float x) { return honeypot::rows::sum(x); });
}

template <class Input>
__global__ void normalize_stream(Input a) { normalize(a, blockIdx.x, blockIdx.y); }

// Single-warp row normalizer shared between 1-row/blk (short prompts) and 8-row/blk (long prompts)
// so both produce bit-identical normalized streams and fused block dots across all row counts.
template <bool Add, bool Block, bool Aligned>
__device__ __forceinline__ void normalize_warp(Read a, int stream, int r, int lane) {
  const size_t wide_off = (size_t(r) * streams + stream) * channels;
  const float* x_in = f(a.wide) + wide_off;
  float* x_out = Add ? f(a.updated) + wide_off : nullptr;
  const half* res = Add ? h(a.result) + size_t(r) * channels : nullptr;
  const float gain = Add ? f(a.gains)[r * streams + stream] : 0.f;

  float4 vals[16];
  float v = 0.f;
#pragma unroll
  for (int it = 0; it < 16; ++it) {
    const int idx = it * 32 + lane;
    const int i = idx * 4;
    float4 q;
    if constexpr (Aligned) {
      q = reinterpret_cast<const float4*>(x_in)[idx];
    } else {
      q = make_float4(x_in[i], x_in[i + 1], x_in[i + 2], x_in[i + 3]);
    }
    if constexpr (Add) {
      const uint2 rh = reinterpret_cast<const uint2*>(res)[idx];
      const float2 r0 = honeypot::as_floats(rh.x), r1 = honeypot::as_floats(rh.y);
      q.x += gain * r0.x;
      q.y += gain * r0.y;
      q.z += gain * r1.x;
      q.w += gain * r1.y;
      if constexpr (Aligned) {
        reinterpret_cast<float4*>(x_out)[idx] = q;
      } else {
        x_out[i] = q.x;
        x_out[i + 1] = q.y;
        x_out[i + 2] = q.z;
        x_out[i + 3] = q.w;
      }
    }
    vals[it] = q;
    v = fmaf(q.x, q.x, v);
    v = fmaf(q.y, q.y, v);
    v = fmaf(q.z, q.z, v);
    v = fmaf(q.w, q.w, v);
  }

  const float inv = rsqrtf(honeypot::warp_sum(v) * (1.f / channels) + 1e-6f);
  float* p = row(a, r);
  if (!lane) p[8192 + rank / 2 + stream] = inv;

  const uint2* nrm = reinterpret_cast<const uint2*>(h(a.norm) + stream * channels);
  uint2* dst = reinterpret_cast<uint2*>(h(p) + stream * channels);
  const uint2* blk = Block ? reinterpret_cast<const uint2*>(h(a.block) + stream * channels) : nullptr;
  float dot[streams]{};

#pragma unroll
  for (int it = 0; it < 16; ++it) {
    const int idx = it * 32 + lane;
    const uint2 nh = __ldg(nrm + idx);
    const float2 n0 = honeypot::as_floats(nh.x), n1 = honeypot::as_floats(nh.y);
    const float4 q = vals[it];
    const float y0 = q.x * inv * (1.f + n0.x);
    const float y1 = q.y * inv * (1.f + n0.y);
    const float y2 = q.z * inv * (1.f + n1.x);
    const float y3 = q.w * inv * (1.f + n1.y);
    dst[idx] = make_uint2(honeypot::as_bits(__floats2half2_rn(y0, y1)),
                          honeypot::as_bits(__floats2half2_rn(y2, y3)));
    if constexpr (Block) {
#pragma unroll
      for (int c = 0; c < streams; ++c) {
        const uint2 bh = __ldg(blk + c * (8192 / 4) + idx);
        const float2 b0 = honeypot::as_floats(bh.x), b1 = honeypot::as_floats(bh.y);
        dot[c] = fmaf(y0, b0.x, dot[c]);
        dot[c] = fmaf(y1, b0.y, dot[c]);
        dot[c] = fmaf(y2, b1.x, dot[c]);
        dot[c] = fmaf(y3, b1.y, dot[c]);
      }
    }
  }
  if constexpr (Block) {
    float* out = p + 4096 + columns * stream + rank;
#pragma unroll
    for (int c = 0; c < streams; ++c) {
      const float s = honeypot::warp_sum(dot[c]);
      if (!lane) out[c] = s;
    }
  }
}

template <bool Add, bool Block, bool Aligned>
__global__ __launch_bounds__(256, 2) void normalize_prompt(Read a) {
  const int r = blockIdx.y * 8 + threadIdx.x / 32;
  if (r < a.rows) normalize_warp<Add, Block, Aligned>(a, blockIdx.x, r, threadIdx.x % 32);
}

template <bool Add, bool Block, bool Aligned>
__global__ __launch_bounds__(32, 16) void normalize_prompt_one(Read a) {
  normalize_warp<Add, Block, Aligned>(a, blockIdx.x, blockIdx.y, threadIdx.x);
}

template <bool Add, bool Block, bool Aligned>
__global__ __launch_bounds__(128, 4) void normalize_prompt_four(Read a) {
  const int r = blockIdx.y * 4 + threadIdx.x / 32;
  if (r < a.rows) normalize_warp<Add, Block, Aligned>(a, blockIdx.x, r, threadIdx.x % 32);
}

static int32_t launch_normalize_prompt(Read a, void* queue) {
  const bool add = a.result != nullptr;
  const bool blk = a.block != nullptr;
  const bool aligned = ((reinterpret_cast<uintptr_t>(a.wide) & 15) == 0) &&
                       (!add || (reinterpret_cast<uintptr_t>(a.updated) & 15) == 0);
  if (a.rows <= 128) {
    const dim3 grid(streams, a.rows);
    if (aligned) {
      if (add && blk) return honeypot::launch("state_mix", normalize_prompt_one<true, true, true>, grid, 32, a, queue);
      if (add && !blk) return honeypot::launch("state_mix", normalize_prompt_one<true, false, true>, grid, 32, a, queue);
      if (!add && blk) return honeypot::launch("state_mix", normalize_prompt_one<false, true, true>, grid, 32, a, queue);
      return honeypot::launch("state_mix", normalize_prompt_one<false, false, true>, grid, 32, a, queue);
    }
    if (add && blk) return honeypot::launch("state_mix", normalize_prompt_one<true, true, false>, grid, 32, a, queue);
    if (add && !blk) return honeypot::launch("state_mix", normalize_prompt_one<true, false, false>, grid, 32, a, queue);
    if (!add && blk) return honeypot::launch("state_mix", normalize_prompt_one<false, true, false>, grid, 32, a, queue);
    return honeypot::launch("state_mix", normalize_prompt_one<false, false, false>, grid, 32, a, queue);
  }
  if (a.rows <= 256) {
    const dim3 grid(streams, (a.rows + 3) / 4);
    if (aligned) {
      if (add && blk) return honeypot::launch("state_mix", normalize_prompt_four<true, true, true>, grid, 128, a, queue);
      if (add && !blk) return honeypot::launch("state_mix", normalize_prompt_four<true, false, true>, grid, 128, a, queue);
      if (!add && blk) return honeypot::launch("state_mix", normalize_prompt_four<false, true, true>, grid, 128, a, queue);
      return honeypot::launch("state_mix", normalize_prompt_four<false, false, true>, grid, 128, a, queue);
    }
    if (add && blk) return honeypot::launch("state_mix", normalize_prompt_four<true, true, false>, grid, 128, a, queue);
    if (add && !blk) return honeypot::launch("state_mix", normalize_prompt_four<true, false, false>, grid, 128, a, queue);
    if (!add && blk) return honeypot::launch("state_mix", normalize_prompt_four<false, true, false>, grid, 128, a, queue);
    return honeypot::launch("state_mix", normalize_prompt_four<false, false, false>, grid, 128, a, queue);
  }
  const dim3 grid(streams, (a.rows + 7) / 8);
  if (aligned) {
    if (add && blk) return honeypot::launch("state_mix", normalize_prompt<true, true, true>, grid, 256, a, queue);
    if (add && !blk) return honeypot::launch("state_mix", normalize_prompt<true, false, true>, grid, 256, a, queue);
    if (!add && blk) return honeypot::launch("state_mix", normalize_prompt<false, true, true>, grid, 256, a, queue);
    return honeypot::launch("state_mix", normalize_prompt<false, false, true>, grid, 256, a, queue);
  }
  if (add && blk) return honeypot::launch("state_mix", normalize_prompt<true, true, false>, grid, 256, a, queue);
  if (add && !blk) return honeypot::launch("state_mix", normalize_prompt<true, false, false>, grid, 256, a, queue);
  if (!add && blk) return honeypot::launch("state_mix", normalize_prompt<false, true, false>, grid, 256, a, queue);
  return honeypot::launch("state_mix", normalize_prompt<false, false, false>, grid, 256, a, queue);
}

namespace dense = honeypot::dense;

struct Down : state_mix_t {
  static constexpr int width = channels, columns = rank + 8;
  __device__ uint4 left(int r, int k) const {
    return dense::eight(h(row(*this, r)) + blockIdx.z * width + k);
  }
  __device__ uint4 right(int c, int k) const {
    const int j = blockIdx.z * width + k;
    if (c < rank) return dense::eight(h(down) + c * 8192 + j);
    if (block && c < rank + streams) return dense::eight(h(block) + (c - rank) * 8192 + j);
    return {};
  }
  __device__ void store(int r, int c, float x, float y) const {
    float* p = row(*this, r) + 4096 + columns * blockIdx.z + c;
    p[0] = x;
    p[1] = y;
  }
};

struct DownTile : state_mix_t {
  static constexpr int width = channels, columns = rank;
  int stream;
  __device__ __forceinline__ const half* row(int r) const {
    return h(honeypot::mix::row(*this, r)) + stream * width;
  }
  __device__ __forceinline__ const half* column(int c) const {
    return h(down) + size_t(c) * 8192 + stream * width;
  }
  __device__ __forceinline__ void store(int r, int c, const honeypot::lines::Eight& e) const {
    honeypot::lines::put(honeypot::mix::row(*this, r) + 4096 + honeypot::mix::columns * stream + c, e);
  }
  __device__ __forceinline__ void store_pair(int r, int c, float x, float y) const {
    *reinterpret_cast<float2*>(honeypot::mix::row(*this, r) + 4096 + honeypot::mix::columns * stream + c) =
        make_float2(x, y);
  }
};

__global__ __launch_bounds__(128, 2) void down_tiles(state_mix_t a) {
  honeypot::tiles::multiply(DownTile{a, int(blockIdx.z)}, 128 * blockIdx.y, 128 * blockIdx.x);
}

__global__ __launch_bounds__(32, 16) void down_warp8x32(state_mix_t a) {
  honeypot::tiles::multiply_warp32<8>(DownTile{a, int(blockIdx.z)}, 8 * blockIdx.y, 32 * blockIdx.x);
}

__global__ __launch_bounds__(32, 16) void down_warp16x32(state_mix_t a) {
  honeypot::tiles::multiply_warp32<16>(DownTile{a, int(blockIdx.z)}, 16 * blockIdx.y, 32 * blockIdx.x);
}

__global__ __launch_bounds__(32, 8) void down_warp32(state_mix_t a) {
  honeypot::tiles::multiply_warp<32>(DownTile{a, int(blockIdx.z)}, 32 * blockIdx.y, 64 * blockIdx.x);
}

template <class Input>
__device__ __forceinline__ void complete(Input a, int row) {
  if constexpr (requires { a.received(row); }) a.received(row);
  finish(a, row);
}

template <class Input>
__global__ void finish_down(Input a) { complete(a, blockIdx.x); }

__device__ half average(float value) { return __float2half_rn(.25f * value); }

struct Up : UpPanel {
  __device__ void write(int r, int i, float value) const {
    h(hidden)[channels * r + i] = average(value);
  }
};

#include "read_mix.cuh"

template <class Input>
__global__ __launch_bounds__(256, 2) void short_streams(Input a) {
  __shared__ MixerRoom room;
  const int block = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int panel = block / streams, stream = block % streams;
  constexpr int readers = (columns / 8) * streams;
  if (block < readers) load_panel(a, room, panel, stream, warp, lane);
  else {
    constexpr int count = normalizers<Input>;
    for (int i = block - readers; i < count * a.rows; i += 160 - readers)
      normalize(a, i % count, i / count);
  }
  cooperative_groups::this_grid().sync();
  if (block < readers) read_panel(a, room, panel, stream, warp, lane);
  cooperative_groups::this_grid().sync();
  if (block < a.rows) complete(a, block);
  cooperative_groups::this_grid().sync();
  if (block < 128) honeypot::mix::up(Up{a}, 2 * block + warp / 4, warp % 4, lane, room.masks[warp / 4]);
}

#include "together.cuh"

template <class Input>
honeypot::Kernels readers() {
  return honeypot::Kernels(normalize_stream<Input>, finish_down<Input>, short_streams<Input>);
}
const auto original = readers<Read>();
const auto pair = readers<honeypot::qwen::Incoming<2, 1>>();
const auto board = readers<honeypot::qwen::Incoming<4, 1>>();
const auto pair_wide = readers<honeypot::qwen::Incoming<2, 2>>();
const auto board_wide = readers<honeypot::qwen::Incoming<4, 2>>();
honeypot::Kernels brought(dense::few<Down, 8>, dense::many<Down, 8>, down_tiles, down_warp8x32, down_warp16x32, down_warp32, together_up,
                          normalize_prompt<true, true, true>, normalize_prompt<true, false, true>,
                          normalize_prompt<false, true, true>, normalize_prompt<false, false, true>,
                          normalize_prompt<true, true, false>, normalize_prompt<true, false, false>,
                          normalize_prompt<false, true, false>, normalize_prompt<false, false, false>,
                          normalize_prompt_four<true, true, true>, normalize_prompt_four<true, false, true>,
                          normalize_prompt_four<false, true, true>, normalize_prompt_four<false, false, true>,
                          normalize_prompt_four<true, true, false>, normalize_prompt_four<true, false, false>,
                          normalize_prompt_four<false, true, false>, normalize_prompt_four<false, false, false>,
                          normalize_prompt_one<true, true, true>, normalize_prompt_one<true, false, true>,
                          normalize_prompt_one<false, true, true>, normalize_prompt_one<false, false, true>,
                          normalize_prompt_one<true, true, false>, normalize_prompt_one<true, false, false>,
                          normalize_prompt_one<false, true, false>, normalize_prompt_one<false, false, false>);
}

template <class Input>
static int32_t read_mix(Input a, void* queue) {
  // The door promises four-byte alignment. Start the vectors at
  // the next 16-byte boundary within the declared scratch space.
  static_assert(8192 + rank / 2 + streams + 3 <= stride);
  a.scratch = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(a.scratch) + 15) & ~uintptr_t{15});
  if (a.rows <= 8) return honeypot::launch_together("state_mix", short_streams<Input>, 160, 256, a, queue);
  constexpr bool fast_norm = std::is_same_v<Input, Read>;
  if constexpr (fast_norm) {
    if (int e = launch_normalize_prompt(a, queue)) return e;
  } else {
    if (int e = honeypot::launch("state_mix", normalize_stream<Input>, dim3(normalizers<Input>, a.rows), 256, a, queue)) return e;
  }
  if ((fast_norm || !a.block) && a.rows > 32) {
    if (a.rows <= 128) {
      const dim3 grid(rank / 32, (a.rows + 7) / 8, streams);
      if (int e = honeypot::launch("state_mix", down_warp8x32, grid, 32, static_cast<state_mix_t>(a), queue)) return e;
    } else if (a.rows <= 256) {
      const dim3 grid(rank / 32, (a.rows + 15) / 16, streams);
      if (int e = honeypot::launch("state_mix", down_warp16x32, grid, 32, static_cast<state_mix_t>(a), queue)) return e;
    } else if (a.rows <= 512) {
      const dim3 grid(rank / 64, (a.rows + 31) / 32, streams);
      if (int e = honeypot::launch("state_mix", down_warp32, grid, 32, static_cast<state_mix_t>(a), queue)) return e;
    } else {
      const dim3 grid(rank / 128, (a.rows + 127) / 128, streams);
      if (int e = honeypot::launch("state_mix", down_tiles, grid, 128, static_cast<state_mix_t>(a), queue)) return e;
    }
  } else {
    const bool small = a.rows <= 256;
    const int tile = small ? 8 : 128;
    const int down_cols = (!fast_norm && a.block) ? columns : rank;
    const dim3 grid((down_cols + tile - 1) / tile, (a.rows + tile - 1) / tile, streams);
    auto project = small ? dense::few<Down, 8> : dense::many<Down, 8>;
    if (int e = honeypot::launch("state_mix", project, grid, small ? 64 : 256, Down{a}, queue)) return e;
  }
  if (int e = honeypot::launch("state_mix", finish_down<Input>, a.rows, 256, a, queue)) return e;
  if (a.rows <= 32) return honeypot::launch("state_mix", together_up, dim3(channels / 8, (a.rows + 7) / 8), 128, Up{a}, queue);
  if (a.rows <= 64) {
    const dim3 tiles((a.rows + 15) / 16, 8192 / 64);
    return honeypot::launch("state_mix", blend_warp16, tiles, 32, BlendTile{Up{a}}, queue);
  }
  if (a.rows <= 256) {
    const dim3 tiles((a.rows + 63) / 64, 8192 / 64);
    return honeypot::launch("state_mix", blend_64x64, tiles, 64, BlendTile{Up{a}}, queue);
  }
  const dim3 tiles((a.rows + 127) / 128, 8192 / 128);
  return honeypot::launch("state_mix", blend_tiles, tiles, 128, BlendTile{Up{a}}, queue);
}

int32_t state_mix(const state_mix_t* d, void* queue) {
  return read_mix(Read{*d, nullptr, nullptr}, queue);
}

int32_t state_add_mix(const state_add_mix_t* d, void* queue) {
  state_mix_t base{d->rows, d->wide, d->norm, d->down, d->up, d->block, d->hidden, d->gains, d->scratch};
  return read_mix(Read{base, d->result, d->wide}, queue);
}

int32_t state_qwen_mix(const state_qwen_mix_t* d, void* queue) {
  using namespace honeypot;
  if (const char* error = qwen::wrong(*d)) return refuse("state_qwen_mix", error);
  const state_mix_t base{d->rows, d->wide, d->norm, d->down, d->up, d->block, d->hidden, d->gains, d->scratch};
  const auto mail = links::mail_of(*d);
  const Read read{base, nullptr, d->wide};
  // Eight rows need pairs beside the down panels. With a separate
  // normalization grid, keep four streams busy until the 32-row tile ends.
  if (d->rows != 8 && d->rows <= 32)
    return d->cards == 2 ? read_mix(qwen::Incoming<2, 1>{read, mail}, queue)
                         : read_mix(qwen::Incoming<4, 1>{read, mail}, queue);
  return d->cards == 2 ? read_mix(qwen::Incoming<2, 2>{read, mail}, queue)
                       : read_mix(qwen::Incoming<4, 2>{read, mail}, queue);
}
